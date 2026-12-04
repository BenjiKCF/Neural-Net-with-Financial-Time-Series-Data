"""Opt-in Mixer research variants, outside the frozen model catalog.

These are local designs for controlled experiments, not reproductions of a
flagship architecture. Every forecast has shape ``[sample, horizon]``. With one
horizon and one loop, the Mixer has the original initialization, parameter names
and numerical forward pass. Additional loop passes reuse the same parameters.
"""

from __future__ import annotations

import torch
from torch import nn

from financial_ts.architectures.financial import (
    SCALES,
    MultiScaleResidualMixerEncoder,
    _clean_inputs,
    _trailing_moments,
    _validate_dimensions,
)
from financial_ts.model import _TemporalEncoder

PART4_ARCHITECTURES = (
    "multiscale_residual_mixer",
    "transformer",
    "mixer_moe",
    "looped_mixer",
    "looped_mixer_moe",
)


def validate_horizons(horizons) -> tuple[int, ...]:
    """Return distinct, increasing positive trading-session forecast horizons."""
    if (
        not isinstance(horizons, (tuple, list))
        or not horizons
        or any(type(horizon) is not int or horizon < 1 for horizon in horizons)
        or list(horizons) != sorted(set(horizons))
    ):
        raise ValueError("horizons must be distinct increasing positive integers")
    return tuple(horizons)


def _positive_integer(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _zero_head(head):
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)


class Part4MixerEncoder(MultiScaleResidualMixerEncoder):
    """Causal Mixer with shared recurrent passes and separate horizon readouts.

    ``num_layers`` counts unique blocks and ``loop_steps`` counts applications
    of that same stack. Effective block depth is their product; parameter count
    is independent of ``loop_steps``. No pass embeddings or pass-specific
    normalizations are added, so the one-pass control is an exact special case.
    """

    def __init__(self, *, horizons=(1,), loop_steps=1, **dimensions):
        self.horizons = validate_horizons(horizons)
        _positive_integer("loop_steps", loop_steps)
        super().__init__(**dimensions)
        self.loop_steps = loop_steps
        self.aux_loss = None
        if len(self.horizons) != 1:
            self.linear_head = nn.Linear(len(SCALES) * self.d_feat, len(self.horizons))
            self.residual_head = nn.Linear(self.final_norm.normalized_shape[0], len(self.horizons))
            _zero_head(self.linear_head)
            _zero_head(self.residual_head)

    def _representations(self, features, padding):
        clean = _clean_inputs(features, padding, self.d_feat)
        means, _, counts = _trailing_moments(clean, padding)
        projected = self.projection(means).masked_fill(counts == 0, 0)
        logits = self.scale_gate(torch.tanh(projected + self.scale_embeddings)).squeeze(-1)
        logits = logits.masked_fill(counts.squeeze(-1) == 0, torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=-1)
        hidden = (weights.unsqueeze(-1) * projected).sum(dim=2)
        for _ in range(self.loop_steps):
            for block in self.blocks:
                hidden = block(hidden, padding)
        hidden = self.final_norm(hidden).masked_fill(padding.unsqueeze(-1), 0)
        return hidden, means.flatten(start_dim=2)

    def forward(self, features: torch.Tensor, padding: torch.Tensor):
        hidden, summaries = self._representations(features, padding)
        return self.linear_head(summaries[:, -1]) + (
            self.residual_gain.sigmoid() * self.residual_head(hidden[:, -1])
        )


class Part4MixerMoEEncoder(Part4MixerEncoder):
    """Multiscale temporal features routed to regime-dependent forecast experts.

    Every expert has a multiscale linear readout plus a readout of the shared
    temporal Mixer state. A dense softmax gate sees that state and six causal
    feature-regime descriptors. These are normalized-factor descriptors, not
    independently estimated market regimes. Dense routing keeps every expert
    differentiable; it does not claim sparse-compute savings.
    """

    def __init__(self, *, num_experts=3, **kwargs):
        _positive_integer("num_experts", num_experts)
        super().__init__(**kwargs)
        self.num_experts = num_experts
        width = self.final_norm.normalized_shape[0]
        # The original scalar readouts must not remain as unused trainable
        # parameters. Names containing "heads" keep these forecast matrices in
        # the AdamW side of the existing conservative Muon parameter partition.
        del self.linear_head
        del self.residual_head
        self.expert_linear_heads = nn.ModuleList(
            [nn.Linear(len(SCALES) * self.d_feat, len(self.horizons)) for _ in range(num_experts)]
        )
        self.expert_residual_heads = nn.ModuleList(
            [nn.Linear(width, len(self.horizons)) for _ in range(num_experts)]
        )
        for head in (*self.expert_linear_heads, *self.expert_residual_heads):
            _zero_head(head)
        self.regime_gate = nn.Sequential(
            nn.Linear(width + 6, width), nn.GELU(), nn.Linear(width, num_experts)
        )

    def _routing(self, features, padding, hidden):
        clean = _clean_inputs(features, padding, self.d_feat)
        means, variances, counts = _trailing_moments(clean, padding)
        descriptors = torch.stack(
            (
                means[:, :, 0].abs().mean(dim=-1),
                (means[:, :, 0] - means[:, :, 1]).abs().mean(dim=-1),
                (means[:, :, 1] - means[:, :, 2]).abs().mean(dim=-1),
                (means[:, :, 2] - means[:, :, 3]).abs().mean(dim=-1),
                (variances[:, :, 2] + 1e-6).sqrt().mean(dim=-1)
                * (counts[:, :, 2, 0] > 0),
            ),
            dim=-1,
        )
        coverage = counts[:, :, -1] / SCALES[-1]
        gate_input = torch.cat((hidden, descriptors.log1p(), coverage), dim=-1)
        return self.regime_gate(gate_input).softmax(dim=-1)

    def routing_weights(self, features: torch.Tensor, padding: torch.Tensor):
        """Return causal normalized expert weights of shape ``[batch,time,expert]``."""
        hidden, _ = self._representations(features, padding)
        return self._routing(features, padding, hidden)

    def forward(self, features: torch.Tensor, padding: torch.Tensor):
        hidden, summaries = self._representations(features, padding)
        weights = self._routing(features, padding, hidden)[:, -1]
        expert_scores = torch.stack(
            [
                linear(summaries[:, -1]) + self.residual_gain.sigmoid() * residual(hidden[:, -1])
                for linear, residual in zip(
                    self.expert_linear_heads, self.expert_residual_heads, strict=True
                )
            ],
            dim=1,
        )
        utilization = weights.mean(dim=0)
        self.aux_loss = (self.num_experts * utilization.square().sum() - 1).clamp_min(0)
        return (weights.unsqueeze(-1) * expert_scores).sum(dim=1)


class Part4TransformerEncoder(_TemporalEncoder):
    """Existing historical-window Transformer with a separate output per horizon."""

    def __init__(self, *, horizons=(1,), **dimensions):
        self.horizons = validate_horizons(horizons)
        _validate_dimensions(**dimensions)
        self.d_feat = dimensions["d_feat"]
        super().__init__(**dimensions)
        if len(self.horizons) != 1:
            self.head = nn.Linear(self.d_model, len(self.horizons))
        self.aux_loss = None

    def forward(self, features: torch.Tensor, padding: torch.Tensor):
        clean = _clean_inputs(features, padding, self.d_feat)
        # Match the data adapter's all-missing-window safety rule for callers
        # that invoke the network directly instead of going through _Windows.
        if padding.all(dim=1).any():
            padding = padding.clone()
            padding[padding.all(dim=1), -1] = False
        prediction = super().forward(clean, padding)
        return prediction.unsqueeze(-1) if prediction.ndim == 1 else prediction


def build_part4_network(config: dict, horizons: tuple[int, ...]) -> nn.Module:
    """Build an explicitly selected research model without expanding old defaults."""
    if not isinstance(config, dict):
        raise ValueError("Network config must be a mapping")
    horizons = validate_horizons(horizons)
    architecture = config.get("architecture")
    if architecture not in PART4_ARCHITECTURES:
        raise ValueError(f"architecture must be one of {PART4_ARCHITECTURES}")
    dimension_names = ("d_feat", "d_model", "nhead", "num_layers", "dropout")
    if any(name not in config for name in dimension_names):
        raise ValueError("Network config is missing common dimensions")
    dimensions = {name: config[name] for name in dimension_names}
    _validate_dimensions(**dimensions)
    kwargs = config.get("architecture_kwargs", {})
    if not isinstance(kwargs, dict):
        raise ValueError("architecture_kwargs must be a mapping")
    allowed = set()
    if architecture in {"looped_mixer", "looped_mixer_moe"}:
        allowed.add("loop_steps")
    if architecture in {"mixer_moe", "looped_mixer_moe"}:
        allowed.add("num_experts")
    if set(kwargs) - allowed:
        raise ValueError(f"Unknown architecture_kwargs for {architecture}: {sorted(set(kwargs) - allowed)}")
    if architecture == "transformer":
        return Part4TransformerEncoder(horizons=horizons, **dimensions)
    loop_steps = kwargs.get("loop_steps", 3) if "loop_steps" in allowed else 1
    cls = Part4MixerMoEEncoder if "num_experts" in allowed else Part4MixerEncoder
    extras = {"num_experts": kwargs.get("num_experts", 3)} if "num_experts" in allowed else {}
    return cls(horizons=horizons, loop_steps=loop_steps, **dimensions, **extras)
