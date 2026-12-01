"""Compact financial adaptations of explicitly cited 2026 forecasting mechanisms.

Spectral views and routing are inspired by M²FMoE (Huang et al., AAAI 2026):
https://arxiv.org/abs/2601.08631. This implementation uses fixed Fourier bands
and causal dyadic mean contrasts, not its learned band splitter, continuous
wavelets, hydrological inputs, or full multiresolution fusion objective.

Random patch interactions and adjacent-scale progression are inspired by
SEMixer (Zhang et al., WWW 2026): https://arxiv.org/abs/2602.16220v3.
We use causal, normalized interactions and deterministic full-interaction
evaluation, plus MIRA's financial linear shortcut. This is not a reproduction.

Optional direct expert supervision is inspired by EliMoE (El Mahtout and Ziel,
2026 preprint, v4): https://arxiv.org/abs/2605.10330v4. It omits the paper's
expert-specific temporal masks and online-learning scheme. Every auxiliary
term is computed solely from the current training batch's supplied targets.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from financial_ts.architectures.financial import (
    SCALES,
    _clean_inputs,
    _trailing_moments,
    _validate_dimensions,
)


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(name, value, *, minimum=0, maximum=None, strict_minimum=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < minimum or (strict_minimum and value == minimum):
        raise ValueError(f"{name} is below its allowed range")
    if maximum is not None and value >= maximum:
        raise ValueError(f"{name} must be below {maximum}")


def _gain(value):
    _finite("residual_gain_init", value, maximum=1, strict_minimum=True)
    return nn.Parameter(torch.tensor(math.log(value / (1 - value))))


def _window(values, padding, length):
    """Keep session positions in a fixed window ending at the decision cutoff."""
    values, padding = values[:, -length:], padding[:, -length:]
    missing = length - values.shape[1]
    if missing:
        values = F.pad(values, (0, 0, missing, 0))
        padding = F.pad(padding, (missing, 0), value=True)
    return values.masked_fill(padding.unsqueeze(-1), 0), padding


class _RandomInteractionBlock(nn.Module):
    """SEMixer-inspired interactions restricted to already observed patch ends."""

    def __init__(self, width, dropout, interaction_dropout):
        super().__init__()
        self.interaction_dropout = interaction_dropout
        self.temporal_norm = nn.RMSNorm(width)
        self.temporal = nn.Linear(width, width, bias=False)
        self.feature_norm = nn.RMSNorm(width)
        self.feature = nn.Sequential(
            nn.Linear(width, 2 * width, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width, bias=False),
        )
        self.temporal_gain = _gain(0.5)
        self.feature_gain = _gain(0.5)

    def forward(self, tokens, missing, ends):
        valid = ~missing
        # The same end time at different resolutions is an allowed causal edge.
        causal = ends.unsqueeze(0) <= ends.unsqueeze(1)
        available = causal.unsqueeze(0) & valid.unsqueeze(1) & valid.unsqueeze(2)
        if self.training and self.interaction_dropout:
            keep = torch.rand(available.shape, device=tokens.device) >= self.interaction_dropout
            diagonal = torch.eye(len(ends), dtype=torch.bool, device=tokens.device)
            available = available & (keep | diagonal.unsqueeze(0))
        weights = available.to(tokens.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1)
        normalized = self.temporal_norm(tokens).masked_fill(missing.unsqueeze(-1), 0)
        update = self.temporal(torch.bmm(weights, normalized))
        tokens = tokens + self.temporal_gain.sigmoid() * update
        tokens = tokens.masked_fill(missing.unsqueeze(-1), 0)
        update = self.feature(self.feature_norm(tokens))
        tokens = tokens + self.feature_gain.sigmoid() * update
        return tokens.masked_fill(missing.unsqueeze(-1), 0)


class _ProgressivePatches(nn.Module):
    """Right-aligned learned pooling, then causal adjacent-scale interaction."""

    def __init__(self, width, num_layers, dropout, window_size, patch_len, interaction_dropout):
        super().__init__()
        _integer("patch_len", patch_len)
        _finite("interaction_dropout", interaction_dropout, maximum=1)
        if window_size % (4 * patch_len):
            raise ValueError("window_size must be divisible by four times patch_len")
        self.window_size = window_size
        self.patch_lengths = (patch_len, 2 * patch_len, 4 * patch_len)
        self.pooling = nn.ParameterList(
            [nn.Parameter(torch.full((length,), 1 / length)) for length in self.patch_lengths]
        )
        self.scale_embeddings = nn.Parameter(torch.randn(3, width) * 0.02)
        self.stages = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _RandomInteractionBlock(width, dropout, interaction_dropout)
                        for _ in range(num_layers)
                    ]
                )
                for _ in self.patch_lengths
            ]
        )
        self.fusion = nn.Linear(3 * width, width, bias=False)
        self.final_norm = nn.RMSNorm(width)

    def scale_features(self, projected, padding):
        values, padding = _window(projected, padding, self.window_size)
        batch, _, width = values.shape
        valid = (~padding).to(values.dtype)
        previous = None
        outputs = []
        for scale, (length, pooling, blocks) in enumerate(
            zip(self.patch_lengths, self.pooling, self.stages, strict=True)
        ):
            count = self.window_size // length
            coverage = valid.reshape(batch, count, length).sum(dim=-1)
            missing = coverage == 0
            tokens = (
                values.reshape(batch, count, length, width) * pooling.reshape(1, 1, length, 1)
            ).sum(dim=2)
            tokens = tokens * (length / coverage.clamp_min(1)).unsqueeze(-1)
            tokens = tokens + self.scale_embeddings[scale]
            tokens = tokens.masked_fill(missing.unsqueeze(-1), 0)
            ends = torch.arange(length - 1, self.window_size, length, device=values.device)
            if previous is not None:
                previous_tokens, previous_missing, previous_ends = previous
                tokens = torch.cat((previous_tokens, tokens), dim=1)
                joined_missing = torch.cat((previous_missing, missing), dim=1)
                joined_ends = torch.cat((previous_ends, ends))
            else:
                joined_missing, joined_ends = missing, ends
            for block in blocks:
                tokens = block(tokens, joined_missing, joined_ends)
            tokens = tokens[:, -count:]
            previous = (tokens, missing, ends)
            outputs.append(previous)
        return outputs

    def forward(self, projected, padding):
        scales = self.scale_features(projected, padding)
        final = torch.cat([tokens[:, -1] for tokens, _, _ in scales], dim=-1)
        final = self.final_norm(self.fusion(final))
        observed = (~padding[:, -self.window_size :]).any(dim=1)
        return final.masked_fill(~observed.unsqueeze(-1), 0)


class ProgressivePatchMixerEncoder(nn.Module):
    """SEMixer-inspired patch progression plus MIRA's linear summary forecast.

    ``forward_features`` returns an endpoint representation [batch,width].
    There are no attention heads; nhead is accepted for the shared interface.
    """

    def __init__(
        self,
        d_feat=157,
        d_model=32,
        nhead=2,
        num_layers=1,
        dropout=0,
        window_size=32,
        patch_len=4,
        interaction_dropout=0.5,
        residual_gain_init=0.5,
    ):
        super().__init__()
        _validate_dimensions(d_feat, d_model, nhead, num_layers, dropout)
        _integer("window_size", window_size, 4)
        self.d_feat = d_feat
        self.window_size = window_size
        self.projection = nn.Linear(d_feat, d_model, bias=False)
        self.patch_mixer = _ProgressivePatches(
            d_model, num_layers, dropout, window_size, patch_len, interaction_dropout
        )
        self.linear_head = nn.Linear(len(SCALES) * d_feat, 1)
        self.residual_head = nn.Linear(d_model, 1)
        self.residual_gain = _gain(residual_gain_init)
        nn.init.zeros_(self.linear_head.weight)
        nn.init.zeros_(self.linear_head.bias)
        nn.init.normal_(self.residual_head.weight, std=0.01)
        nn.init.zeros_(self.residual_head.bias)

    def _state(self, features, padding):
        clean = _clean_inputs(features, padding, self.d_feat)
        means, _, _ = _trailing_moments(clean, padding)
        hidden = self.patch_mixer(self.projection(clean), padding)
        return hidden, means[:, -1].flatten(start_dim=1)

    def forward_features(self, features, padding):
        return self._state(features, padding)[0]

    def forward(self, features, padding):
        hidden, summaries = self._state(features, padding)
        score = self.linear_head(summaries)
        score = score + self.residual_gain.sigmoid() * self.residual_head(hidden)
        return score.squeeze(-1)


class SpectralRegimeMoEEncoder(nn.Module):
    """Fourier/Haar-view residual experts with a MIRA linear shortcut.

    All spectra use a fixed trailing window ending at the decision cutoff.
    ``num_layers`` counts hidden gate layers; expert count is independently set.
    Optional patch_len adds the SEMixer-inspired progressive patch backbone.
    """

    def __init__(
        self,
        d_feat=157,
        d_model=32,
        nhead=2,
        num_layers=1,
        dropout=0,
        window_size=32,
        num_experts=3,
        routing_temperature=1.0,
        expert_loss_weight=0.0,
        residual_gain_init=0.5,
        patch_len=None,
        interaction_dropout=0.5,
    ):
        super().__init__()
        _validate_dimensions(d_feat, d_model, nhead, num_layers, dropout)
        _integer("window_size", window_size, 8)
        _integer("num_experts", num_experts, 2)
        if num_experts > min(4, window_size // 2):
            raise ValueError("num_experts must be between two and four with nonempty bands")
        _finite("routing_temperature", routing_temperature, strict_minimum=True)
        _finite("expert_loss_weight", expert_loss_weight)
        self.d_feat = d_feat
        self.window_size = window_size
        self.num_experts = num_experts
        self.routing_temperature = routing_temperature
        self.expert_loss_weight = expert_loss_weight
        self.projection = nn.Linear(d_feat, d_model, bias=False)
        boundaries = torch.linspace(0, window_size // 2 + 1, num_experts + 1).long()
        bins = torch.arange(window_size // 2 + 1)
        bands = (bins.unsqueeze(0) >= boundaries[:-1, None]) & (
            bins.unsqueeze(0) < boundaries[1:, None]
        )
        self.register_buffer("frequency_masks", bands, persistent=False)
        self.patch_mixer = (
            _ProgressivePatches(
                d_model, num_layers, dropout, window_size, patch_len, interaction_dropout
            )
            if patch_len is not None
            else None
        )
        view_width = (3 if self.patch_mixer is not None else 2) * d_model
        self.expert_hidden = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(view_width, d_model), nn.GELU(), nn.Dropout(dropout))
                for _ in range(num_experts)
            ]
        )
        self.expert_heads = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(num_experts)])
        layers = []
        for layer in range(num_layers):
            layers.extend(
                (
                    nn.Linear(6 + 2 * num_experts if layer == 0 else d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
        layers.append(nn.Linear(d_model, num_experts))
        self.gate = nn.Sequential(*layers)
        self.linear_head = nn.Linear(len(SCALES) * d_feat, 1)
        self.residual_gain = _gain(residual_gain_init)
        nn.init.zeros_(self.linear_head.weight)
        nn.init.zeros_(self.linear_head.bias)
        for head in self.expert_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
        self._last_expert_predictions = None

    def _views(self, clean, padding):
        projected = self.projection(clean)
        window, missing = _window(projected, padding, self.window_size)
        observed = (~missing).to(window.dtype).unsqueeze(-1)
        average = window.sum(dim=1, keepdim=True) / observed.sum(dim=1, keepdim=True).clamp_min(1)
        centered = (window - average) * observed
        spectrum = torch.fft.rfft(centered, dim=1, norm="ortho")
        fourier, power, details = [], [], []
        for index, mask in enumerate(self.frequency_masks):
            component = spectrum * mask.reshape(1, -1, 1)
            fourier.append(
                torch.fft.irfft(component, n=self.window_size, dim=1, norm="ortho")[:, -1]
            )
            power.append(component.abs().square().mean(dim=(1, 2)))
            half = 2**index
            left, right = window[:, -2 * half : -half], window[:, -half:]
            left_n = observed[:, -2 * half : -half].sum(dim=1)
            right_n = observed[:, -half:].sum(dim=1)
            detail = (
                right.sum(dim=1) / right_n.clamp_min(1) - left.sum(dim=1) / left_n.clamp_min(1)
            ) / math.sqrt(2)
            details.append(detail * ((left_n > 0) & (right_n > 0)))
        return projected, fourier, torch.stack(power, dim=1), details

    def _expert_state(self, features, padding):
        clean = _clean_inputs(features, padding, self.d_feat)
        means, variances, counts = _trailing_moments(clean, padding)
        projected, fourier, power, details = self._views(clean, padding)
        descriptors = torch.stack(
            (
                means[:, -1, 0].abs().mean(dim=-1),
                (means[:, -1, 0] - means[:, -1, 1]).abs().mean(dim=-1),
                (means[:, -1, 1] - means[:, -1, 2]).abs().mean(dim=-1),
                (means[:, -1, 2] - means[:, -1, 3]).abs().mean(dim=-1),
                (variances[:, -1, 2] + 1e-6).sqrt().mean(dim=-1) * (counts[:, -1, 2, 0] > 0),
            ),
            dim=-1,
        )
        coverage = counts[:, -1, -1] / SCALES[-1]
        detail_size = torch.stack([x.abs().mean(dim=-1) for x in details], dim=1)
        gate_input = torch.cat((descriptors.log1p(), coverage, power.log1p(), detail_size), dim=1)
        weights = (self.gate(gate_input) / self.routing_temperature).softmax(dim=-1)
        patch = self.patch_mixer(projected, padding) if self.patch_mixer is not None else None
        experts = []
        for index, (hidden, head) in enumerate(
            zip(self.expert_hidden, self.expert_heads, strict=True)
        ):
            views = [fourier[index], details[index]]
            if patch is not None:
                views.append(patch)
            experts.append(head(hidden(torch.cat(views, dim=-1))).squeeze(-1))
        residuals = torch.stack(experts, dim=-1) * self.residual_gain.sigmoid()
        base = self.linear_head(means[:, -1].flatten(start_dim=1))
        return base + residuals, weights

    def routing_weights(self, features, padding):
        """Endpoint expert weights; label-independent and deterministic in eval."""
        return self._expert_state(features, padding)[1]

    def forward_features(self, features, padding):
        """Endpoint [batch,expert] forecasts before routing, in normalized units."""
        return self._expert_state(features, padding)[0]

    def forward(self, features, padding):
        experts, weights = self._expert_state(features, padding)
        self._last_expert_predictions = experts
        return (experts * weights).sum(dim=-1)

    def supervised_auxiliary_loss(self, target, huber_delta):
        """Weighted, gate-independent expert Huber loss for the current batch."""
        experts = self._last_expert_predictions
        if experts is None:
            raise RuntimeError("Expert supervision requires a preceding forward pass")
        if target.shape != experts.shape[:1] or not torch.isfinite(target).all():
            raise ValueError("Expert targets must be finite and aligned with the current batch")
        _finite("huber_delta", huber_delta, strict_minimum=True)
        if self.expert_loss_weight == 0:
            return experts.sum() * 0
        loss = F.huber_loss(experts, target.unsqueeze(-1).expand_as(experts), delta=huber_delta)
        return self.expert_loss_weight * loss


class SpectralPatchMoEEncoder(SpectralRegimeMoEEncoder):
    """Combine the two 2026-inspired mechanisms inside the residual expert paths."""

    def __init__(self, *args, patch_len=4, **kwargs):
        super().__init__(*args, patch_len=patch_len, **kwargs)


RESEARCH_ENCODERS = {
    "spectral_regime_moe": SpectralRegimeMoEEncoder,
    "progressive_patch_mixer": ProgressivePatchMixerEncoder,
    "spectral_patch_moe": SpectralPatchMoEEncoder,
}


def build_research_encoder(name, **kwargs):
    """Construct only explicit opt-in research families; no catalog aliases."""
    if name not in RESEARCH_ENCODERS:
        raise ValueError(f"Unknown 2026 research architecture: {name}")
    return RESEARCH_ENCODERS[name](**kwargs)
