"""Local-affine innovation routing, an experimental MIRA research mechanism.

For a trailing window of size ``s = 2m``, fit a line to observed positions in
its earlier half. The later-half innovation is ``e[j] = x[j] - (a + b*j)``.
Only these innovations enter the correction experts. Their bias-free value
paths satisfy ``f(0) = 0``: on an observed affine history the correction is
zero, independent of the gate. Adding an affine nuisance trend also leaves
the ideal-arithmetic correction unchanged. The separate linear anchor is
not subject to that invariance.

Routing uses relative innovation energy and observed coverage; the default
value path retains innovation magnitude. Finite numerical floors and the
optional amplitude-normalized ablation preclude an unconditional numerical
scale-equivariance claim. This specific candidate mechanism is under test;
detrending, experts, and amplitude-aware forecasting themselves have prior art.
See ``docs/innovation-router.md`` for scope and comparisons.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from financial_ts.architectures.financial import _clean_inputs, _validate_dimensions


def _positive_integer(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _window(features, padding, d_feat, window_size, cutoff):
    """Slice at the declared cutoff before inspecting observed input values."""
    if (not isinstance(features, torch.Tensor) or features.ndim != 3
            or min(features.shape[:2]) < 1 or features.shape[-1] != d_feat):
        raise ValueError(f"Expected [positive_batch,positive_time,{d_feat}] features")
    if not isinstance(padding, torch.Tensor) or padding.shape != features.shape[:2]:
        raise ValueError("padding must match the full [batch,time] feature shape")
    end = features.shape[1] if cutoff is None else cutoff + 1 if type(cutoff) is int else 0
    if not 1 <= end <= features.shape[1]:
        raise ValueError("cutoff must identify an existing zero-based time position")
    values, missing = features[:, max(0, end - window_size):end], padding[
        :, max(0, end - window_size):end
    ]
    values = _clean_inputs(values, missing, d_feat)
    left = window_size - values.shape[1]
    if left:
        values = F.pad(values, (0, 0, left, 0))
        missing = F.pad(missing, (left, 0), value=True)
    return values, missing


def affine_innovation(values, padding, scale, *, detrend="affine"):
    """Return later-half innovations, valid positions, and half-window coverage.

    Session positions are retained when observations are missing. Affine fits
    require two distinct observed earlier positions; mean-only fits require one.
    An unsupported scale contributes zero, without borrowing future values.
    """
    half = scale // 2
    window, missing = values[:, -scale:], padding[:, -scale:]
    earlier, recent = window[:, :half], window[:, half:]
    earlier_ok, recent_ok = ~missing[:, :half], ~missing[:, half:]
    observed = earlier_ok.to(values.dtype)
    count = observed.sum(dim=1, keepdim=True)
    position = torch.arange(half, dtype=values.dtype, device=values.device).unsqueeze(0)
    mean_position = (position * observed).sum(dim=1, keepdim=True) / count.clamp_min(1)
    mean_value = earlier.sum(dim=1) / count.clamp_min(1)
    centered_position = (position - mean_position) * observed
    denominator = centered_position.square().sum(dim=1, keepdim=True)
    if detrend == "affine":
        supported = (count >= 2) & (denominator > 0)
        safe_denominator = torch.where(supported, denominator, torch.ones_like(denominator))
        slope = (centered_position.unsqueeze(-1) * earlier).sum(dim=1) / safe_denominator
        slope = slope * supported
    elif detrend == "mean":
        supported = count >= 1
        slope = torch.zeros_like(mean_value)
    else:
        raise ValueError("detrend must be 'affine' or 'mean'")
    later_position = position + half
    expected = mean_value.unsqueeze(1) + slope.unsqueeze(1) * (
        later_position - mean_position
    ).unsqueeze(-1)
    valid = recent_ok & supported
    innovation = (recent - expected).masked_fill(~valid.unsqueeze(-1), 0)
    coverage = torch.cat((count / half, recent_ok.sum(dim=1, keepdim=True) / half), dim=1)
    return innovation, valid, coverage


class LinearWindowAnchor(nn.Module):
    """Independently usable linear control on the same masked trailing window.

    Output is always ``[batch, output_dim]``. Zero initialization means zero in
    the caller's normalized target space, not necessarily raw zero return.
    """

    def __init__(self, d_feat=157, window_size=32, output_dim=1):
        super().__init__()
        for name, value in (("d_feat", d_feat), ("window_size", window_size),
                            ("output_dim", output_dim)):
            _positive_integer(name, value)
        self.d_feat, self.window_size, self.output_dim = d_feat, window_size, output_dim
        self.head = nn.Linear(window_size * d_feat, output_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, padding, *, cutoff=None):
        values, _ = _window(features, padding, self.d_feat, self.window_size, cutoff)
        return self.head(values.flatten(start_dim=1))


class InnovationResidual(nn.Module):
    """A multiscale correction with configurable output width and ablations.

    The ``scales`` are explicit even trailing-window sizes. Dynamic routing
    consumes one relative energy and two coverage values per scale. Static
    routing learns one global logit per scale. Both mask unsupported experts.
    The value experts and temporal pooling are bias-free; no value-path RMS
    normalization is applied unless ``value_mode='normalized'`` is selected.
    """

    def __init__(self, d_feat=157, d_model=32, output_dim=1, window_size=32,
                 scales=(4, 8, 16, 32), num_layers=1, dropout=0.0,
                 detrend="affine", routing="dynamic", value_mode="raw",
                 residual_gain_init=0.1, normalization_floor=1e-6):
        super().__init__()
        for name, value in (("d_feat", d_feat), ("d_model", d_model),
                            ("output_dim", output_dim), ("window_size", window_size),
                            ("num_layers", num_layers)):
            _positive_integer(name, value)
        if (not isinstance(scales, (tuple, list)) or not scales
                or any(type(s) is not int or s < 4 or s % 2 or s > window_size for s in scales)
                or list(scales) != sorted(set(scales))):
            raise ValueError("scales must be distinct increasing even integers in [4, window_size]")
        if detrend not in {"affine", "mean"} or routing not in {"dynamic", "static"}:
            raise ValueError("Choose affine/mean detrending and dynamic/static routing")
        if value_mode not in {"raw", "normalized"}:
            raise ValueError("value_mode must be 'raw' or 'normalized'")
        for name, value in (("dropout", dropout), ("residual_gain_init", residual_gain_init),
                            ("normalization_floor", normalization_floor)):
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 <= dropout < 1 or not 0 < residual_gain_init < 1 or normalization_floor <= 0:
            raise ValueError("Invalid dropout, residual gain, or normalization floor")
        self.d_feat, self.window_size, self.output_dim = d_feat, window_size, output_dim
        self.scales = tuple(scales)
        self.detrend, self.routing, self.value_mode = detrend, routing, value_mode
        self.normalization_floor = normalization_floor
        self.projection = nn.Linear(d_feat, d_model, bias=False)
        self.temporal_pooling = nn.ParameterList([
            nn.Parameter(torch.full((s // 2,), 2 / s)) for s in self.scales
        ])
        self.expert_hidden = nn.ModuleList()
        self.expert_heads = nn.ModuleList()
        for _ in self.scales:
            layers = []
            for _ in range(num_layers):
                layers.extend((nn.Linear(d_model, d_model, bias=False), nn.ReLU(), nn.Dropout(dropout)))
            self.expert_hidden.append(nn.Sequential(*layers))
            head = nn.Linear(d_model, output_dim, bias=False)
            nn.init.normal_(head.weight, std=0.01)
            self.expert_heads.append(head)
        if routing == "dynamic":
            self.gate = nn.Sequential(nn.Linear(3 * len(self.scales), d_model), nn.GELU(),
                                      nn.Linear(d_model, len(self.scales)))
            self.register_parameter("static_logits", None)
        else:
            self.gate = None
            self.static_logits = nn.Parameter(torch.zeros(len(self.scales)))
        self.residual_gain = nn.Parameter(torch.tensor(math.log(residual_gain_init / (1 - residual_gain_init))))

    def components(self, features, padding, *, cutoff=None):
        values, missing = _window(features, padding, self.d_feat, self.window_size, cutoff)
        innovations, masks, coverages, energies = [], [], [], []
        for scale in self.scales:
            innovation, valid, coverage = affine_innovation(
                values, missing, scale, detrend=self.detrend
            )
            # Accumulate energy in float64 to avoid squaring overflow for otherwise
            # representable float32 observations. Values retain the model dtype.
            energy = innovation.double().square().sum(dim=(1, 2)) / (
                valid.sum(dim=1).clamp_min(1) * self.d_feat
            )
            innovations.append(innovation)
            masks.append(valid)
            coverages.append(coverage)
            energies.append(energy)
        energy = torch.stack(energies, dim=1)
        relative = energy / energy.sum(dim=1, keepdim=True).clamp_min(self.normalization_floor**2)
        gate_input = torch.cat((relative.to(values.dtype), *coverages), dim=1)
        logits = self.gate(gate_input) if self.gate is not None else self.static_logits.expand(values.shape[0], -1)
        available = torch.stack([mask.any(dim=1) for mask in masks], dim=1)
        weights = logits.masked_fill(~available, torch.finfo(logits.dtype).min).softmax(dim=1)
        weights = weights * available
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(self.normalization_floor)
        predictions = []
        for index, (innovation, valid, pooling, hidden, head) in enumerate(zip(
            innovations, masks, self.temporal_pooling, self.expert_hidden, self.expert_heads,
            strict=True,
        )):
            if self.value_mode == "normalized":
                magnitude = energy[:, index].sqrt().clamp_min(self.normalization_floor)
                innovation = innovation / magnitude.to(values.dtype)[:, None, None]
            projected = self.projection(innovation)
            pooled = (projected * pooling[None, :, None]).sum(dim=1)
            pooled = pooled * (len(pooling) / valid.sum(dim=1).clamp_min(1)).unsqueeze(-1)
            predictions.append(head(hidden(pooled)))
        predictions = torch.stack(predictions, dim=1)
        correction = self.residual_gain.sigmoid() * (weights.unsqueeze(-1) * predictions).sum(dim=1)
        return {"correction": correction, "routing_weights": weights,
                "expert_predictions": predictions, "innovation_energy": energy,
                "innovations": innovations, "innovation_masks": masks,
                "coverage": torch.stack(coverages, dim=1)}

    def forward(self, features, padding, *, cutoff=None):
        return self.components(features, padding, cutoff=cutoff)["correction"]


class InnovationRouterEncoder(nn.Module):
    """Linear anchor plus innovation correction, for financial or horizon heads.

    ``output_dim=1`` returns ``[batch]`` for the financial adapter. Larger output
    dimensions return ``[batch, output_dim]``; a domain adapter may reshape them
    into its declared horizon/channel layout. No future targets enter routing.
    ``nhead`` is accepted for compatibility and does not create attention heads.
    """

    def __init__(self, d_feat=157, d_model=32, nhead=2, num_layers=1, dropout=0.0,
                 output_dim=1, window_size=32, scales=(4, 8, 16, 32),
                 detrend="affine", routing="dynamic", value_mode="raw",
                 residual_gain_init=0.1, normalization_floor=1e-6):
        super().__init__()
        _validate_dimensions(d_feat, d_model, nhead, num_layers, dropout)
        self.output_dim = output_dim
        self.anchor = LinearWindowAnchor(d_feat, window_size, output_dim)
        self.innovation = InnovationResidual(
            d_feat=d_feat, d_model=d_model, output_dim=output_dim, window_size=window_size,
            scales=scales, num_layers=num_layers, dropout=dropout, detrend=detrend,
            routing=routing, value_mode=value_mode, residual_gain_init=residual_gain_init,
            normalization_floor=normalization_floor,
        )

    def components(self, features, padding, *, cutoff=None):
        result = self.innovation.components(features, padding, cutoff=cutoff)
        result["anchor"] = self.anchor(features, padding, cutoff=cutoff)
        result["prediction"] = result["anchor"] + result["correction"]
        return result

    def routing_weights(self, features, padding, *, cutoff=None):
        return self.innovation.components(features, padding, cutoff=cutoff)["routing_weights"]

    def forward(self, features, padding, *, cutoff=None):
        prediction = self.anchor(features, padding, cutoff=cutoff) + self.innovation(
            features, padding, cutoff=cutoff
        )
        return prediction.squeeze(-1) if self.output_dim == 1 else prediction
