"""Common 221-input, eight-session adapters for the paper-period experiment.

The native-market panel arm is a compact independent StockMamba-inspired
adaptation, not an implementation supplied by that paper's author. Its scan
reuses the local SSD-style recurrence, while its context is explicitly the 63
market channels following Alpha158. All arms receive the identical input tensor.
Archived Mixer/MoE definitions are unchanged: at this short lookback their fixed
16- and 32-session summaries both use all eight available calendar positions.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from financial_ts.architectures.financial import (
    MultiScaleResidualMixerEncoder,
    RegimeLinearMoEEncoder,
    _clean_inputs,
    _validate_dimensions,
)
from financial_ts.architectures.innovation import (
    InnovationRouterEncoder,
    LinearWindowAnchor,
    _window,
)
from financial_ts.architectures.panel_regime import SelectiveMarketScan

STOCK_FEATURES = 158
MARKET_FEATURES = 63
TOTAL_FEATURES = STOCK_FEATURES + MARKET_FEATURES
LOOKBACK = 8
PAPER_FINANCIAL_ARMS = (
    "linear_anchor", "mira_mixer", "mira_linear_moe", "mira_innovation",
    "mira_innovation_mean", "mira_innovation_static", "mira_innovation_normalized",
    "stockmamba_inspired",
)


def native_market_context(features, padding):
    """Recover broadcast market descriptors by observed-stock mean per session.

    A session with no observed stocks remains an explicit missing position;
    neither stock-factor moments nor targets are substituted for market data.
    """
    clean = _clean_inputs(features, padding, TOTAL_FEATURES)
    count = (~padding).sum(dim=0)
    context = clean[..., STOCK_FEATURES:].sum(dim=0) / count.clamp_min(1).unsqueeze(-1)
    return context, count == 0


class CausalSSDScan(SelectiveMarketScan):
    """Gap-aware use of the existing independent diagonal SSD-style recurrence.

    Missing sessions contribute no input update, but the recurrent state still
    decays for that calendar position. Its step is the learned zero-context
    baseline. Missing outputs are zero; positions are never compressed together.
    """

    def forward(self, context, padding=None):
        if (not isinstance(context, torch.Tensor) or context.ndim != 2
                or context.shape[0] < 1 or context.shape[1] != self.projection.in_features
                or not context.is_floating_point()):
            raise ValueError("Expected nonempty floating [time, market_feature] context")
        if padding is None:
            padding = torch.zeros(len(context), dtype=torch.bool, device=context.device)
        if (not isinstance(padding, torch.Tensor) or padding.shape != context.shape[:1]
                or padding.dtype != torch.bool or padding.device != context.device):
            raise ValueError("Context padding must be boolean [time] on the same device")
        context = context.masked_fill(padding[:, None], 0)
        if not torch.isfinite(context).all():
            raise ValueError("Observed market context must be finite")
        h, p, n = self.heads, self.head_dim, self.state_dim
        value, b, c, step = self.projection(context).split((h * p, h * n, h * n, h), -1)
        value = value.reshape(-1, h, p).masked_fill(padding[:, None, None], 0)
        b, c = b.reshape(-1, h, n), c.reshape(-1, h, n)
        step = F.softplus(step).clamp(max=10)
        decay = torch.exp(-step * self.log_decay.exp().clamp(max=100))
        state = context.new_zeros(h, p, n)
        outputs = []
        for position in range(len(context)):
            update = value[position, :, :, None] * b[position, :, None, :]
            state = (decay[position, :, None, None] * state
                     + step[position, :, None, None] * update)
            outputs.append((state * c[position, :, None, :]).sum(-1)
                           + self.skip * value[position])
        return self.out(torch.stack(outputs).flatten(1)).masked_fill(padding[:, None], 0)


def _nonempty_attention_mask(padding):
    """Allow one zero token where every key is missing; mask outputs afterwards."""
    safe = padding.clone()
    safe[safe.all(dim=1), 0] = False
    return safe


class NativeMarketSSDPanelEncoder(nn.Module):
    """One complete decision-date panel, with native market context and stock attention.

    Temporal attention only sees the supplied historical window. The context scan
    is causal within that window. Stock attention requires the complete date's
    universe; splitting that panel into stock minibatches changes this model.
    Entirely missing stocks retain a finite zero prediction in normalized space.
    """

    def __init__(self, width=16, heads=4, stock_heads=2, state_dim=8,
                 num_layers=1, dropout=0.0, temperature=1.0):
        super().__init__()
        _validate_dimensions(STOCK_FEATURES, width, heads, num_layers, dropout)
        if (type(stock_heads) is not int or stock_heads < 1 or width % stock_heads
                or type(state_dim) is not int or state_dim < 1
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("Invalid stock heads, state size, or gate temperature")
        self.width, self.temperature = width, temperature
        self.scan = CausalSSDScan(MARKET_FEATURES, width, heads, state_dim)
        self.gate = nn.Linear(width, STOCK_FEATURES)
        self.projection = nn.Linear(STOCK_FEATURES, width)
        self.temporal = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(num_layers)
        ])
        self.cross = nn.ModuleList([
            nn.TransformerEncoderLayer(width, stock_heads, 2 * width, dropout,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(num_layers)
        ])
        self.query = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def components(self, features, padding):
        x = _clean_inputs(features, padding, TOTAL_FEATURES)
        context, context_padding = native_market_context(x, padding)
        state = self.scan(context, context_padding)
        gates = STOCK_FEATURES * torch.softmax(self.gate(state) / self.temperature, dim=-1)
        z = self.projection(x[..., :STOCK_FEATURES] * gates[None])
        position = torch.arange(z.shape[1], device=z.device, dtype=z.dtype)[:, None]
        frequency = torch.exp(-math.log(10000) * torch.arange(
            0, z.shape[-1], 2, device=z.device, dtype=z.dtype) / z.shape[-1])
        encoding = torch.stack((torch.sin(position * frequency),
                                torch.cos(position * frequency)), dim=-1).flatten(1)
        z = (z + encoding[:, :self.width]).masked_fill(padding[..., None], 0)
        temporal_mask = _nonempty_attention_mask(padding)
        for block in self.temporal:
            z = block(z, src_key_padding_mask=temporal_mask).masked_fill(padding[..., None], 0)
        cross_mask = _nonempty_attention_mask(padding.T)
        for block in self.cross:
            z = block(z.transpose(0, 1), src_key_padding_mask=cross_mask).transpose(0, 1)
            z = z.masked_fill(padding[..., None], 0)
        query = self.query(z[:, -1])
        logits = (z * query[:, None]).sum(-1) / math.sqrt(self.width)
        weights = logits.masked_fill(padding, torch.finfo(logits.dtype).min).softmax(1)
        weights = weights * ~padding
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        pooled = self.norm((weights[..., None] * z).sum(dim=1))
        prediction = self.head(pooled).squeeze(-1).masked_fill(padding.all(1), 0)
        return {"prediction": prediction, "market_context": context,
                "market_padding": context_padding, "market_state": state,
                "factor_gates": gates}

    def forward(self, features, padding):
        return self.components(features, padding)["prediction"]


class PaperFinancialWindow(nn.Module):
    """Identical masked input window and scalar output contract for every arm."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, padding, *, cutoff=None):
        values, missing = _window(features, padding, TOTAL_FEATURES, LOOKBACK, cutoff)
        prediction = self.model(values, missing)
        return prediction.squeeze(-1) if prediction.ndim == 2 else prediction


def build_paper_financial_model(name, *, width=16, num_layers=1, dropout=0.0, state_dim=8):
    """Build one registered local comparator with common 221-channel inputs."""
    if name not in PAPER_FINANCIAL_ARMS:
        raise ValueError(f"Unknown paper-financial model: {name}")
    common = dict(d_feat=TOTAL_FEATURES, d_model=width, nhead=1,
                  num_layers=num_layers, dropout=dropout)
    if name == "linear_anchor":
        model = LinearWindowAnchor(TOTAL_FEATURES, LOOKBACK)
    elif name == "mira_mixer":
        model = MultiScaleResidualMixerEncoder(**common)
    elif name == "mira_linear_moe":
        model = RegimeLinearMoEEncoder(**common)
    elif name == "stockmamba_inspired":
        model = NativeMarketSSDPanelEncoder(width=width, num_layers=num_layers,
                                           dropout=dropout, state_dim=state_dim)
    else:
        options = {
            "mira_innovation": {},
            "mira_innovation_mean": {"detrend": "mean"},
            "mira_innovation_static": {"routing": "static"},
            "mira_innovation_normalized": {"value_mode": "normalized"},
        }[name]
        model = InnovationRouterEncoder(**common, window_size=LOOKBACK, scales=(4, 8), **options)
    return PaperFinancialWindow(model)
