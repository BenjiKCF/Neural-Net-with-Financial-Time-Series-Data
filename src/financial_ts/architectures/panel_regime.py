"""Independent StockMamba-inspired panel model; not the author's implementation.

Zhang (2026), https://doi.org/10.3390/math14111859 motivates the selective
state-space market scan, dynamic factor gates and rank-position weighting.
This compact local adaptation uses observable cross-sectional Alpha157 moments
instead of the paper's 63 index descriptors. No upstream code or weights.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SelectiveMarketScan(nn.Module):
    """Small pure-Torch SSD-style diagonal recurrence, one scalar decay per head."""

    def __init__(self, input_dim, width=32, heads=4, state_dim=8):
        super().__init__()
        if width % heads or min(input_dim, width, heads, state_dim) < 1:
            raise ValueError("Invalid scan dimensions")
        self.heads, self.head_dim, self.state_dim = heads, width // heads, state_dim
        self.projection = nn.Linear(input_dim, width + heads * (2 * state_dim + 1))
        self.log_decay = nn.Parameter(torch.zeros(heads))
        self.skip = nn.Parameter(torch.ones(heads, self.head_dim))
        self.out = nn.Linear(width, width)

    def forward(self, context):
        if context.ndim != 2 or not len(context):
            raise ValueError("Expected one nonempty chronological context [time, feature]")
        h, p, n = self.heads, self.head_dim, self.state_dim
        value, b, c, step = self.projection(context).split((h * p, h * n, h * n, h), -1)
        value = value.reshape(-1, h, p)
        b, c = b.reshape(-1, h, n), c.reshape(-1, h, n)
        step = F.softplus(step).clamp(max=10)
        decay = torch.exp(-step * self.log_decay.exp().clamp(max=100))
        state = context.new_zeros(h, p, n)
        outputs = []
        for t in range(len(context)):
            update = value[t, :, :, None] * b[t, :, None, :]
            state = decay[t, :, None, None] * state + step[t, :, None, None] * update
            outputs.append((state * c[t, :, None, :]).sum(-1) + self.skip * value[t])
        return self.out(torch.stack(outputs).flatten(1))


def market_context(x, padding):
    """Decision-date eligible universe; no labels used in panel context."""
    valid = (~padding).unsqueeze(-1)
    x = x.masked_fill(~valid, 0)
    count = valid.sum(0).clamp_min(1)
    mean = x.sum(0) / count
    var = ((x - mean).square() * valid).sum(0) / count
    return torch.cat((mean, (var + 1e-6).sqrt()), dim=-1)


def trailing_summary(x, padding):
    valid = (~padding).unsqueeze(-1)
    clean = x.masked_fill(~valid, 0)
    return torch.cat(
        [clean[:, -k:].sum(1) / valid[:, -k:].sum(1).clamp_min(1) for k in (1, 4, 16, 32)],
        dim=-1,
    )


class MultiscaleLinear(nn.Module):
    def __init__(self, d_feat):
        super().__init__()
        self.head = nn.Linear(4 * d_feat, 1)

    def forward(self, features, padding):
        return self.head(trailing_summary(features, padding)).squeeze(-1)


class PanelRegimeForecaster(nn.Module):
    """Whole decision-date panel; temporal scan, factor gates, stock attention.

    The static variant shares the attention stack but uses the last observed
    market descriptor at every step. MIRA-R adds a multiscale linear shortcut
    and stock-specific mixture of compact residual experts.
    """

    def __init__(self, d_feat=157, width=32, heads=4, stock_heads=2, state_dim=8,
                 temperature=1.0, mode="scan", experts=1, dropout=0.0):
        super().__init__()
        if mode not in {"static", "scan", "mira_r"} or temperature <= 0:
            raise ValueError("Invalid regime mode or temperature")
        if width % heads or width % stock_heads or experts < 1:
            raise ValueError("Invalid attention or expert dimensions")
        self.mode, self.temperature, self.d_feat = mode, temperature, d_feat
        self.scan = (nn.Linear(2 * d_feat, width) if mode == "static"
                     else SelectiveMarketScan(2 * d_feat, width, heads, state_dim))
        self.gate = nn.Linear(width, d_feat)
        self.projection = nn.Linear(d_feat, width)
        self.temporal = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.cross = nn.TransformerEncoderLayer(
            width, stock_heads, 2 * width, dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.query = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.experts = nn.Linear(width, experts)
        self.router = nn.Linear(2 * width, experts) if experts > 1 else None
        self.shortcut = nn.Linear(4 * d_feat, 1) if mode == "mira_r" else None

    def forward(self, features, padding):
        if features.ndim != 3 or features.shape[-1] != self.d_feat:
            raise ValueError("Expected [stock, time, factor]")
        if padding.shape != features.shape[:2] or padding.dtype != torch.bool:
            raise ValueError("Invalid padding")
        if padding.all(1).any() or not torch.isfinite(features[~padding]).all():
            raise ValueError("Every stock requires finite observed history")
        x = features.masked_fill(padding.unsqueeze(-1), 0)
        context = market_context(x, padding)
        state = self.scan(context)
        if self.mode == "static":
            state = state[-1:].expand_as(state)
        gates = self.d_feat * torch.softmax(self.gate(state) / self.temperature, dim=-1)
        z = self.projection(x * gates[None])
        # All sequence positions precede or equal the decision date; the scan
        # itself is causal. Temporal attention is over the observed window.
        pos = torch.arange(z.shape[1], device=z.device, dtype=z.dtype)[:, None]
        freq = torch.exp(-math.log(10000) * torch.arange(
            0, z.shape[-1], 2, device=z.device, dtype=z.dtype) / z.shape[-1])
        z = z + torch.stack((torch.sin(pos * freq), torch.cos(pos * freq)), -1).flatten(1)
        z = self.temporal(z, src_key_padding_mask=padding).masked_fill(padding[..., None], 0)
        cross_mask = padding.T.clone()
        cross_mask[cross_mask.all(1), 0] = False
        z = self.cross(z.transpose(0, 1), src_key_padding_mask=cross_mask).transpose(0, 1)
        z = z.masked_fill(padding[..., None], 0)
        q = self.query(z[:, -1])
        logits = (z * q[:, None]).sum(-1) / math.sqrt(z.shape[-1])
        pooled = self.norm((logits.masked_fill(padding, -torch.inf).softmax(1)[..., None] * z).sum(1))
        predictions = self.experts(pooled)
        if self.router is not None:
            routing = self.router(torch.cat((pooled, state[-1].expand_as(pooled)), -1)).softmax(-1)
            result = (predictions * routing).sum(-1)
        else:
            result = predictions.squeeze(-1)
        if self.shortcut is not None:
            result = result + self.shortcut(trailing_summary(x, padding)).squeeze(-1)
        return result


def rank_position_loss(pred, target, tail_weight=2.0, ic_weight=0.1):
    """Local U-shaped target-rank weights with average ranks for ties; train only."""
    if pred.ndim != 1 or target.shape != pred.shape or not len(target):
        raise ValueError("Expected matching nonempty vectors")
    mse = (pred - target).square()
    if len(target) == 1:
        return mse.mean()
    less = (target[:, None] > target[None, :]).sum(1)
    equal = (target[:, None] == target[None, :]).sum(1)
    q = (less + (equal - 1) * 0.5) / (len(target) - 1)
    weight = 1 + tail_weight * (2 * q - 1).square()
    a, b = pred - pred.mean(), target - target.mean()
    weighted = (mse * weight).sum() / weight.sum()
    if b.square().sum().detach() <= 1e-12:
        return weighted
    ic = (a * b).sum() / torch.sqrt(a.square().sum() * b.square().sum() + 1e-8)
    return weighted + ic_weight * (1 - ic)
