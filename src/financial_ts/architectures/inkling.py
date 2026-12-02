"""Compact financial adaptation of Inkling 2 Mini's published looping structure.

The defining structure is four attention-residual blocks: a prelude, two shared
core blocks, and a coda. Each core pass restarts from the embedding/prelude bank
and reads the previous pass's two core sums through separate Q/K/V/FFN messages.
This module is independently implemented from the published equations:

* https://thinkingmachines.ai/news/inkling-2-mini/
* https://www.goodfire.com/research/interpreting-inkling-2-mini/
* https://huggingface.co/docs/transformers/en/model_doc/inkling2_loop

This is a small numeric model trained from scratch, not the pretrained language
model. Global causal attention and sinusoidal positions replace Inkling's hybrid
local/global attention, learned position biases, short convolutions, and caches.
The small softmax-routed MoE reuses MIRA's dispatch and balancing loss rather than
the original 128-expert sigmoid router. There is no shared expert. Width, expert
count, gate rank, and layers per block are scaled down explicitly.
"""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F

from .glm import SparseMoE, _masked_softmax, _position_encoding


def _positive_integer(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _rms_normalize(values, eps=1e-6):
    """Unweighted RMS normalization, accumulating in at least float32."""
    dtype = values.dtype
    working = values if dtype == torch.float64 else values.float()
    normalized = working * torch.rsqrt(working.square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(dtype)


class AttentionResidual(nn.Module):
    """Read a bank of block sums at each token, using learned constant queries.

    Both keys and values are *unweighted RMS-normalized* block sums. Attention
    runs over the block axis, never over time. The result is [batch, time,
    num_queries, width]. A new block has no partial-sum source until its first
    sublayer writes an output; an extra all-zero source would change the mix.
    """

    def __init__(self, width, num_queries=1, eps=1e-6):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(num_queries, width))
        self.scale = width**-0.5
        self.eps = eps

    def forward(self, blocks):
        if not blocks:
            raise ValueError("AttentionResidual requires at least one block source")
        stacked = torch.stack(tuple(blocks), dim=-2)
        working = stacked if stacked.dtype == torch.float64 else stacked.float()
        normalized = _rms_normalize(working, self.eps)
        query = self.query.to(normalized.dtype)
        # Small block banks make the elementwise form cheap; it also keeps the
        # normalization and softmax in float32 under mixed-precision autocast.
        scores = (normalized.unsqueeze(-3) * query[:, None, :]).sum(-1) * self.scale
        weights = scores.softmax(dim=-1)
        mixed = (weights.unsqueeze(-1) * normalized.unsqueeze(-3)).sum(dim=-2)
        return mixed.to(stacked.dtype)


class MessageGate(nn.Module):
    """Low-rank keep/gain merge; initially the message path is closed.

    z = P [RMS(x); RMS(m)]
    output = (1 - tanh(F z)) * x + tanh(G z) * m

    P is random, while F and G start at zero. Consequently the gate initially
    equals the identity and its output projections can learn immediately. The
    gate is shared across passes, with no pass embeddings or per-pass weights.
    """

    def __init__(self, width, rank, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * width, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, width, bias=False)
        self.message_gate_proj = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.forget_gate_proj.weight)
        nn.init.zeros_(self.message_gate_proj.weight)

    def forward(self, hidden, message):
        original_dtype = hidden.dtype
        working_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
        # Stable gate arithmetic also when the surrounding network uses AMP.
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            hidden = hidden.to(working_dtype)
            message = message.to(working_dtype)
            joint = torch.cat(
                (_rms_normalize(hidden, self.eps), _rms_normalize(message, self.eps)), dim=-1
            )
            latent = F.linear(joint, self.down_proj.weight.to(working_dtype))
            forget = F.linear(latent, self.forget_gate_proj.weight.to(working_dtype)).tanh()
            gain = F.linear(latent, self.message_gate_proj.weight.to(working_dtype)).tanh()
            merged = (1 - forget) * hidden + gain * message
        return merged.to(original_dtype)


class CausalAttention(nn.Module):
    """Global causal attention with independent query/key/value input streams."""

    def __init__(self, width, nhead, dropout):
        super().__init__()
        self.nhead = nhead
        self.head_dim = width // nhead
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_input, key_input, value_input, padding):
        batch, length, width = query_input.shape

        def heads(projection, values):
            return (
                projection(values).reshape(batch, length, self.nhead, self.head_dim).transpose(1, 2)
            )

        query = heads(self.q_proj, query_input)
        key = heads(self.k_proj, key_input)
        value = heads(self.v_proj, value_input)
        working_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=query.device.type, enabled=False):
            scores = query.to(working_dtype) @ key.to(working_dtype).transpose(-1, -2)
            scores = scores * self.head_dim**-0.5
            causal = torch.ones(length, length, device=query.device, dtype=torch.bool).tril()
            allowed = causal[None, None] & ~padding[:, None, None, :]
            allowed = allowed & ~padding[:, None, :, None]
            weights = _masked_softmax(scores, allowed)
        weights = self.dropout(weights).to(value.dtype)
        attended = (weights @ value).transpose(1, 2).reshape(batch, length, width)
        return self.out_proj(attended).masked_fill(padding.unsqueeze(-1), 0)


class InklingLayer(nn.Module):
    """Two writes into a block-local sum, with optional cross-loop messages."""

    def __init__(self, width, nhead, dropout, num_experts, top_k, gate_rank, looped):
        super().__init__()
        self.attention_input = AttentionResidual(width, num_queries=3)
        self.ffn_input = AttentionResidual(width)
        self.message_input = AttentionResidual(width, num_queries=4) if looped else None
        self.message_gates = nn.ModuleDict(
            {name: MessageGate(width, gate_rank) for name in ("q", "k", "v", "ffn")}
            if looped
            else {}
        )
        self.q_norm = nn.RMSNorm(width, eps=1e-6)
        self.k_norm = nn.RMSNorm(width, eps=1e-6)
        self.v_norm = nn.RMSNorm(width, eps=1e-6)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)
        self.attention = CausalAttention(width, nhead, dropout)
        self.moe = SparseMoE(
            width, num_experts=num_experts, top_k=top_k, hidden=width, shared_expert=False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, completed_blocks, partial, padding, previous_blocks=None):
        sources = tuple(completed_blocks) + (() if partial is None else (partial,))
        query, key, value = self.attention_input(sources).unbind(dim=-2)
        messages = None
        if previous_blocks is not None:
            if self.message_input is None:
                raise ValueError("Only core layers accept messages from a previous loop")
            messages = self.message_input(previous_blocks).unbind(dim=-2)
            query = self.message_gates["q"](query, messages[0])
            key = self.message_gates["k"](key, messages[1])
            value = self.message_gates["v"](value, messages[2])
        attention_write = self.dropout(
            self.attention(self.q_norm(query), self.k_norm(key), self.v_norm(value), padding)
        )
        partial = attention_write if partial is None else partial + attention_write
        ffn_input = self.ffn_input((*completed_blocks, partial)).squeeze(-2)
        if messages is not None:
            ffn_input = self.message_gates["ffn"](ffn_input, messages[3])
        ffn_write = self.dropout(self.moe(self.ffn_norm(ffn_input), padding))
        return (partial + ffn_write).masked_fill(padding.unsqueeze(-1), 0)


class InklingResidualBlock(nn.Module):
    """Accumulate this block's own attention/FFN writes, starting afresh."""

    def __init__(self, num_layers, width, nhead, dropout, num_experts, top_k, gate_rank, looped):
        super().__init__()
        self.layers = nn.ModuleList(
            InklingLayer(width, nhead, dropout, num_experts, top_k, gate_rank, looped)
            for _ in range(num_layers)
        )

    def forward(self, completed_blocks, padding, previous_blocks=None):
        partial = None
        losses = []
        for layer in self.layers:
            partial = layer(completed_blocks, partial, padding, previous_blocks)
            losses.append(layer.moe.aux_loss)
        return partial, tuple(losses)


class Inkling2MiniEncoder(nn.Module):
    """Four-block Inkling-style numeric encoder with three core passes by default.

    ``num_layers`` is the number of layers *per residual block*. Thus there are
    ``4 * num_layers`` stored layers and ``2 * num_layers + 2 * num_layers *
    loop_steps`` layer applications. Every pass uses the same two core blocks,
    readers, and gates. Parameter count is independent of ``loop_steps``.

    ``forward_features`` returns causal [batch, time, d_model] hidden states,
    with exact zeros at padded tokens. ``forward`` predicts from the final time
    position, matching MIRA's existing encoder contract. An entirely padded row
    has a zero hidden state and therefore a finite head-bias prediction.
    """

    def __init__(
        self,
        d_feat=157,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        loop_steps=3,
        num_experts=4,
        top_k=2,
        gate_rank=16,
    ):
        super().__init__()
        for name, value in {
            "d_feat": d_feat,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "loop_steps": loop_steps,
            "num_experts": num_experts,
            "top_k": top_k,
            "gate_rank": gate_rank,
        }.items():
            _positive_integer(name, value)
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        if top_k > num_experts:
            raise ValueError("top_k must be less than or equal to num_experts")
        if (
            not isinstance(dropout, Real)
            or isinstance(dropout, bool)
            or not math.isfinite(dropout)
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be a finite number in [0, 1)")
        self.d_feat = d_feat
        self.d_model = d_model
        self.num_layers = num_layers
        self.layers_per_block = num_layers
        self.loop_steps = loop_steps
        self.projection = nn.Linear(d_feat, d_model)
        self.embedding_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.blocks = nn.ModuleList(
            InklingResidualBlock(
                num_layers,
                d_model,
                nhead,
                dropout,
                num_experts,
                top_k,
                gate_rank,
                looped=block_index in (1, 2),
            )
            for block_index in range(4)
        )
        self.final_input = AttentionResidual(d_model)
        self.norm = nn.RMSNorm(d_model, eps=1e-6)
        self.head = nn.Linear(d_model, 1)
        self.aux_loss = None
        self.last_layer_applications = 0

    @property
    def prelude(self):
        return self.blocks[0]

    @property
    def core_blocks(self):
        return (self.blocks[1], self.blocks[2])

    @property
    def coda(self):
        return self.blocks[3]

    @property
    def stored_layers(self):
        return 4 * self.num_layers

    @property
    def effective_layers(self):
        return 2 * self.num_layers * (1 + self.loop_steps)

    def _clean_input(self, features, padding):
        if (
            not isinstance(features, torch.Tensor)
            or features.ndim != 3
            or features.shape[0] < 1
            or features.shape[1] < 1
            or features.shape[2] != self.d_feat
        ):
            raise ValueError(f"Expected nonempty [batch, time, {self.d_feat}] features")
        if not features.is_floating_point():
            raise ValueError("features must be a floating-point tensor")
        if (
            not isinstance(padding, torch.Tensor)
            or padding.shape != features.shape[:2]
            or padding.dtype != torch.bool
        ):
            raise ValueError("padding must be a bool [batch, time] tensor")
        if padding.device != features.device:
            raise ValueError("padding and features must be on the same device")
        return torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).masked_fill(
            padding.unsqueeze(-1), 0
        )

    def forward_features(self, features, padding):
        _positive_integer("loop_steps", self.loop_steps)
        hidden = self.projection(self._clean_input(features, padding))
        position_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        positions = _position_encoding(
            hidden.shape[1], self.d_model, hidden.device, position_dtype
        ).to(hidden.dtype)
        embedding = self.embedding_norm(hidden + positions).masked_fill(padding.unsqueeze(-1), 0)

        self.last_layer_applications = 0
        prelude, prelude_losses = self.prelude((embedding,), padding)
        self.last_layer_applications += self.num_layers
        base_bank = (embedding, prelude)
        previous_blocks = None
        losses = list(prelude_losses)
        for _ in range(self.loop_steps):
            # Previous-pass sums enter only through message readers. The current
            # pass's depth bank is rebuilt from the unchanged embedding/prelude.
            current_bank = base_bank
            current_sums = []
            for block in self.core_blocks:
                block_sum, block_losses = block(current_bank, padding, previous_blocks)
                current_bank = (*current_bank, block_sum)
                current_sums.append(block_sum)
                losses.extend(block_losses)
                self.last_layer_applications += self.num_layers
            previous_blocks = tuple(current_sums)

        coda, coda_losses = self.coda(current_bank, padding)
        losses.extend(coda_losses)
        self.last_layer_applications += self.num_layers
        self.aux_loss = torch.stack(losses).mean()
        final = self.final_input((*current_bank, coda)).squeeze(-2)
        return self.norm(final).masked_fill(padding.unsqueeze(-1), 0)

    def forward(self, features, padding):
        return self.head(self.forward_features(features, padding)[:, -1]).squeeze(-1)
