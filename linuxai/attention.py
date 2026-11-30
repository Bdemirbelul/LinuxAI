"""Multi-head attention with an explicit, replaceable matmul path."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from linuxai.ops import ComputeOps, ModularLinear


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention.

    Score and context products both go through ``ops.matmul`` so a custom CUDA
    kernel can replace either call later. Softmax runs in float32.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        ops: ComputeOps | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.ops = ops if ops is not None else ComputeOps()
        self.q_proj = ModularLinear(d_model, d_model, ops=self.ops)
        self.k_proj = ModularLinear(d_model, d_model, ops=self.ops)
        self.v_proj = ModularLinear(d_model, d_model, ops=self.ops)
        self.out_proj = ModularLinear(d_model, d_model, ops=self.ops)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, _ = x.shape
        x = x.view(batch, time, self.n_heads, self.d_head)
        return x.transpose(1, 2)

    def attention_scores(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return self.ops.matmul(query, key.transpose(-2, -1)).float() * self.scale

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        allow_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))
        scores = self.attention_scores(q, k)
        if allow_mask is not None:
            scores = scores.masked_fill(~allow_mask, -1.0e9)
        attn = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
        attn = self.dropout(attn)
        mixed = self.ops.matmul(attn, v)
        mixed = mixed.transpose(1, 2).contiguous().view(query.size(0), query.size(1), self.d_model)
        return self.out_proj(mixed)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float, ops: ComputeOps | None = None) -> None:
        super().__init__()
        self.ops = ops if ops is not None else ComputeOps()
        self.fc1 = ModularLinear(d_model, d_ff, ops=self.ops)
        self.fc2 = ModularLinear(d_ff, d_model, ops=self.ops)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(torch.nn.functional.gelu(self.fc1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, ops: ComputeOps) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, ops)
        self.ff = FeedForward(d_model, d_ff, dropout, ops)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, allow_mask))
        h = self.norm2(x)
        x = x + self.dropout(self.ff(h))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, ops: ComputeOps) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout, ops)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout, ops)
        self.ff = FeedForward(d_model, d_ff, dropout, ops)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_mask: torch.Tensor,
        cross_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.self_attn(h, h, h, self_mask))
        h = self.norm2(x)
        x = x + self.dropout(self.cross_attn(h, memory, memory, cross_mask))
        h = self.norm3(x)
        x = x + self.dropout(self.ff(h))
        return x
