"""Attention masks. True means the query may attend to that key."""

from __future__ import annotations

import torch


def key_padding_allow(tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Boolean mask of shape (batch, 1, 1, time) that blocks pad keys."""
    return tokens.ne(pad_id).unsqueeze(1).unsqueeze(2)


def causal_allow(length: int, device: torch.device) -> torch.Tensor:
    """Lower-triangular boolean mask of shape (1, 1, length, length)."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device)).view(1, 1, length, length)


def decoder_self_allow(tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Causal mask combined with right-padding. Shape (batch, 1, time, time)."""
    causal = causal_allow(tokens.size(1), tokens.device)
    padding = key_padding_allow(tokens, pad_id)
    return causal & padding
