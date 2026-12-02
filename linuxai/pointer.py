"""Pointer-generator mixture. This is not the baseline Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn


def mix_copy(vocab_logits: torch.Tensor, source_ids: torch.Tensor, attention: torch.Tensor, p_gen: torch.Tensor) -> torch.Tensor:
    """Mix a vocabulary distribution with a copy distribution over source tokens.

    ``attention`` is a probability over source positions. ``p_gen`` is the probability
    of generating from the vocabulary rather than copying. Padding ids are ignored
    by the caller, which should put zero attention on them.
    """
    vocab = torch.softmax(vocab_logits, dim=-1) * p_gen
    copy = torch.zeros_like(vocab)
    copy.scatter_add_(1, source_ids.long(), attention * (1.0 - p_gen))
    return torch.log(copy.clamp_min(1e-12))


class PointerGenerator(nn.Module):
    """Separate copy head. It does not replace ``Transformer``."""

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.vocab = nn.Linear(d_model, vocab_size)
        self.gate = nn.Linear(d_model, 1)

    def forward(self, decoder_state: torch.Tensor, source_ids: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        p_gen = torch.sigmoid(self.gate(decoder_state))
        return mix_copy(self.vocab(decoder_state), source_ids, attention, p_gen)
