"""Encoder-decoder Transformer trained from random initialization.

The architecture is pre-norm: LayerNorm sits on the residual branch before
attention and the feed-forward network. Token embeddings are shared with the
output projection. Positional signals are fixed sinusoids.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from linuxai.attention import DecoderLayer, EncoderLayer
from linuxai.config import ModelConfig
from linuxai.masks import decoder_self_allow, key_padding_allow
from linuxai.ops import ComputeOps


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int, dropout: float) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal positions")
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor, ops: ComputeOps | None = None) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"sequence length {x.size(1)} exceeds max_len {self.pe.size(1)}")
        math_ops = ops if ops is not None else ComputeOps()
        position = math_ops.cast(self.pe[:, : x.size(1)], x.dtype)
        return math_ops.dropout(math_ops.add(x, position), self.dropout_p, self.training)


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig, ops: ComputeOps | None = None) -> None:
        super().__init__()
        self.config = config
        self.ops = ops if ops is not None else ComputeOps()
        self.embed = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.position = SinusoidalPositionalEncoding(config.d_model, config.max_len, config.dropout)
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(config.d_model, config.n_heads, config.d_ff, config.dropout, self.ops)
                for _ in range(config.n_encoder_layers)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(config.d_model, config.n_heads, config.d_ff, config.dropout, self.ops)
                for _ in range(config.n_decoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)
        self.decoder_norm = nn.LayerNorm(config.d_model)
        self._reset_embeddings()

    def _reset_embeddings(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embed.weight[self.config.pad_id].zero_()

    def set_ops(self, ops: ComputeOps) -> None:
        """Point every math site at a new kernel bundle."""
        self.ops = ops
        for module in self.modules():
            if hasattr(module, "ops"):
                module.ops = ops

    def tie_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.ops.matmul(hidden, self.embed.weight.transpose(0, 1))

    def _tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.position(self.ops.embedding(tokens, self.embed.weight, self.config.pad_id), self.ops)

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = key_padding_allow(src, self.config.pad_id)
        x = self._tokens(src)
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return self.ops.layer_norm(x, self.encoder_norm.weight, self.encoder_norm.bias, self.encoder_norm.eps), mask

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        self_mask = decoder_self_allow(tgt_in, self.config.pad_id)
        y = self._tokens(tgt_in)
        for layer in self.decoder_layers:
            y = layer(y, memory, self_mask, memory_mask)
        hidden = self.ops.layer_norm(y, self.decoder_norm.weight, self.decoder_norm.bias, self.decoder_norm.eps)
        return self.tie_projection(hidden)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, memory_mask = self.encode(src)
        return self.decode(tgt_in, memory, memory_mask)

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        *,
        max_len: int | None = None,
        bos_id: int | None = None,
        eos_id: int | None = None,
        pad_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding. Finished rows are padded after EOS."""
        was_training = self.training
        self.eval()
        try:
            max_len = self.config.max_len if max_len is None else max_len
            bos_id = self.config.bos_id if bos_id is None else bos_id
            eos_id = self.config.eos_id if eos_id is None else eos_id
            pad_id = self.config.pad_id if pad_id is None else pad_id
            memory, memory_mask = self.encode(src)
            ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
            finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
            for _ in range(max_len - 1):
                logits = self.decode(ys, memory, memory_mask)
                next_id = logits[:, -1, :].argmax(dim=-1)
                next_id = torch.where(finished, torch.full_like(next_id, pad_id), next_id)
                ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)
                finished = finished | next_id.eq(eos_id)
                if bool(finished.all()):
                    break
            return ys
        finally:
            self.train(was_training)

    @torch.no_grad()
    def beam_search(
        self,
        src: torch.Tensor,
        *,
        beam_size: int = 4,
        length_penalty: float = 0.0,
        max_len: int | None = None,
        bos_id: int | None = None,
        eos_id: int | None = None,
        pad_id: int | None = None,
    ) -> torch.Tensor:
        """Beam search. ``length_penalty`` 0 ranks by total log probability. 1 divides by length."""
        if beam_size < 1:
            raise ValueError("beam_size must be at least 1")
        was_training = self.training
        self.eval()
        try:
            max_len = self.config.max_len if max_len is None else max_len
            bos_id = self.config.bos_id if bos_id is None else bos_id
            eos_id = self.config.eos_id if eos_id is None else eos_id
            pad_id = self.config.pad_id if pad_id is None else pad_id
            batch = src.size(0)
            memory, memory_mask = self.encode(src)
            memory = memory.unsqueeze(1).expand(batch, beam_size, *memory.shape[1:]).reshape(batch * beam_size, *memory.shape[1:])
            memory_mask = memory_mask.unsqueeze(1).expand(batch, beam_size, *memory_mask.shape[1:]).reshape(batch * beam_size, *memory_mask.shape[1:])
            sequences = torch.full((batch, beam_size, 1), bos_id, dtype=torch.long, device=src.device)
            scores = torch.full((batch, beam_size), -1e9, dtype=torch.float32, device=src.device)
            scores[:, 0] = 0.0
            finished = torch.zeros(batch, beam_size, dtype=torch.bool, device=src.device)
            for _ in range(max_len - 1):
                flat = sequences.reshape(batch * beam_size, sequences.size(-1))
                logits = self.decode(flat, memory, memory_mask)[:, -1, :].float()
                log_probs = torch.log_softmax(logits, dim=-1).view(batch, beam_size, -1)
                vocab = log_probs.size(-1)
                blocked = finished.unsqueeze(-1) & torch.ones(vocab, dtype=torch.bool, device=src.device).view(1, 1, vocab)
                log_probs = log_probs.masked_fill(blocked, -1e9)
                log_probs[:, :, pad_id] = torch.where(finished, torch.zeros_like(scores), log_probs[:, :, pad_id])
                raw = scores.unsqueeze(-1) + log_probs
                step_length = sequences.ne(pad_id).sum(dim=-1).clamp(min=1).to(raw.dtype) + (~finished).to(raw.dtype)
                rank = length_normalized(raw, step_length, length_penalty)
                chosen = rank.view(batch, -1).topk(beam_size, dim=-1)
                beam_index = torch.div(chosen.indices, vocab, rounding_mode="floor")
                token = chosen.indices.remainder(vocab)
                gathered = torch.gather(sequences, 1, beam_index.unsqueeze(-1).expand(-1, -1, sequences.size(-1)))
                sequences = torch.cat([gathered, token.unsqueeze(-1)], dim=-1)
                scores = raw.view(batch, -1).gather(1, chosen.indices)
                was_finished = torch.gather(finished, 1, beam_index)
                finished = was_finished | token.eq(eos_id)
                if bool(finished.all()):
                    break
            lengths = sequences.ne(pad_id).sum(dim=-1).clamp(min=1)
            order = length_normalized(scores, lengths, length_penalty).topk(1, dim=-1).indices
            best = torch.gather(sequences, 1, order.unsqueeze(-1).expand(-1, -1, sequences.size(-1))).squeeze(1)
            return best
        finally:
            self.train(was_training)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def length_normalized(log_probs: torch.Tensor, lengths: torch.Tensor, length_penalty: float) -> torch.Tensor:
    """Divide token log probabilities by length. A penalty of 0 leaves the sum unchanged."""
    if not length_penalty:
        return log_probs
    scale = lengths.to(log_probs.dtype).clamp(min=1).pow(length_penalty)
    return log_probs / scale.unsqueeze(-1) if log_probs.dim() > lengths.dim() else log_probs / scale


def sequence_cross_entropy(logits: torch.Tensor, target: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Cross entropy over (batch, time, vocab) with pad positions ignored."""
    vocab = logits.size(-1)
    return nn.functional.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1), ignore_index=pad_id)


def token_accuracy(logits: torch.Tensor, target: torch.Tensor, pad_id: int) -> tuple[int, int]:
    pred = logits.argmax(dim=-1)
    mask = target.ne(pad_id)
    correct = int((pred.eq(target) & mask).sum().item())
    total = int(mask.sum().item())
    return correct, total
