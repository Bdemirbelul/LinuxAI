"""Subprocess check: the native allocator is installed before any CUDA tensor."""

from __future__ import annotations

import json

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer
from linuxai.native_allocator import allocator_stats, install_native_allocator
from linuxai.native_loop import apply_grads, forbid_autograd
from linuxai.native_optim import NativeAdamW


def main() -> None:
    install_native_allocator()
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=16, d_model=16, n_heads=2, n_encoder_layers=1, n_decoder_layers=1, d_ff=32, dropout=0.0, max_len=6)
    model = Transformer(config).cuda().train()
    model.set_ops(NativeCudaOps())
    opt = NativeAdamW(model.parameters(), lr=1e-3, weight_decay=0.0, ops=model.ops)
    src = torch.randint(1, 16, (2, 4), device="cuda")
    tgt = torch.randint(1, 16, (2, 4), device="cuda")
    reserved = []
    live = []
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        with forbid_autograd():
            _loss, grads, _logits = manual_gradients(model, src, tgt[:, :-1], tgt[:, 1:])
            apply_grads(model, grads, 1.0)
            model.ops.clip_grad_norm(model.parameters(), 1.0)
            opt.step()
        stats = allocator_stats()
        reserved.append(stats["reserved_bytes"])
        live.append(stats["live_bytes"])
    stats = allocator_stats()
    backend = getattr(torch.cuda.memory, "get_allocator_backend", lambda: "unknown")()
    print(
        json.dumps(
            {
                "errors": stats["errors"],
                "alloc_calls": stats["alloc_calls"],
                "reserved_stable": reserved[2] == reserved[-1],
                "live_stable": live[2] == live[-1],
                "reserved": reserved,
                "live": live,
                "pytorch_caching_allocator": backend,
            }
        )
    )


if __name__ == "__main__":
    main()
