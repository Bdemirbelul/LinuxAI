"""Separate live allocator memory, reserved freelist memory, and nvidia-smi.

Runs a few native steps and records whether live memory grows. Does not train
the full model to convergence.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import CommandDataset, make_collate
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer
from linuxai.native_allocator import allocator_stats, install_native_allocator
from linuxai.native_loop import forbid_autograd
from linuxai.native_optim import NativeAdamW
from linuxai.tokenizer import CommandTokenizer
from linuxai.train import gpu_telemetry

OUT = Path("metrics/sprint5_memory.json")


def snapshot(label: str) -> dict:
    stats = allocator_stats()
    telemetry = gpu_telemetry()
    free, total = torch.cuda.mem_get_info()
    pytorch_error = ""
    try:
        pytorch_allocated = int(torch.cuda.memory_allocated())
        pytorch_reserved = int(torch.cuda.memory_reserved())
    except RuntimeError as exc:
        pytorch_allocated = None
        pytorch_reserved = None
        pytorch_error = str(exc)
    row = {
        "label": label,
        "native_live_bytes": stats["live_bytes"],
        "native_reserved_bytes": stats["reserved_bytes"],
        "native_alloc_calls": stats["alloc_calls"],
        "native_free_calls": stats["free_calls"],
        "pytorch_allocated_bytes": pytorch_allocated,
        "pytorch_reserved_bytes": pytorch_reserved,
        "pytorch_stats_error": pytorch_error,
        "nvidia_smi_used_mb": telemetry.get("gpu_mem_used_mb"),
        "driver_free_bytes": int(free),
        "driver_total_bytes": int(total),
    }
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    install_native_allocator()
    tokenizer = CommandTokenizer.load(Path("data/v2/tokenizer.json"))
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        dropout=0.0,
    )
    model = Transformer(config).cuda().train()
    model.set_ops(NativeCudaOps())
    optimizer = NativeAdamW(model.parameters(), lr=0.0003, weight_decay=0.01, ops=model.ops)
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    rows = []
    rows.append(snapshot("after_model_and_optimizer"))
    data = CommandDataset(Path("data/v2/train.jsonl"), tokenizer, config.max_len, 64)
    loader = torch.utils.data.DataLoader(data, batch_size=8, shuffle=False, collate_fn=make_collate(tokenizer.pad_id))
    batch = next(iter(loader))
    source, target = batch[0].cuda(), batch[1].cuda()
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        with forbid_autograd():
            _loss, grads, _logits = manual_gradients(model, source, target[:, :-1], target[:, 1:])
        for name, param in model.named_parameters():
            param.grad = grads[name]
        optimizer.step()
        torch.cuda.synchronize()
        row = snapshot(f"after_step_{step + 1}_batch8")
        row["step_seconds"] = time.perf_counter() - started
        rows.append(row)
    model.config.dropout = 0.1
    for module in model.modules():
        if hasattr(module, "dropout_p"):
            module.dropout_p = 0.1
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    with forbid_autograd():
        _loss, grads, _logits = manual_gradients(model, source, target[:, :-1], target[:, 1:])
    for name, param in model.named_parameters():
        param.grad = grads[name]
    optimizer.step()
    torch.cuda.synchronize()
    dropped = snapshot("after_one_dropout_0.1_step_batch8")
    dropped["step_seconds"] = time.perf_counter() - started
    rows.append(dropped)
    model.config.dropout = 0.0
    for module in model.modules():
        if hasattr(module, "dropout_p"):
            module.dropout_p = 0.0
    for batch_size, length in ((8, 128), (16, 128)):
        source_full = torch.randint(3, tokenizer.vocab_size, (batch_size, length), device="cuda")
        target_full = torch.randint(3, tokenizer.vocab_size, (batch_size, length), device="cuda")
        source_full[:, 0] = tokenizer.bos_id
        target_full[:, 0] = tokenizer.bos_id
        try:
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            with forbid_autograd():
                _loss, grads, _logits = manual_gradients(model, source_full, target_full[:, :-1], target_full[:, 1:])
            for name, param in model.named_parameters():
                param.grad = grads[name]
            optimizer.step()
            torch.cuda.synchronize()
            full = snapshot(f"after_step_batch{batch_size}_len{length}")
            full["step_seconds"] = time.perf_counter() - started
            rows.append(full)
        except RuntimeError as exc:
            rows.append({"label": f"batch{batch_size}_len{length}_failed", "error": str(exc)})
            torch.cuda.synchronize()
    for length in range(16, 129, 8):
        source_full = torch.randint(3, tokenizer.vocab_size, (8, length), device="cuda")
        target_full = torch.randint(3, tokenizer.vocab_size, (8, length), device="cuda")
        source_full[:, 0] = tokenizer.bos_id
        target_full[:, 0] = tokenizer.bos_id
        optimizer.zero_grad(set_to_none=True)
        with forbid_autograd():
            _loss, grads, _logits = manual_gradients(model, source_full, target_full[:, :-1], target_full[:, 1:])
        for name, param in model.named_parameters():
            param.grad = grads[name]
        optimizer.step()
    varied = snapshot("after_varied_lengths_16_to_128")
    rows.append(varied)
    report = {
        "parameter_bytes": parameter_bytes,
        "gradient_bytes_at_rest": parameter_bytes,
        "adamw_moment_bytes": parameter_bytes * 2,
        "snapshots": rows,
        "live_growth_bytes": rows[4]["native_live_bytes"] - rows[1]["native_live_bytes"],
        "reserved_growth_bytes": rows[4]["native_reserved_bytes"] - rows[1]["native_reserved_bytes"],
        "dropout_reserved_delta_bytes": rows[5]["native_reserved_bytes"] - rows[4]["native_reserved_bytes"],
        "notes": [
            "native_live_bytes is the freelist's outstanding memory after the step returns tensors to the freelist.",
            "native_reserved_bytes is cudaMalloc memory kept by the freelist.",
            "pytorch_reserved_bytes stays near zero because the pluggable allocator owns the cudaMalloc blocks.",
            "ScratchPool is a separate bump allocator and is not the training tape.",
            "The Sprint 4 4.65 GB figure is reserved freelist memory at microbatch 8. The 53 MiB free figure is nvidia-smi during the earlier batch-16 run, when reserved memory was about 10.6 GB.",
        ],
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
