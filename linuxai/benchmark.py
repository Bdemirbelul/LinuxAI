"""CPU versus CUDA benchmark for identical weights and inputs.

Timings on CUDA are taken after torch.cuda.synchronize(). Nothing here trains
the model or executes a shell command.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.model import Transformer
from linuxai.ops import ComputeOps
from linuxai.paths import DATA_DIR, METRICS_DIR
from linuxai.seed import set_seed
from linuxai.tokenizer import CommandTokenizer


def working_set_bytes() -> int:
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    kernel32 = ctypes.windll.kernel32
    kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
    ok = kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        return -1
    return int(counters.WorkingSetSize)


def fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def time_cpu(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def time_cuda(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return samples


def summarize(samples: list[float], batch_size: int, tokens: int) -> dict:
    mean = statistics.fmean(samples)
    return {
        "iterations": len(samples),
        "latency_ms_mean": mean * 1000,
        "latency_ms_median": statistics.median(samples) * 1000,
        "latency_ms_p95": percentile(samples, 0.95) * 1000,
        "throughput_examples_per_sec": batch_size / mean if mean else 0.0,
        "throughput_tokens_per_sec": tokens / mean if mean else 0.0,
    }


def matmul_bench(device: torch.device, iters: int = 30) -> dict:
    ops = ComputeOps()
    shapes = {
        "square_1024": ((1024, 1024), (1024, 1024)),
        "ffn_64x128x256_256x1024": ((64, 128, 256), (256, 1024)),
    }
    report = {}
    for name, (left_shape, right_shape) in shapes.items():
        left = torch.randn(*left_shape)
        right = torch.randn(*right_shape)
        left_gpu = left.to(device)
        right_gpu = right.to(device)

        def run_cpu(left=left, right=right):
            return ops.matmul(left, right)

        def run_gpu(left=left_gpu, right=right_gpu):
            return ops.matmul(left, right)

        cpu_samples = time_cpu(run_cpu, 2, 5)
        gpu_samples = time_cuda(run_gpu, 10, iters)
        tokens = left.numel()
        report[name] = {
            "cpu": summarize(cpu_samples, 1, tokens),
            "cuda": summarize(gpu_samples, 1, tokens),
        }
    return report


def build_config(vocab_size: int) -> ModelConfig:
    return ModelConfig(vocab_size=vocab_size, pad_id=0, bos_id=1, eos_id=2, dropout=0.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the untrained Transformer on CPU and CUDA")
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer.json")
    parser.add_argument("--output", type=Path, default=METRICS_DIR / "benchmark.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the CPU/GPU benchmark")
    set_seed(args.seed)
    if args.tokenizer.exists():
        tokenizer = CommandTokenizer.load(args.tokenizer)
        vocab_size = tokenizer.vocab_size
        pad_id, bos_id = tokenizer.pad_id, tokenizer.bos_id
    else:
        vocab_size, pad_id, bos_id = 4096, 0, 1
    config = build_config(vocab_size)
    config.pad_id = pad_id
    config.bos_id = bos_id
    cpu_model = Transformer(config).eval()
    gpu_model = Transformer(config).to("cuda").eval()
    gpu_model.load_state_dict(cpu_model.state_dict())
    cpu_fp = fingerprint(cpu_model)
    gpu_fp = fingerprint(gpu_model)
    generator = torch.Generator().manual_seed(args.seed)
    source = torch.randint(0, vocab_size, (args.batch_size, args.length), generator=generator)
    target = torch.randint(0, vocab_size, (args.batch_size, args.length), generator=generator)
    source[:, 0] = bos_id
    target[:, 0] = bos_id
    source_gpu = source.to("cuda")
    target_gpu = target.to("cuda")
    target_in = target[:, :-1]
    target_in_gpu = target_gpu[:, :-1]

    def cpu_forward():
        with torch.no_grad():
            return cpu_model(source, target_in)

    def gpu_forward():
        with torch.no_grad():
            return gpu_model(source_gpu, target_in_gpu)

    before = working_set_bytes()
    cpu_samples = time_cpu(cpu_forward, 1, 8)
    after = working_set_bytes()
    with torch.no_grad():
        cpu_logits = cpu_forward()
    torch.cuda.reset_peak_memory_stats()
    gpu_samples = time_cuda(gpu_forward, 10, 30)
    with torch.no_grad():
        gpu_logits = gpu_forward().float().cpu()
    max_abs = float((cpu_logits - gpu_logits).abs().max().item())

    pinned = source.pin_memory()
    target_pinned = target.pin_memory()
    torch.cuda.synchronize()
    start = time.perf_counter()
    copied_source = pinned.to("cuda", non_blocking=False)
    copied_target = target_pinned.to("cuda", non_blocking=False)
    torch.cuda.synchronize()
    transfer_s = time.perf_counter() - start
    moved = (source.numel() + target.numel()) * source.element_size()
    del copied_source, copied_target
    bulk = torch.empty(8_388_608, dtype=torch.float32, pin_memory=True)
    torch.cuda.synchronize()
    bulk_start = time.perf_counter()
    bulk_gpu = bulk.to("cuda", non_blocking=False)
    torch.cuda.synchronize()
    bulk_seconds = time.perf_counter() - bulk_start
    bulk_bytes = bulk.numel() * bulk.element_size()
    del bulk_gpu

    # Training-shaped GPU forward, reported separately from the matched CPU/CUDA pair.
    big_source = torch.randint(0, vocab_size, (64, config.max_len), device="cuda")
    big_target = torch.randint(0, vocab_size, (64, config.max_len), device="cuda")

    def big_forward():
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
            return gpu_model(big_source, big_target[:, :-1])

    torch.cuda.reset_peak_memory_stats()
    big_samples = time_cuda(big_forward, 5, 10)
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in gpu_model.parameters())
    tokens = args.batch_size * (args.length + args.length - 1)
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "vocab_size": vocab_size,
        "parameters": cpu_model.parameter_count(),
        "parameter_bytes": parameter_bytes,
        "weights_identical": cpu_fp == gpu_fp,
        "cpu_weight_sha256": cpu_fp,
        "cuda_weight_sha256": gpu_fp,
        "batch_size": args.batch_size,
        "source_length": args.length,
        "target_in_length": args.length - 1,
        "dtype": "float32",
        "cpu_threads": torch.get_num_threads(),
        "cpu": summarize(cpu_samples, args.batch_size, tokens),
        "cuda": summarize(gpu_samples, args.batch_size, tokens),
        "max_abs_logit_diff": max_abs,
        "cpu_working_set_before_bytes": before,
        "cpu_working_set_after_bytes": after,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "host_to_device_seconds": transfer_s,
        "host_to_device_bytes": moved,
        "host_to_device_GBps": (moved / transfer_s) / 1e9 if transfer_s else 0.0,
        "bulk_host_to_device_bytes": bulk_bytes,
        "bulk_host_to_device_seconds": bulk_seconds,
        "bulk_host_to_device_GBps": (bulk_bytes / bulk_seconds) / 1e9 if bulk_seconds else 0.0,
        "gpu_bf16_batch64_seq128": summarize(big_samples, 64, 64 * (config.max_len + config.max_len - 1)),
        "note": "Matched CPU and CUDA timings use the same fp32 weights and inputs. The bf16 batch-64 timing is GPU-only.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    matmul = matmul_bench(torch.device("cuda"))
    report["matmul"] = matmul
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("weights_identical", "max_abs_logit_diff", "cpu", "cuda", "host_to_device_seconds", "host_to_device_GBps")}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
