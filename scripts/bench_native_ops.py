"""Time native kernels against a CPU loop and the PyTorch CUDA kernels.

Writes metrics/native_ops_bench.json. Figures in that file are the measurement.
"""

from __future__ import annotations

import json
import time

import torch

from linuxai.cuda_ops import NativeCudaOps
from linuxai.paths import METRICS_DIR


def _event_ms(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) / iters)


def _cpu_ms(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - start) * 1000.0 / iters


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    ops = NativeCudaOps()
    rows, cols = 4096, 128
    count = rows * cols
    left = torch.randn(count, device="cuda")
    right = torch.randn(count, device="cuda")
    scores = torch.randn(rows, cols, device="cuda")
    keep = torch.ones(rows, cols, device="cuda", dtype=torch.bool)
    keep[:, ::5] = False
    weight = torch.randn(cols, device="cuda")
    bias = torch.randn(cols, device="cuda")
    cpu_left = left.detach().cpu()
    cpu_right = right.detach().cpu()
    cpu_scores = scores.detach().cpu()
    cpu_keep = keep.detach().cpu()
    iters = 20
    warmup = 5

    def native_mul():
        return ops.mul(left, right)

    def torch_mul():
        return left * right

    def cpu_mul():
        return cpu_left * cpu_right

    def native_softmax():
        return ops.masked_softmax(scores, keep, dim=-1)

    def torch_softmax():
        return torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=-1)

    def cpu_softmax():
        return torch.softmax(cpu_scores.masked_fill(~cpu_keep, float("-inf")), dim=-1)

    def native_ln():
        return ops.layer_norm(scores, weight, bias, 1e-5)

    def torch_ln():
        return torch.nn.functional.layer_norm(scores, (cols,), weight, bias, 1e-5)

    def cpu_ln():
        return torch.nn.functional.layer_norm(cpu_scores, (cols,), weight.cpu(), bias.cpu(), 1e-5)

    def native_sum():
        return ops.reduce_sum(left)

    def torch_sum():
        return left.sum()

    def cpu_sum():
        return cpu_left.sum()

    torch.cuda.reset_peak_memory_stats()
    mul_out = native_mul()
    softmax_out = native_softmax()
    ln_out = native_ln()
    sum_out = native_sum()
    torch.cuda.synchronize()
    report = {
        "device": torch.cuda.get_device_name(0),
        "rows": rows,
        "cols": cols,
        "iters": iters,
        "timing": "cuda events around the Python launch, so the number includes launch overhead and excludes allocation",
        "mul": {
            "native_ms": _event_ms(native_mul, iters, warmup),
            "pytorch_cuda_ms": _event_ms(torch_mul, iters, warmup),
            "cpu_ms": _cpu_ms(cpu_mul, iters, warmup),
            "max_abs_vs_pytorch": float((mul_out - left * right).abs().max()),
        },
        "masked_softmax": {
            "native_ms": _event_ms(native_softmax, iters, warmup),
            "pytorch_cuda_ms": _event_ms(torch_softmax, iters, warmup),
            "cpu_ms": _cpu_ms(cpu_softmax, 3, 1),
            "max_abs_vs_pytorch": float((softmax_out - torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=-1)).abs().max()),
        },
        "layernorm": {
            "native_ms": _event_ms(native_ln, iters, warmup),
            "pytorch_cuda_ms": _event_ms(torch_ln, iters, warmup),
            "cpu_ms": _cpu_ms(cpu_ln, 3, 1),
            "max_abs_vs_pytorch": float((ln_out - torch.nn.functional.layer_norm(scores, (cols,), weight, bias, 1e-5)).abs().max()),
        },
        "reduce_sum": {
            "native_ms": _event_ms(native_sum, iters, warmup),
            "pytorch_cuda_ms": _event_ms(torch_sum, iters, warmup),
            "cpu_ms": _cpu_ms(cpu_sum, iters, warmup),
            "max_abs_vs_pytorch": float((sum_out - left.sum()).abs()),
        },
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "elementwise_bytes_per_call": count * 4 * 3,
        "notes": [
            "CPU timings for softmax and layer norm use PyTorch's vectorized CPU kernels, not a hand-written scalar loop.",
            "A separate scalar CPU GEMM remains in metrics/gemm_bench.json.",
            "Occupancy was not sampled with a profiler in this run.",
        ],
    }
    def e2e_mul():
        sample_a = torch.randn(count, device="cuda")
        sample_b = torch.randn(count, device="cuda")
        return ops.mul(sample_a, sample_b)

    large_count = 8 * 1024 * 1024
    large_left = torch.randn(large_count, device="cuda")
    large_right = torch.randn(large_count, device="cuda")
    large_cpu_left = large_left.detach().cpu()
    large_cpu_right = large_right.detach().cpu()
    large_out = ops.mul(large_left, large_right)
    torch.cuda.synchronize()
    report["large_mul"] = {
        "elements": large_count,
        "native_ms": _event_ms(lambda: ops.mul(large_left, large_right), iters, warmup),
        "pytorch_cuda_ms": _event_ms(lambda: large_left * large_right, iters, warmup),
        "cpu_ms": _cpu_ms(lambda: large_cpu_left * large_cpu_right, 5, 1),
        "max_abs_vs_pytorch": float((large_out - large_left * large_right).abs().max()),
        "end_to_end_ms": _event_ms(
            lambda: ops.mul(torch.randn(large_count, device="cuda"), torch.randn(large_count, device="cuda")),
            5,
            1,
        ),
    }
    report["mul"]["end_to_end_ms"] = _event_ms(e2e_mul, iters, warmup)
    for name, elements in (("mul", count), ("masked_softmax", count), ("layernorm", count), ("reduce_sum", count)):
        cpu = report[name]["cpu_ms"]
        native = report[name]["native_ms"]
        report[name]["cpu_over_native"] = cpu / native if native else None
        report[name]["native_elements_per_sec"] = elements / (native / 1000.0) if native else None
    large = report["large_mul"]
    large["cpu_over_native"] = large["cpu_ms"] / large["native_ms"] if large["native_ms"] else None
    large["native_elements_per_sec"] = large["elements"] / (large["native_ms"] / 1000.0) if large["native_ms"] else None
    report["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    out = METRICS_DIR / "native_ops_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
