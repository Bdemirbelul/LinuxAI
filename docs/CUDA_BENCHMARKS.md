# CUDA benchmarks

Measurements below are copied from JSON written by the programs named in each section. Derived ratios use those values directly.

Device for `metrics/native_ops_bench.json`: NVIDIA GeForce RTX 5070 Ti Laptop GPU. Timing is a CUDA event pair around the Python launch, so it includes launch overhead and excludes the allocation of the inputs. The end-to-end column allocates the inputs inside the timed region.

## Elementwise and row kernels

Problem shape for the first four rows: 4096 by 128 (524,288 fp32 values). The large multiply is 8,388,608 values. CPU softmax and layer norm in this file are PyTorch's CPU kernels, not a scalar loop.

| Op | Native ms | PyTorch CUDA ms | CPU ms | CPU / native | Max abs error | End-to-end ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Multiply, 524,288 | 0.5358 | 0.2466 | 0.2931 | 0.547 | 0 | 0.5920 |
| Masked softmax | 0.5212 | 0.5241 | 1.7441 | 3.346 | 5.96e-8 | |
| LayerNorm | 0.4048 | 0.1348 | 0.8058 | 1.991 | 1.43e-6 | |
| Sum | 0.3647 | 0.1397 | 0.2920 | 0.801 | 7.63e-5 | |
| Multiply, 8,388,608 | 0.4551 | 0.4706 | 4.6936 | 10.313 | 0 | 0.9914 |

At 524,288 elements the native multiply and the native sum are slower than the CPU timing. Launch overhead dominates that working set (about 6.3 MB of traffic for three fp32 vectors). At 8,388,608 elements the native multiply is slightly ahead of the PyTorch CUDA multiply and about 10.3 times the CPU multiply.

Peak allocated memory during the benchmark process was 214,435,328 bytes. That includes the large vectors, not only the 4096 by 128 working set.

A bandwidth figure derived from the large multiply, not from a profiler: three fp32 tensors are 100,663,296 bytes, and the launch-inclusive time is 0.4551 ms, which is about 221 GB/s. The kernel is one fused multiply of contiguous addresses, so consecutive threads read consecutive words.

## GEMM

`build/native/gemm_bench.exe` was run again and wrote `metrics/gemm_bench.json`. The times below are kernel launches after warmup, except the CPU column, which is the host loop. Square fp32 products on the RTX 5070 Ti Laptop:

| n | CPU ms | Naive ms | Tile 16 ms | Tile 32 ms | cuBLAS ms | Tile 16 GFLOP/s | cuBLAS GFLOP/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.9107 | 0.0182 | 0.0157 | 0.0219 | 0.0396 | 267.822 | 105.968 |
| 256 | 9.4852 | 0.0849 | 0.0610 | 0.0725 | 0.0289 | 550.001 | 1162.501 |
| 512 | 77.5692 | 0.5192 | 0.4325 | 0.4117 | 0.1389 | 620.675 | 1932.236 |
| 1024 | 6807.6863 | 4.5845 | 3.4620 | 3.4594 | 0.5274 | 620.305 | 4071.719 |

Tile 16 max absolute error at n=1024 is 6.318e-6. `cudaOccupancyMaxActiveBlocksPerMultiprocessor` estimates 6 resident 16×16 blocks per SM and 1 resident 32×32 block per SM. That call is an estimate from registers and shared memory. It is not a profiled occupancy. Shared memory for the 16×16 tile is two fp32 tiles, 2 KiB. Arithmetic intensity in the file, counting three matrices, is `n/6` flops per byte: 21.333, 42.667, 85.333, and 170.667. At n=1024 the 32×32 tile is 3.4594 ms and the 16×16 tile is 3.4620 ms, so this run does not show a reason to switch the training GEMM.

## GEMM, Sprint 4 rerun

`metrics/gemm_bench.json` was rewritten by a later run of `build/native/gemm_bench.exe` that adds the 8×8 tile, a per-launch median, and three rectangular products. The table above is the earlier run. The production matmul in `native/src/matmul.cu` is still the 16×16 kernel. The rectangular times below come from `tiled_rect<16>` in the benchmark, which is not the training kernel. `tile*_active_blocks_per_sm` is `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. Achieved occupancy was not measured. Nsight Compute previously returned `ERR_NVGPUCTRPERM`.

`*_ms` is the mean of a pipelined loop after warmup, one CUDA event pair around every launch. `launch_median_ms` times each launch with its own synchronize. That second number includes the sync. At n=1024:

| Kernel | Pipeline mean ms | Launch median ms | Launch stdev ms | Max abs |
| --- | ---: | ---: | ---: | ---: |
| Naive | 1.1560 |  |  | 6.318e-6 |
| Tile 8 | 1.1815 |  |  | 6.318e-6 |
| Tile 16 | 0.9071 | 0.9159 | 0.1732 | 6.318e-6 |
| Tile 32 | 1.0047 |  |  | 6.318e-6 |
| cuBLAS | 0.1592 | 0.2280 | 0.0814 | 6.258e-6 |

The occupancy API estimates 24, 6, and 1 blocks per SM for tiles 8, 16, and 32. Tile 16 is the fastest native square tile in this run. cuBLAS is faster on the n=1024 square. On the rectangular shapes the same 16×16 bench kernel is faster than cuBLAS, and both match the host product:

| M | N | K | Tile 16 ms | Tile 16 max abs | cuBLAS ms | cuBLAS max abs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 256 | 256 | 0.0849 | 1.281e-6 | 0.0985 | 1.237e-6 |
| 2048 | 64 | 64 | 0.0426 | 1.192e-6 | 0.1567 | 1.192e-6 |
| 512 | 128 | 512 | 0.0368 | 2.056e-6 | 0.1042 | 2.280e-6 |

## Training step

The full v0.1 epoch 2 in `metrics/sprint3_full_summary.json` took 198.50577289995272 seconds for 1,000 optimizer steps, which is 1532.9377798386095 tokens per second. That figure is end to end. It includes the Python schedule, kernel launches, the optimizer, and the copies inside the step. It is not a kernel-only time. At global step 500 the log records GPU utilization 90%, temperature 46 C, and `nvidia-smi` memory 2434 MB.

`native_train_step.exe` is a kernel-only-plus-launch loop with no PyTorch. Its 30-step loss fell from 2.77421951 to 1.51514518. Compute Sanitizer memcheck reported 0 errors.

## Occupancy

Nsight Compute connected and then returned `ERR_NVGPUCTRPERM`. The user account cannot read GPU performance counters. Achieved occupancy, warp stalls, and hardware bandwidth counters were not collected. The text is in `metrics/sprint3_ncu.txt`. The elementwise multiply moves 12 bytes per multiply, so its arithmetic intensity is 1/12 flop per byte before launch overhead. That statement describes the source, not a profiler counter. The 221 GB/s large-multiply figure in the earlier section is derived from the timed bytes, not from a counter.

## Sprint 5

The production 16×16 GEMM was not changed. The square and rectangular numbers above are still the measurements in `metrics/gemm_bench.json`. Occupancy was not measured again. A full native training step on the 8,422,400-parameter model, batch 16, sequence length 128, took 0.556 seconds in `metrics/sprint5_memory.json`. That time includes the Python schedule, every kernel launch, the tape, and the AdamW update. It is not a kernel-only time. The memory section of that file is the Sprint 5 allocator result: power-of-two freelist buckets, measured before and after.
