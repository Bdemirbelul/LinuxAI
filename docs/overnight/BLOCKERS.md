# Blockers

## Agent orchestration

The overnight protocol asks for one Cursor agent at a time, an 8-hour cap, 60 iterations, three retries, and an explicit spending limit.

- `agent` and `cursor-agent` are not on PATH.
- `docs/overnight/TASK_QUEUE.json` has `spend_limit_usd` set to null.

`scripts/overnight_runner.py` refuses to spawn an agent. This session did not launch another agent and does not claim an overnight runner is available.

## GPU performance counters

Nsight Compute 2025.1.0 connected to `native_train_step.exe` and stopped with `ERR_NVGPUCTRPERM`. The account cannot read NVIDIA GPU performance counters. Achieved occupancy, warp stalls, and hardware bandwidth were not measured. `metrics/sprint3_ncu.txt` has the message. The process did not change GPU permissions or power settings.

`cudaOccupancyMaxActiveBlocksPerMultiprocessor` still reports an estimate: 6 blocks per SM for the 16×16 GEMM and 1 for the 32×32 GEMM. That is not a profiled occupancy.

## Not blockers

The native training command no longer calls `loss.backward()`. The RTX 5070 Ti Laptop GPU compiled and ran the kernels. Compute Sanitizer memcheck on the standalone training executable reported 0 errors.

Resume matches an uninterrupted epoch to 1.62e-5. The checkpoint records the completed epoch, the RNG, and the dataset SHA-256. It does not record a batch index inside an epoch, so a mid-epoch stop resumes at the next epoch.
