# LinuxAI

LinuxAI maps an English instruction to one Linux command with an encoder-decoder Transformer trained from random initialization. The repository contains the PyTorch reference implementation, academic dataset v2, and a native tiled CUDA matmul. Training still runs through PyTorch. A native training engine is not implemented.

## Research objectives

- Train a small Transformer from scratch, with no pretrained language model, no external LLM API, and no command lookup table.
- Keep command generation inside a checked shell grammar so the model is not asked to emit destructive or unsupported commands.
- Measure whether the same weights run correctly on CPU and CUDA, and record the cost of host-to-device copies.
- Leave a single matmul entry point so a later custom CUDA kernel can replace PyTorch matmul without rewriting the model.

## Computer architecture relevance

The model is small enough to compare CPU and GPU execution of identical weights. The benchmark records latency, throughput, process working set, CUDA peak memory, and host-to-device copy time, with `torch.cuda.synchronize()` around the GPU timings. Attention scores, attention context, feed-forward products, and the tied output projection all go through `ComputeOps.matmul`. `NativeCudaOps` replaces that call with the tiled kernel in `native/src/matmul.cu` and is installed with `Transformer.set_ops`. The default `ComputeOps` path still calls PyTorch, which keeps the CPU and CUDA reference measurements comparable.

## What is implemented

- A pre-norm encoder-decoder Transformer in PyTorch: `d_model` 256, 8 heads, 4 encoder layers, 4 decoder layers, feed-forward 1024, dropout 0.1, maximum length 128.
- Shared token embeddings and output projection, sinusoidal positions, a causal decoder mask, and GELU in the position-wise feed-forward network.
- Embeddings are not scaled by `sqrt(d_model)`. Training uses a fixed AdamW learning rate of 0.0003.
- A byte-level BPE tokenizer trained only on the v0.1 training split. The vocabulary has 1,949 tokens.
- Synthetic data generation for 20,000 examples, plus the dataset v2 import and validation pipeline.
- Training, evaluation, inference, and CPU/CUDA benchmark scripts. Inference prints a command and does not run it.
- Automated tests for the grammar, the leakage-safe split, the model, dataset v2, and numerical agreement of the native matmul.
- A tiled CUDA matmul for fp32, fp16, and bf16, plus native softmax, layer norm, GELU, embedding, masked cross-entropy, gradient clipping, and AdamW. `Transformer.set_ops(NativeCudaOps())` selects them. Dropout, the autograd scheduler, the data loader, and checkpoint I/O still use PyTorch. See `docs/overnight/NATIVE_BACKEND.md`.

## What is not implemented

- A training loop with no PyTorch autograd, dropout, data loader, or checkpoint code. The native path replaces the math kernels and AdamW update. `docs/overnight/NATIVE_BACKEND.md` lists what is still PyTorch.
- Execution of generated commands. That belongs in a later isolated Linux environment.
- Retraining on dataset v2. Sprint 2B is specified in `reports/sprint2b_training.md` and has not been run.

## Dataset v2

Dataset v2 is the trainable collection. The original 20,000-example v0.1 files and the frozen test set are kept. Counts below are the measured build, recorded in `data/v2/manifest.json`.

| Split | Examples |
| --- | ---: |
| Train | 27,374 |
| Validation | 2,000 |
| NL2Bash dev | 339 |
| NL2Bash test | 319 |
| Frozen v0.1 test | 2,000 |

Retained rows: 30,032. Rejected rows: 34,508. Candidates checked: 64,540. Every retained row is labeled `verification: automatic`. None are marked manually verified.

| Source | Where it went | Examples |
| --- | --- | ---: |
| Synthetic v0.1 | train and validation | 18,000 |
| Synthetic v2 | train | 6,352 |
| NL2Bash | train, dev, and test | 5,255 |
| tldr pages | train | 425 |

Provenance and licenses are in `reports/SOURCES.md` and `DATASET_CARD.md`. NL2Bash `data/bash` is MIT. tldr page text is CC-BY-4.0. The coreutils, findutils, and grep manuals are included under the GNU Free Documentation License, and each file contains that license. The sed manual is kept only on the local disk because its notice points at `COPYING.DOC`, which is not in this tree. The NL2Bash filter and split scripts are GPL-3 program text and are also kept only locally.

The v0.1 test set has 20,000 examples, 5,000 unique commands, and four paraphrases per command. Train, validation, and test share no commands, instructions, or command groups. Held-out instruction frames occur 1,000 times in test and zero times in train or validation.

## Training and evaluation

Sprint 1 trained the PyTorch model on the v0.1 training split. The run used the NVIDIA GeForce RTX 5070 Ti Laptop GPU, PyTorch 2.11.0+cu128, bfloat16, batch size 64, and early stopping. The model has 7,872,768 parameters.

| Result | Value |
| --- | --- |
| Best epoch | 16 |
| Epochs completed | 21, then early stopping |
| Best validation loss | 0.442018 |
| Best validation token accuracy | 0.8979 |
| Wall time | 537.65 s |
| Test exact match | 0.1305 (261 / 2,000) |
| Familiar-phrasing exact match | 0.261 (1,000 examples) |
| Held-out-phrasing exact match | 0.0 (1,000 examples) |
| Syntax-valid generations | 0.7085 (1,417 / 2,000) |
| Teacher-forced test token accuracy | 0.7275 |
| Generation token accuracy | 0.4767 |

Commands in the evaluation were not executed. Full histories are in `metrics/train_summary.json` and `metrics/eval.json`.

The held-out result follows from the data. The four held-out frames never appear in training. `head` and `tail` in the synthetic generator use only the counts 5, 10, 20, 50, 100, and 200, so an unseen count is a different token sequence even when the frame is familiar.

## CPU and GPU benchmark

`linuxai.benchmark` copies one randomly initialized model to CPU and CUDA, runs the same inputs, and times both sides with `torch.cuda.synchronize()`. The numbers below are the recorded post-training rerun in `metrics/benchmark.json`: fp32, batch 8, source length 32. An earlier idle run, taken before the 30-epoch job, is stored in the same file under `idle_run_before_training`.

| | CPU | CUDA |
| --- | ---: | ---: |
| Mean latency | 126.97 ms | 73.12 ms |
| Examples per second | 63.01 | 109.41 |
| Tokens per second | 3,969.5 | 6,892.6 |

The largest absolute logit difference between the two devices was 1.19e-6. CUDA peak allocated memory was 196,736,512 bytes. A 32 MiB host-to-device copy measured 5.86 GB/s. A separate bf16, batch-64, sequence-128 forward is GPU-only and is labeled as such in the metrics file: mean latency 87.29 ms and 733.2 examples per second on the post-training rerun.

Before training, the same fp32 comparison measured 20.36 ms on CPU and 11.65 ms on CUDA. Those idle figures are not interchangeable with the post-training table.

## Installation

The project expects the existing Windows virtual environment and the CUDA build of PyTorch already installed there. Do not replace that wheel with a CPU build.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m linuxai.infer --instruction "show a long listing of /var/log"
```

`requirements.txt` lists NumPy, pytest, PyYAML, tokenizers, and tqdm. PyTorch 2.11.0+cu128 is already present in `.venv` and is intentionally not reinstalled from the default pip index.

Regenerating the original synthetic set, training, and evaluation:

```powershell
.\.venv\Scripts\python.exe -m linuxai.generate
.\.venv\Scripts\python.exe -m linuxai.tokenizer
.\.venv\Scripts\python.exe -m linuxai.benchmark
.\.venv\Scripts\python.exe -m linuxai.train --epochs 30
.\.venv\Scripts\python.exe -m linuxai.evaluate
```

Rebuild dataset v2 without training:

```powershell
.\.venv\Scripts\python.exe -m linuxai.data_v2.build
```

## Repository structure

```
linuxai/                 PyTorch model, data generation, training, evaluation
linuxai/data_v2/         Academic import, validation, audit, and charts
linuxai/ops.py           ComputeOps.matmul, the PyTorch reference path
linuxai/cuda_ops.py      NativeCudaOps, installed with Transformer.set_ops
native/                  tiled CUDA matmul and the sm_120 device probe
scripts/                 process-local Windows CUDA, MSVC, and CMake setup
data/                    v0.1 JSONL splits, tokenizer, and dataset v2
data/sources/            MIT NL2Bash data, CC-BY tldr pages, GFDL manuals
reports/                 Audit, source licenses, Sprint 2B recommendation, charts
metrics/                 Training, evaluation, and benchmark records
tests/                   Grammar, model, and dataset tests
checkpoints/             Local weight files, not tracked in Git
```

## Native CUDA roadmap

Development of the native engine belongs on `feature/native-cuda-engine`.

1. `NativeCudaOps` replaces matmul, addition, scaling, casts, masked fill, GELU, softmax, layer norm, embedding, and masked cross-entropy. `Transformer.set_ops` remains the routing point. `ComputeOps` remains the PyTorch reference.
2. `tests/test_cuda_matmul.py` and `tests/test_native_ops.py` compare those kernels with PyTorch on this GPU. TensorFloat-32 is disabled for the comparisons.
3. `--native` trains in fp32 with native loss, native gradient clipping, and native AdamW. Dropout and autograd scheduling are still PyTorch, so this is not a fully native trainer.
4. `native/bench/gemm_bench.cu` compared a sequential CPU GEMM, a naive CUDA GEMM, 16×16 and 32×32 tiles, and cuBLAS. The 32×32 tile was slower. The production GEMM stays 16×16.

The kernels are built for `sm_120`. `scripts/windows_build_env.cmd` builds a process-local PATH and does not modify the user or machine PATH. The nvcc host-compiler check is left enabled. Overnight status is in `docs/overnight/`.

The tag `v0.1.0` marks the PyTorch baseline and dataset v2 before the native kernels.

## Current limitations

- Held-out phrasing exact match on the frozen test set is 0.
- The validator parses a documented command subset. It is not a full Bash interpreter, and it never executes a command.
- Dataset v2 has not been used for training. The published weights, stored only on the local disk, match the v0.1 vocabulary.
- Two checkpoint files, `checkpoints/best.pt` and `checkpoints/last.pt`, are about 90.3 MB each. Smoke-test copies add about 180 MB more. Git LFS 3.7.0 is installed. Those weights are not in Git. Uploading them needs a separate decision because Git LFS storage and bandwidth are billed outside normal Git.

## Academic references

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention Is All You Need. NeurIPS 2017.
- Xi Victoria Lin, Chenglong Wang, Luke Zettlemoyer, and Michael D. Ernst. NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System. LREC 2018. https://github.com/TellinaTool/nl2bash
- Tellina. Program Synthesis from Natural Language Using Recurrent Neural Networks. University of Washington Computer Science and Engineering Technical Report UW-CSE-17-03-01, 2017. https://github.com/TellinaTool/tellina The Tellina learning module resolves to the NL2Bash repository, so its pairs are not counted again.
- tldr-pages contributors. tldr pages. CC-BY-4.0. https://github.com/tldr-pages/tldr
- Free Software Foundation. GNU Coreutils Manual, version 9.5. GNU Free Documentation License. https://www.gnu.org/software/coreutils/manual/
