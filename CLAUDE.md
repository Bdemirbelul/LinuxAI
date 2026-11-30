# LinuxAI

Encoder-decoder Transformer that maps a natural-language instruction to one Linux command. Sprint 1 trains it from randomly initialized weights. There is no pretrained language model, no external LLM API, and no command lookup table.

## Environment

- Windows 11, NVIDIA GPU, CUDA build of PyTorch already installed in `.venv`
- Do not reinstall PyTorch. Use `.venv\Scripts\python.exe`
- Do not execute generated commands on the Windows host. A later sprint runs them in an isolated Linux environment

## Layout

- `linuxai/model.py` — pre-norm encoder-decoder Transformer
- `linuxai/attention.py` and `linuxai/ops.py` — attention and `ComputeOps.matmul`, the swap point for a later custom CUDA kernel
- `linuxai/validate.py` — closed grammar for `find`, `grep`, `awk`, `sed`, `sort`, `head`, `tail`, `wc`, `chmod`, `ls`, `du`, `df`, `ps`, `free`, pipes, and redirection
- `linuxai/generate.py` — 20,000 synthetic examples
- `linuxai/tokenizer.py` — byte-level BPE trained only on `data/train.jsonl`
- `linuxai/train.py`, `evaluate.py`, `infer.py`, `benchmark.py`

## Model

- d_model 256, 8 heads, 4 encoder layers, 4 decoder layers, feed-forward 1024, dropout 0.1, max length 128
- Shared token embeddings and output projection, sinusoidal positions, causal decoder mask
- GELU in the position-wise feed-forward network
- Embeddings are not scaled by sqrt(d_model); the learning rate is a fixed 0.0003

## Data

Command groups are split 80/10/10 before paraphrases are written, so every wording of a command stays in one split. Test instructions are half familiar frames and half held-out frames that never appear in train or validation. Every command is checked by `validate_command`. Write redirects into `/etc`, `/usr`, `/bin`, and the other system prefixes are rejected. `find -exec` and `find -delete` are rejected. `chmod` is limited to home, opt, tmp, and relative paths.

The tokenizer sees only `data/train.jsonl`. `data/tokenizer_meta.json` records that path and a hash of the file.

## Train

```powershell
.\.venv\Scripts\python.exe -m linuxai.generate
.\.venv\Scripts\python.exe -m linuxai.tokenizer
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m linuxai.benchmark
.\.venv\Scripts\python.exe -m linuxai.train --smoke
.\.venv\Scripts\python.exe -m linuxai.train --epochs 30
.\.venv\Scripts\python.exe -m linuxai.evaluate
.\.venv\Scripts\python.exe -m linuxai.infer --instruction "show a long listing of /var/log"
```

Training uses CUDA, AdamW at 0.0003, cross-entropy with padding ignored, gradient clipping at 1.0, bfloat16 when the GPU supports it, and early stopping after 5 epochs without a lower validation loss. The starting batch size is 64 and is reduced automatically on out-of-memory. `checkpoints/last.pt` is saved every epoch and `checkpoints/best.pt` is saved when validation improves. Resume with `--resume checkpoints/last.pt`. An explicit resume resets the early-stopping counter.

`linuxai.infer` prints a command and does not run it.

## Benchmark

`linuxai.benchmark` copies one randomly initialized model to CPU and CUDA, runs the same inputs, and times both sides with `torch.cuda.synchronize()`. It records latency, throughput, process working set, CUDA peak memory, and host-to-device copy time. A separate bf16 batch-64 forward is GPU-only and is labeled as such in `metrics/benchmark.json`.

## Extension point

Replace `ComputeOps.matmul` and call `Transformer.set_ops` to route attention scores, attention context, feed-forward products, and the tied output projection through a custom CUDA kernel.
