# Sprint 2B training recommendation

This file is a recommendation. Sprint 2A did not launch training, and the existing checkpoints were not overwritten.

Train on `data/v2/train.jsonl` only. Use `data/v2/val.jsonl` for early stopping. Report four evaluations separately:

- `data/v2/val.jsonl`
- `data/v2/frozen_v0.1_test.jsonl`
- `data/v2/nl2bash_dev.jsonl`
- `data/v2/nl2bash_test.jsonl`

Retrain the byte-level tokenizer on `data/v2/train.jsonl` only, with the same special tokens, vocabulary size 4096, and minimum frequency 2. Do not resume `checkpoints/best.pt` or `checkpoints/last.pt`. Those weights are tied to the v0.1 vocabulary of 1,949 tokens.

Keep the Sprint 1 architecture: d_model 256, 8 heads, 4 encoder layers, 4 decoder layers, feed-forward 1024, dropout 0.1, GELU, shared embeddings, sinusoidal positions, and no square-root embedding scale. Keep AdamW at 0.0003, gradient clipping at 1.0, cross-entropy with padding ignored, bfloat16 when the GPU supports it, batch size 64 with the existing out-of-memory reduction, and early stopping after 5 epochs. Thirty epochs is a sufficient cap because early stopping already ends the run.

The v0.1 tokenizer's 99th percentile content length across the measured v2 fields is 72. Recommended `max_len` is 128, which leaves room for the begin and end markers. Raise it only if a retrained tokenizer still places the 99th percentile above that budget.

Do not execute generated commands on the Windows host. Do not start this run until the dataset is approved.
