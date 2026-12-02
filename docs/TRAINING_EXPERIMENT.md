# Native training experiment

The run that selected the checkpoint is `metrics/sprint3_full_summary.json`. It uses `data/train.jsonl` and `data/val.jsonl`, the tokenizer at `data/tokenizer.json`, and seed 42.

## Configuration

| Setting | Value |
| --- | --- |
| Parameters | 912,512 |
| d_model, layers, heads, d_ff | 128, 2, 4, 256 |
| Dropout | 0 |
| Batch | 16 |
| Learning rate | 0.0003, cosine warmup of 100 steps |
| Epochs | 2 |
| Device | NVIDIA GeForce RTX 5070 Ti Laptop GPU |

A two-step probe at this width reserved 0.04654502868652344 GB. A 1,024-row, three-epoch run reserved 1.2670741081237793 GB and dropped validation loss from 5.470803348786355 to 4.65256029691492. The full split then reserved 2.2992658615112305 GB, so the larger 256-wide, 4-layer specification was not required to fit in the 12 GB GPU for this experiment. The full-split model is the one that was evaluated.

## Result

Validation loss fell on both epochs, from 2.2537996344589413 to 1.8001657505515594. The selected checkpoint is `checkpoints/sprint3_full/best.pt`, epoch 2, global step 2000. The dataset SHA-256 stored in the checkpoint is `7e89d6aaf8c489de9fbcd8f6d0f360c9f3c5f20746377abd47228a82bdb98969`.

The frozen-test numbers are in `docs/overnight/FINAL_REPORT.md` and `metrics/sprint3_full_eval.json`.
