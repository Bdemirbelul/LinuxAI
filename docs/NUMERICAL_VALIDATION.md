# Numerical validation

All of the figures below come from runs on the RTX 5070 Ti Laptop GPU after `scripts/build_native.cmd`. The suite at the end of this session was `.\.venv\Scripts\python.exe -m pytest -q`: 64 passed.

TensorFloat-32 was disabled in the native tests. Comparisons use fp32 unless a test says otherwise. Half and bfloat16 kernels remain compiled for matmul, add, multiply, scale, cast, masked fill, GELU, and plain softmax. The new reductions, masked softmax, dropout, layer norm, embedding, cross-entropy, and AdamW checks are fp32.

## Kernel checks

| Check | Result |
| --- | --- |
| Multiply, including a non-contiguous view, a `(3, 5, 7)` broadcast, and both input gradients | Matches PyTorch. A central difference on the left input matches the analytic gradient |
| Unbroadcastable multiply | Raises |
| Sum of 10,007 values and max of the same buffer | Matches PyTorch within the test tolerance. An empty sum is 0 and an empty max is `-inf` |
| Sum backward | Gradient is 1 everywhere |
| Max backward with a tie | The two winning positions each receive `0.5` |
| Masked softmax on large logits (`1000`, `1001`) and a non-last dimension of width 7 | Matches `-inf` fill plus `torch.softmax`. An all-masked row is NaN |
| Dropout seed 1234, `p=0.25`, 10,000 elements | The same seed reproduces the mask. Kept outputs equal `x / 0.75`. The dropped fraction was within 0.02 of 0.25. Backward equals `grad * mask`. `p=1` and `p<0` raise. Eval mode returns the input |
| LayerNorm width 7 | Matches `F.layer_norm`, including parameter gradients. A central difference matches the input gradient |
| GELU, including an input of 8 | Finite, matches `F.gelu`, and matches a central difference |
| AdamW for three steps at learning rates `1e-3`, `5e-4`, `2e-4` | Matches `torch.optim.AdamW`. Reloading `state_dict` restores step 3 |
| Cosine warmup | Step 0 of a 2-step warmup at `1e-3` is `5e-4`. Step 1 and the first cosine step are `1e-3`. Step 5 is lower than step 3 |

The reduction benchmark on 524,288 values reported a max absolute sum error of `7.629e-5` against PyTorch. That sum uses block reductions and `atomicAdd`. The unit test uses a smaller vector and a looser absolute tolerance of `1e-3`.

## Full model

`manual_gradients` on a 1-layer model (`d_model=16`, 2 heads, dropout 0) matches `loss.backward()` through `NativeCudaOps` with a maximum absolute parameter-gradient difference below `1e-4`.

The same gradients match a `ComputeOps` / PyTorch autograd reference within `5e-3`. One weight element, `encoder_layers.0.ff.fc1.weight[0, 0]`, matches a central difference at `eps=1e-3` within absolute tolerance `1e-3`.

The same central-difference setup, still at `eps=1e-3`, also matches these entries within absolute tolerance `1e-3` and relative tolerance `1e-2`: the tied `embed.weight`, the encoder query, key, value, and output projections, `ff.fc1.weight`, `ff.fc2.bias`, `norm1.weight`, `norm2.bias`, the decoder cross-attention query projection, and `decoder_norm.weight`. The sinusoidal `position.pe[0, 0, 0]` entry matches within absolute `2e-3` and relative `2e-2`. A width-12 model with 3 heads, feed-forward 18, a padded source column, and dropout 0 matches native autograd within `1e-4`. Three native AdamW steps stay within `5e-3` of the reference parameters. Tolerances were not widened.

## Controlled learning run

`metrics/native_manual_learn.json` is a 12-step probe. Batch 4, source length 6 with a trailing pad, `d_model=32`, dropout 0, AdamW learning rate 0.05, weight decay 0, clip 1.

| | Start | Lowest | End |
| --- | ---: | ---: | ---: |
| Native manual loss | 3.209187 | 1.590460 | 2.072248 |
| PyTorch reference loss | 3.209187 | 1.590476 | 2.072244 |

The last step rose above the lowest step. The end is still below the start on both backends. Every recorded gradient was finite. Parameters changed. Restoring the model and Adam moments after 4 steps and replaying 2 steps matched the uninterrupted parameters with max absolute difference 0.

## Memorization

`metrics/sprint3_memorize.json` overfits four short v0.1 training rows whose commands are different. Dropout is 0. The native step is `manual_gradients` plus `NativeAdamW` at learning rate 0.01. Loss starts at 7.605900764465332 and reaches 0.06322935968637466 at step 90, which is also the minimum. Teacher-forced token accuracy is 1 and greedy exact match is 1. The last recorded gradient norm is 0.1789519190788269 and every recorded gradient was finite. Replaying five steps from the step-20 checkpoint differs from the live weights by at most 0.00022628414444625378, on `decoder_layers.0.self_attn.k_proj.bias`.

## Full v0.1 run

`linuxai.train --native` trained all 16,000 v0.1 training rows for two epochs. The configuration selected from the measured memory of a smaller run is `d_model` 128, 2 encoder layers, 2 decoder layers, 4 heads, feed-forward 256, dropout 0, batch 16, AdamW learning rate 0.0003, warmup 100, seed 42. Validation is the full 2,000-row validation split.

| Epoch | Train loss | Val loss | Train token acc | Val token acc |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3.5170196400736193 | 2.2537996344589413 | 0.30331051181431073 | 0.49005057167985927 |
| 2 | 1.8770738473137536 | 1.8001657505515594 | 0.5476538365199967 | 0.5610433157431838 |

Wall time was 371.5514237000607 seconds. The allocator reserved peak in epoch 2 was 2.2992658615112305 GB. The validation-selected checkpoint is epoch 2. Source: `metrics/sprint3_full_summary.json`.

A separate 64-row, `d_model` 64 run compared an uninterrupted two epochs with a stop after epoch 1 and a resume. Both finished at epoch 2, global step 16, with maximum absolute weight difference 1.6229081666097045e-5. The printed epoch-2 train loss is 7.2419 on both sides. The checkpoint stores the completed epoch and the RNG. It does not store a batch cursor inside an epoch, so resume starts the next epoch.

## Sprint 5 dropout

`manual_gradients` draws one inverted-dropout mask per site, stores it, and multiplies the backward gradient by that mask. Evaluation and probability 0 do not draw. The seed is `model.dropout_seed`, saved in the checkpoint as `dropout_seed`. A second forward with the same seed reproduces the mask. The comparison is not `F.dropout`. It is a module replay that consumes the stored masks in order. At probabilities 0, 0.05, 0.1, and 0.2, logits and parameter gradients match that replay within `1e-4`. A central difference at probability 0.1 on `encoder_layers.0.ff.fc1.weight` matches within absolute `1e-3` and relative `1e-2`. Three AdamW steps from the same seed match a second run within `1e-4`. The two runs are not bit-identical: the native reductions use atomic adds. A 64-row native run at dropout 0.1 was stopped at optimizer step 2 and resumed to step 4. The uninterrupted run and the resumed run both ended at global step 4, dropout seed 168, and the same dataset SHA-256. The largest parameter difference was `3.9208243833854795e-6` on `decoder_layers.1.cross_attn.k_proj.bias`. Source: `metrics/sprint5_repro.json`. Tests: `tests/test_manual_dropout.py`.

## Dataset duplicates

`scripts/audit_supervision.py` wrote `metrics/dataset_supervision.json`. v2 train has 27,374 rows and 27,117 unique instructions. The difference is 257 extra occurrences, inside 196 instructions that have more than one command (184 same-tool variations and 12 different-tool alternatives, 453 rows). Exact duplicate pairs are 0. Those rows stay. v0.1 train and test share no instruction strings and no command strings. No raw file was edited. The details are in `docs/DATASET_SUPERVISION.md`.
