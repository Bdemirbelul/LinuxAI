# Sprint 4 report

Sprint 4 keeps the Sprint 3 native training path and trains a new model on dataset v2. The full encoder-decoder is still Python-orchestrated. `native_train_step.exe` remains a tied embedding with no PyTorch link. The numbers below are the measurements on disk. Experiment A stopped at epoch 13 by validation early stopping. The selected checkpoint is epoch 8.

## Generation failure

On 64 rows of `data/val.jsonl`, `checkpoints/sprint3_full/best.pt` produces identical logits from `manual_gradients` and from `Transformer.forward` (max absolute difference 0). A BOS-only decode matches teacher-forced position 0 (max absolute difference 0). First-content-token accuracy is 0.375 for the manual schedule, the module, and the BOS-only decode. Teacher-forced token accuracy is 0.541. Greedy exact match is 0 and greedy command-name accuracy is 0.375. Adjacent repeats occur on 0.562 of those greedy outputs, and every greedy output contains EOS. The shift, the masks, and the BOS/EOS wiring match between training and inference. The model is wrong on the first command token, and later tokens then condition on that error. Source: `metrics/sprint4_generation_diagnosis.json` and `docs/GENERATION_DIAGNOSIS.md`.

## Retrieval command-name accuracy

v0.1 and v2 split command groups before paraphrases are written, so exact command strings do not cross into validation. Instruction templates do. Sprint 3 scored `data/test.jsonl` after training: model exact match 0, model command-name accuracy 0.246, retrieval exact match 0, retrieval command-name accuracy 0.9835. No test command string is in the v0.1 training file. Command-name accuracy can be high while exact match is 0. That frozen file has been inspected. Sprint 4 does not use it for model selection. `data/v2/nl2bash_test.jsonl` and `data/v2/frozen_v0.1_test.jsonl` are untouched holdouts.

## Dataset v2 and the tokenizer

`data/v2/train.jsonl` has 27,374 rows. `data/v2/val.jsonl` has 2,000 rows, all `synthetic_v0.1`. Train and validation share no instruction, command, or `group_id`. They share 46 `template_id` values. The tokenizer comparison is in `docs/DATASET_V2.md`. The selected tokenizer is vocab 4096 at `data/v2/tokenizer.json`. The training-file SHA-256 is `271e804d06384244411d2b49a128313887e217d1209994dd77d4234d9c0fda19`. Unknown-token rate on train and validation is 0. Round-trip failures on the training file are 0. `data/tokenizer.json` was not overwritten.

## Experiment A

The layer counts are separate. Experiment A has 4 encoder layers and 4 decoder layers, d_model 256, 8 heads, feed-forward 1024, max length 128, vocab 4096. `Transformer.parameter_count()` is 8,422,400. The count is the shared embedding `4096 * 256`, two final layer norms, and four encoder plus four decoder layers. Each linear map includes a bias. Sinusoidal positions are a non-persistent buffer.

Dropout is 0 on this run. The candidate configuration listed 0.1. At the time of this run, `manual_gradients` raised if dropout was not 0, because the schedule did not replay a mask. Sprint 5 stores the forward mask and reuses it on the backward pass. This Sprint 4 run stays on dropout 0.

Phase 1 used batch 16, learning rate 0.0003, warmup 100, and a cosine horizon of 3,422 steps. Seed 42.

| Epoch | Train loss | Val loss | Train token accuracy | Val token accuracy | Tokens/s | Reserved peak GB | Free exact | Free command name | Free syntax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.8123099567291536 | 1.0754733927699482 | 0.42229857347192573 | 0.695849367784497 | 464.45 | 9.02588701248169 | 0 | 0.71875 | 0.5625 |
| 2 | 1.1809361013172088 | 0.7524581154209365 | 0.7024090965039239 | 0.7676195711929632 | 457.49 | 9.607396602630615 | 0 | 0.84375 | 0.96875 |
| 3 | 1.118087938596298 | 0.7246173977917403 | 0.7041853595181807 | 0.7711105002748763 | 463.99 | 8.872863292694092 | 0 | 0.875 | 0.78125 |
| 4 | 0.9252654330392083 | 0.6397991324532747 | 0.745833103430713 | 0.7995052226498076 | 418.42 | 9.66081714630127 | 0 | 0.90625 | 1 |
| 5 | 0.7826966638725343 | 0.5764418245574287 | 0.780880873658253 | 0.8295217152281473 | 428.63 | 10.123816967010498 | 0.09375 | 1 | 1 |
| 6 | 0.6625250510329173 | 0.5432286205029278 | 0.8149630528804322 | 0.8508246289169874 | 382.21 | 10.317801475524902 | 0.03125 | 1 | 0.84375 |
| 7 | 0.5481069176264823 | 0.5166025701998321 | 0.8495078669139712 | 0.8719351291918637 | 293.05 | 10.600261211395264 | 0.1875 | 1 | 0.96875 |
| 8 | 0.45044240965537236 | 0.5129466523458837 | 0.8772701999516144 | 0.8813084112149533 | 231.57 | 4.6497297286987305 | 0.1875 | 1 | 0.96875 |
| 9 | 0.3687172110332927 | 0.5399381845169601 | 0.8994469604044022 | 0.8877954920285871 | 359.37 | 5.270910739898682 | 0.125 | 1 | 1 |
| 10 | 0.29975891801194327 | 0.5646220069178935 | 0.9192299040351093 | 0.8873831775700934 | 1249.27 | 5.398312091827393 | 0.125 | 1 | 1 |
| 11 | 0.2422266464538055 | 0.5923446349914449 | 0.9339238647408609 | 0.8913139087410665 | 1294.03 | 5.475006103515625 | 0.25 | 1 | 0.9375 |
| 12 | 0.19195450675774792 | 0.6147670501596056 | 0.947535514649395 | 0.894282572842221 | 1305.33 | 5.637333869934082 | 0.21875 | 1 | 1 |
| 13 | 0.15074714505964493 | 0.6296391237595548 | 0.9582737355002185 | 0.8977735019241342 | 1307.49 | 5.717979907989502 | 0.15625 | 1 | 1 |

The free-running columns are a 32-row prefix of `data/v2/val.jsonl`. The full 2,000-row score is below. Validation loss was lowest at epoch 8, so `checkpoints/sprint4_a/best.pt` is that epoch. Training stopped after epoch 13 because validation loss had not improved for 5 epochs. The recorded epoch durations sum to 13113.20257170056 seconds. The microbatch-8 process reports `wall_seconds` 4853.582292399951. Phase 1, the first two epochs, took 2075.274722300004 seconds. Checkpoints are `checkpoints/sprint4_a/best.pt` and `checkpoints/sprint4_a/last.pt`. `checkpoints/sprint4_a/best_epoch7.pt` keeps the epoch-7 weights from before the microbatch change. The Sprint 3 files `checkpoints/best.pt` and `checkpoints/last.pt` were not overwritten.

At epoch 2, step 1700, global step 3411, the log records learning rate 9.658720165556245e-9, gradient norm 2.512711524963379, live allocator bytes 0.13237476348876953 GB, reserved allocator bytes 9.52853012084961 GB, and nvidia-smi memory 11108 MB at 74% utilization and 47 C. Live bytes at that sample are the post-step resident set. Reserved bytes are the freelist high-water. The device total is the nvidia-smi figure.

The two-epoch cosine had finished, so extending the same horizon would have trained at learning rate 0. The continuation calls `continuation_schedule` and starts a new warmup at global step 3422 over 30,798 steps, through epoch 20 or five epochs without a lower validation loss. The first continued step logged learning rate 0.000003. Epoch 3 then finished at train loss 1.1181, validation loss 0.7246, validation token accuracy 0.771, and reserved peak 8.87 GB. The 32-row free-running sample stayed at exact match 0 through epoch 4. Epoch 5 is the first sample above 0, at 0.09375, with command-name accuracy 1. Epoch 6 validation loss is 0.5432286205029278 and the sample exact match is 0.03125. Epoch 7 validation loss is 0.5166025701998321, the 32-row exact match is 0.1875, and command-name accuracy on that sample is 1. Reserved allocator memory reached 10.600261211395264 GB. nvidia-smi then showed 53 MiB free on the 12227 MiB device, so the batch-16 process was stopped and training resumed from `checkpoints/sprint4_a/best.pt` with microbatch 8 and accumulation 2. The learning rate stayed on the existing cosine, at 0.000247 on the first resumed step. The epoch curve is `metrics/sprint4_a_curves.svg`.

## Retrieval on v2 validation

`scripts/retrieval_baseline.py` copies the earliest v2 training command whose instruction tokens have the highest Jaccard overlap with the validation instruction. It does not execute the command. On all 2,000 validation rows:

| Metric | Value |
| --- | ---: |
| Mean best token Jaccard | 0.780990896343886 |
| Exact match | 0 |
| Multi-reference exact match | 0 |
| Command-name accuracy | 0.993 |
| Flag-set accuracy | 0.7125 |
| Argument-sequence accuracy | 0.028 |
| Syntax validity | 1 |
| Validation commands present in train | 0 |

The high command-name number is template overlap. The exact command is not in the training file, and the arguments almost never match. Source: `metrics/sprint4_retrieval_val.json`. The inverted index matched a brute-force check on the first 20 validation rows before the full score was written.

## Full validation generation

`scripts/eval_split.py` scored `checkpoints/sprint4_a/best.pt` on all 2,000 rows of `data/v2/val.jsonl` with greedy decoding. No command was executed. Source: `metrics/sprint4_a_val_greedy.json`.

| Metric | Greedy model | Retrieval baseline |
| --- | ---: | ---: |
| Teacher-forced loss | 0.5129466548575362 |  |
| Teacher-forced perplexity | 1.6702054738998413 |  |
| Teacher-forced token accuracy | 0.8813084112149533 |  |
| Free-running exact match | 0.2195 | 0 |
| Multi-reference exact match | 0.2195 | 0 |
| Command-name accuracy | 1 | 0.993 |
| Flag-set accuracy | 0.829 | 0.7125 |
| Argument-sequence accuracy | 0.2445 | 0.028 |
| Generation token accuracy | 0.7377254217568354 |  |
| Syntax validity | 0.9865 | 1 |
| Adjacent-repeat rate | 0.0315 |  |

Instructions in this split are unique, so multi-reference exact match equals exact match. The model recovers the command name on every validation row. The remaining exact-match errors are mostly arguments. One repeated error keeps `df -h -i /var/log >> /tmp/linuxai-out/...` and writes a different hash in the output file name. Generate time was 167.26870170002803 seconds.

## Decoding

The same checkpoint and all 2,000 validation rows:

| Decoder | Exact match | Command name | Flags | Arguments | Syntax | Generate seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 0.2195 | 1 | 0.829 | 0.2445 | 0.9865 | 167.26870170002803 |
| Beam 2, penalty 0 | 0.221 | 1 | 0.8335 | 0.2435 | 0.99 | 235.68486599996686 |
| Beam 4, penalty 0 | 0.2205 | 1 | 0.8345 | 0.243 | 0.992 | 309.7002429999411 |
| Beam 4, penalty 1 | 0.22 | 1 | 0.8355 | 0.243 | 0.993 | 716.236566800042 |
| Beam 8, penalty 0, batch 2 | 0.2205 | 1 | 0.834 | 0.243 | 0.9915 | 2101.7085890000453 |

Beam 2 is the highest exact match. It is 0.0015 above greedy, which is 3 validation commands. Width 8 and length penalty 1 do not raise it further. Beam 8 at batch 8 raised `scale failed: out of memory`; the batch-2 row is the completed measurement. Sources: `metrics/sprint4_a_val_greedy.json`, `metrics/sprint4_a_val_beam2.json`, `metrics/sprint4_a_val_beam4.json`, `metrics/sprint4_a_val_beam4_lp1.json`, `metrics/sprint4_a_val_beam8.json`.

## nl2bash development split

`data/v2/val.jsonl` is entirely synthetic v0.1. `data/v2/nl2bash_dev.jsonl` has 339 commands and was not used for training. Greedy decoding of the epoch-8 checkpoint, source `metrics/sprint4_a_nl2bash_dev_greedy.json`:

| Metric | Model, greedy | Nearest training instruction |
| --- | ---: | ---: |
| Teacher-forced loss | 3.277545825256107 |  |
| Teacher-forced perplexity | 26.51063346862793 |  |
| Teacher-forced token accuracy | 0.3809919070346545 |  |
| Exact match | 0.0029498525073746312 | 0 |
| Command-name accuracy | 0.6932153392330384 | 0.831858407079646 |
| Flag-set accuracy | 0.10619469026548672 | 0.25958702064896755 |
| Argument-sequence accuracy | 0.0058997050147492625 | 0.05309734513274336 |
| Generation token accuracy | 0.1611607142857143 |  |
| Syntax validity | 0.5162241887905604 | 0.3215339233038348 |

Zero development commands occur in the training file. Mean best token Jaccard is 0.5823864481915855. Retrieval source: `metrics/sprint4_retrieval_nl2bash_dev.json`. Syntax validity is the project grammar in `linuxai.validate`. Retrieved training commands pass that grammar on 0.3215339233038348 of these rows, so the number is also a statement about grammar coverage.

## Where command-name errors start

On all 339 nl2bash development rows, teacher-forced first-token accuracy is 0.6932153392330384, the same value as greedy command-name accuracy. All 104 wrong command names are already wrong at the first content token. Source: `metrics/sprint4_a_nl2bash_first_token.json`.

## GEMM

The Sprint 4 bench is `metrics/gemm_bench.json`. At n=1024 the pipelined means are naive 1.1560 ms, tile 8 1.1815 ms, tile 16 0.9071 ms, tile 32 1.0047 ms, and cuBLAS 0.1592 ms. Max absolute error against the host product is 6.318e-6 for the native tiles and 6.258e-6 for cuBLAS. Per-launch medians, after a synchronize on every launch, are 0.9159 ms for tile 16 (stdev 0.1732) and 0.2280 ms for cuBLAS (stdev 0.0814). The occupancy API estimates 24, 6, and 1 blocks per SM for tiles 8, 16, and 32. Those are not profiler measurements. An earlier run of the same square comparison, preserved in `docs/CUDA_BENCHMARKS.md`, measured tile 16 at 3.4620 ms and cuBLAS at 0.5274 ms. The production kernel stays the 16×16 matmul in `native/src/matmul.cu`.

Rectangular products from the benchmark-only `tiled_rect<16>` kernel, checked against the host:

| M | N | K | Tile 16 ms | cuBLAS ms |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 256 | 256 | 0.0849 | 0.0985 |
| 2048 | 64 | 64 | 0.0426 | 0.1567 |
| 512 | 128 | 512 | 0.0368 | 0.1042 |

## Experiment B

"6 layers" is read the same way as Experiment A: 6 encoder layers and 6 decoder layers. With d_model 512, feed-forward 2048, and vocab 4096, `parameter_count` is 46,237,696. A four-step probe on 64 training rows at batch 2 reserved 1.13 GB. A 200-step probe on the full training file then reached reserved allocator memory 2.26 GB, train loss 4.9496, and validation loss 4.270058549269665. Sources: `metrics/sprint4_b_probe_summary.json` and `metrics/sprint4_b_steps_summary.json`. During that probe's 32-row free-running sample, `nvidia-smi` reported 11754 MiB used of 12227 MiB. The training step fit. The generation sample filled the device. A full Experiment B run was not started. The epoch-8 Experiment A checkpoint was not overwritten.

## Holdouts

`data/test.jsonl` was scored in Sprint 3. That exposure is recorded in the Sprint 3 section. Sprint 4 did not score it again and did not score `data/v2/nl2bash_test.jsonl` or `data/v2/frozen_v0.1_test.jsonl`.

# Sprint 3 report

The native training path now owns its CUDA bytes, orders the backward pass itself, updates weights with native AdamW, and writes checkpoints by replacing a temporary file. It learned on the full v0.1 training split. Exact command match on the frozen test set is 0 after two epochs.

## Device

NVIDIA GeForce RTX 5070 Ti Laptop GPU, compute capability 12.0. The kernels were built with `scripts/build_native.cmd`. The host-compiler check stayed on. The process-local build script does not change the global PATH. Kernel ABI is 3. PyTorch in the virtualenv is 2.11.0+cu128 and was not reinstalled.

## Training path

`linuxai.train --native` installs `linuxai_pluggable_alloc` before the first CUDA tensor. Python still chooses the batch and launches the kernels. The step calls `manual_gradients`, clips with the native sum of squares, and steps `NativeAdamW`. `forbid_autograd` raises if the step calls `torch.autograd.backward`, `torch.autograd.grad`, or `Tensor.backward`. The reference command, without `--native`, still uses `loss.backward()` and `torch.optim.AdamW`.

`native_train_step.exe` does not link PyTorch. It trains a tied embedding for 30 steps. Loss fell from 2.77421951 to 1.51514518. Compute Sanitizer memcheck reported 0 errors (`metrics/sprint3_sanitizer.txt`).

64 tests passed.

## Learning

Four short rows with different commands were memorized. Loss went from 7.605900764465332 to 0.06322935968637466 at step 90. Greedy decoding matched every command. Five replayed steps differed by at most 0.00022628414444625378.

The full 16,000-row v0.1 train split then ran for two epochs. The model is `d_model` 128, 2 encoder layers, 2 decoder layers, 4 heads, feed-forward 256, dropout 0, batch 16, learning rate 0.0003, warmup 100, seed 42. That size came from a two-step probe whose reserved memory was 0.047 GB, then a 1,024-row run whose reserved peak was 1.27 GB. The full run reserved 2.30 GB.

| Epoch | Train loss | Val loss | Val token accuracy |
| --- | ---: | ---: | ---: |
| 1 | 3.5170196400736193 | 2.2537996344589413 | 0.49005057167985927 |
| 2 | 1.8770738473137536 | 1.8001657505515594 | 0.5610433157431838 |

Wall time was 371.5514237000607 seconds. At global step 500 the log shows GPU utilization 90%, temperature 46 C, and 2434 MB reported by `nvidia-smi`. Epoch 2 is the validation-selected checkpoint. Source: `metrics/sprint3_full_summary.json`.

Stopping after epoch 1 and resuming produced the same printed epoch-2 loss, 7.2419 on the small resume experiment, and a maximum absolute weight difference of 1.6229081666097045e-5 against the uninterrupted run. Both checkpoints are epoch 2, global step 16, and they carry the same dataset SHA-256.

## Frozen test

`metrics/sprint3_full_eval.json` scores `checkpoints/sprint3_full/best.pt` on `data/test.jsonl`. No command was executed.

| Metric | Value |
| --- | ---: |
| Test loss | 2.0295402000477125 |
| Perplexity | 7.610587120056152 |
| Teacher-forced token accuracy | 0.5131578947368421 |
| Exact match | 0 |
| Multi-reference exact match | 0 |
| Command-name accuracy | 0.246 |
| Flag-set accuracy | 0.0285 |
| Argument-sequence accuracy | 0.002 |
| Generation token accuracy | 0.12223636995022572 |
| Syntax validity | 0.1885 |
| Generate latency | 105.43186705000699 ms per example |

Test instructions are unique, so multi-reference exact match equals exact match. No test command string occurs in the training file, so a baseline that copies a training command also scores exact match 0. The nearest-instruction baseline's command-name accuracy is 0.9835. The majority training command, `awk -F , '{print $1}' /var/log/apache2/error.log`, matches no test row.

The first decoded rows are not the target command. One example asks for the first 100 lines of `/tmp/names.txt`, whose target is `head -n 100 /tmp/names.txt`. The checkpoint emitted `ls -n -n /home/log`, which `validate_command` rejects as an unknown flag. Syntax validity and semantic correctness are different: 18.85% of predictions pass the grammar, and 0% match the target text.

## Dataset

v2 train has 27,374 rows and 27,117 unique instructions. The 257 extra occurrences belong to 196 instructions with more than one command. 184 are the same tool with different arguments. 12 use different tools. They were kept. v0.1 was the training set because its tokenizer was fit on `data/train.jsonl` only. v2 was not trained. Details: `docs/DATASET_SUPERVISION.md`.

## Benchmarks and occupancy

The large native multiply remains 0.4551 ms at 8,388,608 elements. The regenerated GEMM at n=1024 is 3.4620 ms for the 16×16 tile (620.305 GFLOP/s) and 0.5274 ms for cuBLAS (4071.719 GFLOP/s). The occupancy API estimates 6 blocks per SM for the 16×16 tile. Nsight Compute did not return counters. Achieved occupancy is unmeasured.

## Limits

Python is still the program that launches the full encoder-decoder. The standalone executable covers the tied-embedding step, not a second copy of the Transformer. Dropout on the native training path is 0. Checkpoint replay is tolerance-based because embedding and loss reductions use float `atomicAdd`. A mid-epoch batch cursor is not stored. Exact command match is 0 after two epochs of this 912,512-parameter model. `checkpoints/best.pt` and `checkpoints/last.pt` were not overwritten.
