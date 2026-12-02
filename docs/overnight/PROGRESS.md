# Progress

Sprint 5 is in progress. The manual schedule now stores each dropout mask and reuses it on the backward pass. Gradients match a same-mask replay within 1e-4 at dropout 0, 0.05, 0.1, and 0.2. The v2 validation split shares all 46 template families with training, so its 21.95% exact match is an in-distribution paraphrase score. The family-disjoint validation file has 0 rows. NL2Bash development remains the generalization benchmark and was not retuned. Of the 1,561 validation misses, the largest primary groups are wrong numbers (405) and wrong filenames (357). Input-specific numbers on those misses were copied 118 times and missed 565 times. The freelist now rounds blocks to the next power of two. A walk over lengths 16 through 128 reserved 1.16 GB after that change and 3.35 GB before it. Live memory stayed near 152 MB both times. Experiment B stopped after epoch 18 by early stopping. The selected checkpoint is epoch 13, `checkpoints/sprint5_b/best.pt`, validation loss 0.4067525663490643, training loss 0.3353674557003311, teacher-forced validation token accuracy 0.9249862561847169. Wall time was 7332.13 seconds. Epoch-13 reserved peak was 0.7000298500061035 GB and training throughput was 1231.56 tokens per second. Greedy decoding on all 2,000 validation rows has exact match 0.4465, command-name accuracy 0.9995, flag accuracy 0.9355, argument accuracy 0.455, and syntax validity 0.999. On the 339-row NL2Bash development split, exact match is still 0.0029498525073746312, command-name accuracy is 0.7286135693215339, flag accuracy is 0.10619469026548672, argument accuracy is 0.02359882005899705, and syntax validity is 0.2536873156342183. The family-disjoint validation file still has 0 rows. Experiment C has not started. The augmentation file is `data/v2/augmented/v1/train.jsonl` (14,884 labeled rows). Sprint 4 checkpoints were not overwritten.

Experiment A stopped after epoch 13 because validation loss rose for five epochs. The selected checkpoint is epoch 8, `checkpoints/sprint4_a/best.pt`, validation loss 0.5129466523458837. Greedy decoding on all 2,000 validation rows has exact match 0.2195 and command-name accuracy 1. On the 339-row nl2bash development split, greedy exact match is 0.0029498525073746312 and command-name accuracy is 0.6932153392330384. Every wrong command name on that split is already wrong at the first content token. Beam 2 reaches validation exact match 0.221. Wider beams do not improve it. The Sprint 4 GEMM rerun is `metrics/gemm_bench.json`. Experiment B has 46,237,696 parameters. Two hundred full-data steps at batch 2 reserved 2.26 GB. During the 32-row generation sample, nvidia-smi reported 11754 MiB used of 12227 MiB, so a full Experiment B run was not started.

The agent-orchestration task and the occupancy profile stay blocked.

## Sprint 4, measured so far

Generation diagnosis on `checkpoints/sprint3_full/best.pt` and 64 rows of `data/val.jsonl`: manual-gradient logits and `Transformer.forward` differ by 0. BOS-only logits and teacher-forced position 0 differ by 0. First-content-token accuracy is 0.375. Teacher-forced token accuracy is 0.541. Greedy exact match is 0. The failure is the first command token, then exposure bias. Source: `metrics/sprint4_generation_diagnosis.json`.

The v2 tokenizer is `data/v2/tokenizer.json`, vocab 4096, fit only on `data/v2/train.jsonl` (SHA-256 `271e804d06384244411d2b49a128313887e217d1209994dd77d4234d9c0fda19`). `data/tokenizer.json` was not overwritten.

Experiment A phase 1 finished two native epochs on all 27,374 v2 training rows. The shape is 4 encoder layers and 4 decoder layers, d_model 256, 8 heads, feed-forward 1024, dropout 0, vocab 4096, 8,422,400 parameters. Experiment A used dropout 0. The candidate list asked for 0.1, and the schedule at that time did not replay a mask. Sprint 5 adds that replay.

| Epoch | Train loss | Val loss | Val token accuracy | Free exact (32) | Free command name | Free syntax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.8123099567291536 | 1.0754733927699482 | 0.695849367784497 | 0 | 0.71875 | 0.5625 |
| 2 | 1.1809361013172088 | 0.7524581154209365 | 0.7676195711929632 | 0 | 0.84375 | 0.96875 |

Wall time 2075.27 seconds. Epoch-2 reserved allocator peak 9.61 GB. At epoch 2 step 1700 the log records live allocator bytes 0.132 GB, reserved 9.53 GB, nvidia-smi 11108 MB, utilization 74%, temperature 47 C, gradient norm 2.513, learning rate 9.66e-9. The cosine for that two-epoch budget had reached the end of its horizon. Source: `metrics/sprint4_a_phase1_summary.json` and `metrics/sprint4_a.jsonl`.

Continuation resumed `checkpoints/sprint4_a/last.pt` at epoch 3 with a new 30,798-step cosine and warmup 100, toward epoch 20 or early stopping. The first resumed step used learning rate 0.000003. Epoch 3 finished at train loss 1.1181, validation loss 0.7246, validation token accuracy 0.771, and reserved peak 8.87 GB. The 32-row free-running sample was exact match 0, command-name accuracy 0.875, syntax validity 0.781. Epoch 4 finished at train loss 0.9252654330392083, validation loss 0.6397991324532747, validation token accuracy 0.7995052226498076, reserved peak 9.66081714630127 GB, free exact 0, free command-name 0.90625, and free syntax 1 on that same 32-row prefix. Epoch 5 is the first epoch whose 32-row sample has free-running exact match above 0: 0.09375, with command-name accuracy 1 and syntax validity 1. Validation loss was 0.5764418245574287. Epoch 6 validation loss was 0.5432286205029278, free exact 0.03125, free command-name 1, free syntax 0.84375, reserved peak 10.317801475524902 GB. During epoch 7, nvidia-smi reported 11800 MiB used of 12227 MiB. By the start of epoch 8 the device had 53 MiB free, so that process was stopped. `checkpoints/sprint4_a/best.pt` is the finished epoch-7 model (global step 11977, validation loss 0.5166025701998321). A copy is `checkpoints/sprint4_a/best_epoch7.pt`. Training resumed from that file at microbatch 8 with gradient accumulation 2, which keeps the optimizer batch at 16 and the cosine horizon at step 34220. The first resumed step logged learning rate 0.000247. At microbatch 200 the reserved allocator memory was 2.93 GB. Epoch 8 finished at train loss 0.45044240965537236, validation loss 0.5129466523458837, validation token accuracy 0.8813084112149533, reserved peak 4.6497297286987305 GB, free exact 0.1875, free command-name 1, and free syntax 0.96875. Epoch 9 validation loss rose to 0.5399381845169601 and epoch 10 to 0.5646220069178935. The early-stopping counter is 2. The selected checkpoint remains the lowest validation loss. `checkpoints/best.pt` and `checkpoints/last.pt` were not overwritten.

The nearest-instruction baseline on all 2,000 v2 validation rows, scored against v2 train, has mean token Jaccard 0.780990896343886, exact match 0, command-name accuracy 0.993, flag-set accuracy 0.7125, and argument-sequence accuracy 0.028. Zero validation command strings occur in the training file. Source: `metrics/sprint4_retrieval_val.json`.

`data/test.jsonl` was scored in Sprint 3. It is a documented exposed holdout. `data/v2/nl2bash_test.jsonl` and `data/v2/frozen_v0.1_test.jsonl` have not been scored in Sprint 4.

## Sprint 3

## Done this session

- `linuxai.train --native` calls `manual_gradients`. A regression test raises if that path calls PyTorch autograd. Three native updates stay within 5e-3 of the reference parameters.
- CUDA storage for that path comes from `linuxai_pluggable_alloc`. A subprocess ran six steps with zero allocator errors and a stable live and reserved set. `native_train_step.exe` trains a tied embedding with no PyTorch link. Its loss fell from 2.77421951 to 1.51514518. Compute Sanitizer memcheck reported 0 errors.
- Central differences cover the embedding, the attention projections, the feed-forward layer, layer norm, the output projection, and one sinusoidal position. A width-12 model matches native autograd within 1e-4.
- Four distinct short training commands were memorized. Loss went from 7.605900764465332 to 0.06322935968637466, and greedy exact match reached 1 at step 90. Source: `metrics/sprint3_memorize.json`.
- The full v0.1 training split ran for two epochs. Validation loss went from 2.2537996344589413 to 1.8001657505515594. Wall time was 371.55 seconds. Peak reserved memory was 2.30 GB. Source: `metrics/sprint3_full_summary.json`.
- The frozen v0.1 test set was scored and no command was executed. Test loss is 2.0295402000477125. Exact match is 0. Command-name accuracy is 0.246. A nearest-instruction baseline also has exact match 0, because no test command string appears in train, and its command-name accuracy is 0.9835. Source: `metrics/sprint3_full_eval.json`.
- An interrupted run and an uninterrupted run finished epoch 2 at global step 16 with maximum absolute weight difference 1.6229081666097045e-5.
- GEMM was measured again. At n=1024 the 16×16 tile took 3.4620 ms and cuBLAS took 0.5274 ms.
- The suite is 64 passed.

## Still blocked

1. `agent-orchestration`: no Cursor Agent CLI and `spend_limit_usd` is null.
2. `occupancy-profile`: Nsight Compute returned `ERR_NVGPUCTRPERM`. Achieved occupancy is unmeasured. The GEMM file's blocks-per-SM number is `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, which is an estimate.

## Do not

Do not push. Do not edit the global PATH. Do not execute a generated Linux command. Do not overwrite `checkpoints/best.pt` or `checkpoints/last.pt`. The new checkpoints are under `checkpoints/sprint3_full` and the smaller probe directories.
