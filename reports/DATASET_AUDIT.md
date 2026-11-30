# Dataset audit

## v0.1 generator

The frozen 20,000-example set is produced by:

- `linuxai/generate.py`
- `linuxai/builders.py`
- `linuxai/phrasing.py`
- `linuxai/validate.py`

`linuxai/generate.py` draws unique commands from `linuxai/builders.py` with seed 42 until each category quota is full. The quotas sum to 5,000 commands. `split_groups` then shuffles within each category with seed 43 and assigns 80/10/10, so every paraphrase of a command stays in one split. `expand_examples` writes four instructions per command with seed 44. Train and validation use the eight training frames in `linuxai/phrasing.py`. The test split uses two of those frames and two of the four held-out frames. Pipe and redirect instructions vary only the frame; the verb phrase is already composed by the builder.

Every generated command is passed through `linuxai/validate.py` before it is written. The validator parses a closed tool list. It does not execute the command.

## Measured v0.1 inventory

- Examples: 20000
- Unique commands: 5000
- Unique instruction strings: 20000
- Exact duplicate instruction/command pairs: 0
- Instruction strings used more than once: 0
- Paraphrase group sizes: {4: 5000}
- Framing templates in code: 12 (8 train, 4 held out)
- Description templates in code: 90 across 15 kinds
- Command skeletons after replacing paths and numbers: 2754
- Skeletons shared by more than one command: 382
- Largest skeleton group: 133 commands

Compositions: pipe 5280, pipe_redirect 640, redirect 2240, single 11840.

Category counts, in examples:

| Category | Examples |
| --- | ---: |
| find | 1680 |
| grep | 1440 |
| awk | 1040 |
| chmod | 1040 |
| sed | 1040 |
| ls | 880 |
| du | 720 |
| ps | 720 |
| sort | 720 |
| wc | 720 |
| redirect_out | 640 |
| redirect_pipe | 640 |
| head | 560 |
| redirect_append | 480 |
| redirect_in | 480 |
| df | 400 |
| pipe_ps_grep | 400 |
| tail_end | 400 |
| free | 320 |
| pipe_find_wc | 320 |
| redirect_both | 320 |
| redirect_err | 320 |
| pipe3_ps_grep_head | 280 |
| pipe_grep_wc | 280 |
| pipe_ls_grep | 280 |
| pipe_find_head | 240 |
| pipe_grep_awk | 240 |
| pipe_grep_sed | 240 |
| pipe_ls_awk | 240 |
| pipe3_du_sort_tail | 200 |
| pipe3_find_grep_head | 200 |
| pipe3_grep_sed_head | 200 |
| pipe_du_sort | 200 |
| pipe_grep_head | 200 |
| pipe_ls_head | 200 |
| pipe_sort_head | 200 |
| pipe3_grep_awk_head | 160 |
| pipe3_ls_grep_wc | 160 |
| pipe3_ps_awk_head | 160 |
| pipe3_sort_head_wc | 160 |
| pipe3_tail_grep_wc | 160 |
| pipe_awk_sort | 160 |
| pipe_df_grep | 160 |
| pipe_tail_grep | 160 |
| tail_start | 160 |
| pipe_ls_wc | 80 |

Split sizes:

| Split | Examples | Unique commands |
| --- | ---: | ---: |
| train | 16000 | 4000 |
| val | 2000 | 500 |
| test | 2000 | 500 |

Command overlap across splits: train_val 0, train_test 0, val_test 0. Instruction overlap: train_val 0, train_test 0, val_test 0. Group overlap: train_val 0, train_test 0, val_test 0.

Held-out frame prefixes occur in train 0 times, validation 0 times, and test 1000 times.

Distinct `head`/`tail` counts in train: ['5', '10', '20', '50', '100', '200'].
Redirect basenames under `/tmp/linuxai-out/`: train 481, validation 60, test 61. Test names also present in train: 1.

## Why familiar phrasing beats held-out phrasing

Sprint 1 evaluation on the frozen test set scored exact match 0.1305 (261 of 2000). Familiar frames scored 0.261 on 1000 examples. Held-out frames scored 0.0 on 1000 examples. Syntax-valid generations were 0.7085.

The held-out frames are a disjoint list from the training frames, and the count above shows those prefixes are absent from train and validation. The test set therefore asks for wrappers the model never observed. A held-out sample from `metrics/eval.json` is:

- Instruction: Turn this into a shell command: return the opening 100 lines of the file /tmp/names.txt.
- Target: `head -n 100 /tmp/names.txt`
- Prediction: `find /backup/daily -type f -iname backup.tar -perm u+x -perm 644`

A familiar-frame miss in the same file keeps the utility and drops the count:

- Instruction: Show me how to show the first 100 lines of the file /tmp/names.txt.
- Target: `head -n 100 /tmp/names.txt`
- Prediction: `head -n 200 /tmp/names.txt`

The train `head`/`tail` counts listed above are the counts the generator samples. The familiar miss predicts another value from that set. Redirect targets are random eight-digit hex names. Test redirect basenames that also occur in train: 1 of 61.

The command split itself does not leak: the overlap counts for commands, instructions, and group ids are zero. The remaining generalization failures come from the small template inventory, the small numeric argument inventory, and unseen path tokens.

## v2 build

Candidates: 64540. Rejected: 34508. Retained: 30032.

Rejection buckets:

| Reason | Examples |
| --- | ---: |
| unsupported | 19541 |
| unresolved_placeholder | 10567 |
| destructive | 3919 |
| invalid_argument | 333 |
| leakage | 76 |
| syntax | 49 |
| other | 11 |
| inconsistent | 5 |
| duplicate | 4 |
| too_long | 3 |

Retained rows by source and split:

| Source | Split | Examples |
| --- | --- | ---: |
| nl2bash | nl2bash_dev | 339 |
| nl2bash | nl2bash_test | 319 |
| nl2bash | train | 4597 |
| synthetic_v0.1 | train | 16000 |
| synthetic_v0.1 | val | 2000 |
| synthetic_v2 | train | 6352 |
| tldr | train | 425 |

Token lengths use the existing v0.1 byte-level tokenizer and count content tokens, without the begin and end markers.

| Field | Rows | p50 | p90 | p99 | max | Over 126 content tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train instruction | 27374 | 27 | 46 | 64 | 114 | 0 |
| train command | 27374 | 16 | 29 | 41 | 107 | 0 |
| validation instruction | 2000 | 28 | 47 | 63 | 69 | 0 |
| validation command | 2000 | 16 | 29 | 38 | 47 | 0 |
| nl2bash dev instruction | 339 | 27 | 46 | 63 | 102 | 0 |
| nl2bash dev command | 339 | 15 | 32 | 70 | 79 | 0 |
| nl2bash test instruction | 319 | 27 | 47 | 72 | 77 | 0 |
| nl2bash test command | 319 | 16 | 36 | 62 | 70 | 0 |

Charts:

- `reports/figures/v2_source_split.png`
- `reports/figures/v2_rejection_reasons.png`
- `reports/figures/v2_train_categories.png`
- `reports/figures/v2_token_lengths.png`
- `reports/figures/v0_categories.png`
