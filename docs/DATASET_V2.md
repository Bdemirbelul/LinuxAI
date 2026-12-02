# Dataset v2

The original JSONL files were not modified. `data/tokenizer.json` was not overwritten. The v2 tokenizer is `data/v2/tokenizer.json`.

## Splits

| Split | Rows | Role |
| --- | ---: | --- |
| `data/v2/train.jsonl` | 27374 | Fit the tokenizer and train |
| `data/v2/val.jsonl` | 2000 | Model selection. All 2000 rows are `synthetic_v0.1` |
| `data/v2/nl2bash_dev.jsonl` | 339 | Development commands. Used for decoding comparisons |
| `data/v2/nl2bash_test.jsonl` | 319 | Untouched holdout |
| `data/v2/frozen_v0.1_test.jsonl` | 2000 | Previous frozen test. Already scored in Sprint 3 |

Train sources: synthetic v0.1 16000, synthetic v2 6352, nl2bash 4597, tldr 425.

Train and validation share no instruction strings, no command strings, and no `group_id` values. They share 46 `template_id` values. Those ids name a command family, such as `redirect:redirect_append` or `nl2bash`. Paraphrases of one command stay in one split. The template wording still overlaps, which is why a nearest-instruction baseline can recover the command name without seeing the target command.

The 257 extra instruction occurrences in v2 train remain. They are 196 instructions with more than one command. The audit is in `metrics/dataset_supervision.json`.

## Tokenizer

Merges were fit only on `data/v2/train.jsonl` (SHA-256 `271e804d06384244411d2b49a128313887e217d1209994dd77d4234d9c0fda19`, 54748 instruction and command strings). Unknown tokens on train and validation are 0 for every candidate. No text exceeds 128 tokens.

| Tokenizer | Vocab | Train mean tokens | Val mean tokens |
| --- | ---: | ---: | ---: |
| v0.1, fit on v0.1 train | 1949 | 23.354 | 23.450 |
| v2, requested 2048 | 2048 | 22.092 | 23.484 |
| v2, requested 4096 | 4096 | 21.726 | 23.448 |
| v2, requested 8192 | 7008 after the frequency floor | 21.576 | 23.448 |

Validation length ties at 23.448 tokens for the 4096 and 7008 vocabularies. The 4096 tokenizer is the one used for Experiment A. The longer vocabulary does not shorten validation sequences. The v2 merges do shorten the training text, which contains nl2bash and tldr, relative to the v0.1 tokenizer. Round-trip failures on the training file are 0. The longest training content is 74 tokens.

## Training use

Experiment A trained on all 27,374 rows and stopped after epoch 13. The selected checkpoint is epoch 8. Greedy decoding on all 2,000 validation rows has exact match 0.2195, command-name accuracy 1, flag-set accuracy 0.829, and argument-sequence accuracy 0.2445. Source: `metrics/sprint4_a_val_greedy.json`.
