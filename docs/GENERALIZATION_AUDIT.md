# Generalization audit

The v2 validation exact match of 21.95% and the NL2Bash development exact match of 0.295% measure different problems. Validation is a paraphrase of training templates. NL2Bash development is not.

## What the splits contain

| | Train | Validation | NL2Bash development |
| --- | ---: | ---: | ---: |
| Rows | 27,374 | 2,000 | 339 |
| Sources | synthetic_v0.1 16,000, synthetic_v2 6,352, nl2bash 4,597, tldr 425 | synthetic_v0.1 only | nl2bash only |
| Template ids | 165 | 46 | 1 (`nl2bash`) |
| Rows whose template id is also in train | 27,374 | 2,000 | 339 |
| Group ids also in train | 27,374 | 0 | 0 |
| Mean instruction words | 19.02 | 20.52 | 12.28 |
| Mean command words | 6.62 | 6.76 | 6.32 |
| Rows with a pipe or redirect | 10,739 | 836 | 94 |
| Rows with a path | 22,732 | 1,684 | 210 |
| Rows with a number | 10,838 | 836 | 80 |

Instruction text does not overlap, command text does not overlap, and group ids do not overlap. All 46 validation template ids are also in training. Within a shared template, the closest training instruction has mean Jaccard similarity 0.777. The validation commands are the same families as training: `grep`, `find`, `ls`, `ps`, `du`, `head`, `awk`, `sort`, `sed`, `chmod`, `df`, and `tail`.

NL2Bash development uses one coarse template id, `nl2bash`, which also appears on the 4,597 NL2Bash training rows. That shared id is a source label. It is not one of the 46 synthetic frames. The closest training instruction inside that coarse bucket has mean Jaccard similarity 0.581. The development commands also include `echo`, `cat`, `mkdir`, `date`, `ln`, `mv`, `od`, and `uname`, which the closed project grammar does not accept. Sprint 4 measured syntax validity 0.516 on this split for that reason.

## The 46 shared families

`awk:awk`, `chmod:chmod`, `df:df`, `du:du`, `find:find`, `free:free`, `grep:grep`, `head:head`, `ls:ls`, the `pipe:*` families, the `redirect:*` families, `ps:ps`, `sed:sed`, `sort:sort`, `tail_end:tail_end`, `tail_start:tail_start`, and `wc:wc`. The full list is in `metrics/sprint5_generalization.json`.

A validation row from `redirect:redirect_append` differs from its training relatives by wording and by the hash in the output path. The model can learn the family and still miss the hash. That is argument copying, not a new command family.

## Family-disjoint protocol

`data/v2/family_disjoint_val.jsonl` contains the validation rows whose `template_id` is absent from training. It has 0 rows. The current validation split therefore cannot host a family-disjoint score. It overestimates real-world generalization: command-name accuracy on validation is 100%, while NL2Bash development command-name accuracy is 69.3% and exact match is 0.295%.

`data/v2/family_disjoint/protocol.json` records the rule. A future family-disjoint model has to remove whole template ids from a copy of the training file before training. The original `data/v2/train.jsonl` and `data/v2/val.jsonl` were not edited. `data/v2/nl2bash_dev.jsonl` stays the development benchmark. `data/test.jsonl`, `data/v2/nl2bash_test.jsonl`, and `data/v2/frozen_v0.1_test.jsonl` were not scored.

## Argument errors on the 1,561 in-distribution misses

`checkpoints/sprint4_a/best.pt` was decoded greedily on all 2,000 validation rows. Exact match was 439/2000 (21.95%). No command was executed. Each miss has one primary label. The labels sum to 1,561.

| Primary label | Misses | Share of misses |
| --- | ---: | ---: |
| Incorrect numeric values | 405 | 25.9% |
| Incorrect filenames | 357 | 22.9% |
| Incorrect flags | 209 | 13.4% |
| Missing arguments | 195 | 12.5% |
| Incorrect paths | 184 | 11.8% |
| Incorrect shell operators | 121 | 7.8% |
| Missing flags | 52 | 3.3% |
| Repeated tokens | 35 | 2.2% |
| Extra arguments | 3 | 0.2% |

No miss was primarily a wrong command name, a premature EOS, or an argument-order swap. Command-name accuracy remains 100% on this split. A multi-label count of missing and extra arguments is much higher (1,507 and 1,495) because a wrong path or number also changes the argument multiset. The primary label keeps the more specific cause.

On the misses, tokens that appear in both the instruction and the gold command were copied into the prediction 729 times and missed 1,068 times (40.6% copied). Numbers were copied 118 times and missed 565 times. Filenames were copied 72 times and missed 85 times. Paths were copied 539 times and missed 418 times.

`linuxai/pointer.py` is a separate pointer-generator mixture. It is not wired into `Transformer`. A unit test checks that a generation probability of 0 returns the attended source token. The Sprint 4 checkpoint remains the baseline.

## Augmentation v1

`scripts/augment_v2.py` reads `data/v2/train.jsonl` and writes `data/v2/augmented/v1/train.jsonl`. The original splits are unchanged. Only `synthetic_v0.1` and `synthetic_v2` rows are eligible. Each copy is labeled `source=augmented_v1`, `synthetic=true`, and `augmentation` of `hash`, `number`, or `paraphrase`. A hash substitution replaces an 8-hex token that occurs in both the instruction and the command, then `validate_command` has to accept the command. A number substitution changes one standalone integer in both strings and validates the command. The paraphrase is `Would you please ...?`, which is not one of the train or held-out frames in `linuxai/phrasing.py`. A row is dropped if the new instruction appears in train, validation, NL2Bash development, or a held-out test file, or if the new command appears in a split other than train.

The written file has 14,884 rows: 2,712 hash, 7,227 number, and 4,945 paraphrase. 729 candidates were dropped as split collisions. `Would you please` does not occur in `data/v2/val.jsonl` or `data/v2/nl2bash_dev.jsonl`. This file has not been used for training. Experiment C waits on the dropout choice from Experiment B.
