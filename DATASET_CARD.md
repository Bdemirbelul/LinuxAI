# Dataset card — LinuxAI v2

Version: v2. Built for Sprint 2A. No model training was run to produce this dataset.

Each trainable row maps one natural-language instruction to one shell command. Provenance is stored on the row. `verification` is `automatic` for every retained row, and `manually_verified` is false. The checks parse shell text. They do not execute it.

## Splits

| Split | File | Examples |
| --- | --- | ---: |
| train | `data/v2/train.jsonl` | 27374 |
| val | `data/v2/val.jsonl` | 2000 |
| nl2bash_dev | `data/v2/nl2bash_dev.jsonl` | 339 |
| nl2bash_test | `data/v2/nl2bash_test.jsonl` | 319 |
| frozen_v0.1_test | `data/v2/frozen_v0.1_test.jsonl` | 2000 |

`frozen_v0.1_test.jsonl` is a byte copy of `data/test.jsonl`. The original train, validation, test, manifest, checkpoints, and Sprint 1 metrics were left in place.

## Counts

| Stage | Count |
| --- | ---: |
| NL2Bash raw parallel lines downloaded | 12607 |
| NL2Bash official split pairs loaded | 9305 |
| NL2Bash pairs missing from the raw corpus | 0 |
| Tellina examples imported as an independent source | 0 |
| tldr pages read | 6907 |
| tldr examples parsed | 30883 |
| Synthetic v0.1 train and validation examples considered | 18000 |
| Synthetic v2 examples generated | 6352 |
| Candidates sent to validation | 64540 |
| Rejected | 34508 |
| Retained in train, validation, NL2Bash dev, and NL2Bash test | 30032 |

## Languages and commands

Instructions are English. Commands are single-line shell pipelines, redirects, or conditional chains whose utilities are covered by the GNU manuals loaded for this build, or by the project's closed grammar. Destructive utilities, in-place `sed`, `find -delete`, `find -exec`, and writes under system prefixes are rejected.

## License

See `reports/SOURCES.md`. NL2Bash `data/bash` is MIT. tldr page text is CC-BY-4.0 and must stay attributed. The synthetic rows are project-generated.

Training is not part of this dataset build. The recommended Sprint 2B setup is `reports/sprint2b_training.md`.
