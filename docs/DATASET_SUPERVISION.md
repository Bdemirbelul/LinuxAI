# Dataset supervision

`scripts/audit_supervision.py` recounts the JSONL files and writes `metrics/dataset_supervision.json`. It does not edit them. The tokenizer file `data/tokenizer.json` was already fit on `data/train.jsonl` only. Its metadata hash matches the v0.1 training file hash from this audit: `7e89d6aaf8c489de9fbcd8f6d0f360c9f3c5f20746377abd47228a82bdb98969`.

## Counts

| Split | Rows | Unique instructions | Unique commands | Exact duplicate pairs | Invalid rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.1 train | 16000 | 16000 | 4000 | 0 | 0 |
| v0.1 val | 2000 | 2000 | 500 | 0 | 0 |
| v0.1 test | 2000 | 2000 | 500 | 0 | 0 |
| v2 train | 27374 | 27117 | 9465 | 0 | 0 |
| v2 val | 2000 | | | 0 instruction overlap with v2 train | 0 |
| nl2bash dev / test | 339 / 319 | | | 0 instruction overlap with v2 train | 0 |
| frozen v0.1 test | 2000 | | | 0 instruction overlap with v2 train | 0 |

v0.1 train and test share no instruction strings and no command strings. v2 train shares no instruction strings with v2 val, the frozen v0.1 test, or nl2bash test, and no command strings with v2 val.

v2 train sources: nl2bash 4597, tldr 425, synthetic v0.1 16000, synthetic v2 6352.

## The 257 extra instruction occurrences

v2 train has 27374 rows and 27117 unique instruction strings. The difference is 257 extra occurrences. They are not 257 instructions. They sit inside 196 instructions that each have more than one command. Those 196 instructions cover 453 rows.

| Kind | Instructions |
| --- | ---: |
| Same tool, different arguments or flags | 184 |
| Different tools | 12 |

No pair is an exact duplicate of instruction plus command. The rows were kept. Examples from the audit:

- "Add group write permission..." maps to `chmod g+w $(ls -1a | grep -v '^..$')` and `chmod g+w .[^.]* ..?*`. Same tool, different arguments.
- "change the permissions of all the directories in the current folder" maps to a `chmod` pipeline and a `find | xargs chmod` pipeline. Different tools, both are attempts at the same request.
- "Find all regular files in the current directory tree and count them" maps to `find -type f -printf '.' | wc -c` and `find -type f | wc -l`. Same tool family, different counting method.

These are alternative commands, not a single corrupted target. A few are context-dependent or only roughly equivalent (`wc -c` versus `wc -l`). Single-reference exact match can mark one of the recorded commands wrong even when the model emits the other recorded command. That affects 453 of 27374 v2 training rows, 1.65%. Multi-reference exact match is the score that accepts any recorded command for that instruction.

The bounded native runs in this session use `data/train.jsonl` and the existing tokenizer. They do not train on v2, because that file needs a tokenizer fit on `data/v2/train.jsonl` and the current tokenizer was fit on v0.1 only.
