"""Compare v2 validation with the NL2Bash development split.

Does not modify the JSONL files and does not score the frozen test sets.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from linuxai.evaluate import canon

TRAIN = Path("data/v2/train.jsonl")
VAL = Path("data/v2/val.jsonl")
DEV = Path("data/v2/nl2bash_dev.jsonl")
OUT = Path("metrics/sprint5_generalization.json")
DISJOINT = Path("data/v2/family_disjoint_val.jsonl")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def words(text: str) -> list[str]:
    return canon(text).lower().split()


def command_name(command: str) -> str:
    tokens = words(command)
    return tokens[0] if tokens else ""


def flags(command: str) -> list[str]:
    return [token for token in words(command) if token.startswith("-")]


def paths(command: str) -> list[str]:
    return [token for token in words(command) if "/" in token or token.startswith(".")]


def numbers(command: str) -> list[str]:
    return [token for token in words(command) if re.fullmatch(r"-?\d+", token)]


def summary(rows: list[dict], train_templates: set[str], train_groups: set[str]) -> dict:
    instructions = [row["instruction"] for row in rows]
    commands = [row["command"] for row in rows]
    sources = Counter(row.get("source", "") for row in rows)
    templates = Counter(row.get("template_id", "") for row in rows)
    compositions = Counter(row.get("composition", "") for row in rows)
    names = Counter(command_name(command) for command in commands)
    inst_len = [len(words(text)) for text in instructions]
    cmd_len = [len(words(text)) for text in commands]
    return {
        "rows": len(rows),
        "unique_instructions": len(set(instructions)),
        "unique_commands": len(set(canon(command) for command in commands)),
        "sources": dict(sources),
        "compositions": dict(compositions),
        "template_ids": len(templates),
        "template_ids_also_in_train": sum(count for key, count in templates.items() if key in train_templates),
        "template_ids_absent_from_train": sum(count for key, count in templates.items() if key not in train_templates),
        "group_ids_also_in_train": sum(1 for row in rows if row.get("group_id") in train_groups),
        "mean_instruction_words": sum(inst_len) / max(len(inst_len), 1),
        "mean_command_words": sum(cmd_len) / max(len(cmd_len), 1),
        "max_command_words": max(cmd_len) if cmd_len else 0,
        "rows_with_pipe_or_redirect": sum(1 for command in commands if any(op in command for op in ("|", ">", "<"))),
        "rows_with_path": sum(1 for command in commands if paths(command)),
        "rows_with_number": sum(1 for command in commands if numbers(command)),
        "rows_with_flag": sum(1 for command in commands if flags(command)),
        "top_commands": names.most_common(12),
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def nearest_template_overlap(train_rows: list[dict], query_rows: list[dict]) -> dict:
    by_template: dict[str, list[set[str]]] = {}
    for row in train_rows:
        by_template.setdefault(row.get("template_id", ""), []).append(set(words(row["instruction"])))
    shared = 0
    scores = []
    for row in query_rows:
        template = row.get("template_id", "")
        if template not in by_template:
            continue
        shared += 1
        query = set(words(row["instruction"]))
        scores.append(max(jaccard(query, other) for other in by_template[template]))
    return {
        "rows_whose_template_is_in_train": shared,
        "mean_best_jaccard_within_shared_template": (sum(scores) / len(scores)) if scores else None,
    }


def main() -> None:
    train_rows = load(TRAIN)
    val_rows = load(VAL)
    dev_rows = load(DEV)
    train_templates = {row.get("template_id", "") for row in train_rows}
    train_groups = {row.get("group_id", "") for row in train_rows}
    shared_templates = sorted(train_templates & {row.get("template_id", "") for row in val_rows})
    disjoint_rows = [row for row in val_rows if row.get("template_id", "") not in train_templates]
    DISJOINT.parent.mkdir(parents=True, exist_ok=True)
    DISJOINT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in disjoint_rows), encoding="utf-8")
    report = {
        "train": summary(train_rows, train_templates, train_groups),
        "val": summary(val_rows, train_templates, train_groups),
        "nl2bash_dev": summary(dev_rows, train_templates, train_groups),
        "shared_template_ids": shared_templates,
        "shared_template_id_count": len(shared_templates),
        "val_overlap": nearest_template_overlap(train_rows, val_rows),
        "nl2bash_dev_overlap": nearest_template_overlap(train_rows, dev_rows),
        "family_disjoint_val_rows": len(disjoint_rows),
        "family_disjoint_path": str(DISJOINT),
        "note": "family_disjoint_val.jsonl keeps validation rows whose template_id is absent from train. It is derived and does not replace data/v2/val.jsonl.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("shared_template_id_count", "family_disjoint_val_rows", "val_overlap", "nl2bash_dev_overlap")}, indent=2))


if __name__ == "__main__":
    main()
