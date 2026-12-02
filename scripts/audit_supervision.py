"""Recount v0.1 and v2 supervision. Does not modify the JSONL files."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tool_name(command: str) -> str:
    parts = command.split()
    return parts[0] if parts else ""


def summarize(path: Path) -> dict:
    rows = load(path)
    instructions = [row.get("instruction", "") for row in rows]
    commands = [row.get("command", "") for row in rows]
    pairs = list(zip(instructions, commands))
    by_instruction = defaultdict(list)
    for instruction, command in pairs:
        by_instruction[instruction].append(command)
    ambiguous = []
    same_tool = 0
    different_tool = 0
    for instruction, group in by_instruction.items():
        unique = sorted(set(group))
        if len(unique) < 2:
            continue
        tools = {tool_name(command) for command in unique}
        kind = "same_tool_different_arguments" if len(tools) == 1 else "different_tools"
        if len(tools) == 1:
            same_tool += 1
        else:
            different_tool += 1
        if len(ambiguous) < 12:
            ambiguous.append({"instruction": instruction, "commands": unique, "kind": kind, "copies": len(group)})
    sources = Counter(row.get("source", "missing") for row in rows)
    families = Counter(tool_name(command) for command in commands)
    invalid = sum(1 for row in rows if not row.get("instruction") or not row.get("command"))
    lengths = [len(instruction) for instruction in instructions]
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256(path),
        "rows": len(rows),
        "unique_instructions": len(set(instructions)),
        "extra_instruction_occurrences": len(instructions) - len(set(instructions)),
        "unique_commands": len(set(commands)),
        "exact_duplicate_pairs": len(pairs) - len(set(pairs)),
        "instructions_with_multiple_commands": same_tool + different_tool,
        "same_tool_variations": same_tool,
        "different_tool_alternatives": different_tool,
        "rows_under_ambiguous_instructions": sum(len(group) for group in by_instruction.values() if len(set(group)) > 1),
        "invalid_rows": invalid,
        "sources": dict(sources),
        "command_families": dict(families.most_common(20)),
        "instruction_chars_mean": (sum(lengths) / len(lengths)) if lengths else 0,
        "ambiguous_samples": ambiguous,
    }


def overlap(left: list[dict], right: list[dict], key: str) -> int:
    return len({row.get(key, "") for row in left} & {row.get(key, "") for row in right})


def main() -> None:
    files = {
        "v0_train": ROOT / "data" / "train.jsonl",
        "v0_val": ROOT / "data" / "val.jsonl",
        "v0_test": ROOT / "data" / "test.jsonl",
        "v2_train": ROOT / "data" / "v2" / "train.jsonl",
        "v2_val": ROOT / "data" / "v2" / "val.jsonl",
        "v2_frozen": ROOT / "data" / "v2" / "frozen_v0.1_test.jsonl",
        "nl2bash_dev": ROOT / "data" / "v2" / "nl2bash_dev.jsonl",
        "nl2bash_test": ROOT / "data" / "v2" / "nl2bash_test.jsonl",
    }
    summary = {name: summarize(path) for name, path in files.items()}
    loaded = {name: load(path) for name, path in files.items()}
    summary["leakage"] = {
        "v2_train_val_instructions": overlap(loaded["v2_train"], loaded["v2_val"], "instruction"),
        "v2_train_frozen_instructions": overlap(loaded["v2_train"], loaded["v2_frozen"], "instruction"),
        "v2_train_nl2bash_test_instructions": overlap(loaded["v2_train"], loaded["nl2bash_test"], "instruction"),
        "v2_train_val_commands": overlap(loaded["v2_train"], loaded["v2_val"], "command"),
        "v0_train_test_instructions": overlap(loaded["v0_train"], loaded["v0_test"], "instruction"),
        "v0_train_test_commands": overlap(loaded["v0_train"], loaded["v0_test"], "command"),
    }
    ambiguous_rows = summary["v2_train"]["rows_under_ambiguous_instructions"]
    summary["exact_match_effect"] = {
        "v2_train_rows": summary["v2_train"]["rows"],
        "rows_whose_instruction_has_another_command": ambiguous_rows,
        "fraction": ambiguous_rows / summary["v2_train"]["rows"],
        "decision": "kept",
        "reason": "Same-tool rows are argument or flag variations. Different-tool rows are alternative commands for one instruction. Single-reference exact match cannot score both as correct. The rows stay in the file; multi-reference scoring is the metric that counts any of the recorded commands.",
    }
    out = ROOT / "metrics" / "dataset_supervision.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out), "v2_ambiguous_instructions": summary["v2_train"]["instructions_with_multiple_commands"], "leakage": summary["leakage"]}, indent=2))


if __name__ == "__main__":
    main()
