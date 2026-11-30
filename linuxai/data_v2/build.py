"""Build dataset v2 and the audit reports.

The original v0.1 files, checkpoints, and Sprint 1 metrics are read and hashed.
This module does not rewrite them and does not train a model.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from linuxai.data_v2.audit import audit_v0
from linuxai.data_v2.charts import write_charts
from linuxai.data_v2.checks import assess, consistent_instruction
from linuxai.data_v2.load import file_sha256, load_nl2bash, load_synthetic_v0, load_synthetic_v2, load_tldr
from linuxai.data_v2.options import load_option_tables
from linuxai.data_v2.reporting import write_documents
from linuxai.paths import DATA_DIR, ROOT
from linuxai.phrasing import FRAMES
from linuxai.tokenizer import CommandTokenizer

PRESERVED = [
    "data/train.jsonl",
    "data/val.jsonl",
    "data/test.jsonl",
    "data/manifest.json",
    "data/tokenizer.json",
    "data/tokenizer_meta.json",
    "metrics/eval.json",
    "metrics/train_summary.json",
    "checkpoints/best.pt",
    "checkpoints/last.pt",
]
OUTPUT_FIELDS = [
    "id",
    "instruction",
    "command",
    "command_original",
    "split",
    "source",
    "source_id",
    "source_split",
    "license",
    "url",
    "origin",
    "verification",
    "manually_verified",
    "argument_check",
    "category",
    "kind",
    "tools",
    "composition",
    "group_id",
    "template_id",
    "held_out_instruction",
    "instruction_tokens",
    "command_tokens",
    "fits_max_len",
]
HELDOUT_PREFIXES = [frame.split("{desc}")[0] for frame in FRAMES["heldout"] if frame.split("{desc}")[0]]


def main() -> None:
    before = _hash_preserved()
    v0 = audit_v0()
    nl_rows, nl_stats = load_nl2bash()
    tldr_rows, tldr_stats = load_tldr()
    synthetic_v0 = load_synthetic_v0()
    test_rows = _read_jsonl(DATA_DIR / "test.jsonl")
    blocked_commands = {row["command"] for row in test_rows}
    blocked_instructions = {row["instruction"] for row in test_rows}
    for row in synthetic_v0:
        blocked_commands.add(row["command"])
        blocked_instructions.add(row["instruction"])
    for row in nl_rows:
        blocked_commands.add(row["command"])
        blocked_instructions.add(row["instruction"])
    synthetic_v2, synthetic_stats = load_synthetic_v2(blocked_commands, blocked_instructions)

    test_block_commands = {row["command"] for row in test_rows}
    test_block_instructions = {row["instruction"] for row in test_rows}
    for row in nl_rows:
        if row["source_split"] in {"dev", "test"}:
            test_block_commands.add(row["command"])
            test_block_instructions.add(row["instruction"])

    rejected: list[dict] = []
    val_seen: set[tuple[str, str]] = set()
    val_rows = []
    for row in synthetic_v0:
        if row["source_split"] != "val":
            continue
        reason = _screen(row, "val", test_block_commands, test_block_instructions, val_seen)
        if reason:
            rejected.append(_rejection(row, "val", reason))
        else:
            val_rows.append(row)

    train_block_commands = set(test_block_commands)
    train_block_instructions = set(test_block_instructions)
    for row in val_rows:
        train_block_commands.add(row["command"])
        train_block_instructions.add(row["instruction"])

    train_seen: set[tuple[str, str]] = set()
    train_rows = []
    train_candidates = (
        [row for row in nl_rows if row["source_split"] == "train"]
        + tldr_rows
        + [row for row in synthetic_v0 if row["source_split"] == "train"]
        + synthetic_v2
    )
    for row in train_candidates:
        reason = _screen(row, "train", train_block_commands, train_block_instructions, train_seen)
        if reason:
            rejected.append(_rejection(row, "train", reason))
        else:
            train_rows.append(row)

    dev_rows = []
    test_kept = []
    dev_seen: set[tuple[str, str]] = set()
    test_seen: set[tuple[str, str]] = set()
    for row in nl_rows:
        if row["source_split"] == "dev":
            reason = _screen(row, "nl2bash_dev", set(), set(), dev_seen)
            if reason:
                rejected.append(_rejection(row, "nl2bash_dev", reason))
            else:
                dev_rows.append(row)
        elif row["source_split"] == "test":
            reason = _screen(row, "nl2bash_test", set(), set(), test_seen)
            if reason:
                rejected.append(_rejection(row, "nl2bash_test", reason))
            else:
                test_kept.append(row)

    tokenizer = CommandTokenizer.load(DATA_DIR / "tokenizer.json")
    length_values = {
        "train instruction": _annotate(train_rows, tokenizer, "instruction"),
        "train command": _annotate(train_rows, tokenizer, "command"),
        "validation instruction": _annotate(val_rows, tokenizer, "instruction"),
        "validation command": _annotate(val_rows, tokenizer, "command"),
        "nl2bash dev instruction": _annotate(dev_rows, tokenizer, "instruction"),
        "nl2bash dev command": _annotate(dev_rows, tokenizer, "command"),
        "nl2bash test instruction": _annotate(test_kept, tokenizer, "instruction"),
        "nl2bash test command": _annotate(test_kept, tokenizer, "command"),
    }
    train_rows = _drop_long(train_rows, rejected, "train")
    val_rows = _drop_long(val_rows, rejected, "val")
    dev_rows = _drop_long(dev_rows, rejected, "nl2bash_dev")
    test_kept = _drop_long(test_kept, rejected, "nl2bash_test")
    length_values = {name: [row[field] for row in rows] for name, (rows, field) in {
        "train instruction": (train_rows, "instruction_tokens"),
        "train command": (train_rows, "command_tokens"),
        "validation instruction": (val_rows, "instruction_tokens"),
        "validation command": (val_rows, "command_tokens"),
        "nl2bash dev instruction": (dev_rows, "instruction_tokens"),
        "nl2bash dev command": (dev_rows, "command_tokens"),
        "nl2bash test instruction": (test_kept, "instruction_tokens"),
        "nl2bash test command": (test_kept, "command_tokens"),
    }.items()}

    out = DATA_DIR / "v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / "frozen_v0.1_test.jsonl").write_bytes((DATA_DIR / "test.jsonl").read_bytes())
    _write_jsonl(out / "train.jsonl", train_rows)
    _write_jsonl(out / "val.jsonl", val_rows)
    _write_jsonl(out / "nl2bash_dev.jsonl", dev_rows)
    _write_jsonl(out / "nl2bash_test.jsonl", test_kept)
    _write_jsonl(
        out / "rejected.jsonl",
        rejected,
        ["instruction", "command", "source", "source_id", "source_split", "proposed_split", "reason"],
    )

    after = _hash_preserved()
    if before != after:
        changed = [name for name in before if before[name] != after.get(name)]
        raise RuntimeError(f"preserved files changed during the build: {changed}")

    split_rows = {
        "train": train_rows,
        "val": val_rows,
        "nl2bash_dev": dev_rows,
        "nl2bash_test": test_kept,
        "frozen_v0.1_test": test_rows,
    }
    token_summary = {name: _length_stats(values) for name, values in length_values.items()}
    p99 = max(item["p99"] for item in token_summary.values())
    needed = p99 + 2
    recommended_max_len = 128 if needed <= 128 else ((needed + 7) // 8) * 8
    tables = load_option_tables()
    manifest = {
        "version": "v2",
        "verification": "automatic",
        "manually_verified_examples": 0,
        "preserved_sha256": before,
        "v0_audit": v0,
        "nl2bash": nl_stats,
        "tldr": tldr_stats,
        "tellina": {
            "repository_url": "https://github.com/TellinaTool/tellina",
            "learning_module_url": "https://github.com/TellinaTool/tellina_learning_module",
            "github_repository_id": 50688806,
            "resolves_to": "https://github.com/TellinaTool/nl2bash",
            "submodule_commit": "2942dbdb1b0910200f1f6c50ce493a03be15ad79",
            "independent_examples_imported": 0,
        },
        "synthetic_v2": synthetic_stats,
        "option_flags": {name: len(table.flags) for name, table in sorted(tables.items()) if name in {"ls", "find", "grep", "sed", "head", "sort", "chmod", "xargs"}},
        "counts": {
            "nl2bash_raw_lines": nl_stats["raw_lines"],
            "nl2bash_split_loaded": nl_stats["pairs_loaded"],
            "nl2bash_missing_from_raw": nl_stats["pairs_missing_from_raw_corpus"],
            "tellina_independent": 0,
            "tldr_pages": tldr_stats["pages"],
            "tldr_examples_parsed": tldr_stats["examples_parsed"],
            "synthetic_v0_considered": len(synthetic_v0),
            "synthetic_v2_generated": synthetic_stats["examples"],
            "candidates": len(train_candidates) + sum(1 for row in synthetic_v0 if row["source_split"] == "val") + sum(1 for row in nl_rows if row["source_split"] in {"dev", "test"}),
            "rejected": len(rejected),
            "retained": len(train_rows) + len(val_rows) + len(dev_rows) + len(test_kept),
        },
        "split_counts": {name: len(rows) for name, rows in split_rows.items()},
        "retained_by_source_and_split": _source_split(train_rows, val_rows, dev_rows, test_kept),
        "train_categories": dict(Counter(row["category"] for row in train_rows)),
        "rejection_buckets": dict(Counter(_bucket(row["reason"]) for row in rejected)),
        "rejection_reasons": dict(Counter(row["reason"] for row in rejected).most_common(40)),
        "token_lengths": token_summary,
        "recommended_max_len": recommended_max_len,
        "output_sha256": {
            "data/v2/train.jsonl": file_sha256(out / "train.jsonl"),
            "data/v2/val.jsonl": file_sha256(out / "val.jsonl"),
            "data/v2/nl2bash_dev.jsonl": file_sha256(out / "nl2bash_dev.jsonl"),
            "data/v2/nl2bash_test.jsonl": file_sha256(out / "nl2bash_test.jsonl"),
            "data/v2/frozen_v0.1_test.jsonl": file_sha256(out / "frozen_v0.1_test.jsonl"),
            "data/v2/rejected.jsonl": file_sha256(out / "rejected.jsonl"),
        },
    }
    manifest["counts"]["candidates"] = (
        len(train_candidates)
        + sum(1 for row in synthetic_v0 if row["source_split"] == "val")
        + sum(1 for row in nl_rows if row["source_split"] in {"dev", "test"})
    )
    manifest["charts"] = write_charts(manifest, length_values, ROOT / "reports" / "figures")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_documents(ROOT, manifest)
    final = _hash_preserved()
    if final != before:
        raise RuntimeError("preserved files changed while writing reports")
    print(json.dumps({"retained": manifest["counts"]["retained"], "rejected": manifest["counts"]["rejected"], "splits": manifest["split_counts"]}, indent=2))


def _screen(row: dict, destination: str, blocked_commands: set[str], blocked_instructions: set[str], seen: set[tuple[str, str]]) -> str | None:
    if row.get("pre_reject"):
        return row["pre_reject"]
    instruction = row["instruction"]
    command = row["command"]
    if destination == "train":
        if command in blocked_commands or instruction in blocked_instructions:
            return "leakage"
        if any(instruction.startswith(prefix) for prefix in HELDOUT_PREFIXES):
            return "template_leakage"
    if destination == "val" and (command in blocked_commands or instruction in blocked_instructions):
        return "leakage"
    key = (instruction, command)
    if key in seen:
        return "duplicate"
    result = assess(command)
    if not result.ok:
        return result.reason
    consistent, why = consistent_instruction(instruction, command)
    if not consistent:
        return why
    row["tools"] = result.tools
    row["composition"] = result.composition
    row["argument_check"] = result.argument_check
    row["verification"] = "automatic"
    row["manually_verified"] = False
    if not row["category"] and result.tools:
        row["category"] = result.tools[0]
    row["split"] = destination
    seen.add(key)
    return None


def _rejection(row: dict, destination: str, reason: str) -> dict:
    return {
        "instruction": row.get("instruction", ""),
        "command": row.get("command", ""),
        "source": row.get("source", ""),
        "source_id": row.get("source_id", ""),
        "source_split": row.get("source_split", ""),
        "proposed_split": destination,
        "reason": reason,
    }


def _drop_long(rows: list[dict], rejected: list[dict], destination: str) -> list[dict]:
    kept = []
    for row in rows:
        if row["instruction_tokens"] > 126 or row["command_tokens"] > 126:
            rejected.append(_rejection(row, destination, "exceeds max content length 126"))
            continue
        row["fits_max_len"] = True
        kept.append(row)
    return kept


def _annotate(rows: list[dict], tokenizer: CommandTokenizer, field: str) -> list[int]:
    values = []
    for row in rows:
        length = tokenizer.content_length(row[field])
        row[f"{field}_tokens"] = length
        values.append(length)
    return values


def _length_stats(values: list[int]) -> dict:
    ordered = sorted(values)
    def pick(percent: float) -> int:
        if not ordered:
            return 0
        index = round((percent / 100) * (len(ordered) - 1))
        return ordered[index]

    return {
        "rows": len(ordered),
        "p50": pick(50),
        "p90": pick(90),
        "p99": pick(99),
        "max": ordered[-1] if ordered else 0,
        "over_126": sum(value > 126 for value in ordered),
    }


def _source_split(*groups: list[dict]) -> dict:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rows in groups:
        for row in rows:
            counts[row["source"]][row["split"]] += 1
    return {source: dict(splits) for source, splits in counts.items()}


def _bucket(reason: str) -> str:
    text = reason.lower()
    if text == "duplicate":
        return "duplicate"
    if "leak" in text:
        return "leakage"
    if "disagree" in text:
        return "inconsistent"
    if "placeholder" in text or "multiline" in text:
        return "unresolved_placeholder"
    if "destructive" in text or "in-place" in text or "system path" in text or "redirect onto" in text:
        return "destructive"
    if "unsupported" in text:
        return "unsupported"
    if "exceeds max" in text:
        return "too_long"
    if "unknown option" in text or "missing its argument" in text:
        return "invalid_argument"
    if any(word in text for word in ("quoting", "unbalanced", "empty", "single line", "too long", "whitespace")):
        return "syntax"
    return "other"


def _write_jsonl(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    chosen = fields or OUTPUT_FIELDS
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps({key: row.get(key) for key in chosen}, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _hash_preserved() -> dict[str, str]:
    hashes = {}
    for relative in PRESERVED:
        path = ROOT / relative
        if path.exists():
            hashes[relative] = file_sha256(path)
    return hashes


if __name__ == "__main__":
    main()
