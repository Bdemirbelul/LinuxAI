"""Recount dataset v2 splits and compare them with data/v2/manifest.json.

Raw files are only read. Nothing is rewritten.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "v2"
SPLITS = {
    "train": V2 / "train.jsonl",
    "val": V2 / "val.jsonl",
    "nl2bash_dev": V2 / "nl2bash_dev.jsonl",
    "nl2bash_test": V2 / "nl2bash_test.jsonl",
    "frozen_v0.1_test": V2 / "frozen_v0.1_test.jsonl",
}


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    manifest = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))
    tables = {name: load(path) for name, path in SPLITS.items()}
    counts = {name: len(rows) for name, rows in tables.items()}
    report: dict = {"counts": counts, "manifest_split_counts": manifest["split_counts"], "count_match": counts == manifest["split_counts"]}
    for name, rows in tables.items():
        pairs = [(row["instruction"], row["command"]) for row in rows]
        instructions = [row["instruction"] for row in rows]
        commands = [row["command"] for row in rows]
        groups = [row.get("group_id") for row in rows]
        report[name] = {
            "duplicate_pairs": len(pairs) - len(set(pairs)),
            "duplicate_instructions": len(instructions) - len(set(instructions)),
            "manually_verified": sum(1 for row in rows if row.get("manually_verified")),
            "verification": sorted({row.get("verification") for row in rows}),
            "licenses": sorted({str(row.get("license")) for row in rows}),
            "unique_commands": len(set(commands)),
            "unique_groups": len(set(groups)),
        }
    def keys(name: str, field: str) -> set:
        return {row[field] for row in tables[name]}

    report["overlaps"] = {}
    for field in ("instruction", "command", "group_id"):
        report["overlaps"][field] = {
            "train_val": len(keys("train", field) & keys("val", field)),
            "train_frozen_test": len(keys("train", field) & keys("frozen_v0.1_test", field)),
            "val_frozen_test": len(keys("val", field) & keys("frozen_v0.1_test", field)),
            "train_nl2bash_test": len(keys("train", field) & keys("nl2bash_test", field)),
        }
    out = ROOT / "metrics" / "dataset_recheck.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"count_match": report["count_match"], "counts": counts, "overlaps": report["overlaps"]}, indent=2))


if __name__ == "__main__":
    main()
