"""Write a versioned train augmentation. Original splits are read and left unchanged."""

from __future__ import annotations

import json
from pathlib import Path

from linuxai.augment import augment_row
from linuxai.dataset import read_jsonl
from linuxai.evaluate import canon

TRAIN = Path("data/v2/train.jsonl")
GUARDS = (Path("data/v2/val.jsonl"), Path("data/v2/nl2bash_dev.jsonl"), Path("data/v2/nl2bash_test.jsonl"), Path("data/v2/frozen_v0.1_test.jsonl"), Path("data/test.jsonl"))
OUT = Path("data/v2/augmented/v1/train.jsonl")
MANIFEST = Path("data/v2/augmented/v1/manifest.json")


def main() -> None:
    train = read_jsonl(TRAIN)
    blocked_instructions = {canon(row["instruction"]) for row in train}
    other_split_commands = set()
    for path in GUARDS:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            blocked_instructions.add(canon(row["instruction"]))
            other_split_commands.add(canon(row["command"]))
    kept = []
    dropped_split = 0
    for row in train:
        if not str(row.get("source", "")).startswith("synthetic"):
            continue
        for variant in augment_row(row, "v1"):
            if canon(variant["instruction"]) in blocked_instructions or canon(variant["command"]) in other_split_commands:
                dropped_split += 1
                continue
            blocked_instructions.add(canon(variant["instruction"]))
            kept.append(variant)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    manifest = {
        "version": "v1",
        "source": str(TRAIN),
        "output": str(OUT),
        "rows": len(kept),
        "dropped_split_collisions": dropped_split,
        "kinds": {kind: sum(1 for row in kept if row["augmentation"] == kind) for kind in ("hash", "number", "paraphrase")},
        "originals_modified": False,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
