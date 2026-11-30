import json
from pathlib import Path

import pytest

from linuxai.generate import split_groups
from linuxai.paths import DATA_DIR
from linuxai.validate import ALLOWED_TOOLS, validate_command

ROOT = Path(__file__).resolve().parents[1]


def test_split_groups_do_not_overlap():
    groups = [
        {"category": "ls", "command": f"ls /tmp/dir-{index}", "kind": "ls", "slots": {}, "tools": ["ls"], "composition": "single"}
        for index in range(30)
    ]
    splits = split_groups(groups, seed=7)
    commands = [{item["command"] for item in splits[name]} for name in ("train", "val", "test")]
    assert commands[0].isdisjoint(commands[1])
    assert commands[0].isdisjoint(commands[2])
    assert commands[1].isdisjoint(commands[2])
    assert sum(len(items) for items in commands) == 30


@pytest.mark.skipif(not (DATA_DIR / "manifest.json").exists(), reason="dataset has not been generated")
def test_generated_dataset_has_no_leakage():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["examples"] == 20_000
    assert manifest["leakage_check"] == "passed"
    rows = []
    by_split = {}
    for split in ("train", "val", "test"):
        split_rows = []
        with (DATA_DIR / f"{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                assert row["split"] == split
                ok, reason = validate_command(row["command"])
                assert ok, reason
                split_rows.append(row)
        by_split[split] = split_rows
        rows.extend(split_rows)
    assert len(rows) == 20_000
    commands = [{row["command"] for row in by_split[name]} for name in ("train", "val", "test")]
    instructions = [{row["instruction"] for row in by_split[name]} for name in ("train", "val", "test")]
    groups = [{row["group_id"] for row in by_split[name]} for name in ("train", "val", "test")]
    for left in range(3):
        for right in range(left + 1, 3):
            assert commands[left].isdisjoint(commands[right])
            assert instructions[left].isdisjoint(instructions[right])
            assert groups[left].isdisjoint(groups[right])
    assert all(not row["held_out_instruction"] for row in by_split["train"])
    assert all(not row["held_out_instruction"] for row in by_split["val"])
    assert any(row["held_out_instruction"] for row in by_split["test"])
    for split_rows in by_split.values():
        tools = {tool for row in split_rows for tool in row["tools"]}
        assert ALLOWED_TOOLS <= tools
    mapping = {}
    for row in rows:
        previous = mapping.get(row["instruction"])
        assert previous is None or previous == row["command"]
        mapping[row["instruction"]] = row["command"]


@pytest.mark.skipif(not (DATA_DIR / "tokenizer_meta.json").exists(), reason="tokenizer has not been trained")
def test_tokenizer_trained_only_on_train_split():
    meta = json.loads((DATA_DIR / "tokenizer_meta.json").read_text(encoding="utf-8"))
    assert meta["trained_on"] == "train.jsonl"
    assert meta["pretrained_merges"] is False
    assert meta["texts_exceeding_max_len"] == 0
    from linuxai.tokenizer import CommandTokenizer

    tokenizer = CommandTokenizer.load(DATA_DIR / "tokenizer.json")
    train_bytes = (DATA_DIR / "train.jsonl").read_bytes()
    import hashlib

    assert meta["trained_on_sha256"] == hashlib.sha256(train_bytes).hexdigest()
    with (DATA_DIR / "val.jsonl").open(encoding="utf-8") as handle:
        sample = json.loads(handle.readline())
    assert tokenizer.decode(tokenizer.encode(sample["command"], 128)) == sample["command"]
    assert tokenizer.decode(tokenizer.encode(sample["instruction"], 128)) == sample["instruction"]
