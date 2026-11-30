import json
from pathlib import Path

import pytest

from linuxai.data_v2.checks import assess, consistent_instruction, normalize_command
from linuxai.data_v2.options import load_option_tables
from linuxai.paths import DATA_DIR, ROOT

V2 = DATA_DIR / "v2"


def test_option_tables_cover_core_utilities():
    tables = load_option_tables()
    assert "-l" in tables["ls"].flags
    assert "-a" in tables["ls"].flags
    assert "-name" in tables["find"].flags
    assert "-size" in tables["find"].flags
    assert "-e" in tables["grep"].flags
    assert "-n" in tables["sed"].flags
    assert "-n" in tables["head"].required_arg


def test_checker_accepts_documented_commands_and_rejects_destructive_ones():
    accepted = [
        "ls -la /tmp",
        "ls -lSR /tmp",
        "head -n 4096 /home/carol/reports/q3.csv",
        "find . -name '*.c' -size +100k",
        "grep -n ERROR /var/log/syslog",
        "echo hello",
        "sort -u notes.txt",
        "ls -l /tmp | head -n 12",
    ]
    for command in accepted:
        result = assess(command)
        assert result.ok, (command, result.reason)
    rejected = {
        "rm -rf /tmp/foo": "rm",
        "find . -delete": "find",
        "chmod 644 /etc/passwd": "system path",
        "sed -i 's/a/b/' notes.txt": "in-place",
        "ls --not-a-real-flag /tmp": "unknown option",
        "sudo ls": "sudo",
        "find . -exec echo {} \\;": "find",
    }
    for command, needle in rejected.items():
        result = assess(command)
        assert not result.ok, command
        assert needle in result.reason


def test_closed_grammar_commands_stay_automatic():
    result = assess("head -n 10 /tmp/names.txt")
    assert result.ok
    assert result.argument_check == "closed_grammar"


def test_normalization_collapses_space_outside_quotes():
    assert normalize_command("ls    -l   /tmp") == "ls -l /tmp"
    assert normalize_command("echo 'a  b'") == "echo 'a  b'"


def test_head_count_consistency_is_checked_when_both_sides_have_a_number():
    assert consistent_instruction("show the first 10 lines", "head -n 10 /tmp/a.txt")[0]
    assert not consistent_instruction("show the first 10 lines", "head -n 200 /tmp/a.txt")[0]
    assert consistent_instruction("show the opening lines", "head -n 10 /tmp/a.txt")[0]


def _rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@pytest.mark.skipif(not (V2 / "manifest.json").exists(), reason="dataset v2 has not been built")
def test_v2_preserves_frozen_test_and_blocks_leakage():
    manifest = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))
    frozen = (V2 / "frozen_v0.1_test.jsonl").read_bytes()
    assert frozen == (DATA_DIR / "test.jsonl").read_bytes()
    assert manifest["tellina"]["independent_examples_imported"] == 0
    train = _rows(V2 / "train.jsonl")
    val = _rows(V2 / "val.jsonl")
    dev = _rows(V2 / "nl2bash_dev.jsonl")
    test = _rows(V2 / "nl2bash_test.jsonl")
    frozen_rows = _rows(V2 / "frozen_v0.1_test.jsonl")
    official = ROOT / "data" / "sources" / "nl2bash-split" / "nl2bash"
    blocked_commands = {row["command"] for row in frozen_rows}
    blocked_instructions = {row["instruction"] for row in frozen_rows}
    for name in ("dev.json", "test.json"):
        for item in json.loads((official / name).read_text(encoding="utf-8")):
            blocked_commands.add(normalize_command(item["bash"]))
            blocked_instructions.add(" ".join(item["nl"].split()))
    train_commands = {row["command"] for row in train}
    train_instructions = {row["instruction"] for row in train}
    assert train_commands.isdisjoint(blocked_commands)
    assert train_instructions.isdisjoint(blocked_instructions)
    assert train_commands.isdisjoint({row["command"] for row in val})
    pairs = [(row["instruction"], row["command"]) for row in train]
    assert len(pairs) == len(set(pairs))
    assert all(row["manually_verified"] is False for row in train + val + dev + test)
    assert all(row["verification"] == "automatic" for row in train + val + dev + test)
    for row in train + val + dev + test:
        result = assess(row["command"])
        assert result.ok, (row["command"], result.reason)
    preserved = manifest["preserved_sha256"]
    for relative, digest in preserved.items():
        assert _sha256(ROOT / relative) == digest


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
