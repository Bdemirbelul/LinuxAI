"""Load the source corpora used to build dataset v2.

Readers only parse text. They do not run shell commands.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from linuxai.builders import BUILDERS
from linuxai.data_v2.checks import normalize_command, normalize_instruction
from linuxai.generate import QUOTAS, _desc_banks, _pick
from linuxai.paths import DATA_DIR, ROOT
from linuxai.phrasing import FRAMES

SOURCES = ROOT / "data" / "sources"
PLACEHOLDER_RE = re.compile(r"\{\{([^{}]*)\}\}")
EXAMPLE_RE = re.compile(r"^- (.+):\n+`([^`]+)`", re.MULTILINE)
PATHS = [
    "/home/alice/notes.txt",
    "/home/bob/docs/report.txt",
    "/tmp/names.txt",
    "/var/log/syslog",
    "/opt/app/logs/app.log",
    "./src/main.py",
    "notes.txt",
    "/srv/data/events.csv",
    "/home/carol/reports/q3.csv",
    "/tmp/linuxai-out/part-07.txt",
]
NUMBERS = ["1", "2", "3", "4", "7", "8", "12", "15", "24", "25", "30", "42", "64", "75", "128", "256", "500", "1000", "1024", "2048", "4096"]
PATTERNS = ["ERROR", "TODO", "FIXME", "timeout", "404", "failed", "WARN"]
EXTRA_COUNTS = ["1", "2", "3", "4", "7", "8", "12", "15", "24", "25", "30", "42", "64", "75", "128", "256", "500", "1000", "1024", "2048", "4096"]
EXTRA_DIRS = ["/home/carol", "/home/carol/reports", "/tmp/work", "/opt/app/cache", "/srv/data/q3", "./build", "~/notes"]
EXTRA_FILES = [
    "/home/carol/reports/q3.csv",
    "/tmp/work/input.txt",
    "/opt/app/cache/trace.log",
    "/srv/data/q3/events.csv",
    "./build/output.txt",
    "q3.csv",
    "trace.log",
]
EXTRA_PIDS = ["42", "1000", "2048", "4096", "8192", "65535"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_nl2bash() -> tuple[list[dict], dict]:
    raw_nl = (SOURCES / "nl2bash" / "all.nl").read_text(encoding="utf-8").splitlines()
    raw_cm = (SOURCES / "nl2bash" / "all.cm").read_text(encoding="utf-8").splitlines()
    raw_pairs = set(zip(raw_nl, raw_cm))
    rows: list[dict] = []
    missing = 0
    per_split: dict[str, int] = {}
    raw_commands: dict[str, set[str]] = {name: set() for name in ("train", "dev", "test")}
    raw_texts: dict[str, set[str]] = {name: set() for name in ("train", "dev", "test")}
    for split, filename in (("train", "train.json"), ("dev", "dev.json"), ("test", "test.json")):
        payload = json.loads((SOURCES / "nl2bash-split" / "nl2bash" / filename).read_text(encoding="utf-8"))
        per_split[split] = len(payload)
        for index, item in enumerate(payload):
            nl = item["nl"]
            bash = item["bash"]
            if (nl, bash) not in raw_pairs:
                missing += 1
                continue
            raw_commands[split].add(bash)
            raw_texts[split].add(nl)
            rows.append(_row(
                instruction=normalize_instruction(nl),
                command=normalize_command(bash),
                command_original=bash,
                source="nl2bash",
                source_id=f"{split}:{index}",
                source_split=split,
                license="MIT",
                url="https://github.com/TellinaTool/nl2bash/tree/master/data/bash",
                origin="human",
                category="",
                kind="nl2bash",
                template_id="nl2bash",
                held_out_instruction=False,
            ))
    commands: dict[str, set[str]] = {name: set() for name in ("train", "dev", "test")}
    texts: dict[str, set[str]] = {name: set() for name in ("train", "dev", "test")}
    for row in rows:
        commands[row["source_split"]].add(row["command"])
        texts[row["source_split"]].add(row["instruction"])
    stats = {
        "raw_lines": len(raw_nl),
        "raw_unique_pairs": len(raw_pairs),
        "raw_nl_sha256": file_sha256(SOURCES / "nl2bash" / "all.nl"),
        "raw_cm_sha256": file_sha256(SOURCES / "nl2bash" / "all.cm"),
        "split_counts": per_split,
        "pairs_loaded": len(rows),
        "pairs_missing_from_raw_corpus": missing,
        "raw_unique_nl": {name: len(values) for name, values in raw_texts.items()},
        "raw_unique_command": {name: len(values) for name, values in raw_commands.items()},
        "raw_command_overlap": {
            "train_dev": len(raw_commands["train"] & raw_commands["dev"]),
            "train_test": len(raw_commands["train"] & raw_commands["test"]),
            "dev_test": len(raw_commands["dev"] & raw_commands["test"]),
        },
        "raw_instruction_overlap": {
            "train_dev": len(raw_texts["train"] & raw_texts["dev"]),
            "train_test": len(raw_texts["train"] & raw_texts["test"]),
            "dev_test": len(raw_texts["dev"] & raw_texts["test"]),
        },
        "unique_nl": {name: len(values) for name, values in texts.items()},
        "unique_command": {name: len(values) for name, values in commands.items()},
        "command_overlap": {
            "train_dev": len(commands["train"] & commands["dev"]),
            "train_test": len(commands["train"] & commands["test"]),
            "dev_test": len(commands["dev"] & commands["test"]),
        },
        "instruction_overlap": {
            "train_dev": len(texts["train"] & texts["dev"]),
            "train_test": len(texts["train"] & texts["test"]),
            "dev_test": len(texts["dev"] & texts["test"]),
        },
        "mirror": "https://www.dropbox.com/s/wy7uahzbir7lrq1/nl2bash.zip?dl=1",
        "mirror_via": "https://huggingface.co/datasets/jiacheng-ye/nl2bash",
    }
    return rows, stats


def load_tldr() -> tuple[list[dict], dict]:
    pages = []
    for folder in ("common", "linux"):
        directory = SOURCES / "tldr" / "pages" / folder
        pages.extend(sorted(directory.glob("*.md")))
    rows: list[dict] = []
    parsed = 0
    unresolved = 0
    for page in pages:
        text = page.read_text(encoding="utf-8")
        relative = page.relative_to(SOURCES / "tldr").as_posix()
        for match in EXAMPLE_RE.finditer(text):
            parsed += 1
            description = normalize_instruction(match.group(1))
            original = match.group(2).strip()
            if "\n" in original:
                unresolved += 1
                rows.append(_rejected_shell(description, original, relative, "multiline example"))
                continue
            filled = _fill_placeholders(original, f"{relative}:{description}:{original}")
            if filled is None:
                unresolved += 1
                rows.append(_rejected_shell(description, original, relative, "unresolved placeholder"))
                continue
            rows.append(_row(
                instruction=description,
                command=normalize_command(filled),
                command_original=original,
                source="tldr",
                source_id=relative,
                source_split="unsplit",
                license="CC-BY-4.0",
                url=f"https://github.com/tldr-pages/tldr/blob/main/{relative}",
                origin="documentation",
                category=page.stem,
                kind="tldr",
                template_id=page.stem,
                held_out_instruction=False,
            ))
    stats = {
        "pages": len(pages),
        "examples_parsed": parsed,
        "unresolved_or_multiline": unresolved,
        "rows": len(rows),
        "license": "CC-BY-4.0",
        "url": "https://github.com/tldr-pages/tldr",
    }
    return rows, stats


def load_synthetic_v0() -> list[dict]:
    rows = []
    for split in ("train", "val", "test"):
        with (DATA_DIR / f"{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                if split == "test":
                    continue
                rows.append(_row(
                    instruction=normalize_instruction(item["instruction"]),
                    command=normalize_command(item["command"]),
                    command_original=item["command"],
                    source="synthetic_v0.1",
                    source_id=item["id"],
                    source_split=split,
                    license="project",
                    url="linuxai/generate.py",
                    origin="synthetic",
                    category=item["category"],
                    kind=item["kind"],
                    template_id=f"{item['kind']}:{item['category']}",
                    held_out_instruction=bool(item["held_out_instruction"]),
                    extra={"group_id": item["group_id"], "v0_split": split},
                ))
    return rows


def load_synthetic_v2(blocked_commands: set[str], blocked_instructions: set[str]) -> tuple[list[dict], dict]:
    import linuxai.builders as builders

    saved = (builders.COUNTS, builders.DIRS, builders.FILES, builders.DF_PATHS, builders.PIDS, builders._DU_POOL, builders._DF_POOL, builders._PS_POOL)
    builders.COUNTS = list(dict.fromkeys([*builders.COUNTS, *EXTRA_COUNTS]))
    builders.DIRS = list(dict.fromkeys([*builders.DIRS, *EXTRA_DIRS]))
    builders.FILES = list(dict.fromkeys([*builders.FILES, *EXTRA_FILES]))
    builders.DF_PATHS = list(dict.fromkeys([*builders.DF_PATHS, *EXTRA_DIRS]))
    builders.PIDS = list(dict.fromkeys([*builders.PIDS, *EXTRA_PIDS]))
    builders._DU_POOL = builders._du_pool()
    builders._DF_POOL = builders._df_pool()
    builders._PS_POOL = builders._ps_pool()
    rows: list[dict] = []
    produced = 0
    skipped = 0
    try:
        rng = random.Random(20261130)
        used = set(blocked_instructions)
        seen = set(blocked_commands)
        for category, quota in QUOTAS.items():
            target = max(8, quota // 3)
            found = 0
            attempts = 0
            while found < target and attempts < target * 80:
                attempts += 1
                item = BUILDERS[category](rng)
                command = normalize_command(item["command"])
                if command in seen:
                    skipped += 1
                    continue
                train_desc, _held = _desc_banks(item["kind"])
                try:
                    texts = _pick(rng, FRAMES["train"], train_desc, item["slots"], 4, used)
                except RuntimeError:
                    skipped += 1
                    continue
                seen.add(command)
                found += 1
                produced += 1
                group_id = hashlib.sha256(command.encode("utf-8")).hexdigest()[:16]
                for index, text in enumerate(texts):
                    rows.append(_row(
                        instruction=text,
                        command=command,
                        command_original=item["command"],
                        source="synthetic_v2",
                        source_id=f"{group_id}-{index}",
                        source_split="train",
                        license="project",
                        url="linuxai/data_v2/load.py",
                        origin="synthetic",
                        category=item["category"],
                        kind=item["kind"],
                        template_id=f"{item['kind']}:{item['category']}",
                        held_out_instruction=False,
                        extra={"group_id": group_id},
                    ))
    finally:
        (
            builders.COUNTS,
            builders.DIRS,
            builders.FILES,
            builders.DF_PATHS,
            builders.PIDS,
            builders._DU_POOL,
            builders._DF_POOL,
            builders._PS_POOL,
        ) = saved
    return rows, {"commands": produced, "examples": len(rows), "skipped_collisions": skipped}


def _fill_placeholders(command: str, key: str) -> str | None:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        if "|" in raw:
            first = raw.strip("[]").split("|", 1)[0].strip().strip("[]")
            return first
        if raw.isdigit():
            return raw
        if raw.startswith(("/", "./", "~/")):
            return raw
        tokens = set(re.split(r"[^a-z0-9]+", raw.lower()))
        tokens.discard("")
        if "..." in raw and _has_stem(tokens, ("path", "file", "dir", "directory", "folder")):
            return _pick_value(PATHS, key + raw + "a") + " " + _pick_value(PATHS, key + raw + "b")
        if _has_stem(tokens, ("path", "file", "filename", "dir", "directory", "folder", "source", "dest", "destination", "target")):
            return _pick_value(PATHS, key + raw)
        if _has_stem(tokens, ("pattern", "regex", "string", "text", "query", "search", "expression")):
            return _pick_value(PATTERNS, key + raw)
        if tokens & {"user", "username", "owner", "group"}:
            return "alice"
        if tokens & {"extension", "suffix", "ext"}:
            return "txt"
        if tokens & {"separator", "delimiter"}:
            return ","
        if tokens & {"command", "program"}:
            return "echo hello"
        if "process" in tokens or _has_stem(tokens, ("count", "number", "num", "line", "lines", "byte", "bytes", "size", "port", "pid", "uid", "gid", "value")):
            return _pick_value(NUMBERS, key + raw)
        if tokens == {"n"} or tokens == {"name"}:
            return "notes.txt" if "name" in tokens else _pick_value(NUMBERS, key + raw)
        if " " in raw and re.fullmatch(r"[A-Za-z0-9 ._-]+", raw):
            return "'" + raw.replace("'", "") + "'"
        return "\0"

    filled = PLACEHOLDER_RE.sub(replace, command)
    if "\0" in filled or "{{" in filled:
        return None
    return filled


def _has_stem(tokens: set[str], stems: tuple[str, ...]) -> bool:
    return any(token == stem or token.startswith(stem) for token in tokens for stem in stems)


def _pick_value(options: list[str], key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return options[digest[0] % len(options)]


def _rejected_shell(instruction: str, command: str, relative: str, reason: str) -> dict:
    row = _row(
        instruction=instruction,
        command=command,
        command_original=command,
        source="tldr",
        source_id=relative,
        source_split="unsplit",
        license="CC-BY-4.0",
        url=f"https://github.com/tldr-pages/tldr/blob/main/{relative}",
        origin="documentation",
        category="",
        kind="tldr",
        template_id="",
        held_out_instruction=False,
    )
    row["pre_reject"] = reason
    return row


def _row(
    instruction: str,
    command: str,
    command_original: str,
    source: str,
    source_id: str,
    source_split: str,
    license: str,
    url: str,
    origin: str,
    category: str,
    kind: str,
    template_id: str,
    held_out_instruction: bool,
    extra: dict | None = None,
) -> dict:
    group_id = hashlib.sha256(command.encode("utf-8")).hexdigest()[:16]
    identity = hashlib.sha256(f"{source}\n{source_id}\n{instruction}\n{command}".encode("utf-8")).hexdigest()[:16]
    row = {
        "id": identity,
        "instruction": instruction,
        "command": command,
        "command_original": command_original,
        "source": source,
        "source_id": source_id,
        "source_split": source_split,
        "license": license,
        "url": url,
        "origin": origin,
        "category": category,
        "kind": kind,
        "template_id": template_id,
        "group_id": group_id,
        "held_out_instruction": held_out_instruction,
        "verification": "automatic",
        "manually_verified": False,
    }
    if extra:
        row.update(extra)
    return row
