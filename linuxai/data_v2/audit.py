"""Measure the frozen v0.1 dataset. This does not modify it."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from linuxai.phrasing import DESC, FRAMES
from linuxai.paths import DATA_DIR, METRICS_DIR

NUMBER_RE = re.compile(r"(?:-n|--lines)(?:\s+|=)(\d+)")
REDIRECT_RE = re.compile(r"/tmp/linuxai-out/(\S+)")
PATH_RE = re.compile(r"(?:(?:~|/|\./)[A-Za-z0-9_./~*?\-\[\]]+)")


def audit_v0() -> dict:
    rows = []
    for split in ("train", "val", "test"):
        with (DATA_DIR / f"{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    commands = {name: {row["command"] for row in items} for name, items in by_split.items()}
    instructions = {name: {row["instruction"] for row in items} for name, items in by_split.items()}
    groups = {name: {row["group_id"] for row in items} for name, items in by_split.items()}
    pair_counts = Counter((row["instruction"], row["command"]) for row in rows)
    instruction_counts = Counter(row["instruction"] for row in rows)
    paraphrases = Counter(row["command"] for row in rows)
    frames = Counter()
    heldout_frames = Counter()
    heldout_prefixes = [frame.split("{desc}")[0] for frame in FRAMES["heldout"]]
    for row in rows:
        frame = _match_frame(row["instruction"])
        frames[f"{row['split']}:{frame}"] += 1
        if any(prefix and row["instruction"].startswith(prefix) for prefix in heldout_prefixes):
            heldout_frames[row["split"]] += 1
    skeletons: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        skeletons[_skeleton(row["command"])].add(row["command"])
    shared = [len(values) for values in skeletons.values() if len(values) > 1]
    head_numbers = {name: set() for name in by_split}
    redirect_names = {name: set() for name in by_split}
    for row in rows:
        for stage in row["command"].split("|"):
            command = stage.strip()
            utility = command.split(" ", 1)[0]
            if utility in {"head", "tail"}:
                head_numbers[row["split"]].update(NUMBER_RE.findall(command))
        redirect_names[row["split"]].update(token.rstrip("'\"") for token in REDIRECT_RE.findall(row["command"]))
    eval_path = METRICS_DIR / "eval.json"
    evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    samples = evaluation.get("samples", [])
    familiar_miss = next((item for item in samples if not item.get("held_out_instruction") and not item.get("exact_match")), None)
    heldout_miss = next((item for item in samples if item.get("held_out_instruction") and not item.get("exact_match")), None)
    return {
        "generator": [
            "linuxai/generate.py",
            "linuxai/builders.py",
            "linuxai/phrasing.py",
            "linuxai/validate.py",
        ],
        "examples": len(rows),
        "unique_commands": len({row["command"] for row in rows}),
        "unique_instructions": len(instruction_counts),
        "duplicate_pairs": sum(count - 1 for count in pair_counts.values() if count > 1),
        "duplicate_instructions": sum(count - 1 for count in instruction_counts.values() if count > 1),
        "paraphrase_sizes": dict(Counter(paraphrases.values())),
        "split_examples": {name: len(items) for name, items in by_split.items()},
        "split_commands": {name: len(values) for name, values in commands.items()},
        "command_overlap": {
            "train_val": len(commands["train"] & commands["val"]),
            "train_test": len(commands["train"] & commands["test"]),
            "val_test": len(commands["val"] & commands["test"]),
        },
        "instruction_overlap": {
            "train_val": len(instructions["train"] & instructions["val"]),
            "train_test": len(instructions["train"] & instructions["test"]),
            "val_test": len(instructions["val"] & instructions["test"]),
        },
        "group_overlap": {
            "train_val": len(groups["train"] & groups["val"]),
            "train_test": len(groups["train"] & groups["test"]),
            "val_test": len(groups["val"] & groups["test"]),
        },
        "categories": dict(Counter(row["category"] for row in rows)),
        "compositions": dict(Counter(row["composition"] for row in rows)),
        "frame_templates": len(FRAMES["train"]) + len(FRAMES["heldout"]),
        "train_frames": len(FRAMES["train"]),
        "heldout_frames": len(FRAMES["heldout"]),
        "description_templates": sum(len(spec["train"]) + len(spec["heldout"]) for spec in DESC.values()),
        "description_kinds": len(DESC),
        "heldout_frame_examples": dict(heldout_frames),
        "frame_assignment": dict(frames),
        "command_skeletons": len(skeletons),
        "skeletons_with_multiple_commands": len(shared),
        "largest_skeleton": max(shared) if shared else 0,
        "head_tail_numbers": {name: sorted(values, key=int) for name, values in head_numbers.items()},
        "redirect_names": {name: len(values) for name, values in redirect_names.items()},
        "redirect_names_shared_with_train": {
            "val": len(redirect_names["val"] & redirect_names["train"]),
            "test": len(redirect_names["test"] & redirect_names["train"]),
        },
        "evaluation": {
            "exact_match": evaluation.get("exact_match"),
            "exact_match_count": evaluation.get("exact_match_count"),
            "examples": evaluation.get("examples"),
            "familiar_instruction_exact_match": evaluation.get("familiar_instruction_exact_match"),
            "familiar_instruction_examples": evaluation.get("familiar_instruction_examples"),
            "held_out_instruction_exact_match": evaluation.get("held_out_instruction_exact_match"),
            "held_out_instruction_examples": evaluation.get("held_out_instruction_examples"),
            "syntax_valid": evaluation.get("syntax_valid"),
            "familiar_miss": _sample(familiar_miss),
            "heldout_miss": _sample(heldout_miss),
        },
    }


def _match_frame(instruction: str) -> str:
    best = ("{desc}", 0)
    for group in ("train", "heldout"):
        for frame in FRAMES[group]:
            prefix, suffix = frame.split("{desc}")
            suffix = suffix.strip()
            score = 0
            if prefix and instruction.startswith(prefix) and (not suffix or instruction.endswith(suffix)):
                score = len(prefix)
            elif not prefix and suffix and instruction.endswith(suffix):
                score = len(suffix)
            if score > best[1]:
                best = (frame, score)
    return best[0]


def _skeleton(command: str) -> str:
    text = REDIRECT_RE.sub("<OUT>", command)
    text = PATH_RE.sub("<PATH>", text)
    text = re.sub(r"\b\d+\b", "<N>", text)
    return text


def _sample(item: dict | None) -> dict | None:
    if not item:
        return None
    return {
        "instruction": item.get("instruction"),
        "target": item.get("target"),
        "prediction": item.get("prediction"),
        "category": item.get("category"),
    }
