"""Generate 20,000 natural-language-to-command examples with a leakage-safe split.

Paraphrases of one command stay in the same split. The byte-level tokenizer is
trained later, and only on the training file this script writes.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from linuxai.builders import BUILDERS
from linuxai.paths import DATA_DIR
from linuxai.phrasing import DESC, FRAMES
from linuxai.validate import ALLOWED_TOOLS, validate_command

TARGET_EXAMPLES = 20_000
PARAPHRASES = 4
SEED = 42

QUOTAS = {
    "ls": 220,
    "find": 420,
    "grep": 360,
    "awk": 260,
    "sed": 260,
    "sort": 180,
    "head": 140,
    "tail_end": 100,
    "tail_start": 40,
    "wc": 180,
    "chmod": 260,
    "du": 180,
    "df": 100,
    "ps": 180,
    "free": 80,
    "pipe_ps_grep": 100,
    "pipe_ls_grep": 70,
    "pipe_ls_head": 50,
    "pipe_ls_awk": 60,
    "pipe_find_wc": 80,
    "pipe_find_head": 60,
    "pipe_grep_wc": 70,
    "pipe_grep_head": 50,
    "pipe_grep_sed": 60,
    "pipe_grep_awk": 60,
    "pipe_du_sort": 50,
    "pipe_df_grep": 40,
    "pipe_sort_head": 50,
    "pipe_tail_grep": 40,
    "pipe_awk_sort": 40,
    "pipe_ls_wc": 20,
    "pipe3_ps_grep_head": 70,
    "pipe3_find_grep_head": 50,
    "pipe3_grep_sed_head": 50,
    "pipe3_du_sort_tail": 50,
    "pipe3_ls_grep_wc": 40,
    "pipe3_grep_awk_head": 40,
    "pipe3_sort_head_wc": 40,
    "pipe3_tail_grep_wc": 40,
    "pipe3_ps_awk_head": 40,
    "redirect_out": 160,
    "redirect_append": 120,
    "redirect_in": 120,
    "redirect_err": 80,
    "redirect_both": 80,
    "redirect_pipe": 160,
}


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _fill(frame: str, desc_template: str, slots: dict[str, str]) -> str:
    return _normalize(frame.format(desc=_normalize(desc_template.format(**slots))))


def _pick(rng: random.Random, frames: list[str], desc_templates: list[str], slots: dict[str, str], count: int, used: set[str]) -> list[str]:
    options = [(frame, desc) for frame in frames for desc in desc_templates]
    rng.shuffle(options)
    chosen: list[str] = []
    local: set[str] = set()
    for frame, desc_template in options:
        text = _fill(frame, desc_template, slots)
        if text in local or text in used:
            continue
        local.add(text)
        used.add(text)
        chosen.append(text)
        if len(chosen) == count:
            return chosen
    raise RuntimeError(f"found {len(chosen)} unique instructions, needed {count}")


def sample_groups(seed: int = SEED) -> list[dict]:
    if set(QUOTAS) != set(BUILDERS):
        raise RuntimeError(f"quota/builder mismatch: {set(QUOTAS) ^ set(BUILDERS)}")
    if sum(QUOTAS.values()) * PARAPHRASES != TARGET_EXAMPLES:
        raise RuntimeError("quotas do not add up to 20,000 examples")
    rng = random.Random(seed)
    seen: set[str] = set()
    groups: list[dict] = []
    for category, quota in QUOTAS.items():
        found: dict[str, dict] = {}
        attempts = 0
        limit = max(20_000, quota * 300)
        while len(found) < quota and attempts < limit:
            attempts += 1
            item = BUILDERS[category](rng)
            command = item["command"]
            if command in seen or command in found:
                continue
            if item["category"] != category:
                raise RuntimeError(f"{category} builder returned {item['category']}")
            found[command] = item
        if len(found) < quota:
            raise RuntimeError(f"{category}: produced {len(found)} unique commands, needed {quota} ({attempts} attempts)")
        picked = list(found.values())
        rng.shuffle(picked)
        for item in picked[:quota]:
            seen.add(item["command"])
            groups.append(item)
        print(f"  {category}: {quota} unique commands ({attempts} attempts)", flush=True)
    return groups


def split_groups(groups: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """Stratified 80/10/10 split. Whole command groups stay together."""
    by_category: dict[str, list[dict]] = defaultdict(list)
    for group in groups:
        by_category[group["category"]].append(group)
    rng = random.Random(seed + 1)
    splits = {"train": [], "val": [], "test": []}
    for category in sorted(by_category):
        items = by_category[category][:]
        rng.shuffle(items)
        count = len(items)
        n_train = int(count * 0.8)
        n_val = int(count * 0.1)
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])
    return splits


def _desc_banks(kind: str) -> tuple[list[str], list[str]]:
    if kind in {"pipe", "redirect"}:
        return ["{desc}"], ["{desc}"]
    spec = DESC[kind]
    return list(spec["train"]), list(spec["heldout"])


def expand_examples(splits: dict[str, list[dict]], seed: int = SEED) -> list[dict]:
    rng = random.Random(seed + 2)
    used: set[str] = set()
    examples: list[dict] = []
    for split_name in ("train", "val", "test"):
        groups = sorted(splits[split_name], key=lambda item: item["command"])
        for group in groups:
            train_desc, held_desc = _desc_banks(group["kind"])
            if split_name == "test":
                familiar = _pick(rng, FRAMES["train"], train_desc, group["slots"], 2, used)
                heldout = _pick(rng, FRAMES["heldout"], held_desc, group["slots"], 2, used)
                chosen = [(text, False) for text in familiar] + [(text, True) for text in heldout]
            else:
                texts = _pick(rng, FRAMES["train"], train_desc, group["slots"], PARAPHRASES, used)
                chosen = [(text, False) for text in texts]
            group_id = hashlib.sha256(group["command"].encode("utf-8")).hexdigest()[:16]
            for index, (instruction, held) in enumerate(chosen):
                examples.append(
                    {
                        "id": f"{group_id}-{index}",
                        "group_id": group_id,
                        "split": split_name,
                        "instruction": instruction,
                        "command": group["command"],
                        "category": group["category"],
                        "kind": group["kind"],
                        "tools": group["tools"],
                        "composition": group["composition"],
                        "held_out_instruction": held,
                    }
                )
    return examples


def assert_dataset(examples: list[dict]) -> dict:
    if len(examples) != TARGET_EXAMPLES:
        raise AssertionError(f"expected {TARGET_EXAMPLES} examples, found {len(examples)}")
    by_split: dict[str, list[dict]] = defaultdict(list)
    instructions: dict[str, str] = {}
    for row in examples:
        by_split[row["split"]].append(row)
        ok, reason = validate_command(row["command"])
        if not ok:
            raise AssertionError(f"invalid command {row['command']!r}: {reason}")
        previous = instructions.get(row["instruction"])
        if previous is not None and previous != row["command"]:
            raise AssertionError(f"instruction maps to two commands: {row['instruction']}")
        instructions[row["instruction"]] = row["command"]
    if set(by_split) != {"train", "val", "test"}:
        raise AssertionError(f"unexpected splits: {set(by_split)}")
    command_sets = {name: {row["command"] for row in rows} for name, rows in by_split.items()}
    instruction_sets = {name: {row["instruction"] for row in rows} for name, rows in by_split.items()}
    group_sets = {name: {row["group_id"] for row in rows} for name, rows in by_split.items()}
    names = ["train", "val", "test"]
    for left in range(3):
        for right in range(left + 1, 3):
            a, b = names[left], names[right]
            if not command_sets[a].isdisjoint(command_sets[b]):
                raise AssertionError(f"command leakage between {a} and {b}")
            if not instruction_sets[a].isdisjoint(instruction_sets[b]):
                raise AssertionError(f"instruction leakage between {a} and {b}")
            if not group_sets[a].isdisjoint(group_sets[b]):
                raise AssertionError(f"group leakage between {a} and {b}")
    for name, rows in by_split.items():
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            grouped[row["group_id"]].append(row)
        for group_id, members in grouped.items():
            if len(members) != PARAPHRASES:
                raise AssertionError(f"{name} group {group_id} has {len(members)} paraphrases")
            commands = {member["command"] for member in members}
            if len(commands) != 1:
                raise AssertionError(f"group {group_id} mixes commands")
        tools = {tool for row in rows for tool in row["tools"]}
        if not ALLOWED_TOOLS <= tools:
            raise AssertionError(f"{name} is missing tools: {ALLOWED_TOOLS - tools}")
        if name != "test" and any(row["held_out_instruction"] for row in rows):
            raise AssertionError(f"held-out phrasing leaked into {name}")
    if not any(row["held_out_instruction"] for row in by_split["test"]):
        raise AssertionError("test split has no held-out instructions")
    held = sum(1 for row in by_split["test"] if row["held_out_instruction"])
    if held * 2 != len(by_split["test"]):
        raise AssertionError(f"expected half of test to be held-out phrasing, found {held}/{len(by_split['test'])}")
    return {
        "examples": len(examples),
        "groups": len({row["group_id"] for row in examples}),
        "split_examples": {name: len(rows) for name, rows in by_split.items()},
        "split_groups": {name: len(group_sets[name]) for name in names},
        "held_out_instructions": held,
        "categories": dict(Counter(row["category"] for row in examples)),
        "compositions": dict(Counter(row["composition"] for row in examples)),
        "tools": sorted(ALLOWED_TOOLS),
    }


def write_dataset(examples: list[dict], data_dir: Path = DATA_DIR) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    report = assert_dataset(examples)
    for split in ("train", "val", "test"):
        rows = [row for row in examples if row["split"] == split]
        rows.sort(key=lambda row: (row["group_id"], row["id"]))
        path = data_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        report[f"{split}_path"] = str(path)
    manifest = {"seed": SEED, "paraphrases_per_command": PARAPHRASES, "leakage_check": "passed", **report}
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    print("Sampling command groups...", flush=True)
    groups = sample_groups(SEED)
    print(f"Splitting {len(groups)} command groups", flush=True)
    splits = split_groups(groups, SEED)
    print("Writing paraphrases...", flush=True)
    examples = expand_examples(splits, SEED)
    manifest = write_dataset(examples, DATA_DIR)
    print(json.dumps({key: manifest[key] for key in ("examples", "groups", "split_examples", "held_out_instructions")}, indent=2))


if __name__ == "__main__":
    main()
