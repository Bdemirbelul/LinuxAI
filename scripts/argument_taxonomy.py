"""Classify free-running validation errors. Commands are not executed."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import make_collate, read_jsonl
from linuxai.evaluate import canon
from linuxai.model import Transformer
from linuxai.native_allocator import install_native_allocator
from linuxai.tokenizer import CommandTokenizer

NUMBER = re.compile(r"-?\d+$")
OPERATORS = {"|", ">", ">>", "<", "2>&1"}


def tokens(command: str) -> list[str]:
    return canon(command).split()


def is_number(token: str) -> bool:
    return bool(NUMBER.fullmatch(token))


def is_flag(token: str) -> bool:
    return token.startswith("-") and not is_number(token) and token not in OPERATORS


def is_path(token: str) -> bool:
    return "/" in token or token.startswith("./") or token.startswith("~/")


def basename(token: str) -> str:
    return token.rstrip("/").split("/")[-1]


def classify(gold: str, prediction: str) -> dict:
    gold_tokens = tokens(gold)
    pred_tokens = tokens(prediction)
    exact = gold_tokens == pred_tokens
    gold_flags = [token for token in gold_tokens if is_flag(token)]
    pred_flags = [token for token in pred_tokens if is_flag(token)]
    gold_ops = [token for token in gold_tokens if token in OPERATORS]
    pred_ops = [token for token in pred_tokens if token in OPERATORS]
    gold_paths = [token for token in gold_tokens if is_path(token)]
    pred_paths = [token for token in pred_tokens if is_path(token)]
    gold_numbers = [token for token in gold_tokens if is_number(token)]
    pred_numbers = [token for token in pred_tokens if is_number(token)]
    gold_args = [token for token in gold_tokens[1:] if not is_flag(token) and token not in OPERATORS]
    pred_args = [token for token in pred_tokens[1:] if not is_flag(token) and token not in OPERATORS]
    labels = []
    if not exact:
        if (gold_tokens[:1] != pred_tokens[:1]) or not pred_tokens:
            labels.append("incorrect_command_name")
        if pred_tokens and gold_tokens[: len(pred_tokens)] == pred_tokens and len(pred_tokens) < len(gold_tokens):
            labels.append("premature_eos")
        if any(pred_tokens[i] == pred_tokens[i + 1] for i in range(len(pred_tokens) - 1)):
            labels.append("repeated_tokens")
        if gold_ops != pred_ops:
            labels.append("incorrect_shell_operators")
        if set(pred_flags) - set(gold_flags):
            labels.append("incorrect_flags")
        if set(gold_flags) - set(pred_flags):
            labels.append("missing_flags")
        if gold_paths != pred_paths:
            if [basename(token) for token in gold_paths] != [basename(token) for token in pred_paths] and [
                token.rsplit("/", 1)[0] if "/" in token else token for token in gold_paths
            ] == [token.rsplit("/", 1)[0] if "/" in token else token for token in pred_paths]:
                labels.append("incorrect_filenames")
            else:
                labels.append("incorrect_paths")
        if gold_numbers != pred_numbers:
            labels.append("incorrect_numeric_values")
        if sorted(gold_args) == sorted(pred_args) and gold_args != pred_args:
            labels.append("incorrect_argument_ordering")
        if Counter(gold_args) - Counter(pred_args):
            labels.append("missing_arguments")
        if Counter(pred_args) - Counter(gold_args):
            labels.append("extra_arguments")
        if not labels:
            labels.append("other")
    priority = [
        "incorrect_command_name",
        "premature_eos",
        "repeated_tokens",
        "incorrect_shell_operators",
        "incorrect_flags",
        "missing_flags",
        "incorrect_filenames",
        "incorrect_paths",
        "incorrect_numeric_values",
        "incorrect_argument_ordering",
        "missing_arguments",
        "extra_arguments",
        "other",
    ]
    primary = next((label for label in priority if label in labels), "exact")
    return {"exact": exact, "labels": labels, "primary": primary}


def copy_stats(instruction: str, gold: str, prediction: str) -> dict:
    instruction_tokens = set(tokens(instruction))
    pred = set(tokens(prediction))
    copied = missed = 0
    by_kind = {"path": [0, 0], "filename": [0, 0], "number": [0, 0]}
    for token in tokens(gold):
        kind = "path" if is_path(token) else "number" if is_number(token) else "filename" if "." in basename(token) else ""
        if token not in instruction_tokens or not kind:
            continue
        hit = token in pred
        copied += int(hit)
        missed += int(not hit)
        by_kind[kind][0] += int(hit)
        by_kind[kind][1] += int(not hit)
    return {"copied": copied, "missed": missed, "by_kind": by_kind}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sprint4_a/best.pt"))
    parser.add_argument("--split", type=Path, default=Path("data/v2/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("metrics/sprint5_argument_taxonomy.json"))
    parser.add_argument("--predictions", type=Path, default=Path("metrics/sprint5_val_predictions.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    install_native_allocator()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer = CommandTokenizer.load(checkpoint.get("tokenizer_path", "data/v2/tokenizer.json"))
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = Transformer(config).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    model.set_ops(NativeCudaOps())
    rows = read_jsonl(args.split)
    collate = make_collate(tokenizer.pad_id)
    encoded = [torch.tensor(tokenizer.encode(row["instruction"], config.max_len), dtype=torch.long) for row in rows]
    predictions = []
    for start in range(0, len(rows), args.batch_size):
        source = collate([(item, item) for item in encoded[start : start + args.batch_size]])[0].cuda()
        output = model.generate(source, max_len=config.max_len)
        predictions.extend(tokenizer.decode(row_ids) for row_ids in output.tolist())
    primary = Counter()
    multi = Counter()
    copy_copied = copy_missed = 0
    kind_hits = Counter()
    kind_misses = Counter()
    failures = 0
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions.open("w", encoding="utf-8") as handle:
        for row, prediction in zip(rows, predictions):
            result = classify(row["command"], prediction)
            stats = copy_stats(row["instruction"], row["command"], prediction)
            if not result["exact"]:
                failures += 1
                primary[result["primary"]] += 1
                for label in result["labels"]:
                    multi[label] += 1
                copy_copied += stats["copied"]
                copy_missed += stats["missed"]
                for kind, (hit, miss) in stats["by_kind"].items():
                    kind_hits[kind] += hit
                    kind_misses[kind] += miss
            handle.write(json.dumps({"id": row["id"], "target": row["command"], "prediction": prediction, **result}, ensure_ascii=False) + "\n")
    report = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "rows": len(rows),
        "exact": len(rows) - failures,
        "failures": failures,
        "failure_rate": failures / max(len(rows), 1),
        "primary": dict(primary),
        "multi_label": dict(multi),
        "copy_on_failures": {
            "input_specific_tokens_copied": copy_copied,
            "input_specific_tokens_missed": copy_missed,
            "copied_rate": copy_copied / max(copy_copied + copy_missed, 1),
            "hits_by_kind": dict(kind_hits),
            "misses_by_kind": dict(kind_misses),
        },
        "executed": False,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
