"""Nearest-instruction baseline. Commands are not executed.

The score is token Jaccard on the instruction, with the same tie break as
scripts/eval_native_checkpoint.py: the earliest training row that reaches the
maximum score. Holdouts require --allow-holdout.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from linuxai.evaluate import canon
from linuxai.validate import validate_command

HOLDOUTS = {
    Path("data/test.jsonl").resolve(),
    Path("data/v2/nl2bash_test.jsonl").resolve(),
    Path("data/v2/frozen_v0.1_test.jsonl").resolve(),
}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def parts(command: str) -> tuple[str, set[str], list[str]]:
    tokens = canon(command).split()
    if not tokens:
        return "", set(), []
    return tokens[0], {token for token in tokens[1:] if token.startswith("-")}, [token for token in tokens[1:] if not token.startswith("-")]


def brute(train_rows: list[dict], query_rows: list[dict]) -> tuple[list[str], list[float]]:
    train_tokens = [set(canon(row["instruction"]).lower().split()) for row in train_rows]
    chosen = []
    scores = []
    for row in query_rows:
        query = set(canon(row["instruction"]).lower().split())
        best_score = -1.0
        best_command = train_rows[0]["command"]
        for tokens, train_row in zip(train_tokens, train_rows):
            score_value = jaccard(query, tokens)
            if score_value > best_score:
                best_score = score_value
                best_command = train_row["command"]
        chosen.append(best_command)
        scores.append(best_score)
    return chosen, scores


def nearest(train_rows: list[dict], query_rows: list[dict]) -> tuple[list[str], list[float]]:
    train_tokens = [set(canon(row["instruction"]).lower().split()) for row in train_rows]
    postings: dict[str, list[int]] = defaultdict(list)
    for index, tokens in enumerate(train_tokens):
        for token in tokens:
            postings[token].append(index)
    chosen = []
    scores = []
    for row in query_rows:
        query = set(canon(row["instruction"]).lower().split())
        seen: set[int] = set()
        for token in query:
            seen.update(postings.get(token, ()))
        candidates = sorted(seen)
        if 0 not in seen:
            candidates.insert(0, 0)
        best_score = -1.0
        best_command = train_rows[0]["command"]
        for index in candidates:
            score_value = jaccard(query, train_tokens[index])
            if score_value > best_score:
                best_score = score_value
                best_command = train_rows[index]["command"]
        chosen.append(best_command)
        scores.append(best_score)
    return chosen, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/v2/train.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/v2/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("metrics/sprint4_retrieval_val.json"))
    parser.add_argument("--allow-holdout", action="store_true")
    parser.add_argument("--check-sample", type=int, default=0)
    args = parser.parse_args()
    if args.split.resolve() in HOLDOUTS and not args.allow_holdout:
        raise SystemExit(f"{args.split} is a holdout. Pass --allow-holdout to score it.")
    train_rows = [json.loads(line) for line in args.train.read_text(encoding="utf-8").splitlines() if line]
    rows = [json.loads(line) for line in args.split.read_text(encoding="utf-8").splitlines() if line]
    if args.check_sample:
        sample = rows[: args.check_sample]
        if brute(train_rows, sample) != nearest(train_rows, sample):
            raise SystemExit("inverted index does not match the brute-force baseline")
    retrieved, scores = nearest(train_rows, rows)
    by_instruction: dict[str, set[str]] = {}
    for row in rows:
        by_instruction.setdefault(row["instruction"], set()).add(canon(row["command"]))
    exact = name_hits = flag_hits = arg_hits = syntax = multi = 0
    for row, command in zip(rows, retrieved):
        exact += int(canon(command) == canon(row["command"]))
        multi += int(canon(command) in by_instruction[row["instruction"]])
        gold_name, gold_flags, gold_args = parts(row["command"])
        pred_name, pred_flags, pred_args = parts(command)
        name_hits += int(pred_name == gold_name and bool(pred_name))
        flag_hits += int(pred_flags == gold_flags)
        arg_hits += int(pred_args == gold_args)
        syntax += int(validate_command(command)[0])
    count = max(len(rows), 1)
    train_commands = {canon(row["command"]) for row in train_rows}
    report = {
        "train": str(args.train),
        "split": str(args.split),
        "train_rows": len(train_rows),
        "examples": len(rows),
        "mean_best_token_jaccard": sum(scores) / count,
        "exact_match": exact / count,
        "multi_reference_exact_match": multi / count,
        "command_name_accuracy": name_hits / count,
        "flag_set_accuracy": flag_hits / count,
        "argument_sequence_accuracy": arg_hits / count,
        "syntax_valid": syntax / count,
        "query_commands_present_in_train": sum(int(canon(row["command"]) in train_commands) for row in rows),
        "executed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
