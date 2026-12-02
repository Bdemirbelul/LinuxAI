"""Score a checkpoint on a chosen split. Commands are not executed.

nl2bash_test.jsonl and data/test.jsonl are holdouts. Scoring them requires
--allow-holdout. data/test.jsonl was already scored in Sprint 3.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import make_collate, read_jsonl
from linuxai.evaluate import canon, content_ids
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer, token_accuracy
from linuxai.native_allocator import install_native_allocator
from linuxai.native_loop import forbid_autograd
from linuxai.tokenizer import CommandTokenizer
from linuxai.validate import validate_command

HOLDOUTS = {
    Path("data/test.jsonl").resolve(),
    Path("data/v2/nl2bash_test.jsonl").resolve(),
    Path("data/v2/frozen_v0.1_test.jsonl").resolve(),
}


def parts(command: str) -> tuple[str, set[str], list[str]]:
    tokens = canon(command).split()
    if not tokens:
        return "", set(), []
    return tokens[0], {token for token in tokens[1:] if token.startswith("-")}, [token for token in tokens[1:] if not token.startswith("-")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--allow-holdout", action="store_true")
    args = parser.parse_args()
    if args.split.resolve() in HOLDOUTS and not args.allow_holdout:
        raise SystemExit(f"{args.split} is a holdout. Pass --allow-holdout to score it.")
    install_native_allocator()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokenizer = CommandTokenizer.load(checkpoint.get("tokenizer_path", "data/tokenizer.json"))
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = Transformer(config).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    model.set_ops(NativeCudaOps())
    rows = read_jsonl(args.split)
    if args.limit:
        rows = rows[: args.limit]
    collate = make_collate(tokenizer.pad_id)
    encoded = []
    for row in rows:
        encoded.append(
            (
                torch.tensor(tokenizer.encode(row["instruction"], config.max_len), dtype=torch.long),
                torch.tensor(tokenizer.encode(row["command"], config.max_len), dtype=torch.long),
            )
        )
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    started = time.perf_counter()
    for start in range(0, len(encoded), args.batch_size):
        source, target = collate(encoded[start : start + args.batch_size])
        source = source.cuda()
        target = target.cuda()
        with forbid_autograd():
            loss, _grads, logits = manual_gradients(model, source, target[:, :-1], target[:, 1:], backward=False)
        correct, count = token_accuracy(logits, target[:, 1:], tokenizer.pad_id)
        total_loss += loss * max(count, 1)
        total_correct += correct
        total_tokens += count
    loss_seconds = time.perf_counter() - started
    predictions = []
    generated_ids = []
    gen_started = time.perf_counter()
    for start in range(0, len(rows), args.batch_size):
        chunk = encoded[start : start + args.batch_size]
        source = collate(chunk)[0].cuda()
        if args.beam <= 1:
            output = model.generate(source, max_len=config.max_len)
        else:
            output = model.beam_search(source, beam_size=args.beam, length_penalty=args.length_penalty, max_len=config.max_len)
        for row_ids in output.tolist():
            predictions.append(tokenizer.decode(row_ids))
            generated_ids.append(row_ids)
    gen_seconds = time.perf_counter() - gen_started
    exact = name_hits = flag_hits = arg_hits = syntax = repeats = gen_correct = gen_total = 0
    by_instruction: dict[str, set[str]] = {}
    for row in rows:
        by_instruction.setdefault(row["instruction"], set()).add(canon(row["command"]))
    multi = 0
    samples = {"correct": [], "incorrect": []}
    for index, (row, prediction, ids) in enumerate(zip(rows, predictions, generated_ids)):
        match = canon(prediction) == canon(row["command"])
        exact += int(match)
        multi += int(canon(prediction) in by_instruction[row["instruction"]])
        gold_name, gold_flags, gold_args = parts(row["command"])
        pred_name, pred_flags, pred_args = parts(prediction)
        name_hits += int(pred_name == gold_name and bool(pred_name))
        flag_hits += int(pred_flags == gold_flags)
        arg_hits += int(pred_args == gold_args)
        valid, reason = validate_command(prediction)
        syntax += int(valid)
        pieces = prediction.split()
        repeats += int(any(pieces[i] == pieces[i + 1] for i in range(len(pieces) - 1)))
        gold_ids = content_ids(tokenizer.encode(row["command"], config.max_len), tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)
        pred_ids = content_ids(ids, tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)
        gen_total += max(len(gold_ids), 1)
        gen_correct += sum(int(left == right) for left, right in zip(pred_ids, gold_ids))
        bucket = samples["correct"] if match else samples["incorrect"]
        if len(bucket) < 3:
            bucket.append({"instruction": row["instruction"], "target": row["command"], "prediction": prediction, "syntax_valid": valid, "syntax_reason": reason})
    count = max(len(rows), 1)
    mean_loss = total_loss / max(total_tokens, 1)
    report = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "examples": len(rows),
        "beam": args.beam,
        "length_penalty": args.length_penalty,
        "teacher_forced_loss": mean_loss,
        "teacher_forced_perplexity": float(torch.exp(torch.tensor(min(mean_loss, 20))).item()),
        "teacher_forced_token_accuracy": total_correct / max(total_tokens, 1),
        "free_running_exact_match": exact / count,
        "multi_reference_exact_match": multi / count,
        "command_name_accuracy": name_hits / count,
        "flag_set_accuracy": flag_hits / count,
        "argument_sequence_accuracy": arg_hits / count,
        "generation_token_accuracy": gen_correct / max(gen_total, 1),
        "syntax_valid": syntax / count,
        "adjacent_repeat_rate": repeats / count,
        "teacher_forced_seconds": loss_seconds,
        "generate_seconds": gen_seconds,
        "samples": samples,
        "executed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
