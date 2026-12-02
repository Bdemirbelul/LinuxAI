"""Score a native checkpoint. Predictions are text. Commands are not executed."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import make_collate, read_jsonl
from linuxai.evaluate import canon, content_ids, score
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer, token_accuracy
from linuxai.native_allocator import install_native_allocator
from linuxai.native_loop import forbid_autograd
from linuxai.paths import DATA_DIR, METRICS_DIR
from linuxai.tokenizer import CommandTokenizer
from linuxai.validate import validate_command


def parts(command: str) -> tuple[str, set[str], list[str]]:
    tokens = canon(command).split()
    if not tokens:
        return "", set(), []
    name = tokens[0]
    flags = {token for token in tokens[1:] if token.startswith("-")}
    arguments = [token for token in tokens[1:] if not token.startswith("-")]
    return name, flags, arguments


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def nearest_commands(train_rows: list[dict], test_rows: list[dict]) -> list[str]:
    index = [(set(canon(row["instruction"]).lower().split()), row["command"]) for row in train_rows]
    chosen = []
    for row in test_rows:
        query = set(canon(row["instruction"]).lower().split())
        best_score = -1.0
        best_command = index[0][1]
        for tokens, command in index:
            score_value = jaccard(query, tokens)
            if score_value > best_score:
                best_score = score_value
                best_command = command
        chosen.append(best_command)
    return chosen


def main() -> None:
    install_native_allocator()
    checkpoint_path = Path("checkpoints/sprint3_full/best.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tokenizer = CommandTokenizer.load(checkpoint["tokenizer_path"])
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = Transformer(config).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    model.set_ops(NativeCudaOps())
    rows = read_jsonl(DATA_DIR / "test.jsonl")
    train_rows = read_jsonl(DATA_DIR / "train.jsonl")
    collate = make_collate(tokenizer.pad_id)
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    started = time.perf_counter()
    batch_size = 16
    encoded = []
    for row in rows:
        source = torch.tensor(tokenizer.encode(row["instruction"], config.max_len), dtype=torch.long)
        target = torch.tensor(tokenizer.encode(row["command"], config.max_len), dtype=torch.long)
        encoded.append((source, target))
    for start in range(0, len(encoded), batch_size):
        source, target = collate(encoded[start : start + batch_size])
        source = source.cuda()
        target = target.cuda()
        with forbid_autograd():
            loss, _grads, logits = manual_gradients(model, source, target[:, :-1], target[:, 1:], backward=False)
        correct, count = token_accuracy(logits, target[:, 1:], tokenizer.pad_id)
        total_loss += loss * max(count, 1)
        total_correct += correct
        total_tokens += count
    loss_seconds = time.perf_counter() - started
    mean_loss = total_loss / max(total_tokens, 1)
    generate_started = time.perf_counter()
    predictions = []
    generated_ids = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        sources = [torch.tensor(tokenizer.encode(row["instruction"], config.max_len), dtype=torch.long) for row in chunk]
        source = collate([(item, item) for item in sources])[0].cuda()
        output = model.generate(source, max_len=config.max_len)
        for row_ids in output.tolist():
            predictions.append(tokenizer.decode(row_ids))
            generated_ids.append(row_ids)
    generate_seconds = time.perf_counter() - generate_started
    generated = score(rows, predictions, generated_ids, tokenizer, config.max_len)
    name_hits = flag_hits = arg_hits = 0
    for row, prediction in zip(rows, predictions):
        gold_name, gold_flags, gold_args = parts(row["command"])
        pred_name, pred_flags, pred_args = parts(prediction)
        name_hits += int(gold_name == pred_name)
        flag_hits += int(gold_flags == pred_flags)
        arg_hits += int(gold_args == pred_args)
    by_instruction = {}
    for row in rows:
        by_instruction.setdefault(row["instruction"], set()).add(canon(row["command"]))
    multi = sum(int(canon(prediction) in by_instruction[row["instruction"]]) for row, prediction in zip(rows, predictions))
    retrieved = nearest_commands(train_rows, rows)
    retrieval_exact = sum(int(canon(command) == canon(row["command"])) for command, row in zip(retrieved, rows))
    majority = Counter(row["command"] for row in train_rows).most_common(1)[0][0]
    majority_exact = sum(int(canon(majority) == canon(row["command"])) for row in rows)
    correct = [item for item in generated["samples"] if item["exact_match"]][:3]
    incorrect = [item for item in generated["samples"] if not item["exact_match"]][:3]
    if len(incorrect) < 3:
        for row, prediction in zip(rows, predictions):
            if canon(prediction) != canon(row["command"]):
                valid, reason = validate_command(prediction)
                incorrect.append({"instruction": row["instruction"], "target": row["command"], "prediction": prediction, "syntax_valid": valid, "syntax_reason": reason})
            if len(incorrect) == 3:
                break
    report = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "dataset_sha256": checkpoint.get("dataset_sha256"),
        "native": True,
        "examples": len(rows),
        "test_loss": mean_loss,
        "perplexity": float(torch.exp(torch.tensor(min(mean_loss, 20))).item()),
        "teacher_forced_token_accuracy": total_correct / max(total_tokens, 1),
        "exact_match": generated["exact_match"],
        "multi_reference_exact_match": multi / len(rows),
        "normalized_command_match": generated["exact_match"],
        "command_name_accuracy": name_hits / len(rows),
        "flag_set_accuracy": flag_hits / len(rows),
        "argument_sequence_accuracy": arg_hits / len(rows),
        "generation_token_accuracy": generated["generation_token_accuracy"],
        "syntax_valid": generated["syntax_valid"],
        "held_out_instruction_exact_match": generated["held_out_instruction_exact_match"],
        "familiar_instruction_exact_match": generated["familiar_instruction_exact_match"],
        "loss_seconds": loss_seconds,
        "generate_seconds": generate_seconds,
        "generate_ms_per_example": 1000.0 * generate_seconds / len(rows),
        "retrieval_nearest_instruction_exact_match": retrieval_exact / len(rows),
        "majority_command_exact_match": majority_exact / len(rows),
        "majority_command": majority,
        "correct_samples": correct,
        "incorrect_samples": incorrect,
        "executed": False,
    }
    out = METRICS_DIR / "sprint3_full_eval.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    printable = {key: value for key, value in report.items() if "sample" not in key}
    print(json.dumps(printable, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
