"""Held-out evaluation. Generated commands are scored, never executed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from linuxai.config import ModelConfig
from linuxai.dataset import CommandDataset, make_collate, read_jsonl
from linuxai.model import Transformer, token_accuracy
from linuxai.paths import CHECKPOINT_DIR, DATA_DIR, METRICS_DIR
from linuxai.tokenizer import CommandTokenizer
from linuxai.validate import validate_command


def canon(text: str) -> str:
    return " ".join(text.strip().split())


def content_ids(ids, bos_id: int, eos_id: int, pad_id: int) -> list[int]:
    content = []
    for token_id in ids:
        token_id = int(token_id)
        if token_id in (bos_id, pad_id):
            continue
        if token_id == eos_id:
            break
        content.append(token_id)
    return content


def teacher_forced(model, dataset, tokenizer, device, batch_size, use_bf16) -> dict:
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=make_collate(tokenizer.pad_id))
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    model.eval()
    with torch.no_grad():
        for source, target in loader:
            source = source.to(device)
            target = target.to(device)
            target_in = target[:, :-1]
            target_out = target[:, 1:]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(source, target_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), target_out.reshape(-1))
            correct, count = token_accuracy(logits, target_out, tokenizer.pad_id)
            total_correct += correct
            total_tokens += count
            total_loss += float(loss.item()) * max(count, 1)
    return {
        "loss": total_loss / max(total_tokens, 1),
        "token_accuracy": total_correct / max(total_tokens, 1),
        "tokens": total_tokens,
    }


def generate_all(model, rows, tokenizer, device, batch_size, max_len) -> tuple[list[str], list[list[int]]]:
    predictions = []
    generated_ids = []
    model.eval()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        encoded = [torch.tensor(tokenizer.encode(row["instruction"], max_len), dtype=torch.long) for row in chunk]
        source = pad_sequence(encoded, batch_first=True, padding_value=tokenizer.pad_id).to(device)
        with torch.no_grad():
            output = model.generate(source, max_len=max_len)
        for row_ids in output.tolist():
            predictions.append(tokenizer.decode(row_ids))
            generated_ids.append(row_ids)
    return predictions, generated_ids


def score(rows, predictions, generated_ids, tokenizer, max_len: int) -> dict:
    exact = 0
    syntax_ok = 0
    gen_correct = 0
    gen_total = 0
    held_exact = 0
    held_total = 0
    familiar_exact = 0
    familiar_total = 0
    samples = []
    for index, (row, prediction) in enumerate(zip(rows, predictions)):
        match = canon(prediction) == canon(row["command"])
        valid, reason = validate_command(prediction)
        exact += int(match)
        syntax_ok += int(valid)
        gold_ids = content_ids(tokenizer.encode(row["command"], max_len), tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)
        pred_ids = content_ids(generated_ids[index], tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)
        gen_total += max(len(gold_ids), 1)
        gen_correct += sum(int(left == right) for left, right in zip(pred_ids, gold_ids))
        if row.get("held_out_instruction"):
            held_total += 1
            held_exact += int(match)
        else:
            familiar_total += 1
            familiar_exact += int(match)
        if len(samples) < 12:
            samples.append(
                {
                    "instruction": row["instruction"],
                    "target": row["command"],
                    "prediction": prediction,
                    "exact_match": match,
                    "syntax_valid": valid,
                    "syntax_reason": reason,
                    "held_out_instruction": bool(row.get("held_out_instruction")),
                    "category": row.get("category"),
                }
            )
    count = max(len(rows), 1)
    return {
        "examples": len(rows),
        "exact_match": exact / count,
        "exact_match_count": exact,
        "syntax_valid": syntax_ok / count,
        "syntax_valid_count": syntax_ok,
        "generation_token_accuracy": gen_correct / max(gen_total, 1),
        "held_out_instruction_examples": held_total,
        "held_out_instruction_exact_match": held_exact / held_total if held_total else None,
        "familiar_instruction_examples": familiar_total,
        "familiar_instruction_exact_match": familiar_exact / familiar_total if familiar_total else None,
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a LinuxAI checkpoint without executing commands")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best.pt")
    parser.add_argument("--test-path", type=Path, default=DATA_DIR / "test.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer.json")
    parser.add_argument("--output", type=Path, default=METRICS_DIR / "eval.json")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation")
    device = torch.device("cuda")
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tokenizer_path = Path(checkpoint.get("tokenizer_path", args.tokenizer))
    tokenizer = CommandTokenizer.load(tokenizer_path if tokenizer_path.exists() else args.tokenizer)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = Transformer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = read_jsonl(args.test_path)
    if args.limit:
        rows = rows[: args.limit]
    dataset = CommandDataset(args.test_path, tokenizer, config.max_len, args.limit)
    forced = teacher_forced(model, dataset, tokenizer, device, args.batch_size, use_bf16)
    predictions, generated_ids = generate_all(model, rows, tokenizer, device, args.batch_size, config.max_len)
    generated = score(rows, predictions, generated_ids, tokenizer, config.max_len)
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "teacher_forced_loss": forced["loss"],
        "teacher_forced_token_accuracy": forced["token_accuracy"],
        **generated,
        "executed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "samples"}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
