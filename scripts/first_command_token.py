"""Ask whether a wrong command name is already wrong at the first decoder token.

Does not execute commands. Does not read holdout splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import make_collate, read_jsonl
from linuxai.evaluate import canon
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer
from linuxai.native_allocator import install_native_allocator
from linuxai.native_loop import forbid_autograd
from linuxai.tokenizer import CommandTokenizer

HOLDOUTS = {
    Path("data/test.jsonl").resolve(),
    Path("data/v2/nl2bash_test.jsonl").resolve(),
    Path("data/v2/frozen_v0.1_test.jsonl").resolve(),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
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
    collate = make_collate(tokenizer.pad_id)
    encoded = []
    for row in rows:
        encoded.append(
            (
                torch.tensor(tokenizer.encode(row["instruction"], config.max_len), dtype=torch.long),
                torch.tensor(tokenizer.encode(row["command"], config.max_len), dtype=torch.long),
            )
        )
    forced_hits = forced_total = 0
    first_hits = first_total = 0
    for start in range(0, len(encoded), args.batch_size):
        source, target = collate(encoded[start : start + args.batch_size])
        source = source.cuda()
        target = target.cuda()
        with forbid_autograd():
            _loss, _grads, logits = manual_gradients(model, source, target[:, :-1], target[:, 1:], backward=False)
        pred = logits.argmax(dim=-1)
        gold = target[:, 1:]
        content = gold.ne(tokenizer.pad_id)
        forced_hits += int((pred.eq(gold) & content).sum())
        forced_total += int(content.sum())
        first_hits += int((pred[:, 0].eq(gold[:, 0]) & content[:, 0]).sum())
        first_total += int(content[:, 0].sum())
    name_wrong = name_wrong_and_first_wrong = name_total = 0
    for start in range(0, len(rows), args.batch_size):
        chunk = encoded[start : start + args.batch_size]
        source = collate(chunk)[0].cuda()
        generated = model.generate(source, max_len=config.max_len)
        for row, ids in zip(rows[start : start + args.batch_size], generated.tolist()):
            prediction = tokenizer.decode(ids)
            gold_ids = tokenizer.encode(row["command"], config.max_len)
            gold_content = [token for token in gold_ids if token not in (tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)]
            pred_content = [token for token in ids if token not in (tokenizer.bos_id, tokenizer.eos_id, tokenizer.pad_id)]
            gold_name = canon(row["command"]).split()[:1]
            pred_name = canon(prediction).split()[:1]
            name_total += 1
            wrong = pred_name != gold_name or not pred_name
            if wrong:
                name_wrong += 1
                first_wrong = not gold_content or not pred_content or pred_content[0] != gold_content[0]
                name_wrong_and_first_wrong += int(first_wrong)
    report = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "examples": len(rows),
        "teacher_forced_token_accuracy": forced_hits / max(forced_total, 1),
        "teacher_forced_first_token_accuracy": first_hits / max(first_total, 1),
        "wrong_command_names": name_wrong,
        "wrong_command_names_whose_first_token_is_wrong": name_wrong_and_first_wrong,
        "fraction_of_wrong_names_wrong_at_first_token": name_wrong_and_first_wrong / max(name_wrong, 1),
        "executed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
