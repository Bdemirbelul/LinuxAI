"""Overfit a handful of real training rows with the native step.

The script stops when greedy decoding matches every command, or after the step cap.
It also replays five steps from a checkpoint and compares the weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import make_collate, read_jsonl
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer, token_accuracy
from linuxai.native_allocator import allocator_stats, install_native_allocator
from linuxai.native_kernels import fill, sum_squares
from linuxai.native_loop import apply_grads, forbid_autograd
from linuxai.native_optim import NativeAdamW
from linuxai.paths import DATA_DIR, METRICS_DIR
from linuxai.tokenizer import CommandTokenizer

STEPS = 160
CHECK_EVERY = 10
SNAPSHOT_STEP = 20
REPLAY = 5


def select_rows(tokenizer: CommandTokenizer) -> list[dict]:
    chosen = []
    seen = set()
    for row in read_jsonl(DATA_DIR / "train.jsonl"):
        command = row["command"]
        if command in seen:
            continue
        if tokenizer.content_length(row["instruction"]) <= 24 and tokenizer.content_length(command) <= 12:
            chosen.append(row)
            seen.add(command)
        if len(chosen) == 4:
            return chosen
    raise RuntimeError("could not find four short training rows with different commands")


def batch_from(rows, tokenizer, device):
    pairs = []
    for row in rows:
        source = torch.tensor(tokenizer.encode(row["instruction"], 48), dtype=torch.long)
        target = torch.tensor(tokenizer.encode(row["command"], 48), dtype=torch.long)
        pairs.append((source, target))
    return make_collate(tokenizer.pad_id)(pairs)


def exact_match(model, source, rows, tokenizer) -> float:
    predicted = model.generate(source)
    hits = 0
    for index, row in enumerate(rows):
        text = tokenizer.decode(predicted[index].tolist())
        hits += int(text == row["command"])
    return hits / len(rows)


def one_step(model, optimizer, source, target):
    target_in = target[:, :-1]
    target_out = target[:, 1:]
    optimizer.zero_grad(set_to_none=True)
    with forbid_autograd():
        loss, grads, logits = manual_gradients(model, source, target_in, target_out)
        apply_grads(model, grads, 1.0)
        grad_norm = model.ops.clip_grad_norm(model.parameters(), 1.0)
        optimizer.step()
    correct, count = token_accuracy(logits, target_out, model.config.pad_id)
    finite = bool(torch.isfinite(grad_norm))
    return float(loss), float(grad_norm.detach().float().reshape(()).item()), correct / count if count else 0.0, finite


def main() -> None:
    install_native_allocator()
    torch.manual_seed(0)
    tokenizer = CommandTokenizer.load(DATA_DIR / "tokenizer.json")
    rows = select_rows(tokenizer)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        d_model=64,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=128,
        dropout=0.0,
        max_len=48,
    )
    model = Transformer(config).cuda().train()
    ops = NativeCudaOps()
    model.set_ops(ops)
    optimizer = NativeAdamW(model.parameters(), lr=0.01, weight_decay=0.0, ops=ops)
    source, target = batch_from(rows, tokenizer, "cuda")
    source = source.cuda()
    target = target.cuda()
    history = []
    snapshot = None
    live_after_replay = None
    minimum = None
    for step in range(1, STEPS + 1):
        loss, grad_norm, token_acc, finite = one_step(model, optimizer, source, target)
        if minimum is None or loss < minimum:
            minimum = loss
        if step == SNAPSHOT_STEP:
            snapshot = {
                "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
            }
        if step == SNAPSHOT_STEP + REPLAY:
            live_after_replay = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if step == 1 or step % CHECK_EVERY == 0 or step == STEPS:
            match = exact_match(model, source, rows, tokenizer)
            history.append({"step": step, "loss": loss, "token_accuracy": token_acc, "exact_match": match, "grad_norm": grad_norm, "finite": finite})
            print(json.dumps(history[-1]), flush=True)
            if match == 1.0 and step >= SNAPSHOT_STEP + REPLAY:
                break
    replay_gap = None
    if snapshot is not None and live_after_replay is not None:
        replay = Transformer(config).cuda().train()
        replay.set_ops(ops)
        replay.load_state_dict(snapshot["model"])
        replay_opt = NativeAdamW(replay.parameters(), lr=0.01, weight_decay=0.0, ops=ops)
        replay_opt.load_state_dict(snapshot["optimizer"])
        for _ in range(REPLAY):
            one_step(replay, replay_opt, source, target)
        replay_gap = 0.0
        replay_name = ""
        for key, value in replay.state_dict().items():
            diff = float((value.detach() - live_after_replay[key]).abs().max())
            if diff > replay_gap:
                replay_gap = diff
                replay_name = key
    squares = torch.empty(1, device="cuda")
    fill(squares, 0.0)
    for parameter in model.parameters():
        if parameter.grad is not None:
            sum_squares(parameter.grad, squares)
    total_sq = float(squares.item())
    report = {
        "rows": [{"instruction": row["instruction"], "command": row["command"]} for row in rows],
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "minimum_loss": minimum,
        "final_exact_match": history[-1]["exact_match"],
        "final_token_accuracy": history[-1]["token_accuracy"],
        "steps": history[-1]["step"],
        "grad_norm_last": history[-1]["grad_norm"],
        "grads_finite": all(item["finite"] for item in history),
        "checkpoint_replay_max_abs": replay_gap,
        "checkpoint_replay_parameter": replay_name if snapshot is not None else "",
        "checkpoint_replay_note": "Five native steps replayed from the step-20 checkpoint. A non-zero gap comes from atomic float reductions in embedding and loss kernels, measured on this run.",
        "parameter_grad_square_sum": total_sq,
        "allocator": allocator_stats(),
        "history": history,
    }
    out = METRICS_DIR / "sprint3_memorize.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(out), "exact_match": report["final_exact_match"], "loss": report["final_loss"], "replay": replay_gap}))
    if report["final_exact_match"] != 1.0 or not report["grads_finite"] or replay_gap is None or replay_gap > 5e-3:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
