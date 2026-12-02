"""Compare teacher-forced logits with greedy decoding on validation rows.

Uses the Sprint 3 checkpoint. Does not read the frozen test set and does not
execute commands.
"""

from __future__ import annotations

import json
from collections import Counter

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.dataset import make_collate, read_jsonl
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer
from linuxai.native_loop import forbid_autograd
from linuxai.paths import DATA_DIR, METRICS_DIR
from linuxai.tokenizer import CommandTokenizer


def main() -> None:
    checkpoint = torch.load("checkpoints/sprint3_full/best.pt", map_location="cpu", weights_only=False)
    tokenizer = CommandTokenizer.load(checkpoint["tokenizer_path"])
    config = ModelConfig.from_dict(checkpoint["model_config"])
    model = Transformer(config).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    model.set_ops(NativeCudaOps())
    rows = read_jsonl(DATA_DIR / "val.jsonl")[:64]
    collate = make_collate(tokenizer.pad_id)
    encoded = []
    for row in rows:
        source = torch.tensor(tokenizer.encode(row["instruction"], config.max_len), dtype=torch.long)
        target = torch.tensor(tokenizer.encode(row["command"], config.max_len), dtype=torch.long)
        encoded.append((source, target))
    source, target = collate(encoded)
    source = source.cuda()
    target = target.cuda()
    tgt_in = target[:, :-1]
    tgt_out = target[:, 1:]
    with forbid_autograd():
        _loss, _grads, manual_logits = manual_gradients(model, source, tgt_in, tgt_out, backward=False)
    module_logits = model(source, tgt_in)
    max_abs = float((manual_logits - module_logits).abs().max())
    gold = tgt_out
    manual_pred = manual_logits.argmax(dim=-1)
    module_pred = module_logits.argmax(dim=-1)
    content = gold.ne(tokenizer.pad_id)
    first = content[:, 0]
    first_manual = int((manual_pred[:, 0].eq(gold[:, 0]) & first).sum())
    first_module = int((module_pred[:, 0].eq(gold[:, 0]) & first).sum())
    forced_hits = int((manual_pred.eq(gold) & content).sum())
    forced_total = int(content.sum())
    bos_only = torch.full((source.size(0), 1), tokenizer.bos_id, dtype=torch.long, device=source.device)
    bos_logits = model.decode(*model.encode(source)[:1], model.encode(source)[1]) if False else None
    memory, memory_mask = model.encode(source)
    bos_logits = model.decode(bos_only, memory, memory_mask)
    bos_vs_forced = float((bos_logits[:, 0] - module_logits[:, 0]).abs().max())
    bos_pred = bos_logits[:, 0].argmax(dim=-1)
    generated = model.generate(source)
    gen_text = [tokenizer.decode(row.tolist()) for row in generated]
    gold_text = [tokenizer.decode(row.tolist()) for row in target]
    exact = sum(int(left == right) for left, right in zip(gen_text, gold_text))
    names = 0
    repeats = 0
    eos_in = 0
    empty = 0
    for text in gen_text:
        tokens = text.split()
        if not tokens:
            empty += 1
            continue
        if len(tokens) >= 2 and tokens[0] == tokens[1]:
            repeats += 1
        if any(token == token for token in tokens):
            pass
    for row in generated:
        eos_in += int(tokenizer.eos_id in row.tolist())
    for pred, gold_command in zip(gen_text, gold_text):
        pred_name = pred.split()[:1]
        gold_name = gold_command.split()[:1]
        names += int(pred_name == gold_name and bool(pred_name))
    doubled = 0
    for text in gen_text:
        parts = text.split()
        doubled += int(any(parts[i] == parts[i + 1] for i in range(len(parts) - 1)))
    prefix_hits = []
    for length in (1, 2, 4):
        prefix = target[:, :length]
        nxt = target[:, length]
        logits = model.decode(prefix, memory, memory_mask)
        pred = logits[:, -1].argmax(dim=-1)
        valid = nxt.ne(tokenizer.pad_id)
        hits = int((pred.eq(nxt) & valid).sum())
        prefix_hits.append({"gold_prefix_tokens": length, "next_token_accuracy": hits / max(int(valid.sum()), 1), "count": int(valid.sum())})
    report = {
        "rows": len(rows),
        "manual_vs_module_max_abs": max_abs,
        "bos_decode_vs_teacher_forced_position0_max_abs": bos_vs_forced,
        "teacher_forced_token_accuracy": forced_hits / max(forced_total, 1),
        "first_content_token_accuracy_manual": first_manual / len(rows),
        "first_content_token_accuracy_module": first_module / len(rows),
        "first_content_token_accuracy_from_bos_only": int(bos_pred.eq(gold[:, 0]).sum()) / len(rows),
        "greedy_exact_match": exact / len(rows),
        "greedy_command_name_accuracy": names / len(rows),
        "greedy_empty": empty,
        "greedy_adjacent_repeat": doubled / len(rows),
        "greedy_contains_eos": eos_in / len(rows),
        "gold_prefix_next_token": prefix_hits,
        "samples": [
            {"instruction": rows[i]["instruction"], "target": gold_text[i], "prediction": gen_text[i]}
            for i in range(4)
        ],
        "prediction_name_counts": Counter(text.split()[:1][0] if text.split() else "" for text in gen_text).most_common(8),
    }
    out = METRICS_DIR / "sprint4_generation_diagnosis.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
