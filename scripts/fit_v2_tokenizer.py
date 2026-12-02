"""Fit versioned tokenizers on data/v2/train.jsonl and record coverage.

Does not read nl2bash_test or the frozen v0.1 test. Does not overwrite
data/tokenizer.json. Validation text is scored after the merges are fit.
"""

from __future__ import annotations

import json
from pathlib import Path

from linuxai.paths import DATA_DIR, METRICS_DIR
from linuxai.tokenizer import CommandTokenizer, train_tokenizer

CANDIDATES = (2048, 4096, 8192)


def coverage(tokenizer: CommandTokenizer, path: Path, max_len: int = 128) -> dict:
    tokens = 0
    texts = 0
    unk = 0
    longest = 0
    over = 0
    failures = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for text in (row["instruction"], row["command"]):
                ids = tokenizer.tokenizer.encode(text).ids
                texts += 1
                tokens += len(ids)
                longest = max(longest, len(ids))
                unk += sum(token == tokenizer.unk_id for token in ids)
                if len(ids) + 2 > max_len:
                    over += 1
                if failures < 5 and tokenizer.decode(tokenizer.encode(text, max_len=max(max_len, len(ids) + 2))) != text:
                    failures += 1
    return {
        "texts": texts,
        "mean_content_tokens": tokens / max(texts, 1),
        "max_content_tokens": longest,
        "unk_tokens": unk,
        "texts_over_max_len": over,
        "roundtrip_failures_seen": failures,
    }


def main() -> None:
    train_path = DATA_DIR / "v2" / "train.jsonl"
    val_path = DATA_DIR / "v2" / "val.jsonl"
    out_dir = DATA_DIR / "v2" / "tokenizers"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    v0 = CommandTokenizer.load(DATA_DIR / "tokenizer.json")
    rows.append({"name": "v0.1", "vocab_size": v0.vocab_size, "train": coverage(v0, train_path), "val": coverage(v0, val_path)})
    for vocab in CANDIDATES:
        out_path = out_dir / f"tokenizer_{vocab}.json"
        meta_path = out_dir / f"tokenizer_{vocab}_meta.json"
        meta = train_tokenizer(train_path, out_path, meta_path, vocab_size=vocab)
        tokenizer = CommandTokenizer.load(out_path)
        rows.append({"name": f"v2-{vocab}", "meta": meta, "train": coverage(tokenizer, train_path), "val": coverage(tokenizer, val_path)})
        print(json.dumps({"name": rows[-1]["name"], "train_mean": rows[-1]["train"]["mean_content_tokens"], "val_mean": rows[-1]["val"]["mean_content_tokens"], "unk": rows[-1]["val"]["unk_tokens"]}), flush=True)
    eligible = [row for row in rows if row["name"] != "v0.1" and row["train"]["roundtrip_failures_seen"] == 0 and row["val"]["unk_tokens"] == 0 and row["val"]["texts_over_max_len"] == 0]
    selected = min(eligible, key=lambda row: (round(row["val"]["mean_content_tokens"], 3), row["meta"]["requested_vocab_size"]))
    chosen_path = out_dir / f"tokenizer_{selected['meta']['requested_vocab_size']}.json"
    final_path = DATA_DIR / "v2" / "tokenizer.json"
    final_meta = DATA_DIR / "v2" / "tokenizer_meta.json"
    final_path.write_bytes(chosen_path.read_bytes())
    meta = json.loads((out_dir / f"tokenizer_{selected['meta']['requested_vocab_size']}_meta.json").read_text(encoding="utf-8"))
    meta["selected_because"] = "lowest validation mean content length among v2-fit tokenizers with no unknown tokens and no sequences over 128"
    meta["compared_to_v0"] = rows[0]
    final_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    report = {"selected": selected["name"], "candidates": rows}
    out = METRICS_DIR / "sprint4_tokenizer.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected["name"], "wrote": str(final_path)}, indent=2))


if __name__ == "__main__":
    main()
