"""Byte-level BPE trained from scratch on the training split only.

The ``tokenizers`` library supplies the BPE algorithm. No pretrained merges or
vocabulary are loaded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import ByteLevelBPETokenizer, Tokenizer

from linuxai.paths import DATA_DIR

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
VOCAB_SIZE = 4096
MIN_FREQUENCY = 2


class CommandTokenizer:
    def __init__(self, tokenizer: Tokenizer, pad_id: int, bos_id: int, eos_id: int, unk_id: int) -> None:
        self.tokenizer = tokenizer
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, max_len: int = 128) -> list[int]:
        content = self.tokenizer.encode(text).ids
        content = content[: max(0, max_len - 2)]
        return [self.bos_id, *content, self.eos_id]

    def decode(self, ids) -> str:
        content: list[int] = []
        for raw in ids:
            token_id = int(raw)
            if token_id in (self.bos_id, self.pad_id):
                continue
            if token_id == self.eos_id:
                break
            content.append(token_id)
        if not content:
            return ""
        return self.tokenizer.decode(content)

    def content_length(self, text: str) -> int:
        return len(self.tokenizer.encode(text).ids)

    @classmethod
    def load(cls, path: str | Path) -> "CommandTokenizer":
        tokenizer = Tokenizer.from_file(str(path))
        ids = {name: tokenizer.token_to_id(name) for name in SPECIAL_TOKENS}
        if any(value is None for value in ids.values()):
            raise RuntimeError(f"tokenizer at {path} is missing special tokens: {ids}")
        return cls(tokenizer, ids["<pad>"], ids["<bos>"], ids["<eos>"], ids["<unk>"])


def iter_train_texts(train_path: Path):
    with train_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            yield row["instruction"]
            yield row["command"]


def train_tokenizer(
    train_path: Path | None = None,
    out_path: Path | None = None,
    meta_path: Path | None = None,
    vocab_size: int = VOCAB_SIZE,
    max_len: int = 128,
) -> dict:
    train_path = train_path or (DATA_DIR / "train.jsonl")
    out_path = out_path or (DATA_DIR / "tokenizer.json")
    meta_path = meta_path or (DATA_DIR / "tokenizer_meta.json")
    if train_path.name != "train.jsonl":
        raise RuntimeError(f"tokenizer must be trained on train.jsonl, got {train_path}")
    v0_tokenizer = (DATA_DIR / "tokenizer.json").resolve()
    v0_train = (DATA_DIR / "train.jsonl").resolve()
    if out_path.resolve() == v0_tokenizer and train_path.resolve() != v0_train:
        raise RuntimeError("refusing to overwrite data/tokenizer.json with a tokenizer fit on another split")
    texts = list(iter_train_texts(train_path))
    model = ByteLevelBPETokenizer(add_prefix_space=False)
    model.train_from_iterator(
        texts,
        vocab_size=vocab_size,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    wrapper = CommandTokenizer.load(out_path)
    failures = []
    longest = 0
    truncated = 0
    for text in texts:
        length = wrapper.content_length(text)
        longest = max(longest, length)
        if length + 2 > max_len:
            truncated += 1
        decoded = wrapper.decode(wrapper.encode(text, max_len=max(max_len, length + 2)))
        if decoded != text and len(failures) < 5:
            failures.append({"text": text, "decoded": decoded})
    if failures:
        raise RuntimeError(f"tokenizer failed to round-trip training text: {failures}")
    meta = {
        "trained_on": train_path.name,
        "trained_on_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "num_texts": len(texts),
        "vocab_size": wrapper.vocab_size,
        "requested_vocab_size": vocab_size,
        "min_frequency": MIN_FREQUENCY,
        "special_tokens": {
            "<pad>": wrapper.pad_id,
            "<bos>": wrapper.bos_id,
            "<eos>": wrapper.eos_id,
            "<unk>": wrapper.unk_id,
        },
        "longest_content_tokens": longest,
        "texts_exceeding_max_len": truncated,
        "max_len": max_len,
        "pretrained_merges": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if truncated:
        raise RuntimeError(f"{truncated} training texts exceed {max_len} tokens (longest content {longest})")
    return meta


def main() -> None:
    meta = train_tokenizer()
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
