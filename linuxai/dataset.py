"""JSONL dataset and padding collate. No command is executed."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from linuxai.tokenizer import CommandTokenizer


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class CommandDataset(Dataset):
    def __init__(self, path: str | Path, tokenizer: CommandTokenizer, max_len: int = 128, limit: int = 0) -> None:
        self.rows = read_jsonl(path)
        if limit > 0:
            self.rows = self.rows[:limit]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        source = torch.tensor(self.tokenizer.encode(row["instruction"], self.max_len), dtype=torch.long)
        target = torch.tensor(self.tokenizer.encode(row["command"], self.max_len), dtype=torch.long)
        return source, target


def make_collate(pad_id: int):
    def collate(batch):
        sources, targets = zip(*batch)
        source = pad_sequence(sources, batch_first=True, padding_value=pad_id)
        target = pad_sequence(targets, batch_first=True, padding_value=pad_id)
        return source, target

    return collate
