"""Write dataset distribution charts next to the audit report."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_charts(manifest: dict, lengths: dict[str, list[int]], directory: Path) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    written = [
        _bar(directory / "v2_source_split.png", "Dataset v2 retained examples", manifest["retained_by_source_and_split"]),
        _bar(directory / "v2_rejection_reasons.png", "Dataset v2 rejection reasons", _top(manifest["rejection_buckets"], 12)),
        _bar(directory / "v2_train_categories.png", "Dataset v2 training categories", _top(manifest["train_categories"], 20)),
        _histogram(directory / "v2_token_lengths.png", lengths),
        _bar(directory / "v0_categories.png", "Dataset v0.1 categories", _top(manifest["v0_audit"]["categories"], 20)),
    ]
    return [str(path.relative_to(directory.parents[1])).replace("\\", "/") for path in written]


def _top(counts: dict, limit: int) -> dict[str, int]:
    return dict(Counter(counts).most_common(limit))


def _bar(path: Path, title: str, counts: dict) -> Path:
    labels = list(counts)
    values = [counts[label] if not isinstance(counts[label], dict) else sum(counts[label].values()) for label in labels]
    if isinstance(next(iter(counts.values()), None), dict):
        _stacked(path, title, counts)
        return path
    figure, axis = plt.subplots(figsize=(10, max(3.5, 0.35 * max(len(labels), 1))))
    axis.barh(list(reversed(labels)), list(reversed(values)), color="#2f6f8f")
    axis.set_title(title)
    axis.set_xlabel("examples")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def _stacked(path: Path, title: str, counts: dict[str, dict[str, int]]) -> None:
    splits = sorted({split for row in counts.values() for split in row})
    labels = list(counts)
    figure, axis = plt.subplots(figsize=(10, max(3.5, 0.4 * max(len(labels), 1))))
    offsets = [0] * len(labels)
    colors = ["#2f6f8f", "#d17a22", "#3f8f6b", "#8f4f6f", "#6f6f2f"]
    for index, split in enumerate(splits):
        values = [counts[label].get(split, 0) for label in labels]
        axis.barh(list(reversed(labels)), list(reversed(values)), left=list(reversed(offsets)), color=colors[index % len(colors)], label=split)
        offsets = [base + extra for base, extra in zip(offsets, values)]
    axis.set_title(title)
    axis.set_xlabel("examples")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _histogram(path: Path, lengths: dict[str, list[int]]) -> Path:
    figure, axis = plt.subplots(figsize=(10, 4.5))
    bins = [0, 16, 32, 48, 64, 80, 96, 112, 128, 160, 256, 512]
    for label, values in lengths.items():
        if values:
            axis.hist(values, bins=bins, histtype="step", linewidth=1.8, label=label)
    axis.set_title("Token lengths under the v0.1 byte-level tokenizer")
    axis.set_xlabel("content tokens")
    axis.set_ylabel("examples")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path
