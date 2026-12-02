"""Compare an uninterrupted native run with one resumed from a mid-epoch checkpoint.

Uses a 64-row prefix and a private checkpoint directory. Sprint 4 checkpoints
are not read or written.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
COMMON = [
    str(PYTHON),
    "-m",
    "linuxai.train",
    "--native",
    "--dropout",
    "0.1",
    "--train-path",
    "data/v2/train.jsonl",
    "--val-path",
    "data/v2/val.jsonl",
    "--tokenizer",
    "data/v2/tokenizer.json",
    "--epochs",
    "1",
    "--batch-size",
    "4",
    "--accum-steps",
    "1",
    "--limit-train",
    "64",
    "--limit-val",
    "16",
    "--seed",
    "42",
    "--lr",
    "0.0003",
    "--patience",
    "5",
    "--checkpoint-every",
    "2",
    "--no-auto-batch",
]


def run(extra: list[str]) -> None:
    subprocess.run(COMMON + extra, cwd=ROOT, check=True)


def weights(path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state["model"], state


def main() -> None:
    interrupt = Path("checkpoints/sprint5_repro/interrupt")
    continuous = Path("checkpoints/sprint5_repro/continuous")
    run(
        [
            "--checkpoint-dir",
            str(interrupt),
            "--log-file",
            "metrics/sprint5_repro_interrupt.jsonl",
            "--summary-file",
            "metrics/sprint5_repro_interrupt_summary.json",
            "--max-steps",
            "2",
        ]
    )
    run(
        [
            "--checkpoint-dir",
            str(continuous),
            "--log-file",
            "metrics/sprint5_repro_continuous.jsonl",
            "--summary-file",
            "metrics/sprint5_repro_continuous_summary.json",
            "--max-steps",
            "4",
        ]
    )
    run(
        [
            "--checkpoint-dir",
            str(interrupt),
            "--log-file",
            "metrics/sprint5_repro_resumed.jsonl",
            "--summary-file",
            "metrics/sprint5_repro_resumed_summary.json",
            "--resume",
            str(interrupt / "last.pt"),
            "--max-steps",
            "4",
        ]
    )
    left, left_state = weights(continuous / "last.pt")
    right, right_state = weights(interrupt / "last.pt")
    worst = 0.0
    worst_name = ""
    for name, value in left.items():
        diff = float((value - right[name]).abs().max())
        if diff > worst:
            worst = diff
            worst_name = name
    report = {
        "worst_parameter": worst_name,
        "max_abs": worst,
        "tolerance": 1e-4,
        "within_tolerance": worst < 1e-4,
        "continuous_step": left_state["global_step"],
        "resumed_step": right_state["global_step"],
        "continuous_dropout_seed": left_state.get("dropout_seed"),
        "resumed_dropout_seed": right_state.get("dropout_seed"),
        "resumed_batches_completed": right_state.get("batches_completed"),
        "dataset_sha256_matches": left_state.get("dataset_sha256") == right_state.get("dataset_sha256"),
    }
    Path("metrics/sprint5_repro.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["within_tolerance"] or left_state["global_step"] != right_state["global_step"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
