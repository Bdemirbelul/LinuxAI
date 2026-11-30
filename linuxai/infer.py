"""Load a checkpoint and translate one instruction. The command is not executed."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.model import Transformer
from linuxai.paths import CHECKPOINT_DIR, DATA_DIR
from linuxai.tokenizer import CommandTokenizer
from linuxai.validate import validate_command


def predict(checkpoint: Path, instruction: str, tokenizer_path: Path, device: torch.device) -> str:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    stored = Path(payload.get("tokenizer_path", tokenizer_path))
    tokenizer = CommandTokenizer.load(stored if stored.exists() else tokenizer_path)
    config = ModelConfig.from_dict(payload["model_config"])
    model = Transformer(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    source = torch.tensor([tokenizer.encode(instruction, config.max_len)], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.generate(source, max_len=config.max_len)
    return tokenizer.decode(output[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate one instruction. Does not execute the command.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "best.pt")
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer.json")
    parser.add_argument("--instruction", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    command = predict(args.checkpoint, args.instruction, args.tokenizer, device)
    valid, reason = validate_command(command)
    print(f"instruction: {args.instruction}")
    print(f"command: {command}")
    print(f"syntax_valid: {valid} ({reason})")
    print("executed: false")


if __name__ == "__main__":
    main()
