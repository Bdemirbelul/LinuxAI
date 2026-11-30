"""Model and training hyperparameters for sprint 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 256
    n_heads: int = 8
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1
    max_len: int = 128
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    max_epochs: int = 30
    lr: float = 0.0003
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    patience: int = 5
    min_delta: float = 0.0
    use_bf16: bool = True
    num_workers: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
