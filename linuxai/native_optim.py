"""AdamW whose parameter update runs in the native CUDA kernel."""

from __future__ import annotations

import math

import torch

from linuxai.ops import ComputeOps


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 0.0) -> float:
    """Linear warmup followed by a cosine decay. ``step`` is zero-based."""
    step = max(0, int(step))
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / float(total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


class NativeAdamW:
    """Decoupled AdamW. Moments live next to the parameters and the step is native on CUDA."""

    def __init__(
        self,
        parameters,
        lr: float = 0.0003,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ops: ComputeOps | None = None,
    ) -> None:
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.ops = ops if ops is not None else ComputeOps()
        self.state: dict[int, dict] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            if set_to_none:
                parameter.grad = None
            else:
                parameter.grad.zero_()

    def step(self) -> None:
        beta1, beta2 = self.betas
        for parameter in self.parameters:
            if parameter.grad is None:
                continue
            slot = self.state.get(id(parameter))
            if slot is None:
                slot = {
                    "step": 0,
                    "exp_avg": torch.zeros_like(parameter),
                    "exp_avg_sq": torch.zeros_like(parameter),
                }
                self.state[id(parameter)] = slot
            slot["step"] += 1
            self.ops.adamw_step(
                parameter,
                parameter.grad,
                slot["exp_avg"],
                slot["exp_avg_sq"],
                lr=self.lr,
                beta1=beta1,
                beta2=beta2,
                eps=self.eps,
                weight_decay=self.weight_decay,
                step=slot["step"],
            )

    def state_dict(self) -> dict:
        states = []
        for parameter in self.parameters:
            slot = self.state.get(id(parameter))
            if slot is None:
                states.append(None)
            else:
                states.append(
                    {
                        "step": slot["step"],
                        "exp_avg": slot["exp_avg"].detach().cpu().clone(),
                        "exp_avg_sq": slot["exp_avg_sq"].detach().cpu().clone(),
                    }
                )
        return {
            "lr": self.lr,
            "betas": self.betas,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "param_states": states,
        }

    def load_state_dict(self, state: dict) -> None:
        self.lr = float(state["lr"])
        self.betas = tuple(state["betas"])
        self.eps = float(state["eps"])
        self.weight_decay = float(state["weight_decay"])
        self.state = {}
        for parameter, slot in zip(self.parameters, state["param_states"]):
            if slot is None:
                continue
            self.state[id(parameter)] = {
                "step": int(slot["step"]),
                "exp_avg": slot["exp_avg"].to(device=parameter.device, dtype=parameter.dtype),
                "exp_avg_sq": slot["exp_avg_sq"].to(device=parameter.device, dtype=parameter.dtype),
            }
