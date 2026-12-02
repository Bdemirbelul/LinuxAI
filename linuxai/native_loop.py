"""Native training step used by ``linuxai.train --native``.

The step calls ``manual_gradients`` and ``NativeAdamW``. It does not call
``loss.backward``. Python chooses the batch and writes the checkpoint.
"""

from __future__ import annotations

import torch

from linuxai.native_kernels import add_inplace, scale
from linuxai.native_optim import cosine_warmup_lr


class _Forbidden:
    def __enter__(self):
        self._backward = torch.autograd.backward
        self._grad = torch.autograd.grad
        self._tensor_backward = torch.Tensor.backward

        def boom(*_args, **_kwargs):
            raise RuntimeError("native training path invoked PyTorch autograd")

        torch.autograd.backward = boom
        torch.autograd.grad = boom
        torch.Tensor.backward = boom
        return self

    def __exit__(self, exc_type, exc, tb):
        torch.autograd.backward = self._backward
        torch.autograd.grad = self._grad
        torch.Tensor.backward = self._tensor_backward
        return False


def forbid_autograd():
    return _Forbidden()


def scheduled_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    return cosine_warmup_lr(step, total_steps, warmup_steps, base_lr)


def continuation_schedule(
    global_step: int,
    steps_per_epoch: int,
    requested_epochs: int,
    saved_total: int,
    saved_offset: int = 0,
    saved_end: int = 0,
) -> tuple[int, int, int]:
    """Return ``(step_offset, horizon, schedule_end_step)`` for a resumed cosine.

    The same budget keeps the checkpoint horizon, so a mid-epoch resume does not
    move the learning rate. A longer ``--epochs`` budget starts a new warmup and
    cosine at the current step instead of continuing a schedule that has already
    reached its final learning rate.
    """
    requested_end = int(steps_per_epoch) * int(requested_epochs)
    if saved_end and requested_end <= saved_end:
        return int(saved_offset), int(saved_total), int(saved_end)
    if saved_total and requested_end <= int(saved_total) and int(saved_offset) == 0:
        return 0, int(saved_total), int(saved_total)
    offset = int(global_step)
    horizon = max(1, requested_end - offset)
    return offset, horizon, offset + horizon


def apply_grads(model, grads: dict, scale_value: float) -> None:
    for name, param in model.named_parameters():
        grad = grads[name]
        if scale_value != 1.0:
            grad = scale(grad, scale_value)
        if param.grad is None:
            param.grad = grad
        else:
            add_inplace(param.grad, grad if grad.is_contiguous() else grad.contiguous())
        if not torch.isfinite(param.grad).all():
            raise RuntimeError(f"non-finite gradient for {name}")
