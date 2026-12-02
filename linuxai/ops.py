"""Swappable math kernels.

The model calls this bundle instead of hard-coding PyTorch math. ``ComputeOps``
is the PyTorch reference. ``NativeCudaOps`` overrides the methods that have a
CUDA kernel and is installed with ``Transformer.set_ops``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComputeOps:
    """PyTorch reference for every math site the Transformer can swap."""

    def matmul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.matmul(left, right)

    def add(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return left + right

    def mul_scalar(self, tensor: torch.Tensor, scalar: float) -> torch.Tensor:
        return tensor * scalar

    def mul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return left * right

    def reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.float().sum()

    def reduce_max(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.numel() == 0:
            return torch.tensor(float("-inf"), device=tensor.device, dtype=torch.float32)
        return tensor.float().amax()

    def masked_softmax(self, tensor: torch.Tensor, keep_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
        keep = keep_mask if keep_mask.shape == tensor.shape else keep_mask.expand_as(tensor)
        return torch.softmax(tensor.masked_fill(~keep, float("-inf")), dim=dim)

    def dropout(self, tensor: torch.Tensor, p: float, training: bool) -> torch.Tensor:
        if (not training) or p == 0.0:
            return tensor
        if not 0.0 <= p < 1.0:
            raise RuntimeError("dropout probability must be in [0, 1)")
        return F.dropout(tensor, p, training=True)

    def cast(self, tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return tensor.to(dtype)

    def masked_fill_kept(self, tensor: torch.Tensor, keep_mask: torch.Tensor, value: float) -> torch.Tensor:
        keep = keep_mask if keep_mask.shape == tensor.shape else keep_mask.expand_as(tensor)
        return tensor.masked_fill(~keep, value)

    def gelu(self, tensor: torch.Tensor) -> torch.Tensor:
        return F.gelu(tensor)

    def softmax(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.softmax(tensor, dim=dim)

    def layer_norm(
        self,
        tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return F.layer_norm(tensor, (tensor.shape[-1],), weight, bias, eps)

    def embedding(self, tokens: torch.Tensor, weight: torch.Tensor, padding_idx: int | None) -> torch.Tensor:
        return F.embedding(tokens, weight, padding_idx=padding_idx)

    def cross_entropy(self, logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> torch.Tensor:
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=ignore_index)

    def accumulate_(self, destination: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        destination.add_(source)
        return destination

    def sum_squares(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.float().pow(2).sum()

    def scale_(self, tensor: torch.Tensor, scalar: float) -> torch.Tensor:
        tensor.mul_(scalar)
        return tensor

    def clip_grad_norm(self, parameters, max_norm: float) -> torch.Tensor:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def adamw_step(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        exp_avg: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        step: int,
    ) -> None:
        """One AdamW update. Decay is applied before the moment correction."""
        bias_c1 = 1.0 - beta1**step
        bias_c2 = 1.0 - beta2**step
        param.mul_(1.0 - lr * weight_decay)
        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_c2)).add_(eps)
        param.addcdiv_(exp_avg, denom, value=-lr / bias_c1)


DEFAULT_OPS = ComputeOps()


class ModularLinear(nn.Module):
    """Linear layer whose product and bias add go through ``ComputeOps``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        ops: ComputeOps | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.ops = ops if ops is not None else ComputeOps()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ops.matmul(x, self.weight.transpose(0, 1))
        if self.bias is not None:
            out = self.ops.add(out, self.bias)
        return out
