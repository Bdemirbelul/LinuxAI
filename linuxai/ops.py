"""Swappable math kernels.

Attention and the feed-forward network call into ``ComputeOps`` instead of
hard-coding ``torch.matmul``. A later sprint can replace ``matmul`` with a
custom CUDA kernel without rewriting the Transformer.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ComputeOps:
    """Kernel bundle. Override ``matmul`` to plug in a custom CUDA kernel."""

    def matmul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.matmul(left, right)


DEFAULT_OPS = ComputeOps()


class ModularLinear(nn.Module):
    """Linear layer whose product goes through ``ComputeOps.matmul``."""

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
            out = out + self.bias
        return out
