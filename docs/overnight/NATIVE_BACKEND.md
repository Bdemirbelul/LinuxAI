# Native and PyTorch operations

`ComputeOps` is the PyTorch reference. `NativeCudaOps`, installed with `Transformer.set_ops`, replaces the operations below when tensors are on CUDA. `--native` also turns autocast off and uses `NativeAdamW`.

| Operation | Native CUDA | Still PyTorch |
| --- | --- | --- |
| Matmul, including attention projections and the tied output | 16×16 tiled GEMM, fp32 accumulation | Reference path and CPU fallback |
| Add, including residual, bias, and positional add | Contiguous and strided fp32 kernels | Reference path |
| Scale, cast, masked fill | Elementwise kernels | Reference path |
| GELU | `0.5 * x * (1 + erf(x / sqrt(2)))` and its derivative | Reference path |
| Softmax | Stable max-subtract softmax and `y * (dy - sum(dy * y))` | Reference path |
| LayerNorm | Biased variance, `rsqrt(var + eps)`, parameter gradients | Reference path. Module weights are still `nn.Parameter` |
| Embedding | Gather, padding row skipped in the atomic scatter | Reference path |
| Masked mean cross-entropy | Row log-sum-exp, ignore index, grad `(p - one_hot) / count` | Reference path |
| Gradient accumulation | In-place add of contiguous gradient buffers. `--accum-steps` divides the loss before backward | The `.grad` slot is still a PyTorch tensor |
| Global grad clip | Sum of squares, then in-place scale when `max_norm / (norm + 1e-6) < 1` | Reference `clip_grad_norm_` |
| AdamW | Decoupled decay, then bias-corrected moments | Reference `torch.optim.AdamW` when `--native` is off |
| Elementwise multiply | Contiguous fp32/fp16/bf16 kernel, with broadcast done before launch | Reference path |
| Masked softmax | One block per row. Masked entries stay out of the max and the normalizer. An all-masked row is NaN | Reference path uses `-inf` fill then `torch.softmax` |
| Sum and max | Block reductions. Max ties split the incoming gradient evenly | Reference path |
| Dropout | Counter-hash mask, inverted scale `1/(1-p)`, stored on the manual tape and reused by the backward multiply. Evaluation and probability 0 skip the draw. | Same masks as the forward pass. A module replay that multiplies by those masks matches within `1e-4`. |
| Backward schedule | `linuxai.manual_backward.manual_gradients` calls the kernels in reverse and does not call `loss.backward()` | `linuxai.train --native` still uses `torch.autograd` to order the same kernels |
| Positions | The add and cast are native | The sine/cosine table is built once with PyTorch |
| Parameters and checkpoints | Adam moments are plain tensors | `nn.Parameter`, `DataLoader`, `torch.save` |
| Commands | Never executed | — |

## Equations and source

Attention scores, with `d` the head size:

```
scores = (Q K^T) / sqrt(d)
scores = -inf where the allow-mask is false
A = softmax(scores)
```

`linuxai/attention.py` calls `ops.matmul`, `ops.mul_scalar`, `ops.masked_softmax`, and `ops.dropout`. The CUDA code is `native/src/matmul.cu` and `native/src/ops.cu`. The fused masked-softmax kernel writes 0 on masked columns and NaN when a row has no kept column.

LayerNorm over the last dimension, matching `F.layer_norm` with the default biased variance:

```
mu = mean(x)
y = (x - mu) / sqrt(mean((x - mu)^2) + eps) * weight + bias
```

GELU is the exact erf form used by `F.gelu`, not the tanh approximation.

AdamW, matching the PyTorch documentation order for one element:

```
theta <- theta - lr * weight_decay * theta
m <- beta1 * m + (1 - beta1) * g
v <- beta2 * v + (1 - beta2) * g^2
theta <- theta - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
```

Cross-entropy is the mean of `logsumexp(logits) - logits[target]` over labels that are not the ignore index. An empty valid set returns NaN, as PyTorch does.
