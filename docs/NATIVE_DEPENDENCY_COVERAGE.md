# Native dependency coverage

The production native path is `linuxai.train --native` after `install_native_allocator`. Python is the orchestration layer. It does not own the GPU bytes and it does not call autograd. The reference path without `--native` is unchanged.

`native_train_step.exe` runs a tied-embedding training step with no PyTorch link. The full encoder-decoder schedule is the Python manual schedule, on purpose, so the backward implementation exists once.

| Operation | Native implementation | Memory owner | Gradient | PyTorch dependency | Numerical validation | Integration |
| --- | --- | --- | --- | --- | --- | --- |
| Matmul | `linuxai_matmul`, 16x16 tiled GEMM | Pluggable allocator, or `linuxai_device_alloc` in the executable | Two more GEMMs in `manual_gradients` | None on the native path | Manual vs autograd < 1e-4; vs reference < 5e-3 | Training and executable |
| Add, multiply, scale, cast, masked fill | `linuxai_add`, `linuxai_mul`, `linuxai_scale`, `linuxai_cast`, `linuxai_masked_fill_kept` | Pluggable allocator | Analytic kernels or the identity scale | None for the arithmetic | Multiply matches PyTorch, including non-contiguous inputs | Training |
| Sum, sum of squares, column sum, maximum | Reduction kernels in `ops.cu` | Pluggable allocator | Max ties split the gradient; sum gradient is ones | None for the arithmetic | Sum of 10007 and max match PyTorch | Clip and backward |
| Softmax and masked softmax | Fused row kernels, masked entries stay out of the max and the normalizer | Pluggable allocator | Native softmax backward | None for the arithmetic | Matches `-inf` then softmax, including a non-final dimension | Attention |
| LayerNorm | `linuxai_layernorm` and `linuxai_layernorm_backward` | Pluggable allocator | Native weight, bias, and input gradients | None for the arithmetic | Matches `F.layer_norm` and a central difference at width 7 | Training |
| GELU | Exact erf form | Pluggable allocator | Native `gelu_backward` | None for the arithmetic | Matches `F.gelu`, including input 8 | Training |
| Embedding | Lookup and padding-aware atomic scatter | Pluggable allocator | `linuxai_embedding_backward` | None for the arithmetic | Padding gradient test; central difference on `embed.weight` | Training and executable |
| Cross-entropy | Masked mean, ignore index excluded | Pluggable allocator | Native `dlogits` | None for the arithmetic | Ignore-index test; loss matches the manual forward | Training and executable |
| Dropout | Counter-hash mask, inverted scale `1/(1-p)` | Pluggable allocator when the kernel runs | `grad * mask` | None for the kernel | Seed 1234, p=0.25, 10000 elements | Not used by `--native`. Dropout is 0 there |
| AdamW | `linuxai_adamw` | Moments live on the pluggable allocator | Not a gradient | None for the update | Three steps match `torch.optim.AdamW` | Training and executable |
| Clip and accumulation | Sum of squares, scale, in-place add | Pluggable allocator | Uses the manual gradients | None | Multi-step parameter trajectory within 5e-3 of the reference | Training |
| Learning-rate schedule | Host `cosine_warmup_lr` | Host scalar | None | None | Step 0 of warmup 2 at 1e-3 is 5e-4 | Training writes `NativeAdamW.lr` |
| Full backward order | `manual_gradients` | Activations on the pluggable allocator | Every trainable parameter, plus `position.pe` for checks | Python launches the kernels. No autograd | Family central differences; odd width 12; autograd call raises | `linuxai.train --native` |
| Standalone step | `native_train_step.exe` | `linuxai_device_alloc` | Embedding plus projection | No PyTorch linked | Loss fell from 2.77421951 to 1.51514518 in 30 steps | Separate executable |
| Data loader, tokenizer, checkpoints | Host code | Host files and the checkpoint tensor dump | None | PyTorch `DataLoader` and `torch.save` for the full model | Dataset SHA-256 recorded in the checkpoint | Orchestration only |
| Reference training | `ComputeOps`, `loss.backward`, `torch.optim.AdamW` | PyTorch caching allocator | Autograd | The whole step | Comparison target | Available without `--native` |

## Boundary

These four statements are different:

- Native CUDA computation: the matmul, elementwise, normalization, softmax, embedding, cross-entropy, AdamW, and clip kernels run in `linuxai_kernels.dll`.
- Autograd-independent training: `linuxai.train --native` calls `manual_gradients` under `forbid_autograd`. It does not call `loss.backward()`.
- Native memory ownership: after `install_native_allocator`, CUDA tensor storage comes from the freelist in `memory.cu`. A logged live-byte sample is the post-step resident set. Reserved bytes are the freelist high-water and are not the same number as `nvidia-smi` memory used.
- Fully standalone C++/CUDA training: `native_train_step.exe` is a tied embedding with no PyTorch link. The full encoder-decoder is still launched from Python. That standalone Transformer has not been demonstrated.

A native training process still imports PyTorch. The import builds the module graph, moves batches, and calls the DLL. After installation, CUDA tensor storage is the native freelist. The tests in `tests/test_native_train.py` refuse the step if autograd is invoked, compare three native updates with the reference, and run a subprocess whose allocator stats show a stable live set and a stable reserved set with zero errors.

Compute Sanitizer memcheck on `native_train_step.exe` reported 0 errors (`metrics/sprint3_sanitizer.txt`).
