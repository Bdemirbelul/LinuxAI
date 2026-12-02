# Native training architecture

LinuxAI keeps two math backends. The native training command uses the manual backward schedule and the CUDA allocator in `linuxai_kernels.dll`. PyTorch remains the reference backend and the language that launches the full encoder-decoder schedule.

## Who owns the work

Python chooses the batch, the learning rate, and the checkpoint. It does not call `loss.backward()` on the native path. The arithmetic and the bytes live in the native library.

`linuxai.train --native` does this, in order:

1. Install `linuxai_pluggable_alloc` before any CUDA tensor exists.
2. Build the batch on that allocator.
3. Run `manual_gradients` for the forward pass, the masked cross-entropy, and the backward pass.
4. Add the gradients into `parameter.grad`, dividing by the accumulation count.
5. Apply the cosine schedule to `NativeAdamW.lr`.
6. Clip with the native sum-of-squares kernel.
7. Update every parameter with `linuxai_adamw`.
8. Run validation with the same forward schedule and `backward=False`.
9. Write `last.pt` through a temporary file and `os.replace`. Write `best.pt` the same way when validation improves.

`forbid_autograd` replaces `torch.autograd.backward`, `torch.autograd.grad`, and `Tensor.backward` for the duration of the native step. A call raises `RuntimeError`. The reference path, without `--native`, still uses `loss.backward()` and `torch.optim.AdamW`.

New native runs set dropout to 0. The manual schedule treats dropout as the identity, so a checkpoint whose dropout is not 0 is refused.

## Backends

`ComputeOps` in `linuxai/ops.py` is the reference. It calls PyTorch for every math site.

`NativeCudaOps` in `linuxai/cuda_ops.py` replaces those sites for CUDA tensors. `Transformer.set_ops` points the encoder, decoder, attention, feed-forward, embedding, and tied output projection at one bundle. Kernels are in `native/src/matmul.cu` and `native/src/ops.cu`. The loader accepts ABI 3.

`manual_gradients` replays the pre-norm encoder-decoder, including the tied embedding and output projection. It calls the native kernels directly. Activations are tensors whose storage comes from the installed allocator.

## Memory

`linuxai_pluggable_alloc` and `linuxai_pluggable_free` are the process CUDA allocator after `install_native_allocator`. Blocks are 512-byte aligned. A free returns the block to a size-class freelist. Unknown pointers increment an error counter and are not freed twice. `linuxai_allocator_stats` reports live bytes, reserved bytes, calls, and errors.

`DeviceBuffer` still owns one `cudaMalloc` block until `close`. `ScratchPool` still owns one block and rewinds 256-byte slices on `reset`. The standalone program uses `linuxai_device_alloc` for every buffer it creates. The Python training loop uses the freelist allocator, because a bump pool cannot free one activation while later activations are still live.

`native/src/train_entry.cu` is a separate executable, `native_train_step.exe`. It links only the native library. It trains a tied embedding and a linear projection with native embedding, GEMM, cross-entropy, and AdamW. It is the proof that those operations do not need PyTorch. The full encoder-decoder schedule stays in `manual_gradients` so there is one backward implementation.

## Optimizer and checkpoints

`NativeAdamW` keeps first and second moments beside each parameter. On CUDA fp32 the update is `linuxai_adamw`: decoupled weight decay, then bias-corrected moments. `cosine_warmup_lr` runs on the host. Step 0 with warmup 0 is the base learning rate.

A checkpoint holds the model, optimizer moments, epoch, global step, best validation loss, tokenizer path, history, dataset path and SHA-256, warmup, total steps, base learning rate, the native flag, and Python, torch, and CUDA RNG states. The write goes to `*.partial` and replaces the destination only after the write returns.

Five replayed steps on the memorization model differed from the live weights by a measured maximum of 2.26e-4. The largest entry was `decoder_layers.0.self_attn.k_proj.bias`. The same five-step procedure on a tiny model matched exactly. The gap that remains is the float `atomicAdd` in the embedding gradient and the loss reduction. Integer counts from those atomics are exact. This is tolerance-based reproducibility, not bit-exact reproducibility.

## Commands

Generated Linux commands are not executed. The model emits text. `linuxai.infer` prints a command and stops.
