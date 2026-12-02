# GPU memory ownership

The Sprint 4 report mixed two measurements from different runs.

- `4.65 GB` is native freelist reserved memory during the microbatch-8, accumulation-2 continuation. It is `allocator_stats()["reserved_bytes"]`, logged as `gpu_peak_gb` on the epoch-8 checkpoint summary.
- `53 MiB` free is `nvidia-smi` during the earlier batch-16 epoch, when the same freelist had reserved about `10.60 GB` on a `12227 MiB` device. The process was stopped for that reason.

Live memory after a step, reserved freelist memory, and `nvidia-smi` used memory are three different quantities. `torch.cuda.memory_allocated` and `torch.cuda.memory_reserved` cannot be read after the pluggable allocator is installed. PyTorch raises `CUDAPluggableAllocator does not yet support getDeviceStats`.

## What owns the bytes

Python builds the module and launches kernels. After `install_native_allocator()`, `torch.empty` on CUDA calls `linuxai_pluggable_alloc` in `native/src/memory.cu`. A free returns the block to a freelist. It does not call `cudaFree`. `DeviceBuffer` is a separate `cudaMalloc` owner used outside this tape. `ScratchPool` is a bump allocator and is not the training tape. The tape is the set of PyTorch tensors retained by `manual_gradients` until the step returns.

Parameter storage for the 8,422,400-parameter model is `33,689,600` bytes. AdamW keeps two moment tensors, `67,379,200` bytes. Gradients are another parameter-sized tensor while the step is applying them. After the step, live allocator memory on a short batch was `139,218,944` bytes. That is parameters, gradients, moments, and a small amount of leftover tape, not the multi-gigabyte reserved figure.

## Repeated steps

On one repeated batch of 8 short training rows, live memory was unchanged from step 2 through step 4 (`live_growth_bytes` 0). Reserved memory rose when a new size appeared and then stayed at `238,082,048` bytes. One dropout-0.1 step on that same batch added `19,922,944` reserved bytes for the new mask sizes and did not increase live memory after the step. Dropout masks are stored only for the backward pass and are freed with the rest of the tape.

A single batch of 16 sequences of length 128 reserved `1,062,866,944` bytes and left live memory at `168,611,840` bytes. `nvidia-smi` reported `1360 MB` used. One step at batch 16 does not fill the GPU.

Walking lengths 16, 24, ..., 128 at batch 8 is what grows the freelist. Each new shape is a new size. The old exact-size freelist, aligned only to 512 bytes, kept every size. Reserved memory after that walk was `3,350,453,760` bytes while live memory stayed `151,686,656` bytes, and `nvidia-smi` reported `3954 MB`. A full epoch of real lengths does the same thing at larger scale. That is the route from a 1 GB step to the 4.65 GB and 10.6 GB reserved totals.

## Reuse change

`align_block` now rounds each allocation up to the next power of two, with a 512-byte minimum. Free still returns the actual block, so a later request in the same bucket reuses it. The same length walk then reserved `1,158,461,440` bytes. Live memory stayed `151,818,240` bytes. `nvidia-smi` fell from `3954 MB` to `1452 MB`. The before file is `metrics/sprint5_memory_before.json` and the after file is `metrics/sprint5_memory.json`.

This is still not full native ownership of the encoder-decoder. Python and PyTorch still own the module, the step loop, and the tensor objects. The freelist owns the CUDA blocks those tensors view.
