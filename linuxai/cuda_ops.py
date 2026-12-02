"""Native CUDA matmul routed through ``Transformer.set_ops``.

``ComputeOps`` remains the PyTorch reference. ``NativeCudaOps`` replaces that
product with the tiled kernel in ``native/src/matmul.cu``. The kernel reads
strided, broadcast batch dimensions and accumulates in fp32.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

from linuxai.ops import ComputeOps
from linuxai.paths import ROOT

MAX_BATCH_RANK = 8
_DTYPE_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}
_LIBRARY: ctypes.CDLL | None = None


def kernel_dll_path() -> Path | None:
    candidates = [
        ROOT / "build" / "native" / "linuxai_kernels.dll",
        ROOT / "build" / "native" / "Release" / "linuxai_kernels.dll",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _cuda_bin() -> Path:
    cuda_path = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8")
    return Path(cuda_path) / "bin"


def load_library() -> ctypes.CDLL:
    global _LIBRARY
    if _LIBRARY is not None:
        return _LIBRARY
    dll = kernel_dll_path()
    if dll is None:
        raise FileNotFoundError("native kernel is not built; run scripts\\build_native.cmd")
    os.add_dll_directory(str(_cuda_bin()))
    os.add_dll_directory(str(dll.parent))
    library = ctypes.CDLL(str(dll))
    library.linuxai_kernel_abi.argtypes = []
    library.linuxai_kernel_abi.restype = ctypes.c_int
    library.linuxai_matmul.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    library.linuxai_matmul.restype = ctypes.c_int
    if library.linuxai_kernel_abi() != 3:
        raise RuntimeError("native kernel ABI does not match this Python module")
    from linuxai.native_kernels import bind_ops

    bind_ops(library)
    _LIBRARY = library
    return library


def _execution_dtype(left: torch.Tensor, right: torch.Tensor) -> torch.dtype:
    if left.is_cuda and torch.is_autocast_enabled():
        autocast_dtype = torch.get_autocast_gpu_dtype()
        if autocast_dtype in _DTYPE_CODE:
            return autocast_dtype
    return torch.result_type(left, right)


def _batch_strides(tensor: torch.Tensor, out_batch: tuple[int, ...]) -> list[int]:
    in_shape = tensor.shape[:-2]
    in_strides = tensor.stride()[:-2]
    pad = len(out_batch) - len(in_shape)
    sizes = (1,) * pad + tuple(in_shape)
    strides = (0,) * pad + tuple(int(item) for item in in_strides)
    aligned: list[int] = []
    for size, stride, out_size in zip(sizes, strides, out_batch):
        if size == out_size:
            aligned.append(stride)
        elif size == 1:
            aligned.append(0)
        else:
            raise RuntimeError(f"cannot broadcast batch {tuple(in_shape)} to {out_batch}")
    return aligned


def _shape_text(tensor: torch.Tensor) -> str:
    return "(" + ", ".join(str(size) for size in tensor.shape) + ")"


def _sum_to_shape(grad: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    while grad.ndim > len(shape):
        grad = grad.sum(dim=0)
    for index, size in enumerate(shape):
        if size == 1 and grad.shape[index] != 1:
            grad = grad.sum(dim=index, keepdim=True)
    return grad.reshape(shape)


def _launch(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    if out.numel() == 0:
        return
    if a.ndim < 2 or b.ndim < 2 or out.ndim < 2:
        raise RuntimeError("native matmul launch expects matrix dimensions")
    batch = out.shape[:-2]
    if len(batch) > MAX_BATCH_RANK:
        raise RuntimeError(f"native matmul supports at most {MAX_BATCH_RANK} batch dimensions")
    dtype_code = _DTYPE_CODE.get(out.dtype)
    if dtype_code is None:
        raise RuntimeError(f"native matmul does not support {out.dtype}")

    rank = len(batch)
    sizes = (ctypes.c_int32 * MAX_BATCH_RANK)(*([*batch, *([0] * (MAX_BATCH_RANK - rank))]))
    a_strides = (ctypes.c_int64 * MAX_BATCH_RANK)(*(_batch_strides(a, batch) + [0] * (MAX_BATCH_RANK - rank)))
    b_strides = (ctypes.c_int64 * MAX_BATCH_RANK)(*(_batch_strides(b, batch) + [0] * (MAX_BATCH_RANK - rank)))
    c_strides = (ctypes.c_int64 * MAX_BATCH_RANK)(*(_batch_strides(out, batch) + [0] * (MAX_BATCH_RANK - rank)))
    error = ctypes.create_string_buffer(512)
    torch.cuda.set_device(out.device)
    stream = torch.cuda.current_stream(out.device).cuda_stream
    status = load_library().linuxai_matmul(
        ctypes.c_void_p(a.data_ptr()),
        ctypes.c_void_p(b.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        dtype_code,
        out.device.index if out.device.index is not None else 0,
        rank,
        sizes,
        a_strides,
        b_strides,
        c_strides,
        int(a.shape[-2]),
        int(b.shape[-1]),
        int(a.shape[-1]),
        int(a.stride(-2)),
        int(a.stride(-1)),
        int(b.stride(-2)),
        int(b.stride(-1)),
        int(out.stride(-2)),
        int(out.stride(-1)),
        ctypes.c_uint64(stream),
        error,
        len(error),
    )
    if status != 0:
        message = error.value.decode() or f"native matmul failed with status {status}"
        raise RuntimeError(message)


def _native_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.ndim == 0 or right.ndim == 0:
        raise RuntimeError("native matmul expects vectors or matrices")
    left_was_vector = left.ndim == 1
    right_was_vector = right.ndim == 1
    if left_was_vector:
        left = left.unsqueeze(-2)
    if right_was_vector:
        right = right.unsqueeze(-1)
    if left.shape[-1] != right.shape[-2]:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({_shape_text(left)} and {_shape_text(right)})")
    batch = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
    out = torch.empty(batch + (left.shape[-2], right.shape[-1]), device=left.device, dtype=left.dtype)
    _launch(left, right, out)
    if left_was_vector and right_was_vector:
        return out.reshape(out.shape[:-2])
    if left_was_vector:
        return out.squeeze(-2)
    if right_was_vector:
        return out.squeeze(-1)
    return out


def _grad_left(grad: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.ndim == 1 and right.ndim == 1:
        return grad * right
    if left.ndim == 1:
        product = _native_matmul(grad.unsqueeze(-2), right.transpose(-2, -1))
        return _sum_to_shape(product, left.shape)
    if right.ndim == 1:
        product = _native_matmul(grad.unsqueeze(-1), right.unsqueeze(0))
        return _sum_to_shape(product, left.shape)
    return _sum_to_shape(_native_matmul(grad, right.transpose(-2, -1)), left.shape)


def _grad_right(grad: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.ndim == 1 and right.ndim == 1:
        return grad * left
    if right.ndim == 1:
        product = _native_matmul(left.transpose(-2, -1), grad.unsqueeze(-1)).squeeze(-1)
        return _sum_to_shape(product, right.shape)
    if left.ndim == 1:
        product = _native_matmul(left.unsqueeze(-1), grad.unsqueeze(-2))
        return _sum_to_shape(product, right.shape)
    return _sum_to_shape(_native_matmul(left.transpose(-2, -1), grad), right.shape)


class NativeMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        return _native_matmul(left, right)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        left, right = ctx.saved_tensors
        grad_left = _grad_left(grad, left, right) if ctx.needs_input_grad[0] else None
        grad_right = _grad_right(grad, left, right) if ctx.needs_input_grad[1] else None
        return grad_left, grad_right


class NativeCudaOps(ComputeOps):
    """``ComputeOps`` bundle whose CUDA products run in the native kernel."""

    def matmul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.device.type != "cuda" and right.device.type != "cuda":
            return torch.matmul(left, right)
        if left.device.type != "cuda" or right.device.type != "cuda" or left.device != right.device:
            raise RuntimeError("native matmul expects both tensors on the same CUDA device")
        dtype = _execution_dtype(left, right)
        if dtype not in _DTYPE_CODE:
            return torch.matmul(left, right)
        if left.dtype != dtype:
            left = left.to(dtype)
        if right.dtype != dtype:
            right = right.to(dtype)
        return NativeMatmul.apply(left, right)

    def add(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.device.type != "cuda" or right.device.type != "cuda":
            return super().add(left, right)
        from linuxai.native_kernels import NativeAdd

        return NativeAdd.apply(left, right)

    def mul_scalar(self, tensor: torch.Tensor, scalar: float) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().mul_scalar(tensor, scalar)
        from linuxai.native_kernels import NativeScale

        return NativeScale.apply(tensor, float(scalar))

    def mul(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if left.device.type != "cuda" or right.device.type != "cuda":
            return super().mul(left, right)
        from linuxai.native_kernels import NativeMul

        return NativeMul.apply(left, right)

    def reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().reduce_sum(tensor)
        from linuxai.native_kernels import NativeReduceSum

        return NativeReduceSum.apply(tensor)

    def reduce_max(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().reduce_max(tensor)
        from linuxai.native_kernels import NativeReduceMax

        return NativeReduceMax.apply(tensor)

    def masked_softmax(self, tensor: torch.Tensor, keep_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().masked_softmax(tensor, keep_mask, dim)
        from linuxai.native_kernels import NativeMaskedSoftmax

        if dim < 0:
            dim += tensor.ndim
        keep = keep_mask if keep_mask.shape == tensor.shape else keep_mask.expand_as(tensor)
        if dim != tensor.ndim - 1:
            moved = NativeMaskedSoftmax.apply(tensor.movedim(dim, -1), keep.movedim(dim, -1))
            return moved.movedim(-1, dim)
        return NativeMaskedSoftmax.apply(tensor, keep)

    def dropout(self, tensor: torch.Tensor, p: float, training: bool) -> torch.Tensor:
        if tensor.device.type != "cuda" or tensor.dtype != torch.float32:
            return super().dropout(tensor, p, training)
        if (not training) or p == 0.0:
            return tensor
        if not 0.0 <= p < 1.0:
            raise RuntimeError("dropout probability must be in [0, 1)")
        from linuxai.native_kernels import NativeDropout

        return NativeDropout.apply(tensor, float(p))

    def cast(self, tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if tensor.device.type != "cuda" or tensor.dtype == dtype:
            return super().cast(tensor, dtype)
        from linuxai.native_kernels import NativeCast

        return NativeCast.apply(tensor, dtype)

    def masked_fill_kept(self, tensor: torch.Tensor, keep_mask: torch.Tensor, value: float) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().masked_fill_kept(tensor, keep_mask, value)
        from linuxai.native_kernels import NativeMaskedFill

        return NativeMaskedFill.apply(tensor, keep_mask, float(value))

    def gelu(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().gelu(tensor)
        from linuxai.native_kernels import NativeGelu

        return NativeGelu.apply(tensor)

    def softmax(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().softmax(tensor, dim)
        from linuxai.native_kernels import NativeSoftmax

        if dim < 0:
            dim += tensor.ndim
        if dim != tensor.ndim - 1:
            return NativeSoftmax.apply(tensor.movedim(dim, -1)).movedim(-1, dim)
        return NativeSoftmax.apply(tensor)

    def layer_norm(self, tensor: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().layer_norm(tensor, weight, bias, eps)
        from linuxai.native_kernels import NativeLayerNorm, cast

        work = tensor if tensor.dtype == torch.float32 else cast(tensor, torch.float32)
        result = NativeLayerNorm.apply(work, weight, bias, float(eps))
        if tensor.dtype == torch.float32 or torch.is_autocast_enabled():
            return result
        return cast(result, tensor.dtype)

    def embedding(self, tokens: torch.Tensor, weight: torch.Tensor, padding_idx: int | None) -> torch.Tensor:
        if weight.device.type != "cuda":
            return super().embedding(tokens, weight, padding_idx)
        from linuxai.native_kernels import NativeEmbedding

        return NativeEmbedding.apply(tokens, weight, -1 if padding_idx is None else int(padding_idx))

    def cross_entropy(self, logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> torch.Tensor:
        if logits.device.type != "cuda":
            return super().cross_entropy(logits, target, ignore_index)
        from linuxai.native_kernels import NativeCrossEntropy

        return NativeCrossEntropy.apply(logits, target, int(ignore_index))

    def accumulate_(self, destination: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        if destination.device.type != "cuda":
            return super().accumulate_(destination, source)
        from linuxai.native_kernels import add_inplace, add_strided, broadcast_add

        if destination.is_contiguous() and source.is_contiguous() and source.dtype == destination.dtype:
            add_inplace(destination, source)
            return destination
        if destination.dtype == torch.float32:
            add_strided(destination, source if source.dtype == torch.float32 else source.float(), destination)
            return destination
        from linuxai.native_kernels import broadcast_add

        destination.copy_(broadcast_add(destination, source))
        return destination

    def sum_squares(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().sum_squares(tensor)
        from linuxai.native_kernels import sum_squares

        acc = torch.zeros((), device=tensor.device, dtype=torch.float32)
        sum_squares(tensor, acc)
        return acc

    def scale_(self, tensor: torch.Tensor, scalar: float) -> torch.Tensor:
        if tensor.device.type != "cuda":
            return super().scale_(tensor, scalar)
        from linuxai.native_kernels import scale, scale_inplace

        if tensor.is_contiguous():
            scale_inplace(tensor, scalar)
        else:
            tensor.copy_(scale(tensor, scalar))
        return tensor

    def clip_grad_norm(self, parameters, max_norm: float) -> torch.Tensor:
        grads = [parameter.grad for parameter in parameters if getattr(parameter, "grad", None) is not None]
        if not grads or grads[0].device.type != "cuda":
            return super().clip_grad_norm(parameters, max_norm)
        from linuxai.native_kernels import sum_squares

        acc = torch.zeros((), device=grads[0].device, dtype=torch.float32)
        for grad in grads:
            sum_squares(grad, acc)
        norm = float(acc.item()) ** 0.5
        coef = max_norm / (norm + 1e-6)
        if coef < 1.0:
            for grad in grads:
                self.scale_(grad, coef)
        return torch.tensor(norm, device=grads[0].device)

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
        if param.device.type != "cuda" or param.dtype != torch.float32:
            return super().adamw_step(
                param, grad, exp_avg, exp_avg_sq, lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay, step=step
            )
        from linuxai.native_kernels import adamw

        bias_c1 = 1.0 - beta1**step
        bias_c2 = 1.0 - beta2**step
        flat_grad = grad if grad.dtype == torch.float32 else grad.float()
        adamw(param.view(-1), flat_grad.contiguous().view(-1), exp_avg.view(-1), exp_avg_sq.view(-1), lr, beta1, beta2, eps, weight_decay, bias_c1, bias_c2)
