"""CUDA launches and autograd wrappers for the non-matmul native kernels."""

from __future__ import annotations

import ctypes

import torch

_DTYPE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_BOUND = False


def bind_ops(library: ctypes.CDLL) -> None:
    global _BOUND
    if _BOUND:
        return
    i32 = ctypes.c_int
    i64 = ctypes.c_int64
    f32 = ctypes.c_float
    u64 = ctypes.c_uint64
    vp = ctypes.c_void_p
    tail = [i32, u64, ctypes.c_char_p, i32]
    specs = {
        "linuxai_add": [vp, vp, vp, i64, i32, *tail],
        "linuxai_add_inplace": [vp, vp, i64, i32, *tail],
        "linuxai_add_strided": [vp, vp, vp, i32, i32, i32, ctypes.POINTER(i64), ctypes.POINTER(i64), ctypes.POINTER(i64), ctypes.POINTER(i64), i64, *tail[1:]],
        "linuxai_cast": [vp, vp, i64, i32, i32, *tail],
        "linuxai_scale": [vp, vp, i64, f32, i32, *tail],
        "linuxai_scale_inplace": [vp, i64, f32, i32, *tail],
        "linuxai_masked_fill_kept": [vp, ctypes.POINTER(ctypes.c_uint8), vp, i64, f32, i32, *tail],
        "linuxai_gelu": [vp, vp, i64, i32, *tail],
        "linuxai_gelu_backward": [vp, vp, vp, i64, i32, *tail],
        "linuxai_softmax": [vp, vp, i64, i64, i32, *tail],
        "linuxai_softmax_backward": [vp, vp, vp, i64, i64, i32, *tail],
        "linuxai_layernorm": [vp, vp, vp, vp, vp, vp, i64, i64, f32, *tail],
        "linuxai_layernorm_backward": [vp, vp, vp, vp, vp, vp, vp, vp, i64, i64, *tail],
        "linuxai_embedding": [vp, vp, vp, i64, i64, i64, i32, *tail],
        "linuxai_embedding_backward": [vp, vp, vp, i64, i64, i32, *tail],
        "linuxai_cross_entropy_forward": [vp, vp, vp, vp, vp, i64, i64, i32, *tail],
        "linuxai_cross_entropy_backward": [vp, vp, vp, vp, f32, i64, i64, i32, *tail],
        "linuxai_sum_squares": [vp, vp, i64, *tail],
        "linuxai_sum_columns": [vp, vp, i64, i64, *tail],
        "linuxai_adamw": [vp, vp, vp, vp, i64, f32, f32, f32, f32, f32, f32, f32, *tail],
        "linuxai_mul": [vp, vp, vp, i64, i32, *tail],
        "linuxai_fill": [vp, i64, f32, *tail],
        "linuxai_reduce_sum": [vp, vp, i64, *tail],
        "linuxai_reduce_max": [vp, vp, i64, *tail],
        "linuxai_reduce_max_backward": [vp, vp, vp, vp, i64, *tail],
        "linuxai_masked_softmax": [vp, ctypes.POINTER(ctypes.c_uint8), vp, i64, i64, *tail],
        "linuxai_dropout": [vp, vp, vp, i64, f32, ctypes.c_uint32, i32, *tail],
        "linuxai_dropout_backward": [vp, vp, vp, i64, *tail],
        "linuxai_device_alloc": [ctypes.POINTER(vp), i64, i32, ctypes.c_char_p, i32],
        "linuxai_device_free": [vp, i32, ctypes.c_char_p, i32],
        "linuxai_memcpy_h2d": [vp, vp, i64, i32, u64, ctypes.c_char_p, i32],
        "linuxai_memcpy_d2h": [vp, vp, i64, i32, u64, ctypes.c_char_p, i32],
        "linuxai_device_synchronize": [i32, ctypes.c_char_p, i32],
        "linuxai_pool_create": [ctypes.POINTER(vp), i64, i32, ctypes.c_char_p, i32],
        "linuxai_pool_acquire": [vp, ctypes.POINTER(vp), i64, ctypes.c_char_p, i32],
        "linuxai_pool_reset": [vp, ctypes.c_char_p, i32],
        "linuxai_pool_destroy": [vp, ctypes.c_char_p, i32],
        "linuxai_tensor_describe": [ctypes.POINTER(i64), i32, i32, ctypes.c_void_p, ctypes.c_char_p, i32],
    }
    # add_strided's device/stream tail was hand-packed because rank sits before the arrays.
    specs["linuxai_add_strided"] = [
        vp, vp, vp, i32, i32, i32,
        ctypes.POINTER(i64), ctypes.POINTER(i64), ctypes.POINTER(i64), ctypes.POINTER(i64), i64,
        u64, ctypes.c_char_p, i32,
    ]
    for name, argtypes in specs.items():
        fn = getattr(library, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
    _BOUND = True


def _library():
    from linuxai.cuda_ops import load_library

    return load_library()


def _code(dtype: torch.dtype) -> int:
    try:
        return _DTYPE[dtype]
    except KeyError as exc:
        raise RuntimeError(f"native kernel does not support {dtype}") from exc


def _index(tensor: torch.Tensor) -> int:
    return 0 if tensor.device.index is None else int(tensor.device.index)


def _stream(tensor: torch.Tensor) -> int:
    return int(torch.cuda.current_stream(tensor.device).cuda_stream)


def _check(status: int, error: ctypes.Array, what: str) -> None:
    if status != 0:
        message = error.value.decode() or what
        raise RuntimeError(message)


def _error() -> ctypes.Array:
    return ctypes.create_string_buffer(512)


def _ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def add_contiguous(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> None:
    error = _error()
    status = _library().linuxai_add(
        _ptr(left), _ptr(right), _ptr(out), int(out.numel()), _code(out.dtype), _index(out), _stream(out), error, len(error)
    )
    _check(status, error, "add")


def add_inplace(destination: torch.Tensor, source: torch.Tensor) -> None:
    error = _error()
    status = _library().linuxai_add_inplace(
        _ptr(destination), _ptr(source), int(destination.numel()), _code(destination.dtype), _index(destination), _stream(destination), error, len(error)
    )
    _check(status, error, "add inplace")


def add_strided(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> None:
    rank = out.ndim
    sizes = (ctypes.c_int64 * 8)(*list(out.shape) + [0] * (8 - rank))
    def strides(tensor: torch.Tensor) -> ctypes.Array:
        aligned = _broadcast_strides(tensor, tuple(out.shape))
        return (ctypes.c_int64 * 8)(*aligned + [0] * (8 - rank))

    error = _error()
    status = _library().linuxai_add_strided(
        _ptr(left), _ptr(right), _ptr(out), _code(out.dtype), _index(out), rank, sizes, strides(left), strides(right), strides(out),
        int(out.numel()), _stream(out), error, len(error),
    )
    _check(status, error, "strided add")


def _broadcast_strides(tensor: torch.Tensor, out_shape: tuple[int, ...]) -> list[int]:
    pad = len(out_shape) - tensor.ndim
    sizes = (1,) * pad + tuple(tensor.shape)
    strides = (0,) * pad + tuple(int(item) for item in tensor.stride())
    aligned = []
    for size, stride, out_size in zip(sizes, strides, out_shape):
        if size == out_size:
            aligned.append(stride)
        elif size == 1:
            aligned.append(0)
        else:
            raise RuntimeError(f"cannot broadcast {tuple(tensor.shape)} to {out_shape}")
    return aligned


def cast(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if tensor.dtype == dtype:
        return tensor
    out = torch.empty(tensor.shape, device=tensor.device, dtype=dtype)
    flat_in = tensor.contiguous().view(-1)
    flat_out = out.view(-1)
    error = _error()
    status = _library().linuxai_cast(
        _ptr(flat_in), _ptr(flat_out), int(flat_out.numel()), _code(tensor.dtype), _code(dtype), _index(out), _stream(out), error, len(error)
    )
    _check(status, error, "cast")
    return out


def scale(tensor: torch.Tensor, scalar: float) -> torch.Tensor:
    out = torch.empty_like(tensor)
    flat_in = tensor.contiguous().view(-1)
    flat_out = out.view(-1)
    error = _error()
    status = _library().linuxai_scale(
        _ptr(flat_in), _ptr(flat_out), int(flat_out.numel()), float(scalar), _code(tensor.dtype), _index(out), _stream(out), error, len(error)
    )
    _check(status, error, "scale")
    return out.reshape(tensor.shape)


def scale_inplace(tensor: torch.Tensor, scalar: float) -> None:
    flat = tensor.contiguous()
    if flat.data_ptr() != tensor.data_ptr():
        raise RuntimeError("in-place scale requires a contiguous tensor")
    error = _error()
    status = _library().linuxai_scale_inplace(
        _ptr(flat), int(flat.numel()), float(scalar), _code(tensor.dtype), _index(tensor), _stream(tensor), error, len(error)
    )
    _check(status, error, "scale inplace")


def masked_fill_kept(tensor: torch.Tensor, keep: torch.Tensor, value: float) -> torch.Tensor:
    keep = keep.expand_as(tensor).contiguous().to(torch.uint8)
    source = tensor.contiguous()
    out = torch.empty_like(source)
    error = _error()
    status = _library().linuxai_masked_fill_kept(
        _ptr(source.view(-1)),
        ctypes.cast(keep.view(-1).data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        _ptr(out.view(-1)),
        int(out.numel()),
        float(value),
        _code(tensor.dtype),
        _index(tensor),
        _stream(tensor),
        error,
        len(error),
    )
    _check(status, error, "masked fill")
    return out.reshape(tensor.shape)


def gelu(tensor: torch.Tensor) -> torch.Tensor:
    source = tensor.contiguous()
    out = torch.empty_like(source)
    error = _error()
    status = _library().linuxai_gelu(
        _ptr(source.view(-1)), _ptr(out.view(-1)), int(out.numel()), _code(tensor.dtype), _index(tensor), _stream(tensor), error, len(error)
    )
    _check(status, error, "gelu")
    return out.reshape(tensor.shape)


def gelu_backward(tensor: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    source = tensor.contiguous()
    grad_c = grad.contiguous()
    out = torch.empty_like(source)
    error = _error()
    status = _library().linuxai_gelu_backward(
        _ptr(source.view(-1)), _ptr(grad_c.view(-1)), _ptr(out.view(-1)), int(out.numel()), _code(tensor.dtype), _index(tensor), _stream(tensor), error, len(error)
    )
    _check(status, error, "gelu backward")
    return out.reshape(tensor.shape)


def _rows_cols(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    cols = int(tensor.shape[-1])
    rows = int(tensor.numel() // cols) if cols else 0
    return tensor.reshape(rows, cols).contiguous(), rows, cols


def softmax_last(tensor: torch.Tensor) -> torch.Tensor:
    flat, rows, cols = _rows_cols(tensor)
    out = torch.empty_like(flat)
    error = _error()
    status = _library().linuxai_softmax(
        _ptr(flat), _ptr(out), rows, cols, _code(tensor.dtype), _index(tensor), _stream(tensor), error, len(error)
    )
    _check(status, error, "softmax")
    return out.reshape(tensor.shape)


def softmax_backward(probs: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    flat_p, rows, cols = _rows_cols(probs)
    flat_g = grad.reshape(rows, cols).contiguous()
    out = torch.empty_like(flat_p)
    error = _error()
    status = _library().linuxai_softmax_backward(
        _ptr(flat_p), _ptr(flat_g), _ptr(out), rows, cols, _code(probs.dtype), _index(probs), _stream(probs), error, len(error)
    )
    _check(status, error, "softmax backward")
    return out.reshape(probs.shape)


def layernorm(tensor: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat, rows, cols = _rows_cols(tensor)
    out = torch.empty_like(flat)
    mean = torch.empty(rows, device=tensor.device, dtype=torch.float32)
    rstd = torch.empty(rows, device=tensor.device, dtype=torch.float32)
    error = _error()
    status = _library().linuxai_layernorm(
        _ptr(flat), _ptr(weight.contiguous()), _ptr(bias.contiguous()), _ptr(out), _ptr(mean), _ptr(rstd), rows, cols, float(eps),
        _index(tensor), _stream(tensor), error, len(error),
    )
    _check(status, error, "layer norm")
    return out.reshape(tensor.shape), mean, rstd


def layernorm_backward(grad, flat_x, weight, mean, rstd) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = flat_x.shape
    grad_flat = grad.reshape(rows, cols).contiguous()
    grad_x = torch.empty_like(flat_x)
    grad_weight = torch.empty_like(weight)
    grad_bias = torch.empty_like(weight)
    error = _error()
    status = _library().linuxai_layernorm_backward(
        _ptr(grad_flat), _ptr(flat_x), _ptr(weight.contiguous()), _ptr(mean), _ptr(rstd), _ptr(grad_x), _ptr(grad_weight), _ptr(grad_bias),
        rows, cols, _index(grad), _stream(grad), error, len(error),
    )
    _check(status, error, "layer norm backward")
    return grad_x, grad_weight, grad_bias


def embedding(tokens: torch.Tensor, weight: torch.Tensor, padding_idx: int) -> torch.Tensor:
    ids = tokens.contiguous().view(-1).to(torch.int64)
    out = torch.empty(ids.shape[0], weight.shape[1], device=weight.device, dtype=weight.dtype)
    error = _error()
    status = _library().linuxai_embedding(
        _ptr(ids), _ptr(weight.contiguous()), _ptr(out), int(ids.numel()), int(weight.shape[0]), int(weight.shape[1]), int(padding_idx),
        _index(weight), _stream(weight), error, len(error),
    )
    _check(status, error, "embedding")
    return out.reshape(*tokens.shape, weight.shape[1])


def embedding_backward(tokens: torch.Tensor, grad: torch.Tensor, weight: torch.Tensor, padding_idx: int) -> torch.Tensor:
    ids = tokens.contiguous().view(-1).to(torch.int64)
    grad_flat = grad.reshape(ids.shape[0], weight.shape[1]).contiguous()
    grad_weight = torch.zeros_like(weight)
    error = _error()
    status = _library().linuxai_embedding_backward(
        _ptr(ids), _ptr(grad_flat), _ptr(grad_weight), int(ids.numel()), int(weight.shape[1]), int(padding_idx),
        _index(weight), _stream(weight), error, len(error),
    )
    _check(status, error, "embedding backward")
    return grad_weight


def cross_entropy_forward(logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1]).contiguous()
    labels = target.reshape(-1).contiguous().to(torch.int64)
    loss_sum = torch.empty((), device=logits.device, dtype=torch.float32)
    valid = torch.empty((), device=logits.device, dtype=torch.int32)
    mean = torch.empty((), device=logits.device, dtype=torch.float32)
    error = _error()
    status = _library().linuxai_cross_entropy_forward(
        _ptr(flat), _ptr(labels), _ptr(loss_sum), _ptr(valid), _ptr(mean), int(flat.shape[0]), int(flat.shape[1]), int(ignore_index),
        _index(logits), _stream(logits), error, len(error),
    )
    _check(status, error, "cross entropy")
    return mean.to(dtype=logits.dtype)


def cross_entropy_backward(logits: torch.Tensor, target: torch.Tensor, ignore_index: int, grad_output: float) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1]).contiguous()
    labels = target.reshape(-1).contiguous().to(torch.int64)
    grad = torch.empty_like(flat)
    valid = torch.empty((), device=logits.device, dtype=torch.int32)
    error = _error()
    status = _library().linuxai_cross_entropy_backward(
        _ptr(flat), _ptr(labels), _ptr(grad), _ptr(valid), float(grad_output), int(flat.shape[0]), int(flat.shape[1]), int(ignore_index),
        _index(logits), _stream(logits), error, len(error),
    )
    _check(status, error, "cross entropy backward")
    return grad.reshape(logits.shape)


def sum_squares(tensor: torch.Tensor, accumulator: torch.Tensor) -> None:
    flat = tensor.detach().float().contiguous().view(-1)
    error = _error()
    status = _library().linuxai_sum_squares(
        _ptr(flat), _ptr(accumulator), int(flat.numel()), _index(accumulator), _stream(accumulator), error, len(error)
    )
    _check(status, error, "sum of squares")


def sum_columns(matrix: torch.Tensor, out: torch.Tensor) -> None:
    error = _error()
    status = _library().linuxai_sum_columns(
        _ptr(matrix), _ptr(out), int(matrix.shape[0]), int(matrix.shape[1]), _index(matrix), _stream(matrix), error, len(error)
    )
    _check(status, error, "sum columns")


def mul_contiguous(left: torch.Tensor, right: torch.Tensor, out: torch.Tensor) -> None:
    error = _error()
    status = _library().linuxai_mul(
        _ptr(left), _ptr(right), _ptr(out), int(out.numel()), _code(out.dtype), _index(out), _stream(out), error, len(error)
    )
    _check(status, error, "mul")


def broadcast_mul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    dtype = torch.result_type(left, right)
    if left.dtype != dtype:
        left = cast(left, dtype)
    if right.dtype != dtype:
        right = cast(right, dtype)
    out_shape = torch.broadcast_shapes(left.shape, right.shape)
    out = torch.empty(out_shape, device=left.device, dtype=dtype)
    if out.numel() == 0:
        return out
    left_c = left if left.shape == out_shape and left.is_contiguous() else left.expand(out_shape).contiguous()
    right_c = right if right.shape == out_shape and right.is_contiguous() else right.expand(out_shape).contiguous()
    mul_contiguous(left_c.view(-1), right_c.view(-1), out.view(-1))
    return out


def fill(tensor: torch.Tensor, value: float) -> None:
    flat = tensor.view(-1)
    error = _error()
    status = _library().linuxai_fill(_ptr(flat), int(flat.numel()), float(value), _index(tensor), _stream(tensor), error, len(error))
    _check(status, error, "fill")


def reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.detach().float().contiguous().view(-1)
    out = torch.empty((), device=tensor.device, dtype=torch.float32)
    error = _error()
    status = _library().linuxai_reduce_sum(_ptr(flat), _ptr(out), int(flat.numel()), _index(out), _stream(out), error, len(error))
    _check(status, error, "reduce sum")
    return out


def reduce_max(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.detach().float().contiguous().view(-1)
    out = torch.empty((), device=tensor.device, dtype=torch.float32)
    error = _error()
    status = _library().linuxai_reduce_max(_ptr(flat), _ptr(out), int(flat.numel()), _index(out), _stream(out), error, len(error))
    _check(status, error, "reduce max")
    return out


def reduce_max_backward(tensor: torch.Tensor, maximum: torch.Tensor, grad_out: torch.Tensor) -> torch.Tensor:
    flat = tensor.detach().float().contiguous().view(-1)
    grad = torch.empty_like(flat)
    error = _error()
    status = _library().linuxai_reduce_max_backward(
        _ptr(flat), _ptr(maximum.float().reshape(())), _ptr(grad), _ptr(grad_out.float().reshape(())), int(flat.numel()),
        _index(grad), _stream(grad), error, len(error),
    )
    _check(status, error, "reduce max backward")
    return grad.reshape(tensor.shape)


def masked_softmax_last(tensor: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    flat, rows, cols = _rows_cols(tensor.float())
    keep_flat = keep.expand_as(tensor).reshape(rows, cols).contiguous().to(torch.uint8)
    out = torch.empty_like(flat)
    error = _error()
    status = _library().linuxai_masked_softmax(
        _ptr(flat),
        ctypes.cast(keep_flat.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        _ptr(out),
        rows,
        cols,
        _index(flat),
        _stream(flat),
        error,
        len(error),
    )
    _check(status, error, "masked softmax")
    return out.reshape(tensor.shape)


def dropout_forward(tensor: torch.Tensor, p: float, seed: int, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
    source = tensor.float().contiguous()
    out = torch.empty_like(source)
    mask = torch.empty_like(source)
    error = _error()
    status = _library().linuxai_dropout(
        _ptr(source.view(-1)),
        _ptr(out.view(-1)),
        _ptr(mask.view(-1)),
        int(source.numel()),
        float(p),
        int(seed) & 0xFFFFFFFF,
        1 if training else 0,
        _index(source),
        _stream(source),
        error,
        len(error),
    )
    _check(status, error, "dropout")
    return out.reshape(tensor.shape), mask.reshape(tensor.shape)


def dropout_backward(grad: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    grad_c = grad.float().contiguous()
    mask_c = mask.float().contiguous()
    out = torch.empty_like(grad_c)
    error = _error()
    status = _library().linuxai_dropout_backward(
        _ptr(grad_c.view(-1)), _ptr(mask_c.view(-1)), _ptr(out.view(-1)), int(out.numel()), _index(out), _stream(out), error, len(error)
    )
    _check(status, error, "dropout backward")
    return out.reshape(grad.shape)


def adamw(param, grad, exp_avg, exp_avg_sq, lr, beta1, beta2, eps, weight_decay, bias_c1, bias_c2) -> None:
    error = _error()
    status = _library().linuxai_adamw(
        _ptr(param), _ptr(grad), _ptr(exp_avg), _ptr(exp_avg_sq), int(param.numel()), float(lr), float(beta1), float(beta2), float(eps),
        float(weight_decay), float(bias_c1), float(bias_c2), _index(param), _stream(param), error, len(error),
    )
    _check(status, error, "adamw")


def sum_to_shape(grad: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if tuple(grad.shape) == tuple(shape):
        return grad
    original = grad.dtype
    work = grad if grad.dtype == torch.float32 else grad.float()
    while work.ndim > len(shape):
        work = _sum_leading(work)
    for index, size in enumerate(shape):
        if size == 1 and work.shape[index] != 1:
            work = _sum_dim(work, index, keepdim=True)
    work = work.reshape(shape)
    return work if original == torch.float32 else work.to(original)


def _sum_leading(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    if tensor.ndim == 0:
        return tensor
    rows = int(tensor.shape[0])
    if rows == 0:
        return torch.zeros(tensor.shape[1:], device=tensor.device, dtype=tensor.dtype)
    if tensor.ndim == 1:
        matrix = tensor.reshape(rows, 1)
        out = torch.empty(1, device=tensor.device, dtype=tensor.dtype)
        sum_columns(matrix, out)
        return out.reshape(())
    rest = int(tensor.numel() // rows)
    matrix = tensor.reshape(rows, rest)
    out = torch.empty(rest, device=tensor.device, dtype=tensor.dtype)
    sum_columns(matrix, out)
    return out.reshape(tensor.shape[1:])


def _sum_dim(tensor: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:
    moved = tensor.movedim(dim, 0)
    reduced = _sum_leading(moved)
    if keepdim:
        return reduced.unsqueeze(0).movedim(0, dim)
    return reduced


def broadcast_add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    dtype = torch.result_type(left, right)
    if left.dtype != dtype:
        left = cast(left, dtype)
    if right.dtype != dtype:
        right = cast(right, dtype)
    out_shape = torch.broadcast_shapes(left.shape, right.shape)
    out = torch.empty(out_shape, device=left.device, dtype=dtype)
    if out.numel() == 0:
        return out
    same = left.shape == right.shape == out.shape
    if same and left.is_contiguous() and right.is_contiguous():
        add_contiguous(left, right, out)
        return out
    if dtype == torch.float32 and out.ndim <= 8:
        add_strided(left, right, out)
        return out
    add_contiguous(left.expand(out_shape).contiguous(), right.expand(out_shape).contiguous(), out)
    return out


class NativeAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        return broadcast_add(left, right)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        left, right = ctx.saved_tensors
        grad_left = sum_to_shape(grad, left.shape) if ctx.needs_input_grad[0] else None
        grad_right = sum_to_shape(grad, right.shape) if ctx.needs_input_grad[1] else None
        if grad_left is not None and grad_left.dtype != left.dtype:
            grad_left = cast(grad_left, left.dtype)
        if grad_right is not None and grad_right.dtype != right.dtype:
            grad_right = cast(grad_right, right.dtype)
        return grad_left, grad_right


class NativeScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, scalar: float) -> torch.Tensor:
        ctx.scalar = float(scalar)
        return scale(tensor, ctx.scalar)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return (scale(grad, ctx.scalar) if ctx.needs_input_grad[0] else None), None


class NativeCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        ctx.input_dtype = tensor.dtype
        return cast(tensor, dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return (cast(grad, ctx.input_dtype) if ctx.needs_input_grad[0] else None), None


class NativeMaskedFill(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, keep: torch.Tensor, value: float) -> torch.Tensor:
        ctx.save_for_backward(keep)
        return masked_fill_kept(tensor, keep, float(value))

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (keep,) = ctx.saved_tensors
        grad_in = masked_fill_kept(grad, keep, 0.0) if ctx.needs_input_grad[0] else None
        return grad_in, None, None


class NativeGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(tensor)
        return gelu(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (tensor,) = ctx.saved_tensors
        return gelu_backward(tensor, grad) if ctx.needs_input_grad[0] else None


class NativeSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        output = softmax_last(tensor)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (output,) = ctx.saved_tensors
        return softmax_backward(output, grad)


class NativeLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        output, mean, rstd = layernorm(tensor, weight, bias, float(eps))
        flat = tensor.reshape(-1, tensor.shape[-1]).contiguous()
        ctx.save_for_backward(flat, weight, bias, mean, rstd)
        ctx.out_shape = tensor.shape
        return output

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        flat, weight, bias, mean, rstd = ctx.saved_tensors
        grad_x, grad_weight, grad_bias = layernorm_backward(grad, flat, weight, mean, rstd)
        return (
            grad_x.reshape(ctx.out_shape) if ctx.needs_input_grad[0] else None,
            grad_weight if ctx.needs_input_grad[1] else None,
            grad_bias if ctx.needs_input_grad[2] else None,
            None,
        )


class NativeEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens: torch.Tensor, weight: torch.Tensor, padding_idx: int) -> torch.Tensor:
        if weight.dtype != torch.float32:
            raise RuntimeError("native embedding expects float32 weights")
        ctx.padding_idx = int(padding_idx)
        ctx.save_for_backward(tokens, weight)
        return embedding(tokens, weight, int(padding_idx))

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        tokens, weight = ctx.saved_tensors
        grad_weight = embedding_backward(tokens, grad, weight, ctx.padding_idx) if ctx.needs_input_grad[1] else None
        return None, grad_weight, None


class NativeMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        return broadcast_mul(left, right)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        left, right = ctx.saved_tensors
        grad_left = sum_to_shape(broadcast_mul(grad, right), left.shape) if ctx.needs_input_grad[0] else None
        grad_right = sum_to_shape(broadcast_mul(grad, left), right.shape) if ctx.needs_input_grad[1] else None
        if grad_left is not None and grad_left.dtype != left.dtype:
            grad_left = cast(grad_left, left.dtype)
        if grad_right is not None and grad_right.dtype != right.dtype:
            grad_right = cast(grad_right, right.dtype)
        return grad_left, grad_right


class NativeReduceSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        ctx.shape = tensor.shape
        ctx.input_dtype = tensor.dtype
        return reduce_sum(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None
        out = torch.empty(ctx.shape, device=grad.device, dtype=torch.float32)
        fill(out, float(grad.detach().float().reshape(()).item()))
        return out if ctx.input_dtype == torch.float32 else cast(out, ctx.input_dtype)


class NativeReduceMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(tensor.detach().float())
        ctx.input_dtype = tensor.dtype
        ctx.shape = tensor.shape
        return reduce_max(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None
        (saved,) = ctx.saved_tensors
        out = reduce_max_backward(saved, reduce_max(saved), grad)
        return out.reshape(ctx.shape) if ctx.input_dtype == torch.float32 else cast(out, ctx.input_dtype)


class NativeMaskedSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        output = masked_softmax_last(tensor, keep)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (output,) = ctx.saved_tensors
        grad_in = softmax_backward(output, grad.float()).to(dtype=output.dtype)
        return grad_in, None


class NativeDropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, p: float) -> torch.Tensor:
        seed = int(torch.randint(0, 2**31 - 1, ()).item())
        output, mask = dropout_forward(tensor, float(p), seed, True)
        ctx.save_for_backward(mask)
        ctx.input_dtype = tensor.dtype
        return output if tensor.dtype == torch.float32 else cast(output, tensor.dtype)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (mask,) = ctx.saved_tensors
        grad_in = dropout_backward(grad, mask)
        if ctx.input_dtype != torch.float32:
            grad_in = cast(grad_in, ctx.input_dtype)
        return grad_in, None


class NativeCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> torch.Tensor:
        work = logits if logits.dtype == torch.float32 else cast(logits, torch.float32)
        ctx.save_for_backward(work, target)
        ctx.ignore_index = int(ignore_index)
        ctx.input_dtype = logits.dtype
        loss = cross_entropy_forward(work, target, int(ignore_index))
        return loss if logits.dtype == torch.float32 else cast(loss, logits.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, target = ctx.saved_tensors
        scale = float(grad_output.detach().float().reshape(()).item())
        grad = cross_entropy_backward(logits, target, ctx.ignore_index, scale)
        if ctx.input_dtype != torch.float32:
            grad = cast(grad, ctx.input_dtype)
        return grad, None, None

