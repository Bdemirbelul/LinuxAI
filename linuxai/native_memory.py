"""RAII owners for CUDA allocations that are not PyTorch tensors.

``DeviceBuffer`` frees its pointer on close. ``ScratchPool`` is one allocation
reused as borrowed slices. Tensor rank, shape, and contiguous stride live in
``TensorDesc`` and are checked by the native descriptor call. Kernels still
receive raw pointers; this module does not run the math.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from linuxai.cuda_ops import load_library


class TensorInfo(ctypes.Structure):
    _fields_ = [
        ("sizes", ctypes.c_int64 * 8),
        ("strides", ctypes.c_int64 * 8),
        ("rank", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("numel", ctypes.c_int64),
        ("nbytes", ctypes.c_int64),
    ]


_DTYPE_CODE = {"float32": 0, "float16": 1, "bfloat16": 2}
_DTYPE_WIDTH = {"float32": 4, "float16": 2, "bfloat16": 2}


def _check(status: int, error: ctypes.Array, what: str) -> None:
    if status != 0:
        message = error.value.decode() or what
        raise RuntimeError(message)


def _error() -> ctypes.Array:
    return ctypes.create_string_buffer(512)


def describe_tensor(shape: tuple[int, ...], dtype: str) -> TensorInfo:
    if dtype not in _DTYPE_CODE:
        raise RuntimeError(f"unsupported tensor dtype {dtype}")
    info = TensorInfo()
    rank = len(shape)
    sizes = (ctypes.c_int64 * rank)(*shape) if rank else (ctypes.c_int64 * 1)()
    error = _error()
    status = load_library().linuxai_tensor_describe(
        sizes, rank, _DTYPE_CODE[dtype], ctypes.cast(ctypes.byref(info), ctypes.c_void_p), error, len(error)
    )
    _check(status, error, "tensor describe")
    return info


@dataclass
class TensorDesc:
    """Shape and contiguous stride for a native allocation. The buffer is separate."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    numel: int
    nbytes: int
    device: int

    @classmethod
    def contiguous(cls, shape: tuple[int, ...], dtype: str = "float32", device: int = 0) -> "TensorDesc":
        info = describe_tensor(shape, dtype)
        return cls(
            shape=tuple(int(info.sizes[i]) for i in range(info.rank)),
            stride=tuple(int(info.strides[i]) for i in range(info.rank)),
            dtype=dtype,
            numel=int(info.numel),
            nbytes=int(info.nbytes),
            device=device,
        )


class DeviceBuffer:
    """Owns one cudaMalloc block until ``close``."""

    def __init__(self, nbytes: int, device: int = 0) -> None:
        self.nbytes = int(nbytes)
        self.device = int(device)
        self._ptr = ctypes.c_void_p()
        self._closed = False
        error = _error()
        status = load_library().linuxai_device_alloc(ctypes.byref(self._ptr), self.nbytes, self.device, error, len(error))
        _check(status, error, "device alloc")

    def pointer(self) -> int:
        if self._closed or not self._ptr.value:
            raise RuntimeError("device buffer is closed")
        return int(self._ptr.value)

    def copy_from_host(self, host: ctypes.Array, nbytes: int | None = None) -> None:
        size = self.nbytes if nbytes is None else int(nbytes)
        if size > self.nbytes:
            raise RuntimeError("host copy is larger than the device buffer")
        error = _error()
        status = load_library().linuxai_memcpy_h2d(
            ctypes.c_void_p(self.pointer()), ctypes.cast(host, ctypes.c_void_p), size, self.device, 0, error, len(error)
        )
        _check(status, error, "host to device")

    def copy_to_host(self, host: ctypes.Array, nbytes: int | None = None) -> None:
        size = self.nbytes if nbytes is None else int(nbytes)
        if size > self.nbytes:
            raise RuntimeError("device copy is larger than the device buffer")
        error = _error()
        status = load_library().linuxai_memcpy_d2h(
            ctypes.cast(host, ctypes.c_void_p), ctypes.c_void_p(self.pointer()), size, self.device, 0, error, len(error)
        )
        _check(status, error, "device to host")
        sync = _error()
        status = load_library().linuxai_device_synchronize(self.device, sync, len(sync))
        _check(status, sync, "device synchronize")

    def close(self) -> None:
        if self._closed:
            return
        error = _error()
        status = load_library().linuxai_device_free(self._ptr, self.device, error, len(error))
        self._closed = True
        self._ptr = ctypes.c_void_p()
        _check(status, error, "device free")

    def __enter__(self) -> "DeviceBuffer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            return


class ScratchPool:
    """One device block handed out in 256-byte slices and rewound by ``reset``."""

    def __init__(self, nbytes: int, device: int = 0) -> None:
        self.nbytes = int(nbytes)
        self.device = int(device)
        self._pool = ctypes.c_void_p()
        self._closed = False
        error = _error()
        status = load_library().linuxai_pool_create(ctypes.byref(self._pool), self.nbytes, self.device, error, len(error))
        _check(status, error, "pool create")

    def acquire(self, nbytes: int) -> int:
        if self._closed:
            raise RuntimeError("scratch pool is closed")
        ptr = ctypes.c_void_p()
        error = _error()
        status = load_library().linuxai_pool_acquire(self._pool, ctypes.byref(ptr), int(nbytes), error, len(error))
        _check(status, error, "pool acquire")
        return int(ptr.value or 0)

    def reset(self) -> None:
        error = _error()
        status = load_library().linuxai_pool_reset(self._pool, error, len(error))
        _check(status, error, "pool reset")

    def close(self) -> None:
        if self._closed:
            return
        error = _error()
        status = load_library().linuxai_pool_destroy(self._pool, error, len(error))
        self._closed = True
        self._pool = ctypes.c_void_p()
        _check(status, error, "pool destroy")

    def __enter__(self) -> "ScratchPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            return


def synchronize(device: int = 0) -> None:
    error = _error()
    status = load_library().linuxai_device_synchronize(device, error, len(error))
    _check(status, error, "device synchronize")
