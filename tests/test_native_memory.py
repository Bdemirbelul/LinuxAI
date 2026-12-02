import ctypes

import pytest
import torch

from linuxai.cuda_ops import kernel_dll_path, load_library
from linuxai.native_memory import DeviceBuffer, ScratchPool, TensorDesc, describe_tensor


def _ready() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if kernel_dll_path() is None:
        pytest.skip("native kernel is not built")


def test_tensor_metadata_and_invalid_shapes():
    _ready()
    desc = TensorDesc.contiguous((3, 5, 7), "float32", device=0)
    assert desc.shape == (3, 5, 7)
    assert desc.stride == (35, 7, 1)
    assert desc.numel == 105
    assert desc.nbytes == 420
    with pytest.raises(RuntimeError):
        describe_tensor((4, -1), "float32")
    with pytest.raises(RuntimeError):
        describe_tensor((), "float32")
    with pytest.raises(RuntimeError):
        describe_tensor((2, 2), "float64")


def test_device_buffer_roundtrip_and_native_add():
    _ready()
    count = 7
    left = (ctypes.c_float * count)(1.5, -2, 3, 4, 0.25, 8, -1)
    right = (ctypes.c_float * count)(1, 1, -1, 0.5, 4, -3, 2)
    out = (ctypes.c_float * count)()
    with DeviceBuffer(count * 4) as a, DeviceBuffer(count * 4) as b, DeviceBuffer(count * 4) as y:
        a.copy_from_host(left)
        b.copy_from_host(right)
        error = ctypes.create_string_buffer(512)
        status = load_library().linuxai_add(
            ctypes.c_void_p(a.pointer()),
            ctypes.c_void_p(b.pointer()),
            ctypes.c_void_p(y.pointer()),
            count,
            0,
            0,
            0,
            error,
            len(error),
        )
        assert status == 0, error.value.decode()
        y.copy_to_host(out)
    expected = [left[i] + right[i] for i in range(count)]
    for got, want in zip(out, expected):
        assert got == pytest.approx(want)
    closed = DeviceBuffer(32)
    closed.close()
    closed.close()
    with pytest.raises(RuntimeError):
        DeviceBuffer(-8)
    with pytest.raises(RuntimeError):
        DeviceBuffer(16, device=99)


def test_scratch_pool_reuses_and_rejects_overflow():
    _ready()
    with ScratchPool(4096) as pool:
        first = pool.acquire(100)
        second = pool.acquire(100)
        assert second - first == 256
        pool.reset()
        third = pool.acquire(100)
        assert third == first
        with pytest.raises(RuntimeError):
            pool.acquire(4096)
    pool = ScratchPool(1024)
    pool.close()
    pool.close()


def test_null_pointer_is_rejected():
    _ready()
    error = ctypes.create_string_buffer(512)
    status = load_library().linuxai_mul(None, None, None, 4, 0, 0, 0, error, len(error))
    assert status != 0
    assert b"null" in error.value
