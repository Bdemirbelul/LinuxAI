"""Install the CUDA allocator implemented in ``linuxai_kernels``.

Python still builds the module graph and launches kernels. After installation,
``torch.empty`` on CUDA asks ``linuxai_pluggable_alloc`` for bytes. Those bytes
come from ``cudaMalloc`` and return to a size-class freelist in ``memory.cu``.
This has to run before the first CUDA allocation in the process.
"""

from __future__ import annotations

import ctypes

import torch

from linuxai.cuda_ops import kernel_dll_path, load_library

_INSTALLED = False


def allocator_installed() -> bool:
    return _INSTALLED


def install_native_allocator() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    dll = kernel_dll_path()
    if dll is None:
        raise RuntimeError("native kernel is not built; run scripts\\build_native.cmd")
    if torch.cuda.is_available() and torch.cuda.memory_allocated() != 0:
        raise RuntimeError("the native allocator must be installed before any CUDA tensor is allocated")
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(dll), "linuxai_pluggable_alloc", "linuxai_pluggable_free")
    torch.cuda.memory.change_current_allocator(allocator)
    _INSTALLED = True


def allocator_stats() -> dict[str, int]:
    library = load_library()
    fn = library.linuxai_allocator_stats
    fn.argtypes = [ctypes.POINTER(ctypes.c_int64)] * 5
    fn.restype = ctypes.c_int
    live = ctypes.c_int64()
    reserved = ctypes.c_int64()
    allocs = ctypes.c_int64()
    frees = ctypes.c_int64()
    errors = ctypes.c_int64()
    status = fn(
        ctypes.byref(live),
        ctypes.byref(reserved),
        ctypes.byref(allocs),
        ctypes.byref(frees),
        ctypes.byref(errors),
    )
    if status != 0:
        raise RuntimeError("allocator stats call failed")
    return {
        "live_bytes": int(live.value),
        "reserved_bytes": int(reserved.value),
        "alloc_calls": int(allocs.value),
        "free_calls": int(frees.value),
        "errors": int(errors.value),
    }
