"""Check that a retained tensor survives later allocations from the native freelist."""

import torch

from linuxai.native_allocator import allocator_stats, install_native_allocator
from linuxai.native_kernels import fill

install_native_allocator()
kept = torch.empty(1_000_000, device="cuda")
fill(kept, 3.0)
before = float(kept[:4].sum().item())
for _ in range(100):
    temporary = torch.empty(1_000_000, device="cuda")
    fill(temporary, 7.0)
    del temporary
after = float(kept[:4].sum().item())
print({"before": before, "after": after, "stats": allocator_stats(), "intact": before == after == 12.0})
