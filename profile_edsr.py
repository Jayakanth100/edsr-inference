"""Show where the GPU time goes in one EDSR run, in float32 and float16.

Usage:
    python profile_edsr.py
"""
import torch
from torch.profiler import ProfilerActivity, profile

from model import load_edsr

for dtype in (torch.float32, torch.float16):
    model = load_edsr().cuda().to(dtype)
    x = torch.rand(1, 3, 100, 100, device="cuda", dtype=dtype)
    with torch.no_grad():
        for _ in range(10):  # warm-up
            model(x)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(x)
            torch.cuda.synchronize()

    kernels = [e for e in prof.key_averages() if e.device_type.name == "CUDA"]
    total = sum(e.device_time_total for e in kernels)
    print(f"\n=== {dtype}: GPU busy {total / 1000:.2f} ms")
    for e in sorted(kernels, key=lambda e: -e.device_time_total)[:6]:
        share = 100 * e.device_time_total / total
        print(f"{e.device_time_total / 1000:7.2f} ms {share:5.1f}%  x{e.count:<3} {e.key[:90]}")
