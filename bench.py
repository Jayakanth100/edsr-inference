"""Time EDSR x4 inference: one 100x100 image -> 400x400.

Usage:
    python bench.py                 # GPU, float32  (baseline, "X")
    python bench.py --half          # GPU, float16  (slower on GTX 1650 Ti: no Tensor Cores)
    python bench.py --compile       # GPU, float32 + torch.compile
    python bench.py --device cpu    # CPU, for comparison
"""
import argparse
import statistics
import time

import torch

from model import load_edsr

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
p.add_argument("--half", action="store_true", help="use float16 (GPU only)")
p.add_argument("--compile", action="store_true",
               help="torch.compile: fuse small ops, use CUDA Graphs (GPU only)")
p.add_argument("--size", type=int, default=100, help="input height and width")
p.add_argument("--warmup", type=int, default=20)
p.add_argument("--runs", type=int, default=100)
args = p.parse_args()

if args.device == "cpu":
    args.half = args.compile = False
    args.warmup, args.runs = 2, min(args.runs, 10)  # CPU is slow; 10 runs is enough

dtype = torch.float16 if args.half else torch.float32
dev = torch.device(args.device)

# 1. Load the model and a random input image (values 0-1, like a real photo).
model = load_edsr().to(dev, dtype)
if args.compile:
    import torch._inductor.config as inductor_config

    # By default torch.compile switches convs to the "channels_last" layout.
    # On this GPU that stops cuDNN from using its fast Winograd kernels
    # (22.6 ms instead of 17.7 ms), so keep the normal layout.
    inductor_config.layout_optimization = False
    # Fuses the small steps (bias, ReLU, residual add) into fewer GPU calls.
    model = torch.compile(model, mode="reduce-overhead")
x = torch.rand(1, 3, args.size, args.size, device=dev, dtype=dtype)


def sync():
    # The GPU runs asynchronously: wait until it has really finished.
    if dev.type == "cuda":
        torch.cuda.synchronize()


times_ms = []
with torch.no_grad():  # inference only: do not store data for training
    # 2. Warm-up: the first runs are slow (CUDA setup, memory allocation,
    #    and with --compile the compiling itself, which can take a minute).
    for _ in range(args.warmup):
        model(x)
    sync()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 3. Timed runs: one image at a time, wait for the GPU, read the clock.
    for _ in range(args.runs):
        t0 = time.perf_counter()
        y = model(x)
        sync()
        times_ms.append((time.perf_counter() - t0) * 1000)

# 4. Report.
name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
print(f"device   : {name}")
print(f"precision: {'float16' if args.half else 'float32'}"
      f"{' + torch.compile' if args.compile else ''}")
print(f"input    : {tuple(x.shape)} -> output {tuple(y.shape)}")
print(f"runs     : {args.runs} (after {args.warmup} warm-up)")
print(f"mean     : {statistics.mean(times_ms):.2f} ms")
print(f"median   : {statistics.median(times_ms):.2f} ms")
print(f"min/max  : {min(times_ms):.2f} / {max(times_ms):.2f} ms")
if dev.type == "cuda":
    print(f"peak mem : {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
