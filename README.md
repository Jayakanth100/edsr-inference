# edsr-inference

Measuring and speeding up EDSR image super-resolution (×4) on a small GPU.

## Why

In an earlier study I compared bicubic interpolation with two deep super-resolution models, EDSR and Waifu2x, in C++ with OpenCV. On a CPU, bicubic upscaled a 100×100 image to 400×400 at more than 1,700 frames per second, while the deep models each needed over a second per image. This project asks how fast EDSR can run on modest hardware, and what limits it.

Note: the earlier study ran EDSR with OpenCV in C++ on a CPU. This project uses the **EDSR baseline** (1.5 M parameters) in PyTorch, so the numbers below are not directly comparable with that one-second figure.

## Setup

- GPU: NVIDIA GeForce GTX 1650 Ti (4 GB, Turing sm_75, **no Tensor Cores**)
- CPU: AMD Ryzen 7 4800HS (8 cores, 16 threads)
- Arch Linux, Python 3.14, PyTorch 2.14.1 (CUDA 12.6 build), cuDNN 9.10
- Model: EDSR baseline ×4 (16 residual blocks, 64 channels), weights from [`eugenesiow/edsr-base`](https://huggingface.co/eugenesiow/edsr-base)
- Task: one 100×100 RGB image → 400×400, batch size 1
- Timing: 20 warm-up runs, then 100 timed runs; `torch.cuda.synchronize()` before each clock read; `torch.no_grad()`

## Results

| Setup | Median per image | Peak GPU memory |
|---|---|---|
| CPU, float32 (10 runs) | 101.9 ms | – |
| GPU, float32 (baseline) | **17.7 ms** | 90 MiB |
| GPU, float16 | 66.1 ms (3.7× slower) | 55 MiB |
| GPU, float32 + `torch.compile` (default) | 22.6 ms | – |
| GPU, float32 + `torch.compile`, layout optimization off | **16.5 ms** (−7%) | – |

Peak memory is not shown for `torch.compile`: it uses a CUDA Graph, whose memory is reserved during warm-up and so is not counted by the measurement.

Quality check (`check_quality.py`): on four test photos, EDSR beat bicubic by 1.5–7.4 dB PSNR (Y channel).

## What limits the speed

From `profile_edsr.py` (one run, float32, 15.7 ms of GPU time):

- **76%**: the 3×3 convolutions (cuDNN Winograd kernels).
- **About 20%**: small elementwise steps between them (bias add, ReLU, residual adds).

Findings:

1. **Half precision is slower on this GPU.** In float16, cuDNN chooses `sm75_xmma` implicit-GEMM kernels, which are built for Tensor Cores. The GTX 1650 Ti has none, so these run slowly. The two upsampling convolutions (64→256 channels) alone take 21.5 ms.
2. **`torch.compile` with default settings is slower** (22.6 ms). It switches convolutions to the `channels_last` layout. In this layout, cuDNN does not use its Winograd kernels. Plain PyTorch shows the same effect: 24.9 ms with `channels_last`.
3. **With the layout change turned off, `torch.compile` helps a little** (16.5 ms), because it fuses the small elementwise steps. The output is identical. The convolutions are already close to what this GPU can do, so a larger gain would need a smaller or different model, not more tuning.

A CUDA Graph alone (without compile) gave no gain, so Python launch overhead is not the problem.

## Run it

```
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install numpy pillow
mkdir -p weights
curl -L -o weights/edsr_base_x4.pt https://huggingface.co/eugenesiow/edsr-base/resolve/main/pytorch_model_4x.pt

python bench.py                 # GPU float32 baseline
python bench.py --half          # GPU float16
python bench.py --compile       # GPU float32 + torch.compile
python bench.py --device cpu    # CPU
python profile_edsr.py          # where the time goes
python check_quality.py photo.jpg
```

## A bug worth noting

The checkpoint contains `sub_mean`/`add_mean` layers. The original EDSR code uses them with 0–255 pixels. With these weights, that gave output **worse than bicubic**, even though the weights loaded without errors. The `super-image` code these weights come from never calls those layers and feeds 0–1 pixels, so `model.py` does the same. The quality check is what caught this.

## Next

- Try batch sizes above 1 (throughput instead of latency).
- TensorRT, on a machine with more disk space.
