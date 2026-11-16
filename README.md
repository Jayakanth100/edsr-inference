# edsr-inference

Making EDSR image super-resolution fast on a small GPU.

## Why

In an earlier study I compared bicubic interpolation with two deep super-resolution models, EDSR and Waifu2x, in C++ with OpenCV. On a CPU, bicubic upscaled a 100×100 image to 400×400 at more than 1,700 frames per second, while the deep models each needed over a second per image. This project asks how far that one-second figure can be reduced on modest hardware.

## Plan

1. Baseline: EDSR in PyTorch on a 4 GB GTX 1650 Ti, with latency and memory measured.
2. Profile the model to find where the time goes.
3. Half precision (FP16).
4. TensorRT.
5. Report latency, throughput, memory and image quality (PSNR, SSIM) at every step.

## Status

Work in progress. No measurements yet; results will be added here as each step is completed.
