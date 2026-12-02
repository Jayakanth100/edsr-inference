"""Check that the model really works: EDSR should beat bicubic on real photos.

For each photo: shrink it 4x (bicubic), enlarge it back 4x with bicubic and
with EDSR, and compare both to the original. PSNR is measured on the Y
(brightness) channel with a 4-pixel border removed, as in the EDSR paper.

Usage:
    python check_quality.py photo1.jpg photo2.png ...
"""
import sys

import numpy as np
import torch
from PIL import Image

from model import load_edsr

model = load_edsr().cuda()


def to_tensor(im):
    """PIL image -> 1x3xHxW tensor on the GPU, pixels 0-1."""
    arr = np.asarray(im, dtype=np.float32) / 255
    return torch.from_numpy(arr).permute(2, 0, 1)[None].cuda()


def psnr_y(a, b, border=4):
    """PSNR in dB between two 0-1 images, on the Y channel."""
    w = torch.tensor([65.481, 128.553, 24.966], device=a.device).view(1, 3, 1, 1)
    ya, yb = (a.clamp(0, 1) * w).sum(1), (b * w).sum(1)
    diff = (ya - yb)[..., border:-border, border:-border]
    return (10 * torch.log10(255**2 / (diff**2).mean())).item()


for path in sys.argv[1:]:
    hr = Image.open(path).convert("RGB")
    # use at most an 800x800 crop, with sides divisible by 4
    hr = hr.crop((0, 0, min(hr.width // 4 * 4, 800), min(hr.height // 4 * 4, 800)))
    lr = hr.resize((hr.width // 4, hr.height // 4), Image.BICUBIC)

    with torch.no_grad():
        sr = model(to_tensor(lr))
    bicubic = to_tensor(lr.resize(hr.size, Image.BICUBIC))
    original = to_tensor(hr)

    print(f"{path.split('/')[-1][:30]:30}  bicubic {psnr_y(bicubic, original):5.2f} dB"
          f"   EDSR {psnr_y(sr, original):5.2f} dB")
