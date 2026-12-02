"""EDSR baseline (x4): 16 residual blocks, 64 channels, ~1.5M parameters.

Layer names match the eugenesiow/edsr-base checkpoint, so the weights load
with strict=True. Input and output pixels are in the range 0-1.

Note: the checkpoint stores sub_mean/add_mean layers, but the super-image
code it came from never calls them, and it feeds 0-1 pixels. We do the same;
using them (the original EDSR-PyTorch way, 0-255) gives worse-than-bicubic output.
"""
import torch
from torch import nn

WEIGHTS_URL = "https://huggingface.co/eugenesiow/edsr-base/resolve/main/pytorch_model_4x.pt"


class MeanShift(nn.Conv2d):
    """1x1 conv that subtracts (or adds back) the dataset RGB mean."""

    def __init__(self):
        super().__init__(3, 3, kernel_size=1)


class ResBlock(nn.Module):
    def __init__(self, n_feats):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class EDSR(nn.Module):
    def __init__(self, n_resblocks=16, n_feats=64, scale=4):
        super().__init__()
        assert scale == 4, "this checkpoint is x4"
        self.sub_mean = MeanShift()
        self.add_mean = MeanShift()
        self.head = nn.Sequential(nn.Conv2d(3, n_feats, 3, padding=1))
        self.body = nn.Sequential(
            *[ResBlock(n_feats) for _ in range(n_resblocks)],
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )
        # x4 = two (conv -> PixelShuffle x2) stages
        self.tail = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(n_feats, 4 * n_feats, 3, padding=1),
                nn.PixelShuffle(2),
                nn.Conv2d(n_feats, 4 * n_feats, 3, padding=1),
                nn.PixelShuffle(2),
            ),
            nn.Conv2d(n_feats, 3, 3, padding=1),
        )

    def forward(self, x):
        x = self.head(x)
        x = x + self.body(x)
        return self.tail(x)


def load_edsr(path="weights/edsr_base_x4.pt"):
    model = EDSR()
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()
