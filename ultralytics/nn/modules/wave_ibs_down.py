# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

"""AWI-YOLO wavelet-gated downsampling.

Spatial encoding adapted from FRFDet IBS_D (Apache-2.0). The learnable wavelet
gate follows the subband idea of LWTformer and acts before phase packing.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .conv import Conv


class SpatialEncoder(nn.Module):
    """Residual spatial encoding at the input resolution."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        hidden = 2 * c2
        self.conv = nn.Sequential(
            Conv(c1, hidden, 1), Conv(hidden, hidden, 3, g=hidden), Conv(hidden, c2 // 4, 1)
        )

    def forward(self, x):
        x = self.conv[0](x)
        return self.conv[2](x + self.conv[1](x))


class LDWT2D(nn.Module):
    """L-DWT2D with trainable separable filters initialized to the Haar basis."""

    def __init__(self):
        super().__init__()
        s = 1 / math.sqrt(2)
        self.low = nn.Parameter(torch.tensor([s, s]))
        self.high = nn.Parameter(torch.tensor([s, -s]))

    def forward(self, x):
        low, high = self.low, self.high
        filters = torch.stack((
            torch.outer(low, low), torch.outer(high, low), torch.outer(low, high), torch.outer(high, high)
        ))
        weight = filters.repeat(x.shape[1], 1, 1).unsqueeze(1)
        samples = F.conv2d(x, weight, stride=2, groups=x.shape[1])
        return samples.unflatten(1, (x.shape[1], 4)).transpose(1, 2).flatten(1, 2)


class WaveIBSDown(nn.Module):
    """Apply subband gates and pack spatial phases into output channels."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        if c2 <= 0 or c2 % 4:
            raise ValueError("The output width must be a positive multiple of four.")
        self.ibs = SpatialEncoder(c1, c2)
        self.wavelet_filters = LDWT2D()
        bands = 4 * c1
        self.subband_attn = nn.Sequential(
            nn.Conv2d(bands, bands, 3, padding=1, groups=bands),
            nn.GroupNorm(bands, bands),
            nn.GELU(),
            nn.Conv2d(bands, c2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        attention = self.subband_attn(self.wavelet_filters(x))
        features = self.ibs(x)
        b, c, h, w = attention.shape
        # Restore the phase-first gate to the input grid before residual modulation.
        gate = attention.reshape(b, 2, 2, c // 4, h, w).permute(0, 3, 4, 1, 5, 2).reshape_as(features)
        out = features + features * gate
        return out.reshape(b, c // 4, h, 2, w, 2).permute(0, 3, 5, 1, 2, 4).reshape(b, c, h, w)
