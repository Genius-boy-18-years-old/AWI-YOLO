# Ultralytics AGPL-3.0 License - https://ultralytics.com/license

"""AWI-YOLO • asymmetric dual branches and scale-specific fusion."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .block import C3k2, SPPF
from .conv import Conv
from .wave_ibs_down import WaveIBSDown


class CSwitch(nn.Module):
    """Project one feature map and split it into receiver-specific channel groups."""

    def __init__(self, in_channels: int, split_channels: Sequence[int], bias: bool = False) -> None:
        super().__init__()
        if in_channels <= 0 or not split_channels or any(channels <= 0 for channels in split_channels):
            raise ValueError("CSwitch requires positive input and split channel counts")
        self.in_channels = int(in_channels)
        self.split_channels = tuple(int(channels) for channels in split_channels)
        self.proj = nn.Conv2d(self.in_channels, sum(self.split_channels), 1, bias=bias)

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected NCHW input with {self.in_channels} channels, got {tuple(x.shape)}")
        return self.proj(x).split(self.split_channels, dim=1)


__all__ = ("CSwitch",)


class PzConv(nn.Module):
    """FBRT-YOLO MKP with stride-one depthwise kernels, pointwise mixing and a residual."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            Conv(channels, channels, 1),
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels),
            Conv(channels, channels, 1),
            nn.Conv2d(channels, channels, 7, padding=3, groups=channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class _GuidedCrossAttention(nn.Module):
    """Use one branch to compute channel attention over the other branch's values."""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.query_key = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, 1, bias=False),
            nn.Conv2d(2 * channels, 2 * channels, 3, padding=1, groups=2 * channels, bias=False),
        )
        self.value = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
        )
        self.project = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, guide: Tensor, source: Tensor) -> Tensor:
        batch, _, height, width = guide.shape
        head_shape = (batch, self.num_heads, -1, height * width)
        query, key = self.query_key(guide).chunk(2, dim=1)
        eps = max(1e-12, torch.finfo(query.dtype).tiny)
        query = F.normalize(query.reshape(head_shape), dim=-1, eps=eps)
        key = F.normalize(key.reshape(head_shape), dim=-1, eps=eps)
        value = self.value(source).reshape(head_shape)
        attention = ((query @ key.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        return self.project((attention @ value).reshape_as(guide))


class CrossGatedFusion(nn.Module):
    """Bidirectional cross-attention and gated fusion from LCAFNet (Wu et al., 2026)."""

    def __init__(self, channels: int, num_heads: int = 8) -> None:
        super().__init__()
        if num_heads < 1 or channels < 1 or channels % num_heads:
            raise ValueError("CrossGatedFusion requires channels divisible by the positive attention head count.")
        self.detail_attention = _GuidedCrossAttention(channels, num_heads)
        self.base_attention = _GuidedCrossAttention(channels, num_heads)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, detail: Tensor, base: Tensor) -> Tensor:
        if detail.shape != base.shape:
            raise ValueError(f"CrossGatedFusion expects matching feature shapes, got {detail.shape} and {base.shape}.")
        detail_out = detail + self.detail_attention(detail, base)
        base_out = base + self.base_attention(base, detail)
        weight = self.gate(torch.cat((detail_out, base_out), dim=1))
        return weight * detail_out + (1 - weight) * base_out


def _haar_filters(channels: int) -> torch.Tensor:
    """Return grouped 2-D Haar analysis/synthesis filters."""
    s = 1.0 / math.sqrt(2.0)
    low, high = torch.tensor([s, s]), torch.tensor([s, -s])
    filters = torch.stack((torch.outer(low, low), torch.outer(low, high), torch.outer(high, low), torch.outer(high, high)))
    return filters[:, None].repeat(channels, 1, 1, 1)


class WMSA(nn.Module):
    """Window self-attention with relative bias and optional masked cyclic shifting."""

    def __init__(self, channels: int, shifted: bool, window_size: int = 4) -> None:
        super().__init__()
        self.window_size = window_size
        self.shifted = shifted
        self.heads = 4
        self.head_dim = 8
        width = self.heads * self.head_dim
        self.qkv = nn.Linear(channels, 3 * width)
        self.project = nn.Linear(width, channels)

        side = 2 * window_size - 1
        self.relative_bias = nn.Parameter(torch.empty(side * side, self.heads))
        nn.init.trunc_normal_(self.relative_bias, std=0.02)
        coords = torch.cartesian_prod(torch.arange(window_size), torch.arange(window_size))
        delta = coords[:, None] - coords[None, :] + window_size - 1
        self.register_buffer("relative_index", delta[..., 0] * side + delta[..., 1], persistent=False)

    def _partition(self, x: Tensor) -> Tensor:
        batch, height, width, channels = x.shape
        size = self.window_size
        return x.reshape(batch, height // size, size, width // size, size, channels).transpose(2, 3).reshape(
            batch, -1, size * size, channels
        )

    def _bias(self, height: int, width: int, hp: int, wp: int, sh: int, sw: int, q: Tensor) -> Tensor:
        bias = self.relative_bias[self.relative_index].permute(2, 0, 1).to(q.dtype)[None]
        if (height, width, sh, sw) == (hp, wp, 0, 0):
            return bias

        row = torch.arange(hp, device=q.device)[:, None]
        col = torch.arange(wp, device=q.device)[None, :]
        # After rolling, split the final windows across cyclic edges and mask padded keys.
        region = 2 * (row >= hp - sh) + (col >= wp - sw)
        valid = ((row + sh) % hp < height) & ((col + sw) % wp < width)
        region = self._partition(region[None, :, :, None]).squeeze(-1)
        valid = self._partition(valid[None, :, :, None]).squeeze(-1)
        allowed = (region.unsqueeze(-1) == region.unsqueeze(-2)) & valid.unsqueeze(-2)
        # Padding queries are cropped later. Give them valid softmax rows for finite gradients.
        allowed = allowed | ~valid.unsqueeze(-1)
        return bias.masked_fill(~allowed.squeeze(0).unsqueeze(1), float("-inf"))

    def forward(self, x: Tensor) -> Tensor:
        batch, height, width, channels = x.shape
        size = self.window_size
        pad_h, pad_w = -height % size, -width % size
        hp, wp = height + pad_h, width + pad_w
        sh = size // 2 if self.shifted and height > size else 0
        sw = size // 2 if self.shifted and width > size else 0
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        if sh or sw:
            x = torch.roll(x, (-sh, -sw), dims=(1, 2))
        windows = self._partition(x)
        q, k, v = self.qkv(windows).reshape(-1, size * size, 3, self.heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        ).unbind(0)
        bias = self._bias(height, width, hp, wp, sh, sw, q)
        if bias.shape[0] > 1 and batch > 1:
            bias = bias.repeat(batch, 1, 1, 1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = self.project(x.transpose(1, 2).flatten(-2))
        x = x.reshape(batch, hp // size, wp // size, size, size, channels).transpose(2, 3).reshape(
            batch, hp, wp, channels
        )
        if sh or sw:
            x = torch.roll(x, (sh, sw), dims=(1, 2))
        return x[:, :height, :width]


class WSR(nn.Module):
    """Haar DWT, low-band window attention, shared high-band convolution, and IDWT."""

    def __init__(self, channels: int, shifted: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.register_buffer("haar", _haar_filters(1).flatten(1), persistent=False)
        self.attention = WMSA(channels, shifted)
        self.high_freq = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.LeakyReLU(),
        )
        self.channel_proj = nn.Conv2d(channels, channels, 1)
        self.mlp_norm = nn.LayerNorm(channels)
        hidden = min(32, max(8, channels // 4))
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))
        # Start with small residual updates so the original fusion path dominates initially.
        for layer in (self.channel_proj, self.mlp[-1]):
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.zeros_(layer.bias)

    def _wavelet_features(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        if height % 2 or width % 2:
            x = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate")
        h, w = x.shape[-2] // 2, x.shape[-1] // 2
        # Each 2x2 patch is one vector in the orthonormal Haar basis.
        patches = F.pixel_unshuffle(x, 2).reshape(batch, channels, 4, h, w).movedim(2, -1)
        bands = (patches @ self.haar.T).movedim(-1, 2)
        low = self.attention(bands[:, :, 0].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        # Treat the three bands as separate samples to apply the same convolution to each.
        high = bands[:, :, 1:].transpose(1, 2).reshape(3 * batch, channels, h, w)
        high = self.high_freq(high).reshape(batch, 3, channels, h, w).transpose(1, 2)
        bands = torch.cat((low.unsqueeze(2), high), dim=2).movedim(2, -1)
        patches = (bands @ self.haar).movedim(-1, 2).flatten(1, 2)
        x = F.pixel_shuffle(patches, 2)
        return self.channel_proj(x[:, :, :height, :width])

    def forward(self, x: Tensor) -> Tensor:
        normalized = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = x + self._wavelet_features(normalized)
        update = self.mlp(self.mlp_norm(x.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x + update


class WCGF(nn.Module):
    """Wavelet-enhanced cross-gated fusion at P2, including WSR."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fusion = CrossGatedFusion(channels)
        self.refine = WSR(channels)

    def forward(self, base: Tensor, detail: Tensor) -> Tensor:
        return self.refine(self.fusion(detail, base))


class WeightedFusion(nn.Module):
    def __init__(self, channels: int, shifted: bool) -> None:
        super().__init__()
        self.detail_weight_logit = nn.Parameter(torch.zeros(()))
        self.refine = WSR(channels, shifted)

    def forward(self, base: Tensor, detail: Tensor) -> Tensor:
        if base.shape != detail.shape:
            raise ValueError(f"Fusion inputs must have identical shapes, got {base.shape} and {detail.shape}.")
        return self.refine(base + self.detail_weight_logit.sigmoid().to(base.dtype) * detail)


class AsymmetricDualBackbone(nn.Module):
    """Feed RGB to both branches on VisDrone, or RGB and IR separately on DroneVehicle."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        if c1 not in (3, 4) or c2 != 64:
            raise ValueError("AWI-YOLO expects RGB or RGB+IR and a 64-channel P2.")
        self.paired = c1 == 4
        self.out_channels = (64, 128, 128)
        self.stem = WaveIBSDown(3, 16)
        self.down_p2 = WaveIBSDown(16, 32)
        self.stage_p2 = C3k2(32, 64, 1, False, 0.25)
        self.down_p3 = WaveIBSDown(64, 128)
        self.stage_p3 = C3k2(128, 128, 1, False, 0.25)
        self.down_p4 = WaveIBSDown(128, 128)
        self.stage_p4 = C3k2(128, 128, 1, True)
        self.switches = nn.ModuleList(CSwitch(c, (c,)) for c in self.out_channels)
        self.fusion_stem = WaveIBSDown(1 if self.paired else 3, 16)
        self.fusion_down = nn.ModuleList(
            WaveIBSDown(i, o) for i, o in zip((16, 64, 128), self.out_channels)
        )
        self.fusion_refine = nn.ModuleList([
            WCGF(64), WeightedFusion(128, shifted=True), WeightedFusion(128, shifted=False)
        ])
        self.mkp = PzConv(128)
        self.p4_context = SPPF(128, 128, 5)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        rgb, auxiliary = (x[:, :3], x[:, 3:4]) if self.paired else (x, x)
        d2 = self.stage_p2(self.down_p2(self.stem(rgb)))
        d3 = self.stage_p3(self.down_p3(d2))
        d4 = self.stage_p4(self.down_p4(d3))
        fusion = self.fusion_stem(auxiliary)
        levels = []
        for detail, switch, down, refine in zip((d2, d3, d4), self.switches, self.fusion_down, self.fusion_refine):
            fusion = refine(down(fusion), switch(detail)[0])
            levels.append(fusion)
        return levels[0], levels[1], self.p4_context(self.mkp(levels[2]))
