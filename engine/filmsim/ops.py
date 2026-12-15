"""Small tensor operations shared by the stages."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _gauss_kernel(sigma: float, dev: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur_direct(img: torch.Tensor, sigma: float) -> torch.Tensor:
    c = img.shape[0]
    k = _gauss_kernel(sigma, img.device)
    r = (k.numel() - 1) // 2
    x = img.unsqueeze(0)
    mode = "reflect" if min(img.shape[-2:]) > r else "replicate"
    x = F.pad(x, (r, r, 0, 0), mode=mode)
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = F.pad(x, (0, 0, r, r), mode=mode)
    x = F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return x.squeeze(0)


def gaussian_blur(img: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """Separable Gaussian blur of a (C, H, W) tensor. Large sigmas run on a downsampled copy."""
    if sigma_px < 0.3:
        return img
    if sigma_px <= 12.0:
        return _blur_direct(img, sigma_px)
    factor = int(sigma_px // 6.0)
    h, w = img.shape[-2:]
    small = F.avg_pool2d(img.unsqueeze(0), factor, ceil_mode=True).squeeze(0)
    small_sigma = math.sqrt(max(sigma_px**2 - (factor**2) / 12.0, 1.0)) / factor
    small = _blur_direct(small, small_sigma)
    return F.interpolate(small.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0)


def resize_long_edge(img: torch.Tensor, long_edge: int) -> torch.Tensor:
    h, w = img.shape[-2:]
    scale = long_edge / max(h, w)
    if scale >= 1.0:
        return img
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    return F.interpolate(img.unsqueeze(0), size=size, mode="area").squeeze(0)


# --- counter-based hashing for deterministic grain (ADR-0003) -------------------------

_M32 = 0xFFFFFFFF


def hash32(x: torch.Tensor) -> torch.Tensor:
    """lowbias32 integer hash on int64 tensors holding uint32 values."""
    x = x & _M32
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    x = x ^ (x >> 16)
    return x


def hashed_uniform(rows: torch.Tensor, cols: torch.Tensor, key: int) -> torch.Tensor:
    """Uniform (0, 1) per (row, col) for an integer key. rows: (H,1), cols: (1,W) int64."""
    k = hash32(torch.tensor(key & _M32, dtype=torch.int64, device=rows.device))
    h = hash32(rows + k)
    h = hash32(cols + h * 0x9E3779B1)
    return (h.to(torch.float64) + 0.5) / 4294967296.0
