"""Grain renderer (SPEC §3.4, ADR-0003).

Each layer's net density is made of discrete dye clouds from two populations:
large "fast" clouds that dominate low densities and small "slow" clouds. The number of
clouds in a pixel is Poisson with mean `D_j * A_px / a_j`, where `a_j` is one cloud's
integrated density (density·µm²). Counts come from a hash of absolute pixel position, so
the same frame and seed always give the same grain. The count image is then blurred by
the cloud size.

B&W film is a Boolean model of opaque silver grains (discs of radius r, Newson et al.
2017): a pixel's transmission is the product of (1 − overlap) over the grains whose
centres fall in or near it, so its density is a linear filter of the grain-count image
with kernel −log10(1 − overlap). Mean transmission is exact at any resolution; at the
loupe's finest grid single grains become visible as sharp specks.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .ops import gaussian_blur, hashed_uniform
from .stock import Grain

APERTURE_VAR_UM2 = 144.0  # 48 µm circular aperture ≈ Gaussian with σ² = A / 4π
LN10 = math.log(10.0)
MAX_OVERLAP = 0.9995  # one grain covering a pixel completely: density 3.3, not infinite
MAX_PIXEL_DENSITY = 4.0
POISSON_EXACT_MAX_MEAN = 12.0
CHUNK_ROWS = 512


def cloud_strengths(g: Grain) -> tuple[float, float]:
    """(a_fast, a_slow) calibrated so RMS granularity at net density 1.0 equals g.rms/1000."""
    d_fast = g.fast_saturation_density * (1.0 - math.exp(-1.0 / g.fast_saturation_density))
    d_slow = 1.0 - d_fast
    denom = (
        d_fast * g.fast_amplitude_ratio / (g.fast_sigma_um**2 + APERTURE_VAR_UM2)
        + d_slow / (g.slow_sigma_um**2 + APERTURE_VAR_UM2)
    )
    c = (g.rms / 1000.0) ** 2 * 4.0 * math.pi / denom
    return c * g.fast_amplitude_ratio, c


def split_populations(dd: torch.Tensor, g: Grain) -> tuple[torch.Tensor, torch.Tensor]:
    fs = g.fast_saturation_density
    d_fast = fs * (1.0 - torch.exp(-dd / fs))
    return d_fast, (dd - d_fast).clamp_min(0.0)


def _sample_counts(mu: torch.Tensor, key: int, origin: tuple[int, int], exact: bool) -> torch.Tensor:
    """Poisson (exact) counts hashed per absolute pixel, or Gaussian-approximated (fast)
    counts from the device RNG: repeatable per frame and seed, but not crop-consistent."""
    if not exact:
        gen = torch.Generator(device=mu.device).manual_seed((key * 2654435761 + origin[0] * 40503 + origin[1]) & 0x7FFFFFFFFFFF)
        z = torch.randn(mu.shape, generator=gen, device=mu.device, dtype=mu.dtype)
        # Unclamped so the mean stays exact; the Gaussian may dip below zero at tiny means.
        return mu + torch.sqrt(mu) * z
    out = torch.empty_like(mu)
    h, w = mu.shape
    cols = (torch.arange(w, device=mu.device, dtype=torch.int64) + origin[1]).view(1, -1)
    for r0 in range(0, h, CHUNK_ROWS):
        m = mu[r0 : r0 + CHUNK_ROWS]
        rows = (torch.arange(r0, r0 + m.shape[0], device=mu.device, dtype=torch.int64) + origin[0]).view(-1, 1)
        u1 = hashed_uniform(rows, cols, key * 2).float()
        u2 = hashed_uniform(rows, cols, key * 2 + 1).float()
        z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
        normal = m + torch.sqrt(m) * z
        small = m <= POISSON_EXACT_MAX_MEAN
        ms = torch.where(small, m, torch.zeros_like(m))
        # Inverse-CDF Poisson from u2 for small means.
        k = torch.zeros_like(ms)
        p = torch.exp(-ms)
        cdf = p.clone()
        active = small & (u2 > cdf)
        for i in range(1, 64):
            if i % 4 == 0 and not bool(active.any()):
                break
            k = k + active.float()
            p = p * ms / i
            cdf = cdf + p
            active = active & (u2 > cdf)
        large = torch.round(normal).clamp_min(0.0)
        out[r0 : r0 + m.shape[0]] = torch.where(small, k, large)
    return out


def silver_radius_um(g: Grain) -> float:
    """Grain radius giving RMS granularity g.rms at net density 1.0 (48 µm aperture).

    Shot-noise limit of the Boolean model: Var(D) = log10(e)·D·πr² / (4π·σ_ap²).
    """
    area = (g.rms / 1000.0) ** 2 * 4.0 * math.pi * APERTURE_VAR_UM2 / math.log10(math.e)
    return math.sqrt(area / math.pi)


@lru_cache(maxsize=64)
def _silver_kernel(r_um: float, pixel_um: float) -> np.ndarray:
    """Mean overlap of a disc whose centre lies anywhere in pixel 0 with pixel k, as a
    fraction of the pixel: (1/p²)∫_disc tri(k·p + v) dv, tri = box autocorrelation.
    Sums to πr²/p² exactly."""
    rad = int(math.ceil(r_um / pixel_um)) + 1
    n = 48
    v = (np.arange(n) + 0.5) / n * 2 * r_um - r_um
    vx, vy = np.meshgrid(v, v)
    inside = vx**2 + vy**2 < r_um**2
    vx, vy = vx[inside], vy[inside]
    ks = np.arange(-rad, rad + 1)

    def tri(d):
        return np.clip(1.0 - np.abs(d) / pixel_um, 0.0, None)

    tx = tri(ks[:, None] * pixel_um + vx[None, :])  # (K, V)
    ty = tri(ks[:, None] * pixel_um + vy[None, :])
    k = ty @ tx.T  # (K, K): rows = y offset
    k *= (math.pi * r_um**2 / pixel_um**2) / k.sum()  # exact normalisation
    return k


def _apply_silver(dd: torch.Tensor, g: Grain, pixel_um: float, seed: int, exact: bool, origin: tuple[int, int]) -> torch.Tensor:
    r = silver_radius_um(g)
    overlap = torch.tensor(_silver_kernel(round(r, 4), round(pixel_um, 4)), device=dd.device, dtype=dd.dtype)
    kernel = -torch.log10(1.0 - overlap.clamp(max=MAX_OVERLAP))
    pad = kernel.shape[0] // 2
    out = torch.zeros_like(dd)
    for layer in range(dd.shape[0]):
        # Grains per pixel: λ·p² with λ·πr² = D·ln10 (covered fraction 1 − 10^−D).
        mu = dd[layer].clamp_min(0.0) * (LN10 * pixel_um**2 / (math.pi * r * r))
        key = (seed * 131 + layer * 7 + 5) & 0x7FFFFFFF
        counts = _sample_counts(mu, key, origin, exact)
        if not exact:
            counts = counts.clamp_min(0.0)  # a negative count would make negative density
        d = F.conv2d(F.pad(counts[None, None], (pad, pad, pad, pad), mode="replicate"), kernel[None, None])[0, 0]
        out[layer] = d.clamp(max=MAX_PIXEL_DENSITY)
    return out


def apply_grain(
    dd: torch.Tensor,
    g: Grain,
    pixel_um: float,
    seed: int,
    exact: bool = True,
    origin: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    """Replace mean net density dd (L, H, W) with grainy density of the same mean
    (dye clouds) or the same mean transmission (silver grains)."""
    if g.model == "silver":
        return _apply_silver(dd, g, pixel_um, seed, exact, origin)
    a_fast, a_slow = cloud_strengths(g)
    area = pixel_um * pixel_um
    out = torch.zeros_like(dd)
    for layer in range(dd.shape[0]):
        d_fast, d_slow = split_populations(dd[layer].clamp_min(0.0), g)
        for pop, (d, a, sigma) in enumerate(((d_fast, a_fast, g.fast_sigma_um), (d_slow, a_slow, g.slow_sigma_um))):
            mu = (d * (area / a)).clamp_min(0.0)
            key = (seed * 131 + layer * 7 + pop) & 0x7FFFFFFF
            counts = _sample_counts(mu, key, origin, exact)
            out[layer] += (a / area) * gaussian_blur(counts.unsqueeze(0), sigma / pixel_um).squeeze(0)
    return out
