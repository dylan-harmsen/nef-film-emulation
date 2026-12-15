"""Expose, develop and scan stages of mode B (SPEC §3.2, §3.3, §3.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import spectral
from .ops import gaussian_blur
from .stock import Curve, Stock

LENS_FILTERS = {  # mired shift
    "none": 0.0,
    "85B": 131.0,
    "85": 112.0,
    "85C": 81.0,
    "81A": 18.0,
    "82A": -18.0,
    "80C": -81.0,
    "80B": -112.0,
    "80A": -131.0,
}

GREY = 0.18
LOG_GREY = math.log10(GREY)
AUTO_METER_TARGET = 0.10  # weighted log-mean of a typical well-exposed scene
D65_WHITE = spectral.white_xyz(6504.0)
REC709_LUMA = (0.2126, 0.7152, 0.0722)


# --- Expose -----------------------------------------------------------------------------


def auto_meter_gain(y: torch.Tensor) -> float:
    """Centre-weighted log-average metering; returns the gain that re-anchors grey."""
    return log_mean_gain(y, AUTO_METER_TARGET)


def log_mean_gain(y: torch.Tensor, target: float) -> float:
    """Gain that brings the centre-weighted log-mean of y to `target`."""
    small = F.interpolate(y[None, None], size=(96, 144), mode="area")[0, 0]
    hh, ww = small.shape
    yy = torch.linspace(-1, 1, hh, device=y.device).view(-1, 1)
    xx = torch.linspace(-1, 1, ww, device=y.device).view(1, -1)
    weight = torch.exp(-(xx**2 + yy**2) / (2 * 0.45**2))
    logmean = (torch.log(small.clamp_min(1e-5)) * weight).sum() / weight.sum()
    return float(target / math.exp(float(logmean)))


def expose(
    xyz: torch.Tensor,
    clipped: torch.Tensor,
    st: Stock,
    pixel_um: float,
    *,
    exposure_ev: float,
    ei: float,
    lens_filter: str,
    auto_meter: bool,
    highlight_boost: float,
    halation: float,
    bloom: float,
) -> torch.Tensor:
    """Scene XYZ -> per-layer film exposure, relative so metered grey at box speed = 0.18."""
    dev = xyz.device
    # Highlight extension: clipped sensor areas are treated as brighter (and neutral).
    if highlight_boost > 1.0 and bool(clipped.any()):
        m = gaussian_blur(clipped[None], 12.0 / pixel_um)[0].clamp(0, 1)
        white = torch.tensor(D65_WHITE, device=dev, dtype=xyz.dtype).view(3, 1, 1)
        xyz = torch.lerp(xyz, xyz[1:2] * white, (0.7 * m)[None])
        xyz = xyz * (1.0 + (highlight_boost - 1.0) * m)[None]

    gain = 2.0**exposure_ev * (st.box_speed / ei)
    if auto_meter:
        gain *= auto_meter_gain(xyz[1])

    m = torch.tensor(st.xyz_to_layers, device=dev, dtype=xyz.dtype)
    e = torch.einsum("lc,chw->lhw", m, xyz)
    filt = torch.tensor(st.filter_gains(LENS_FILTERS[lens_filter]), device=dev, dtype=xyz.dtype)
    e = (e * (gain * filt).view(-1, 1, 1)).clamp_min(1e-7)

    # Halation: light reaching the base reflects back, mostly into the red (bottom) layer.
    if halation > 0 and float(st.halation_strength.max()) > 0:
        src = e[0:1]
        halo = torch.zeros_like(src)
        for r_mm, w in zip(st.halation_radius_mm, st.halation_weights):
            halo += w * gaussian_blur(src, r_mm * 1000.0 / pixel_um)
        k = torch.tensor(st.halation_strength, device=dev, dtype=e.dtype).view(-1, 1, 1)
        e = e + halation * k * halo

    # Bloom: scattering inside the emulsion, energy conserving.
    if bloom > 0 and st.bloom_strength > 0:
        b = min(1.0, st.bloom_strength * bloom)
        e = (1.0 - b) * e + b * gaussian_blur(e, st.bloom_radius_mm * 1000.0 / pixel_um)
    return e


# --- Develop ----------------------------------------------------------------------------


def characteristic(log_e: torch.Tensor, c: Curve, st: Stock, push: float) -> torch.Tensor:
    """Net density above base for log10 exposure relative to metered grey at box speed."""
    gamma = c.gamma * (1.0 + st.push_gamma_per_stop * push)
    toe = c.toe - st.push_speed_per_stop * push
    fog = max(st.push_fog_per_stop * push, -0.02)
    w = c.toe_width
    lin = gamma * w * F.softplus((log_e - toe) / w)
    dd = lin / (1.0 + (lin / c.range) ** c.shoulder) ** (1.0 / c.shoulder)
    return dd + fog


def develop(e: torch.Tensor, st: Stock, push: float) -> torch.Tensor:
    log_e = torch.log10(e) - LOG_GREY
    dd = torch.stack([characteristic(log_e[i], st.curves[i], st, push) for i in range(st.layers)])
    if st.layers > 1 and st.interlayer:
        dd = dd + st.interlayer * (dd - dd.mean(dim=0, keepdim=True))
    return dd.clamp_min(0.0)


def develop_reference(st: Stock, push: float, log_e: float, dev: torch.device) -> torch.Tensor:
    """Net layer densities of a neutral patch at log exposure `log_e` (no grain)."""
    x = torch.full((st.layers, 1, 1), log_e, device=dev)
    return develop(10.0 ** (x + LOG_GREY), st, push)


# --- Scan -------------------------------------------------------------------------------


@dataclass
class ScanParams:
    inversion: str = "fixed"  # "fixed" | "auto"
    exposure_ev: float = 0.0
    wb_kelvin: float = 6504.0  # light colour to neutralise; 6504 = no change
    tint: float = 0.0  # + = more magenta, - = more green
    contrast: float = 1.0
    saturation: float = 1.0
    black_point: float = 1.0
    blur_um: float = 4.0  # scanner optics


def channel_density(dd: torch.Tensor, st: Stock) -> torch.Tensor:
    base = torch.tensor([c.dmin for c in st.curves], device=dd.device, dtype=dd.dtype).view(-1, 1, 1)
    x = torch.tensor(st.crosstalk, device=dd.device, dtype=dd.dtype)
    return base + torch.einsum("cl,lhw->chw", x, dd)


WHITE_STOPS = 2.7  # scanner white point, stops above grey


def _tone(x: torch.Tensor, contrast: float) -> torch.Tensor:
    """Contrast around grey, then an extended-Reinhard shoulder that keeps grey at 0.18
    and reaches display white WHITE_STOPS above grey (like a lab scanner's white point)."""
    x = GREY * (x.clamp_min(0.0) / GREY) ** contrast
    xw = GREY * 2.0**WHITE_STOPS

    def f(z, w):
        return z * (1.0 + z / (w * w)) / (1.0 + z)

    # Find scale g with f(g·0.18, g·xw) = 0.18 by bisection.
    lo, hi = 0.5, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid * GREY, mid * xw) < GREY else (lo, mid)
    g = 0.5 * (lo + hi)
    return f(g * x, g * xw)


def invert(dd: torch.Tensor, st: Stock, push: float, pixel_um: float, black_point: float, blur_um: float) -> torch.Tensor:
    """Negative -> linear positive per channel, anchored so metered grey -> 0.18."""
    dev = dd.device
    d = channel_density(dd, st)
    ref = channel_density(develop_reference(st, push, 0.0, dev), st)
    hi = channel_density(develop_reference(st, push, 0.15, dev), st)
    lo = channel_density(develop_reference(st, push, -0.15, dev), st)
    gamma = ((hi - lo) / 0.30).clamp_min(0.05)
    base = channel_density(torch.zeros_like(ref), st)

    pos = GREY * 10.0 ** ((d - ref) / gamma)
    floor = GREY * 10.0 ** ((base - ref) / gamma)
    bp = black_point * floor
    pos = (pos - bp) * GREY / (GREY - bp)
    return gaussian_blur(pos, blur_um / pixel_um)


def scan(
    dd: torch.Tensor,
    st: Stock,
    push: float,
    pixel_um: float,
    p: ScanParams,
    cast_gains: np.ndarray | None = None,
) -> torch.Tensor:
    """Developed negative -> display-linear positive (3, H, W), roughly linear sRGB.

    cast_gains: per-channel gains that neutralise the scene light's cast (used by auto
    inversion), from `neutral_gains`.
    """
    dev = dd.device
    pos = invert(dd, st, push, pixel_um, p.black_point, p.blur_um)
    if p.inversion == "auto":
        pos = _auto_levels(pos, cast_gains)

    if pos.shape[0] == 1:
        pos = pos.expand(3, -1, -1)
    gains = spectral.kelvin_to_srgb_gains(p.wb_kelvin) * np.array([1.0, 2.0 ** (-0.1 * p.tint), 1.0])
    gains = gains / gains[1]
    pos = pos * torch.tensor(gains * 2.0**p.exposure_ev, device=dev, dtype=pos.dtype).view(3, 1, 1)

    luma = torch.tensor(REC709_LUMA, device=dev, dtype=pos.dtype).view(3, 1, 1)
    y = (pos * luma).sum(0, keepdim=True)
    pos = y + p.saturation * (pos - y)
    out = _tone(pos, p.contrast)
    # Roll blown highlights off to white instead of letting channels clip one by one.
    y_out = _tone(y, p.contrast)
    peak = out.amax(dim=0, keepdim=True)
    t = ((peak - 0.85) / 0.3).clamp(0.0, 1.0)
    return torch.lerp(out, y_out.expand_as(out), t * t * (3 - 2 * t))


AUTO_NEUTRALISE = 0.85  # share of the light's cast a lab-style scan removes
AUTO_TARGET = 0.11  # centre-weighted log-mean the lab scan normalises the positive to


def _auto_levels(pos: torch.Tensor, cast_gains: np.ndarray | None) -> torch.Tensor:
    """Lab-scanner style: per-channel black point, remove most of the light's colour cast,
    normalise brightness."""
    small = F.interpolate(pos[None], size=(120, 180), mode="area")[0].clamp_min(1e-6)
    blacks = torch.quantile(small.flatten(1), 0.002, dim=1).view(-1, 1, 1) * 0.9
    pos = pos - blacks
    if cast_gains is not None and pos.shape[0] == 3:
        g = torch.tensor(np.asarray(cast_gains) ** AUTO_NEUTRALISE, device=pos.device, dtype=pos.dtype)
        pos = pos * g.view(3, 1, 1)
    y = pos.mean(0) if pos.shape[0] == 1 else torch.einsum("c,chw->hw", torch.tensor(REC709_LUMA, device=pos.device, dtype=pos.dtype), pos)
    return pos * log_mean_gain(y.clamp_min(1e-6), AUTO_TARGET)


def negative_view(dd: torch.Tensor, st: Stock) -> torch.Tensor:
    """What the negative looks like on a light table (transmittance), roughly linear sRGB."""
    t = 10.0 ** (-channel_density(dd, st))
    if t.shape[0] == 1:
        t = t.expand(3, -1, -1)
    return (t / 0.6).clamp(0, 1)


def to_srgb(lin: torch.Tensor) -> torch.Tensor:
    x = lin.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.pow(1.0 / 2.4) - 0.055)
