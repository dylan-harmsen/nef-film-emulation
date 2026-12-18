"""Expose, develop and scan stages of mode B (SPEC §3.2, §3.3, §3.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import spectral, spectral_engine
from .ops import gaussian_blur
from .stock import Curve, Stock

LENS_FILTERS = {  # colour-conversion filters for colour film: mired shift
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
BW_FILTERS = list(spectral.CONTRAST_FILTERS)  # contrast filters for B&W film (spectral)
ALL_FILTERS = list(LENS_FILTERS) + BW_FILTERS

# Halation colour: how strongly the reflected light re-exposes each layer [red, green, blue],
# relative to the stock's strongest layer. Light comes back from the base, reaching the red
# layer first, so red → orange → yellow → white are physical (thinner or missing filter
# layers); pink, green and blue are creative.
HALATION_COLORS: dict[str, tuple[float, float, float] | None] = {
    "stock": None,
    "red": (1.0, 0.12, 0.0),
    "orange": (1.0, 0.45, 0.03),
    "yellow": (1.0, 0.95, 0.08),
    "white": (1.0, 1.0, 1.0),
    "pink": (1.0, 0.1, 0.55),
    "green": (0.1, 1.0, 0.1),
    "blue": (0.05, 0.25, 1.0),
    "custom": None,
}

GREY = 0.18
BW_LIFT = 0.4  # silver scans keep deeper blacks than dye scans (reference HP5 scans)
SCAN_GAMMA = 0.62  # the gamma a scanner's standard negative conversion expects
AUTO_BLACK_MAX = 0.3  # lab auto black point at most this × the channel median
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


HIGHLIGHT_FILL_UM = (60.0, 400.0)  # radii to borrow colour from around a clipped area
HIGHLIGHT_MAX_STOPS = 6.0  # cap on reconstructed brightness above the clip


def extend_highlights(
    xyz: torch.Tensor,
    clipped: torch.Tensor,
    cam_to_xyz: np.ndarray,
    clip_level: float,
    pixel_um: float,
    boost: float,
) -> torch.Tensor:
    """Reconstruct sensor-clipped highlights in camera RGB.

    clipped: (3, H, W) per-channel clip mask (0..1). Where only some channels clipped,
    the colour of the unclipped glow around the area says how much brighter the clipped
    channels must have been (a blue beam stays blue). Where every channel clipped (the
    light source itself), brightness is unknown and `boost` sets it.
    """
    dev, dt = xyz.device, xyz.dtype
    m2c = torch.tensor(np.linalg.inv(cam_to_xyz), device=dev, dtype=dt)
    c2x = torch.tensor(cam_to_xyz, device=dev, dtype=dt)
    cam = torch.einsum("ij,jhw->ihw", m2c, xyz).clamp_min(0.0)
    soft = gaussian_blur(clipped, 6.0 / pixel_um).clamp(0, 1)  # (3, H, W)
    any_clip = clipped.amax(0)
    all_clip = soft.amin(0)

    # Colour (max-normalised camera RGB) of reliable pixels around clipped areas.
    unreliable = F.max_pool2d(any_clip[None, None], 5, stride=1, padding=2)[0, 0]
    peak = cam.amax(0).clamp_min(1e-6)
    chroma = cam / peak
    w = ((1.0 - unreliable) * peak)[None]
    fill = chroma.clone()
    found = torch.zeros_like(peak, dtype=torch.bool)
    for r_um in HIGHLIGHT_FILL_UM:  # near glow first, wider surroundings as fallback
        den = gaussian_blur(w, r_um / pixel_um)
        num = gaussian_blur(chroma * w, r_um / pixel_um)
        take = (~found) & (den[0] > 1e-5)
        fill = torch.where(take[None], num / den.clamp_min(1e-9), fill)
        found = found | take
    fill = (fill / fill.amax(0, keepdim=True).clamp_min(1e-6)).clamp_min(0.03)

    # Scale s with cam ≈ s·fill: bounded below by unclipped channels (their real value)
    # and by clipped channels (true value ≥ clip level).
    hard = clipped > 0.5
    from_unclipped = torch.where(hard, torch.zeros_like(cam), cam / fill).amax(0)
    from_clipped = torch.where(hard, clip_level / fill, torch.zeros_like(cam)).amax(0)
    s = torch.maximum(from_unclipped, from_clipped)
    s = s * (1.0 + (boost - 1.0) * all_clip)
    s = s.clamp(max=clip_level * 2.0**HIGHLIGHT_MAX_STOPS)
    recon = torch.maximum(cam, s[None] * fill)
    cam = torch.lerp(cam, recon, soft)
    return torch.einsum("ij,jhw->ihw", c2x, cam)


def expose(
    xyz: torch.Tensor,
    clipped: torch.Tensor,
    st: Stock,
    pixel_um: float,
    *,
    cam_to_xyz: np.ndarray | None = None,
    clip_level: float = 1.0,
    exposure_ev: float,
    ei: float,
    lens_filter: str,
    meter_gain: float = 1.0,
    highlight_boost: float,
    halation: float,
    bloom: float,
    kelvin: float = 6500.0,
    halation_size: float = 1.0,
    halation_threshold: float = 0.0,
    halation_color: str = "stock",
    halation_layers: list[float] | None = None,
) -> torch.Tensor:
    """Scene XYZ -> per-layer film exposure, relative so metered grey at box speed = 0.18.

    Mode B integrates through a fitted 3×3 layer matrix; mode C (st.engine == "spectral")
    reconstructs each pixel's spectrum under a blackbody of `kelvin`, the scene light."""
    dev = xyz.device
    if highlight_boost > 1.0 and bool(clipped.any()):
        c2x = spectral.SRGB_TO_XYZ if cam_to_xyz is None else cam_to_xyz
        xyz = extend_highlights(xyz, clipped, c2x, clip_level, pixel_um, highlight_boost)

    gain = 2.0**exposure_ev * (st.box_speed / ei) * meter_gain

    if st.engine == "spectral":
        e = (spectral_engine.expose(xyz, st, lens_filter, kelvin) * gain).clamp_min(1e-7)
    else:
        m = torch.tensor(st.layer_matrix(lens_filter), device=dev, dtype=xyz.dtype)
        e = torch.einsum("lc,chw->lhw", m, xyz)
        filt = torch.tensor(st.filter_gains(LENS_FILTERS.get(lens_filter, 0.0)), device=dev, dtype=xyz.dtype)
        e = (e * (gain * filt).view(-1, 1, 1)).clamp_min(1e-7)

    # Halation: light reaching the base reflects back, mostly into the red (bottom) layer.
    k = halation_strengths(st, halation_color, halation_layers)
    if halation > 0 and float(k.max()) > 0:
        src = e[0:1]  # mostly red light gets through the emulsion to the base
        if halation_threshold > 0:  # creative: only light above ~threshold stops over grey
            src = (src - GREY * (2.0**halation_threshold - 1.0)).clamp_min(0.0)
        halo = torch.zeros_like(src)
        for r_mm, w in zip(st.halation_radius_mm, st.halation_weights):
            halo += w * gaussian_blur(src, r_mm * halation_size * 1000.0 / pixel_um)
        e = e + halation * torch.tensor(k, device=dev, dtype=e.dtype).view(-1, 1, 1) * halo

    # Bloom: scattering inside the emulsion, energy conserving.
    if bloom > 0 and st.bloom_strength > 0:
        b = min(1.0, st.bloom_strength * bloom)
        e = (1.0 - b) * e + b * gaussian_blur(e, st.bloom_radius_mm * 1000.0 / pixel_um)
    return e


def halation_strengths(st: Stock, color: str = "stock", layers: list[float] | None = None) -> np.ndarray:
    """Per-layer halation strength: the stock's own, or its strongest layer's value spread
    over the layers by a colour preset or custom weights."""
    if st.layers == 1 or color == "stock":
        return np.asarray(st.halation_strength, dtype=np.float64)
    if color == "custom":
        weights = np.clip(np.asarray(layers if layers is not None else [1.0, 0.0, 0.0], dtype=np.float64), 0.0, 1.0)
    elif color in HALATION_COLORS:
        weights = np.asarray(HALATION_COLORS[color], dtype=np.float64)
    else:
        raise ValueError(f"Unknown halation colour '{color}'")
    if weights.shape != (st.layers,):
        raise ValueError(f"halation_layers needs {st.layers} values")
    return float(np.max(st.halation_strength)) * weights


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


@dataclass(frozen=True)
class Scanner:
    """A lab scanner's rendering taste (SPEC §3.5): not physics, a look."""

    contrast: float = 1.0
    saturation: float = 1.0
    white_stops: float = 2.7  # where display white sits above grey; higher = softer highlights
    matrix: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))  # linear RGB, rows sum to 1
    shadow_tint: tuple = (0.0, 0.0, 0.0)  # per-channel gain offsets in the shadows
    highlight_tint: tuple = (0.0, 0.0, 0.0)  # ... and in the highlights
    black_lift: float = 0.005  # lab scans don't crush black (reference scans: L* 4–7 at the 2nd percentile)


SCANNERS = {
    "neutral": Scanner(),
    # Fuji Frontier-ish: punchy, cooler cyan-leaning greens and skies, cool-green shadows,
    # slightly warm highlights.
    "frontier": Scanner(
        contrast=1.08,
        saturation=1.10,
        matrix=((1.04, -0.02, -0.02), (-0.03, 1.02, 0.01), (-0.02, 0.05, 0.97)),
        shadow_tint=(-0.05, 0.015, 0.02),
        highlight_tint=(0.02, 0.0, -0.025),
        black_lift=0.004,
    ),
    # Noritsu-ish: neutral-warm, true reds, softer contrast and highlight roll-off,
    # slightly lifted shadows.
    "noritsu": Scanner(
        contrast=0.95,
        saturation=1.04,
        white_stops=3.0,
        matrix=((1.03, -0.02, -0.01), (-0.01, 1.01, 0.0), (0.0, -0.02, 1.02)),
        shadow_tint=(0.015, 0.0, -0.015),
        highlight_tint=(0.025, 0.006, -0.025),
        black_lift=0.012,
    ),
}


@dataclass
class ScanParams:
    scanner: str = "neutral"  # rendering preset, see SCANNERS
    inversion: str = "auto"  # colour: "fixed" keeps the film's cast, "auto" neutralises it like a lab
    auto_exposure: bool = True  # normalise brightness like a lab scan (independent of colour)
    exposure_ev: float = 0.0
    wb_kelvin: float = 6504.0  # light colour to neutralise; 6504 = no change
    tint: float = 0.0  # + = more magenta, - = more green
    contrast: float = 1.0
    saturation: float = 1.0
    black_point: float = 1.0
    blur_um: float = 4.0  # scanner optics


def channel_density(dd: torch.Tensor, st: Stock) -> torch.Tensor:
    """Layer densities -> scanner channel densities: the crosstalk matrix (mode B) or dye
    spectra integrated over the scanner's bands (mode C, colour film)."""
    if st.engine == "spectral" and st.layers == 3:
        return spectral_engine.channel_density(dd, st)
    base = torch.tensor([c.dmin for c in st.curves], device=dd.device, dtype=dd.dtype).view(-1, 1, 1)
    x = torch.tensor(st.crosstalk, device=dd.device, dtype=dd.dtype)
    return base + torch.einsum("cl,lhw->chw", x, dd)


WHITE_STOPS = 2.7  # default scanner white point, stops above grey


def _tone(x: torch.Tensor, contrast: float, white_stops: float = WHITE_STOPS) -> torch.Tensor:
    """Contrast around grey, then an extended-Reinhard shoulder that keeps grey at 0.18
    and reaches display white `white_stops` above grey (like a lab scanner's white point)."""
    x = GREY * (x.clamp_min(0.0) / GREY) ** contrast
    xw = GREY * 2.0**white_stops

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
    """Negative -> linear positive per channel, anchored so metered grey -> 0.18.

    Like a lab scanner with one conversion for all film of a kind: each channel is
    balanced at grey and scaled by the stock's own unpushed channel slope, then by
    SCAN_GAMMA / the stock's mean layer gamma, so a contrastier stock (or a pushed roll)
    scans contrastier, while layers stay in step at grey."""
    dev = dd.device
    d = _scanner_optics(channel_density(dd, st), pixel_um, blur_um)
    ref = channel_density(develop_reference(st, push, 0.0, dev), st)
    hi = channel_density(develop_reference(st, 0.0, 0.15, dev), st)
    lo = channel_density(develop_reference(st, 0.0, -0.15, dev), st)
    stock_gamma = float(np.mean([c.gamma for c in st.curves]))
    gamma = ((hi - lo) / 0.30).clamp_min(0.05) * (SCAN_GAMMA / stock_gamma)
    base = channel_density(torch.zeros_like(ref), st)

    pos = GREY * 10.0 ** ((d - ref) / gamma)
    floor = GREY * 10.0 ** ((base - ref) / gamma)
    bp = black_point * floor
    pos = (pos - bp) * GREY / (GREY - bp)
    return pos


def _scanner_optics(d: torch.Tensor, pixel_um: float, blur_um: float) -> torch.Tensor:
    """The scanner's lens blurs transmitted light, not density: matters where single
    opaque silver grains are resolved (loupe on B&W film)."""
    if blur_um / pixel_um < 0.05:
        return d
    t = gaussian_blur(10.0 ** (-d), blur_um / pixel_um)
    return -torch.log10(t.clamp_min(1e-5))


@dataclass
class ScanStats:
    """Whole-frame measurements a lab scanner makes. Measured once per frame (on a small
    proxy) and reused, so previews, loupe crops and full renders match exactly."""

    blacks: list[float]
    exposure_gain: float


def measure_scan(
    dd: torch.Tensor, st: Stock, push: float, pixel_um: float, p: ScanParams, cast_gains: np.ndarray | None
) -> ScanStats:
    pos = invert(dd, st, push, pixel_um, p.black_point, p.blur_um)
    blacks = [0.0] * pos.shape[0]
    if p.inversion == "auto":
        small = F.interpolate(pos[None], size=(120, 180), mode="area")[0].clamp_min(1e-6)
        flat = small.flatten(1)
        # Black at the darkest tones, but never above a fraction of the median: a flat or
        # foggy frame must not be stretched until grain dominates (a lab wouldn't).
        blacks = torch.minimum(torch.quantile(flat, 0.002, dim=1) * 0.9, AUTO_BLACK_MAX * flat.median(dim=1).values).tolist()
        pos = _auto_colour(pos, cast_gains, blacks)
        if (st.lab_warmth_mired or st.lab_tint) and pos.shape[0] == 3:
            pos = pos * torch.tensor(lab_warmth_gains(st), device=pos.device, dtype=pos.dtype).view(3, 1, 1)
    gain = _auto_exposure_gain(pos) * 2.0**st.lab_exposure_ev if p.auto_exposure else 1.0
    return ScanStats(blacks=blacks, exposure_gain=gain)


def scan(
    dd: torch.Tensor,
    st: Stock,
    push: float,
    pixel_um: float,
    p: ScanParams,
    cast_gains: np.ndarray | None = None,
    stats: ScanStats | None = None,
) -> torch.Tensor:
    """Developed negative -> display-linear positive (3, H, W), roughly linear sRGB.

    cast_gains: per-channel gains that neutralise the scene light's cast (used by auto
    inversion), from `neutral_gains`. stats: whole-frame scan measurements; measured
    from `dd` when omitted.
    """
    dev = dd.device
    if stats is None:
        stats = measure_scan(dd, st, push, pixel_um, p, cast_gains)
    pos = invert(dd, st, push, pixel_um, p.black_point, p.blur_um)
    if p.inversion == "auto":
        pos = _auto_colour(pos, cast_gains, stats.blacks)
        if (st.lab_warmth_mired or st.lab_tint) and pos.shape[0] == 3:
            pos = pos * torch.tensor(lab_warmth_gains(st), device=dev, dtype=pos.dtype).view(3, 1, 1)
    pos = pos * (stats.exposure_gain * 2.0**p.exposure_ev)
    sc = SCANNERS.get(p.scanner, SCANNERS["neutral"])
    contrast = p.contrast * sc.contrast

    if pos.shape[0] == 1:  # B&W: one silver image, no colour controls
        out = _tone(pos, contrast, sc.white_stops).expand(3, -1, -1)
        return _lift(out, sc.black_lift * BW_LIFT)

    gains = spectral.kelvin_to_srgb_gains(p.wb_kelvin) * np.array([1.0, 2.0 ** (-0.1 * p.tint), 1.0])
    gains = gains / gains[1]
    pos = pos * torch.tensor(gains, device=dev, dtype=pos.dtype).view(3, 1, 1)
    if sc.matrix != SCANNERS["neutral"].matrix:
        pos = torch.einsum("ij,jhw->ihw", torch.tensor(sc.matrix, device=dev, dtype=pos.dtype), pos)

    luma = torch.tensor(REC709_LUMA, device=dev, dtype=pos.dtype).view(3, 1, 1)
    y = (pos * luma).sum(0, keepdim=True)
    pos = y + p.saturation * sc.saturation * (pos - y)
    out = _tone_rgb(pos, contrast, sc.white_stops)
    if any(sc.shadow_tint) or any(sc.highlight_tint):
        y = (out * luma).sum(0, keepdim=True).clamp(0.0, 1.0)
        sh = torch.tensor(sc.shadow_tint, device=dev, dtype=out.dtype).view(3, 1, 1)
        hi = torch.tensor(sc.highlight_tint, device=dev, dtype=out.dtype).view(3, 1, 1)
        out = out * (1.0 + sh * (1.0 - y) ** 3 + hi * y**2)
    return _lift(out, sc.black_lift)


def _lift(out: torch.Tensor, lift: float) -> torch.Tensor:
    """Matte blacks: raise the deepest shadows only, leaving mid-tones alone."""
    return out if lift == 0 else out + lift * (1.0 - out.clamp(0.0, 1.0)) ** 6


HUE_PRESERVE = 0.65  # blend of hue-preserving vs per-channel tone mapping


def _tone_rgb(pos: torch.Tensor, contrast: float, white_stops: float = WHITE_STOPS) -> torch.Tensor:
    """Per-channel tone mapping desaturates and hue-shifts bright colours (e.g. skin turns
    orange-white, blue lights turn magenta-white); the hue-preserving version keeps the
    colour of lights. A blend of the two, with a gentle roll to white at the very top."""
    per_channel = _tone(pos, contrast, white_stops)
    peak = pos.amax(dim=0, keepdim=True).clamp_min(1e-6)
    hue_kept = pos.clamp_min(0.0) * (_tone(peak, contrast, white_stops) / peak)
    out = torch.lerp(per_channel, hue_kept, HUE_PRESERVE)
    luma = torch.tensor(REC709_LUMA, device=pos.device, dtype=pos.dtype).view(3, 1, 1)
    y_out = (out * luma).sum(0, keepdim=True)
    t = ((y_out - 0.8) / 0.2).clamp(0.0, 1.0)
    return torch.lerp(out, y_out.expand_as(out), 0.6 * t * t * (3 - 2 * t))


AUTO_NEUTRALISE = 0.85  # share of the light's cast a lab-style scan removes
AUTO_TARGET = 0.11  # centre-weighted log-mean the lab scan normalises the positive to
AUTO_HIGHLIGHT_STOPS = 2.6  # keep the scene's bright areas (97th pct) mostly below this over grey


def lab_warmth_gains(st: Stock) -> np.ndarray:
    """The lab's film-term colour balance for a stock (Frontier/Noritsu set one per film
    type): gains that neutralise a light `lab_warmth_mired` bluer than D65, plus a tint."""
    g = spectral.kelvin_to_srgb_gains(1e6 / (1e6 / 6504.0 - st.lab_warmth_mired))
    g = g * np.array([1.0, 2.0 ** (-0.1 * st.lab_tint), 1.0])
    return g / g[1]


def _auto_colour(pos: torch.Tensor, cast_gains: np.ndarray | None, blacks: list[float]) -> torch.Tensor:
    """Lab-scanner colour: per-channel black point, remove most of the light's colour cast."""
    pos = pos - torch.tensor(blacks, device=pos.device, dtype=pos.dtype).view(-1, 1, 1)
    if cast_gains is not None and pos.shape[0] == 3:
        g = torch.tensor(np.asarray(cast_gains) ** AUTO_NEUTRALISE, device=pos.device, dtype=pos.dtype)
        pos = pos * g.view(3, 1, 1)
    return pos


def _auto_exposure_gain(pos: torch.Tensor) -> float:
    """Lab-scanner brightness: centre-weighted log-mean to a target, but pulled back if
    that would push a large share of the frame past the scanner's white point."""
    y = pos.mean(0) if pos.shape[0] == 1 else torch.einsum("c,chw->hw", torch.tensor(REC709_LUMA, device=pos.device, dtype=pos.dtype), pos)
    y = y.clamp_min(1e-6)
    gain = log_mean_gain(y, AUTO_TARGET)
    small = F.interpolate(y[None, None], size=(120, 180), mode="area")[0, 0]
    bright = float(torch.quantile(small.flatten(), 0.97)) * gain
    limit = GREY * 2.0**AUTO_HIGHLIGHT_STOPS
    if bright > limit:
        gain *= (limit / bright) ** 0.3
    return gain


def negative_view(dd: torch.Tensor, st: Stock) -> torch.Tensor:
    """What the negative looks like on a light table (transmittance), roughly linear sRGB."""
    if st.engine == "spectral" and st.layers == 3:
        t = spectral_engine.light_table_view(dd, st)
    else:
        t = 10.0 ** (-channel_density(dd, st))
    if t.shape[0] == 1:
        t = t.expand(3, -1, -1)
    return (t / 0.6).clamp(0, 1)


def digital_view(xyz: torch.Tensor, scene_white_xyz: np.ndarray) -> torch.Tensor:
    """The plain digital rendering (for before/after): camera white balance, same tone curve."""
    m = torch.tensor(spectral.XYZ_TO_SRGB, device=xyz.device, dtype=xyz.dtype)
    rgb = torch.einsum("ij,jhw->ihw", m, xyz)
    white = spectral.XYZ_TO_SRGB @ (np.asarray(scene_white_xyz) / scene_white_xyz[1])
    rgb = rgb / torch.tensor(white / white[1], device=xyz.device, dtype=xyz.dtype).view(3, 1, 1)
    return _tone_rgb(rgb.clamp_min(0.0), 1.0)


def to_srgb(lin: torch.Tensor) -> torch.Tensor:
    x = lin.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.pow(1.0 / 2.4) - 0.055)
