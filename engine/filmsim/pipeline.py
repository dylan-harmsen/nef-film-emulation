"""Settings and the full Expose → Develop → Grain → Scan pipeline (modes B and C)."""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import asdict, dataclass, field, fields
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from . import spectral_engine
from . import stock as stocks
from .decode import Decoded
from .grain import apply_grain
from .ops import device, resize_long_edge
from .process import (
    GREY,
    ScanParams,
    ScanStats,
    auto_meter_gain,
    develop,
    digital_view,
    expose,
    invert,
    measure_scan,
    negative_view,
    scan,
    to_srgb,
)

# Long edge of the frame in mm, smallest first. The format sets the frame's physical size,
# so grain, halation and bloom (all in µm) scale with it; it doesn't crop.
FORMATS_LONG_EDGE_MM = {
    "super8": 5.79,  # Super 8 cine, 5.79 × 4.01 mm
    "16mm": 10.26,  # 16 mm cine, 10.26 × 7.49 mm
    "110": 17.0,  # 110 pocket film, 17 × 13 mm
    "half": 24.0,  # half-frame 35 mm, 24 × 18 mm
    "35mm": 36.0,
    "645": 56.0,
    "6x6": 56.0,
    "6x7": 70.0,
}
STATS_LONG_EDGE = 1024  # proxy size for whole-frame measurements
CROP_MARGIN_MM = 1.4  # context around a crop: halation + highlight fill reach


@dataclass
class Settings:
    stock: str = "portra400"
    film_format: str = "35mm"
    engine: Literal["physical", "spectral"] = "physical"  # mode B | mode C
    # Expose
    exposure_ev: float = 0.0
    ei: float | None = None  # None = box speed
    lens_filter: str = "none"
    auto_meter: bool = False
    highlight_boost: float = 12.0
    halation: float = 1.0
    halation_size: float = 1.0  # × the stock's halo radii
    halation_threshold: float = 0.0  # stops over grey below which light causes no halation (0 = all light)
    halation_color: str = "stock"  # see process.HALATION_COLORS
    halation_layers: list[float] | None = None  # [red, green, blue] weights when halation_color == "custom"
    bloom: float = 1.0
    # Develop
    push: float = 0.0
    # Grain
    grain: Literal["true", "fast", "off"] = "true"
    seed: int = 1
    # Motion (video only)
    gate_weave: float = 0.0  # frame unsteadiness; 1 = a typical Super 8 camera, scaled by the format
    flicker: float = 0.0  # frame-to-frame exposure jitter; 1 = a typical Super 8 camera
    video_fps: float = 0.0  # camera frame rate (24, 18, 16); 0 = keep the source's
    # Scan
    scan: ScanParams = field(default_factory=ScanParams)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        """Tolerant of unknown or missing keys, so old sidecars keep loading."""
        known = {f.name for f in fields(cls)}
        scan_known = {f.name for f in fields(ScanParams)}
        d = {k: v for k, v in dict(d).items() if k in known}
        d["scan"] = ScanParams(**{k: v for k, v in dict(d.get("scan") or {}).items() if k in scan_known})
        return cls(**d)


# Settings that can't change whole-frame measurements (metering, scan statistics): changing
# them must not trigger a re-measure. Motion only moves or re-times developed frames.
NOT_MEASURED = ("seed", "grain", "gate_weave", "flicker", "video_fps")


def stats_key(s: "Settings") -> str:
    d = s.to_dict()
    for k in NOT_MEASURED:
        d.pop(k, None)
    return repr(d)


@dataclass
class FrameStats:
    """Whole-frame measurements shared by preview, loupe and final render."""

    meter_gain: float
    cast_gains: list[float] | None
    scan: ScanStats


@dataclass
class Result:
    positive: np.ndarray  # (H, W, 3) float32, sRGB-encoded 0..1
    negative: np.ndarray | None
    digital: np.ndarray | None
    timings: dict[str, float]
    pixel_um: float
    stats: FrameStats


def _pixel_um(s: Settings, long_edge_px: int) -> float:
    return FORMATS_LONG_EDGE_MM[s.film_format] * 1000.0 / long_edge_px


def load_stock(s: Settings) -> stocks.Stock:
    """The stock, set up for the chosen engine."""
    if s.engine not in ("physical", "spectral"):
        raise ValueError(f"Unknown engine '{s.engine}'")
    return dataclasses.replace(stocks.load(s.stock), engine=s.engine)


def _expose(xyz, clipped, st, s: Settings, dec: Decoded, pixel_um: float, meter_gain: float):
    return expose(
        xyz,
        clipped,
        st,
        pixel_um,
        cam_to_xyz=dec.cam_to_xyz,
        clip_level=dec.clip_level,
        exposure_ev=s.exposure_ev,
        ei=s.ei or st.box_speed,
        lens_filter=s.lens_filter,
        meter_gain=meter_gain,
        highlight_boost=s.highlight_boost,
        halation=s.halation,
        bloom=s.bloom,
        kelvin=spectral_engine.cct(np.asarray(dec.scene_white_xyz)),
        halation_size=s.halation_size,
        halation_threshold=s.halation_threshold,
        halation_color=s.halation_color,
        halation_layers=s.halation_layers,
    )


def upload(dec: Decoded, long_edge: int | None, dev: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame data on the compute device, optionally downscaled. Callers may cache this."""
    dev = dev or device()
    with torch.no_grad():
        xyz = torch.from_numpy(dec.xyz).to(dev)
        clipped = torch.from_numpy(dec.clipped).to(dev).float()
        if long_edge:
            xyz = resize_long_edge(xyz, long_edge)
            clipped = resize_long_edge(clipped, long_edge)
    return xyz, clipped


def measure(
    dec: Decoded,
    s: Settings,
    dev: torch.device | None = None,
    proxy: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> FrameStats:
    """Measure metering and scanner statistics on a small, grain-free proxy
    (`proxy` = a cached `upload(dec, STATS_LONG_EDGE)`)."""
    dev = dev or device()
    st = load_stock(s)
    with torch.no_grad():
        xyz, clipped = proxy or upload(dec, STATS_LONG_EDGE, dev)
        meter = auto_meter_gain(xyz[1]) if s.auto_meter else 1.0
        pixel_um = _pixel_um(s, max(dec.xyz.shape[-2:])) * max(dec.xyz.shape[-2:]) / max(xyz.shape[-2:])
        e = _expose(xyz, clipped, st, s, dec, pixel_um, meter)
        dd = develop(e, st, s.push)
        cast = neutral_gains(st, s, dec.scene_white_xyz, dev) if s.scan.inversion == "auto" else None
        scan_stats = measure_scan(dd, st, s.push, pixel_um, s.scan, cast)
    return FrameStats(meter_gain=meter, cast_gains=None if cast is None else cast.tolist(), scan=scan_stats)


def run(
    dec: Decoded,
    s: Settings,
    long_edge: int | None = None,
    want_negative: bool = False,
    want_digital: bool = False,
    dev: torch.device | None = None,
    crop: tuple[int, int, int, int] | None = None,
    zoom: int = 1,
    stats: FrameStats | None = None,
    grain_mode: str | None = None,
    source: tuple[torch.Tensor, torch.Tensor] | None = None,
    as_tensor: bool = False,
) -> Result:
    """Develop a frame.

    long_edge: downscale for previews. crop: (y0, x0, h, w) in `dec` pixel coordinates,
    rendered with surrounding context so halation is correct; zoom > 1 renders the crop
    on a finer film grid (grain microscope). Grain is positioned in full-frame
    coordinates, so a crop at zoom 1 matches the full render exactly. source: a cached
    `upload(dec, long_edge)` to skip the host-to-device copy. as_tensor: leave the images
    on the compute device as (H, W, 3) tensors (video encodes straight from the GPU).
    """
    dev = dev or device()
    st = load_stock(s)
    stats = stats or measure(dec, s, dev)
    grain_mode = grain_mode or s.grain
    t: dict[str, float] = {}
    t0 = time.perf_counter()

    def mark(name):
        nonlocal t0
        if dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        t[name] = now - t0
        t0 = now

    full_h, full_w = dec.xyz.shape[-2:]
    with torch.no_grad():
        if crop is None:
            xyz, clipped = source or upload(dec, long_edge, dev)
            pixel_um = _pixel_um(s, max(full_h, full_w)) * max(full_h, full_w) / max(xyz.shape[-2:])
            origin = (0, 0)
            inner = None
        else:
            y0, x0, h, w = crop
            base_um = _pixel_um(s, max(full_h, full_w))
            reach_mm = 3.0 * max(st.halation_radius_mm) * s.halation_size  # 3σ of the widest halo
            margin = int(math.ceil(max(CROP_MARGIN_MM, reach_mm) * 1000.0 / base_um))
            ya, xa = max(0, y0 - margin), max(0, x0 - margin)
            yb, xb = min(full_h, y0 + h + margin), min(full_w, x0 + w + margin)
            xyz = torch.from_numpy(np.ascontiguousarray(dec.xyz[:, ya:yb, xa:xb])).to(dev)
            clipped = torch.from_numpy(np.ascontiguousarray(dec.clipped[:, ya:yb, xa:xb])).to(dev).float()
            if zoom > 1:
                size = ((yb - ya) * zoom, (xb - xa) * zoom)
                xyz = F.interpolate(xyz[None], size=size, mode="bilinear", align_corners=False)[0]
                clipped = F.interpolate(clipped[None], size=size, mode="bilinear", align_corners=False)[0]
            pixel_um = base_um / zoom
            origin = (ya * zoom, xa * zoom)
            inner = ((y0 - ya) * zoom, (x0 - xa) * zoom, h * zoom, w * zoom)
        mark("upload")

        digital = to_srgb(digital_view(xyz, dec.scene_white_xyz)) if want_digital else None
        e = _expose(xyz, clipped, st, s, dec, pixel_um, stats.meter_gain)
        del xyz, clipped
        mark("expose")
        dd = develop(e, st, s.push)
        del e
        mark("develop")
        if grain_mode != "off":
            dd = apply_grain(dd, st.grain, pixel_um, s.seed, exact=(grain_mode == "true"), origin=origin)
        mark("grain")
        cast = None if stats.cast_gains is None else np.asarray(stats.cast_gains)
        neg = to_srgb(negative_view(dd, st)) if want_negative else None
        pos = to_srgb(scan(dd, st, s.push, pixel_um, s.scan, cast, stats.scan))
        mark("scan")

        def out(img):
            if img is None:
                return None
            if inner is not None:
                iy, ix, ih, iw = inner
                img = img[:, iy : iy + ih, ix : ix + iw]
            img = img.permute(1, 2, 0).contiguous()
            return img if as_tensor else img.cpu().numpy()

        return Result(
            positive=out(pos),
            negative=out(neg),
            digital=out(digital),
            timings=t,
            pixel_um=pixel_um,
            stats=stats,
        )


def neutral_gains(st: stocks.Stock, s: Settings, white_xyz: np.ndarray, dev: torch.device) -> np.ndarray:
    """Per-channel gains that make a grey card under the scene light come out neutral."""
    xyz = torch.tensor(np.asarray(white_xyz) / white_xyz[1] * GREY, dtype=torch.float32, device=dev).view(3, 1, 1)
    e = expose(
        xyz,
        torch.zeros(3, 1, 1, device=dev),
        st,
        10.0,
        exposure_ev=0.0,
        ei=st.box_speed,
        lens_filter=s.lens_filter,
        highlight_boost=1.0,
        halation=0.0,
        bloom=0.0,
        kelvin=spectral_engine.cct(np.asarray(white_xyz)),
    )
    pos = invert(develop(e, st, s.push), st, s.push, 10.0, s.scan.black_point, 0.0)[:, 0, 0].cpu().numpy()
    if pos.shape[0] == 1:
        return np.ones(1)
    return pos[1] / np.maximum(pos, 1e-6)
