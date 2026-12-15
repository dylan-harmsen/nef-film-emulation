"""Settings and the full Expose → Develop → Grain → Scan pipeline (mode B)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import torch

from . import stock as stocks
from .decode import Decoded
from .grain import apply_grain
from .ops import device, resize_long_edge
from .process import GREY, ScanParams, develop, expose, invert, negative_view, scan, to_srgb

FORMATS_LONG_EDGE_MM = {"35mm": 36.0, "645": 56.0, "6x6": 56.0, "6x7": 70.0}


@dataclass
class Settings:
    stock: str = "portra400"
    film_format: str = "35mm"
    # Expose
    exposure_ev: float = 0.0
    ei: float | None = None  # None = box speed
    lens_filter: str = "none"
    auto_meter: bool = False
    highlight_boost: float = 12.0
    halation: float = 1.0
    bloom: float = 1.0
    # Develop
    push: float = 0.0
    # Grain
    grain: Literal["true", "fast", "off"] = "true"
    seed: int = 1
    # Scan
    scan: ScanParams = field(default_factory=ScanParams)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        d = dict(d)
        d["scan"] = ScanParams(**d.get("scan", {}))
        return cls(**d)


@dataclass
class Result:
    positive: np.ndarray  # (H, W, 3) float32, sRGB-encoded 0..1
    negative: np.ndarray | None
    timings: dict[str, float]
    pixel_um: float


def run(
    dec: Decoded,
    s: Settings,
    long_edge: int | None = None,
    want_negative: bool = False,
    dev: torch.device | None = None,
) -> Result:
    dev = dev or device()
    st = stocks.load(s.stock)
    t = {}
    t0 = time.perf_counter()

    def mark(name):
        nonlocal t0
        if dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        t[name] = now - t0
        t0 = now

    with torch.no_grad():
        xyz = torch.from_numpy(dec.xyz).to(dev)
        clipped = torch.from_numpy(dec.clipped).to(dev).float()
        if long_edge:
            xyz = resize_long_edge(xyz, long_edge)
            clipped = resize_long_edge(clipped, long_edge)
        pixel_um = FORMATS_LONG_EDGE_MM[s.film_format] * 1000.0 / max(xyz.shape[-2:])
        mark("upload")

        e = expose(
            xyz,
            clipped,
            st,
            pixel_um,
            cam_to_xyz=dec.cam_to_xyz,
            clip_level=dec.clip_level,
            exposure_ev=s.exposure_ev,
            ei=s.ei or st.box_speed,
            lens_filter=s.lens_filter,
            auto_meter=s.auto_meter,
            highlight_boost=s.highlight_boost if dec.is_raw else 1.0,
            halation=s.halation,
            bloom=s.bloom,
        )
        del xyz
        mark("expose")
        dd = develop(e, st, s.push)
        del e
        mark("develop")
        if s.grain != "off":
            dd = apply_grain(dd, st.grain, pixel_um, s.seed, exact=(s.grain == "true"))
        mark("grain")
        gains = neutral_gains(st, s, dec.scene_white_xyz, dev) if s.scan.inversion == "auto" else None
        neg = to_srgb(negative_view(dd, st)).permute(1, 2, 0).cpu().numpy() if want_negative else None
        pos = to_srgb(scan(dd, st, s.push, pixel_um, s.scan, gains)).permute(1, 2, 0).contiguous().cpu().numpy()
        mark("scan")
    return Result(positive=pos, negative=neg, timings=t, pixel_um=pixel_um)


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
        auto_meter=False,
        highlight_boost=1.0,
        halation=0.0,
        bloom=0.0,
    )
    pos = invert(develop(e, st, s.push), st, s.push, 10.0, s.scan.black_point, 0.0)[:, 0, 0].cpu().numpy()
    if pos.shape[0] == 1:
        return np.ones(1)
    return pos[1] / np.maximum(pos, 1e-6)
