"""Pipeline consistency: crops (grain loupe) must match the full render."""

from pathlib import Path

import numpy as np
import pytest

from filmsim.decode import D65_WHITE, Decoded
from filmsim.pipeline import Settings, measure, run
from filmsim.process import ScanParams
from filmsim.spectral import SRGB_TO_XYZ


def synthetic_frame(h=600, w=900, seed=0) -> Decoded:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([0.05 + 0.3 * xx / w, 0.05 + 0.3 * yy / h, 0.2 + 0.1 * np.sin(xx / 40)]).astype(np.float32)
    rgb += rng.uniform(0, 0.02, rgb.shape).astype(np.float32)
    spot = ((yy - 300) ** 2 + (xx - 450) ** 2) < 15**2
    rgb[:, spot] = 1.0
    clipped = np.zeros((3, h, w), np.uint8)
    clipped[:, spot] = 1
    xyz = np.einsum("ij,jhw->ihw", SRGB_TO_XYZ.astype(np.float32), rgb)
    return Decoded(xyz=xyz, clipped=clipped, is_raw=True, source=Path("synthetic"), scene_white_xyz=D65_WHITE / D65_WHITE[1])


@pytest.mark.parametrize("stock_id,inversion", [("portra400", "auto"), ("cinestill800t", "fixed"), ("hp5", "auto")])
def test_crop_matches_full_render(stock_id, inversion):
    dec = synthetic_frame()
    s = Settings(stock=stock_id, grain="true", scan=ScanParams(inversion=inversion))
    stats = measure(dec, s)
    full = run(dec, s, stats=stats).positive
    y0, x0, h, w = 250, 380, 120, 160  # includes the halating bright spot
    crop = run(dec, s, stats=stats, crop=(y0, x0, h, w)).positive
    assert crop.shape == (h, w, 3)
    assert float(np.abs(crop - full[y0 : y0 + h, x0 : x0 + w]).max()) < 2.0 / 255


@pytest.mark.parametrize("stock_id", ["portra400", "hp5"])
def test_zoomed_crop_keeps_brightness(stock_id):
    dec = synthetic_frame()
    s = Settings(stock=stock_id)
    stats = measure(dec, s)
    full = run(dec, s, stats=stats).positive[100:160, 100:160]
    zoomed = run(dec, s, stats=stats, crop=(100, 100, 60, 60), zoom=4).positive
    assert zoomed.shape == (240, 240, 3)
    assert float(np.abs(zoomed.mean() - full.mean())) < 0.02


def test_settings_roundtrip_ignores_unknown_keys():
    s = Settings(stock="cinestill800t", push=1.0, scan=ScanParams(inversion="auto", contrast=1.2))
    d = s.to_dict()
    d["future_option"] = 3
    d["scan"]["future_scan_option"] = 1
    assert Settings.from_dict(d) == s


@pytest.mark.parametrize("stock_id", ["portra400", "hp5"])
def test_smaller_formats_show_bigger_grain(stock_id):
    """The same picture on a smaller frame: grain is bigger relative to the image."""
    dec = synthetic_frame(400, 600)
    dec.xyz[:] = dec.xyz.mean(axis=(1, 2), keepdims=True)  # flat grey: only grain varies

    def noise(fmt):
        img = run(dec, Settings(stock=stock_id, film_format=fmt, grain="true"), long_edge=600).positive
        return float(img[..., 1].std())

    sizes = [noise(f) for f in ("super8", "110", "35mm", "6x7")]
    assert sizes[0] > sizes[1] > sizes[2] > sizes[3]
