"""Datasheet-level checks of stock data, curves and colour balance (SPEC §7)."""

import numpy as np
import pytest
import torch

from filmsim import spectral, stock
from filmsim.process import ScanParams, characteristic, develop, expose, scan

STOCKS = stock.available()


@pytest.mark.parametrize("sid", STOCKS)
def test_white_under_balance_illuminant_exposes_layers_equally(sid):
    st = stock.load(sid)
    e = st.xyz_to_layers @ spectral.white_xyz(st.balance_kelvin)
    np.testing.assert_allclose(e, 1.0, atol=1e-9)


def test_tungsten_film_in_daylight_is_blue_and_85b_corrects_it():
    st = stock.load("cinestill800t")
    e = st.xyz_to_layers @ spectral.white_xyz(5500)
    assert e[2] > 1.8 * e[0]
    e85 = e * st.filter_gains(131)
    assert abs(np.log2(e85[2] / e85[0])) < 0.35


@pytest.mark.parametrize("sid", STOCKS)
def test_metered_grey_lands_on_straight_line(sid, dev):
    """Metered grey at box speed sits above the toe: net density ≈ γ·(−toe) per layer."""
    st = stock.load(sid)
    x = torch.zeros(1, device=dev)
    for c in st.curves:
        dd = float(characteristic(x, c, st, 0.0))
        assert dd == pytest.approx(c.gamma * -c.toe, rel=0.08)


@pytest.mark.parametrize("sid", STOCKS)
def test_curve_is_monotonic_and_bounded(sid, dev):
    st = stock.load(sid)
    x = torch.linspace(-4, 4, 400, device=dev)
    for c in st.curves:
        d = characteristic(x, c, st, 0.0)
        assert bool((d[1:] >= d[:-1]).all())
        assert float(d.max()) <= c.range + 1e-3


@pytest.mark.parametrize("sid", STOCKS)
def test_push_raises_contrast_and_pull_lowers_it(sid, dev):
    st = stock.load(sid)
    x = torch.tensor([-0.15, 0.15], device=dev)
    c = st.curves[1]

    def slope(push):
        d = characteristic(x, c, st, push)
        return float(d[1] - d[0]) / 0.3

    assert slope(2) > slope(0) > slope(-1)


@pytest.mark.parametrize("sid", STOCKS)
@pytest.mark.parametrize("level", [0.05, 0.18, 0.7])
def test_grey_under_balance_illuminant_scans_neutral(sid, level, dev):
    st = stock.load(sid)
    w = spectral.white_xyz(st.balance_kelvin)
    xyz = torch.tensor(w / w[1] * level, dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, 4, 4).contiguous()
    e = expose(xyz, torch.zeros(3, 4, 4, device=dev), st, 6.0, exposure_ev=0, ei=st.box_speed, lens_filter="none",
               auto_meter=False, highlight_boost=1, halation=0, bloom=0)
    pos = scan(develop(e, st, 0.0), st, 0.0, 6.0, ScanParams(blur_um=0))[:, 0, 0].cpu().numpy()
    # Deep shadows sit in the toe, where per-layer toe differences give a small crossover.
    assert pos.max() / pos.min() < (1.05 if level < 0.1 else 1.03)


def test_overexposure_holds_highlight_detail_on_portra(dev):
    """Portra's long straight line: +5 stops is still clearly separated from +4 stops."""
    st = stock.load("portra400")
    x = torch.tensor([4 * 0.301, 5 * 0.301], device=dev)
    d = characteristic(x, st.curves[1], st, 0.0)
    assert float(d[1] - d[0]) > 0.1


def test_clipped_coloured_light_keeps_its_colour(dev):
    """A blue light that clipped only in the blue channel must stay blue (and get brighter),
    not turn neutral white."""
    from filmsim.process import extend_highlights

    h = w = 64
    cam = torch.zeros(3, h, w, device=dev)
    cam[0], cam[1], cam[2] = 0.05, 0.15, 0.8  # blue glow
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    core = ((yy - 32) ** 2 + (xx - 32) ** 2) < 100
    cam[:, core] = torch.tensor([0.2, 0.6, 1.0], device=dev)[:, None]  # blue clipped at 1.0
    clipped = torch.zeros(3, h, w, device=dev)
    clipped[2, core] = 1.0
    c2x = spectral.SRGB_TO_XYZ
    xyz = torch.einsum("ij,jhw->ihw", torch.tensor(c2x, dtype=torch.float32, device=dev), cam)
    out = extend_highlights(xyz, clipped, c2x, 1.0, 6.0, boost=12.0)
    rgb = torch.einsum("ij,jhw->ihw", torch.tensor(np.linalg.inv(c2x), dtype=torch.float32, device=dev), out)[:, 32, 32]
    assert float(rgb[2]) > 2.0  # reconstructed above the clip
    assert float(rgb[2]) > 3.0 * float(rgb[0])  # still clearly blue
