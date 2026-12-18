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
    c = st.curves[st.layers // 2]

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
               highlight_boost=1, halation=0, bloom=0)
    pos = scan(develop(e, st, 0.0), st, 0.0, 6.0, ScanParams(blur_um=0, inversion="fixed"))[:, 0, 0].cpu().numpy()
    # Deep shadows sit in the toe, where per-layer toe differences give a small crossover;
    # consumer stocks (Gold) shoulder unevenly by design, giving warm highlights.
    tol = 1.06 if level < 0.1 else 1.03 if level <= 0.18 else 1.08
    assert pos.max() / pos.min() < tol


def _patch_exposure(st, rgb, lens_filter, dev):
    xyz = torch.tensor(spectral.SRGB_TO_XYZ @ np.asarray(rgb), dtype=torch.float32, device=dev).view(3, 1, 1)
    e = expose(xyz, torch.zeros(3, 1, 1, device=dev), st, 6.0, exposure_ev=0, ei=st.box_speed,
               lens_filter=lens_filter, highlight_boost=1, halation=0, bloom=0)
    return float(e[0, 0, 0])


def test_bw_contrast_filters_darken_skies_and_lighten_reds(dev):
    st = stock.load("hp5")
    sky, red, foliage = (0.15, 0.3, 0.8), (0.6, 0.06, 0.05), (0.12, 0.25, 0.06)

    def ratio(f, a, b):
        return _patch_exposure(st, a, f, dev) / _patch_exposure(st, b, f, dev)

    # Sky relative to a red object: each warmer filter darkens it further.
    r = [ratio(f, sky, red) for f in ("none", "yellow", "orange", "red")]
    assert r[0] > r[1] > r[2] > r[3]
    assert r[0] / r[3] > 4.0  # the red filter separates them by more than two stops
    # The green filter lightens foliage relative to reds.
    assert ratio("green", foliage, red) > 2.0 * ratio("none", foliage, red)


def test_bw_scans_to_neutral_grey(dev):
    st = stock.load("hp5")
    xyz = torch.tensor(spectral.white_xyz(5500) * 0.18, dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, 4, 4).contiguous()
    e = expose(xyz, torch.zeros(3, 4, 4, device=dev), st, 6.0, exposure_ev=0, ei=400, lens_filter="none",
               highlight_boost=1, halation=0, bloom=0)
    for scanner in ("neutral", "frontier", "noritsu"):
        pos = scan(develop(e, st, 0.0), st, 0.0, 6.0, ScanParams(blur_um=0, scanner=scanner, wb_kelvin=3000, tint=5))
        px = pos[:, 0, 0].cpu().numpy()
        assert px.max() - px.min() < 1e-6  # white balance and tint don't tint B&W


@pytest.mark.parametrize("scanner", ["frontier", "noritsu"])
def test_scanner_presets_change_the_look_but_keep_grey(scanner, dev):
    st = stock.load("portra400")
    w = spectral.white_xyz(st.balance_kelvin)
    levels = torch.tensor([0.03, 0.18, 0.7], device=dev)
    xyz = (torch.tensor(w / w[1], dtype=torch.float32, device=dev).view(3, 1, 1) * levels.view(1, 1, 3)).contiguous()
    e = expose(xyz, torch.zeros(3, 1, 3, device=dev), st, 6.0, exposure_ev=0, ei=400, lens_filter="none",
               highlight_boost=1, halation=0, bloom=0)
    dd = develop(e, st, 0.0)
    base = scan(dd, st, 0.0, 6.0, ScanParams(blur_um=0)).cpu().numpy()
    look = scan(dd, st, 0.0, 6.0, ScanParams(blur_um=0, scanner=scanner)).cpu().numpy()
    assert np.abs(look - base).max() > 0.01
    assert look[:, 0, 1].mean() == pytest.approx(base[:, 0, 1].mean(), rel=0.08)  # mid grey stays put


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


def _grey_scan(st, level, dev, push=0.0, inversion="auto"):
    w = spectral.white_xyz(st.balance_kelvin)
    xyz = torch.tensor(w / w[1] * level, dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, 4, 4).contiguous()
    e = expose(xyz, torch.zeros(3, 4, 4, device=dev), st, 6.0, exposure_ev=0, ei=st.box_speed, lens_filter="none",
               highlight_boost=1, halation=0, bloom=0)
    p = ScanParams(blur_um=0, inversion=inversion, auto_exposure=False)
    return scan(develop(e, st, push), st, push, 6.0, p, cast_gains=np.ones(st.layers))[:, 0, 0].cpu().numpy()


def test_lab_auto_prints_gold_warm_and_cinestill_cool(dev):
    gold = _grey_scan(stock.load("gold200"), 0.18, dev)
    assert gold[0] > 1.05 * gold[2]
    cine = _grey_scan(stock.load("cinestill800t"), 0.18, dev)
    assert cine[2] > cine[0]


def test_pushed_film_scans_contrastier(dev):
    """A scanner converts every negative the same way, so a push's extra gamma shows."""
    from filmsim.process import invert

    st = stock.load("hp5")

    def spread(push):
        xyz = torch.tensor(spectral.white_xyz(st.balance_kelvin) * 0.09, dtype=torch.float32, device=dev).view(3, 1, 1)
        xyz = xyz * torch.tensor([1.0, 4.0], device=dev).view(1, 1, 2)  # one stop under and over grey
        e = expose(xyz, torch.zeros_like(xyz), st, 6.0, exposure_ev=0, ei=st.box_speed, lens_filter="none",
                   highlight_boost=1, halation=0, bloom=0)
        pos = invert(develop(e, st, push), st, push, 6.0, 0.0, 0.0)[0, 0].cpu().numpy()
        return np.log2(pos[1] / pos[0])

    assert spread(1.0) > 1.06 * spread(0.0)  # HP5: +13% gamma per stop, partly spent as toe speed


def test_contrastier_stock_scans_contrastier(dev):
    def spread(sid):
        st = stock.load(sid)
        return np.log2(_grey_scan(st, 0.5, dev, inversion="fixed")[1] / _grey_scan(st, 0.05, dev, inversion="fixed")[1])

    assert spread("gold200") > 1.04 * spread("portra400")
