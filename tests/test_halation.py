"""Halation controls: amount, size, threshold and colour (which layers are re-exposed)."""

import numpy as np
import pytest
import torch

from filmsim import stock
from filmsim.process import HALATION_COLORS, expose, halation_strengths

PIXEL_UM = 20.0


def _point_light(dev, n=161, level=50.0, background=0.001):
    xyz = torch.full((3, n, n), background, device=dev)
    xyz[:, n // 2 - 1 : n // 2 + 2, n // 2 - 1 : n // 2 + 2] = level
    return xyz


def _halo(st, dev, **kw):
    """Exposure added around a point light, per layer, along a row through it."""
    xyz = _point_light(dev)
    args = dict(exposure_ev=0, ei=st.box_speed, lens_filter="none", highlight_boost=1, bloom=0)
    on = expose(xyz, torch.zeros_like(xyz), st, PIXEL_UM, halation=1.0, **args, **kw)
    off = expose(xyz, torch.zeros_like(xyz), st, PIXEL_UM, halation=0.0, **args)
    n = xyz.shape[1]
    return (on - off)[:, n // 2, n // 2 + 3 :].cpu().numpy()  # (L, r) outside the light


def _radius(profile):
    w = profile / profile.sum()
    return float((w * np.arange(len(w))).sum())


def test_halation_size_widens_the_halo(dev):
    st = stock.load("cinestill800t")
    small, big = _halo(st, dev, halation_size=0.5)[0], _halo(st, dev, halation_size=2.0)[0]
    assert _radius(big) > 2.0 * _radius(small)


def test_threshold_keeps_halation_to_bright_light(dev):
    st = stock.load("cinestill800t")
    xyz = torch.full((3, 64, 64), 0.5, device=dev)  # a bright but ordinary wall, no light sources
    args = dict(exposure_ev=0, ei=st.box_speed, lens_filter="none", highlight_boost=1, bloom=0)
    plain = expose(xyz, torch.zeros_like(xyz), st, PIXEL_UM, halation=0.0, **args)
    all_light = expose(xyz, torch.zeros_like(xyz), st, PIXEL_UM, halation=1.0, **args)
    thresholded = expose(xyz, torch.zeros_like(xyz), st, PIXEL_UM, halation=1.0, halation_threshold=3.0, **args)
    assert float((all_light - plain).mean()) > 0.01
    assert float((thresholded - plain).abs().max()) < 1e-6
    # A real light source still glows.
    assert _halo(st, dev, halation_threshold=3.0)[0].max() > 0.5 * _halo(st, dev)[0].max()


@pytest.mark.parametrize("color", [c for c in HALATION_COLORS if c not in ("stock", "custom")])
def test_halation_colour_sets_which_layers_glow(color, dev):
    st = stock.load("portra400")
    halo = _halo(st, dev, halation_color=color).sum(1)
    want = np.asarray(HALATION_COLORS[color])
    np.testing.assert_allclose(halo / halo.max(), want / want.max(), atol=0.02)
    # Scaled from the stock's own strongest layer, so "red" stays the stock's strength.
    assert halation_strengths(st, color).max() == pytest.approx(st.halation_strength.max())


def test_custom_halation_layers(dev):
    st = stock.load("cinestill800t")
    halo = _halo(st, dev, halation_color="custom", halation_layers=[0.0, 1.0, 0.5]).sum(1)
    np.testing.assert_allclose(halo / halo.max(), [0.0, 1.0, 0.5], atol=0.02)


def test_bw_film_ignores_halation_colour():
    st = stock.load("hp5")
    np.testing.assert_allclose(halation_strengths(st, "blue"), st.halation_strength)


def test_unknown_halation_colour_is_rejected():
    with pytest.raises(ValueError):
        halation_strengths(stock.load("portra400"), "plaid")
    with pytest.raises(ValueError):
        halation_strengths(stock.load("portra400"), "custom", [1.0, 0.5])
