"""Grain statistics: calibration to RMS granularity, fast ≈ true, determinism (ADR-0003)."""

import pytest
import torch

from filmsim import stock
from filmsim.grain import _sample_counts, apply_grain
from filmsim.ops import gaussian_blur

PIXEL_UM = 2.0
APERTURE_SIGMA_UM = 12.0  # Gaussian equivalent of a 48 µm circular aperture


def _measured_rms(dd, g, exact, dev, pixel_um=PIXEL_UM):
    """RMS granularity ×1000 and mean density, measured like a microdensitometer:
    transmission averaged over the aperture, then converted to density."""
    out = apply_grain(dd, g, pixel_um, seed=7, exact=exact)
    t = 10.0 ** (-out)
    ap = gaussian_blur(t, APERTURE_SIGMA_UM / pixel_um)[:, 40:-40, 40:-40]
    return float(torch.log10(ap).std()) * 1000, float(-torch.log10(t.mean()))


@pytest.mark.parametrize("sid", stock.available())
def test_rms_granularity_matches_stock_target(sid, dev):
    g = stock.load(sid).grain
    dd = torch.ones(1, 768, 768, device=dev)
    rms, mean = _measured_rms(dd, g, True, dev)
    assert mean == pytest.approx(1.0, rel=0.015)
    assert rms == pytest.approx(g.rms, rel=0.12)


@pytest.mark.parametrize("pixel_um", [0.75, 2.0, 6.0, 20.0])
def test_silver_grain_keeps_mean_transmission_at_any_scale(pixel_um, dev):
    """Boolean silver grains: from the loupe's finest grid to preview pixels, the film
    passes the same light on average, so the picture's brightness doesn't change."""
    g = stock.load("hp5").grain
    for density in (0.2, 1.0, 2.0):
        out = apply_grain(torch.full((1, 512, 512), density, device=dev), g, pixel_um, seed=3)
        assert float(-torch.log10((10.0 ** -out).mean())) == pytest.approx(density, rel=0.02)


def test_silver_grains_are_resolved_on_a_fine_grid(dev):
    """At 0.5 µm per pixel single opaque grains show: many pixels clear, many dense."""
    g = stock.load("hp5").grain
    out = apply_grain(torch.full((1, 256, 256), 0.5, device=dev), g, 0.5, seed=3)
    assert float((out < 0.05).float().mean()) > 0.08
    assert float((out > 1.0).float().mean()) > 0.1


@pytest.mark.parametrize("density", [0.05, 0.4, 1.5])
def test_fast_and_true_grain_agree(density, dev):
    g = stock.load("cinestill800t").grain
    dd = torch.full((1, 768, 768), density, device=dev)
    true_rms, true_mean = _measured_rms(dd, g, True, dev)
    fast_rms, fast_mean = _measured_rms(dd, g, False, dev)
    assert fast_mean == pytest.approx(true_mean, rel=0.02)
    assert fast_rms == pytest.approx(true_rms, rel=0.1)


def test_grain_is_deterministic_and_crop_consistent(dev):
    mu = torch.full((300, 400), 3.0, device=dev)
    full = _sample_counts(mu, key=11, origin=(0, 0), exact=True)
    again = _sample_counts(mu, key=11, origin=(0, 0), exact=True)
    crop = _sample_counts(mu[100:200, 150:300], key=11, origin=(100, 150), exact=True)
    assert torch.equal(full, again)
    assert torch.equal(full[100:200, 150:300], crop)


def test_different_seed_gives_different_grain(dev):
    mu = torch.full((64, 64), 3.0, device=dev)
    a = _sample_counts(mu, key=1, origin=(0, 0), exact=True)
    b = _sample_counts(mu, key=2, origin=(0, 0), exact=True)
    assert not torch.equal(a, b)


def test_poisson_counts_have_poisson_statistics(dev):
    for m in (0.3, 4.0, 30.0):
        mu = torch.full((512, 512), m, device=dev)
        n = _sample_counts(mu, key=3, origin=(0, 0), exact=True)
        assert float(n.mean()) == pytest.approx(m, rel=0.02)
        assert float(n.var()) == pytest.approx(m, rel=0.05)
        assert bool((n == n.round()).all())
