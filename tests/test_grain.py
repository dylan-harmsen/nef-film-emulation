"""Grain statistics: calibration to RMS granularity, fast ≈ true, determinism (ADR-0003)."""

import pytest
import torch

from filmsim import stock
from filmsim.grain import _sample_counts, apply_grain
from filmsim.ops import gaussian_blur

PIXEL_UM = 2.0
APERTURE_SIGMA_UM = 12.0  # Gaussian equivalent of a 48 µm circular aperture


def _measured_rms(dd, g, exact, dev):
    out = apply_grain(dd, g, PIXEL_UM, seed=7, exact=exact)
    measured = gaussian_blur(out, APERTURE_SIGMA_UM / PIXEL_UM)[:, 40:-40, 40:-40]
    return float(measured.std()) * 1000, float(out.mean())


@pytest.mark.parametrize("sid", stock.available())
def test_rms_granularity_matches_stock_target(sid, dev):
    g = stock.load(sid).grain
    dd = torch.ones(1, 768, 768, device=dev)
    rms, mean = _measured_rms(dd, g, True, dev)
    assert mean == pytest.approx(1.0, rel=0.01)
    assert rms == pytest.approx(g.rms, rel=0.12)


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
