"""Mode C, the spectral engine (SPEC §2): upsampling, exposure, dyes and scan."""

import dataclasses

import numpy as np
import pytest
import torch

from filmsim import spectral, stock
from filmsim import spectral_engine as se
from filmsim.pipeline import Settings, run
from filmsim.process import ScanParams, develop, expose, scan

from test_pipeline import synthetic_frame

STOCKS = stock.available()
COLOUR = [s for s in STOCKS if not stock.load(s).is_bw]


def spectral_stock(sid):
    return dataclasses.replace(stock.load(sid), engine="spectral")


def patch(xyz, dev, n=4):
    return torch.tensor(np.asarray(xyz), dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, n, n).contiguous()


def _expose(st, xyz, dev, kelvin, lens_filter="none"):
    return expose(xyz, torch.zeros_like(xyz), st, 6.0, exposure_ev=0, ei=st.box_speed, lens_filter=lens_filter,
                  highlight_boost=1, halation=0, bloom=0, kelvin=kelvin)


@pytest.mark.parametrize("kelvin", [3200.0, 5500.0, 6500.0])
def test_upsampled_spectra_reproduce_their_colours(kelvin):
    """Reconstructed reflectances, lit by the scene light, give back the colour asked for."""
    light, cmf = spectral.illuminant(kelvin), spectral.cmf()
    rgb = se._table_rgb(se.TABLE_N, torch.device("cpu")).numpy().reshape(-1, 3)
    target = (rgb * (se.XYZ_TO_REC2020 @ (cmf @ light))) @ se.REC2020_TO_XYZ.T
    got = (se.reflectance(se.upsampling_table(kelvin).reshape(-1, 3)) * light) @ cmf.T
    err = np.abs(got - target).max(1)
    assert np.mean(err < 2e-3) > 0.97  # all but the most saturated gamut corners
    assert np.median(err) < 1e-4


def test_white_becomes_a_flat_spectrum():
    c = se.upsampling_table(5500.0)
    flat = se.reflectance(c[0, -1, -1])  # rgb = (1, 1, 1) at brightness 0.5
    assert np.ptp(flat) < 0.01 and flat.mean() == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("sid", STOCKS)
def test_grey_under_balance_light_exposes_layers_equally(sid, dev):
    st = spectral_stock(sid)
    w = spectral.white_xyz(st.balance_kelvin)
    e = _expose(st, patch(w * 0.18, dev), dev, st.balance_kelvin)[:, 0, 0].cpu().numpy()
    np.testing.assert_allclose(e, 0.18, rtol=1e-3)


def test_tungsten_film_in_daylight_is_blue_and_85b_corrects_it(dev):
    st = spectral_stock("cinestill800t")
    xyz = patch(spectral.white_xyz(5500.0), dev)
    e = _expose(st, xyz, dev, 5500.0)[:, 0, 0].cpu().numpy()
    assert e[2] > 1.8 * e[0]
    e85 = _expose(st, xyz, dev, 5500.0, "85B")[:, 0, 0].cpu().numpy()
    assert abs(np.log2(e85[2] / e85[0])) < 0.35


@pytest.mark.parametrize("sid", STOCKS)
def test_modes_agree_on_everyday_colours(sid, dev):
    """Smooth, moderate colours: both modes integrate the same sensitivities. Mode B's
    fitted matrix is a least-squares approximation, so a weak layer can differ (mode B
    can starve the red layer of a green-cyan), but never by much of the patch's light."""
    rng = np.random.default_rng(1)
    rgb = 0.05 + 0.5 * rng.random((3, 40))
    xyz = torch.tensor(spectral.SRGB_TO_XYZ @ rgb, dtype=torch.float32, device=dev).view(3, 1, 40)
    b = _expose(stock.load(sid), xyz, dev, 5500.0)[:, 0].cpu().numpy()
    c = _expose(spectral_stock(sid), xyz, dev, 5500.0)[:, 0].cpu().numpy()
    assert np.median(np.abs(np.log2(c / b))) < 0.12
    assert (np.abs(c - b) / b.max(0)).max() < 0.2


def test_bw_contrast_filters_work_spectrally(dev):
    st = spectral_stock("hp5")
    sky, red = (0.15, 0.3, 0.8), (0.6, 0.06, 0.05)

    def ratio(f):
        s_, r_ = (patch(spectral.SRGB_TO_XYZ @ np.asarray(c), dev, 1) for c in (sky, red))
        return float(_expose(st, s_, dev, 5500.0, f)[0, 0, 0] / _expose(st, r_, dev, 5500.0, f)[0, 0, 0])

    r = [ratio(f) for f in ("none", "yellow", "orange", "red")]
    assert r[0] > r[1] > r[2] > r[3]
    assert r[0] / r[3] > 4.0


@pytest.mark.parametrize("sid", COLOUR)
def test_dyes_reproduce_the_stock_crosstalk_and_base(sid):
    dyes, base = se.dye_spectra(sid)
    st = stock.load(sid)
    x = np.array([[se._band_density(dyes[lay], c) for lay in range(3)] for c in range(3)])
    np.testing.assert_allclose(x, st.crosstalk, atol=0.03)
    np.testing.assert_allclose([se._band_density(base, c) for c in range(3)], [c.dmin for c in st.curves], atol=0.01)


@pytest.mark.parametrize("sid", COLOUR)
def test_spectral_channel_density_matches_the_datasheet_on_neutrals(sid, dev):
    st = stock.load(sid)
    sst = spectral_stock(sid)
    from filmsim.process import channel_density

    d = torch.linspace(0, 3, 13, device=dev)
    dd = d.view(1, 1, -1).expand(3, 1, -1).contiguous()
    b, c = channel_density(dd, st)[:, 0].cpu().numpy(), channel_density(dd, sst)[:, 0].cpu().numpy()
    assert np.all(np.diff(c, axis=1) > 0)
    np.testing.assert_allclose(c, b, atol=0.01)  # neutrals read like the datasheet
    # Off-neutral: a pure cyan patch still reads close to the crosstalk matrix.
    cyan = torch.tensor([1.5, 0.0, 0.0], device=dev).view(3, 1, 1)
    np.testing.assert_allclose(channel_density(cyan, sst)[:, 0, 0].cpu().numpy(),
                               channel_density(cyan, st)[:, 0, 0].cpu().numpy(), atol=0.12)


@pytest.mark.parametrize("sid", STOCKS)
@pytest.mark.parametrize("level", [0.05, 0.18, 0.7])
def test_grey_scans_neutral_in_spectral_mode(sid, level, dev):
    st = spectral_stock(sid)
    w = spectral.white_xyz(st.balance_kelvin)
    e = _expose(st, patch(w / w[1] * level, dev), dev, st.balance_kelvin)
    pos = scan(develop(e, st, 0.0), st, 0.0, 6.0, ScanParams(blur_um=0, inversion="fixed"))[:, 0, 0].cpu().numpy()
    # As mode B, plus a little: finite scanner bands make dye density slightly nonlinear.
    tol = 1.06 if level < 0.1 else 1.03 if level <= 0.18 else 1.08
    assert pos.max() / pos.min() < tol


@pytest.mark.parametrize("sid", ["portra400", "hp5"])
def test_spectral_render_is_close_to_physical_on_an_ordinary_frame(sid):
    dec = synthetic_frame()
    b = run(dec, Settings(stock=sid, grain="off"), long_edge=600).positive
    c = run(dec, Settings(stock=sid, grain="off", engine="spectral"), long_edge=600).positive
    assert np.isfinite(c).all()
    assert abs(float(c.mean()) - float(b.mean())) < 0.03
    assert float(np.median(np.abs(c - b))) < 0.04


def test_spectral_negative_view_shows_the_orange_mask():
    dec = synthetic_frame()
    r = run(dec, Settings(engine="spectral", grain="off"), long_edge=300, want_negative=True)
    neg = r.negative.reshape(-1, 3).mean(0)
    assert neg[0] > neg[1] > neg[2]


def test_scene_light_temperature():
    assert se.cct(spectral.white_xyz(3200.0)) == pytest.approx(3200, abs=100)
    assert se.cct(spectral.white_xyz(6500.0)) == pytest.approx(6500, abs=150)


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError):
        run(synthetic_frame(60, 90), Settings(engine="nonsense"), long_edge=90)
