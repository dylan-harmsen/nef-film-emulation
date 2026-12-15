"""Analytic spectral helpers: CIE 1931 colour-matching functions, blackbody illuminants,
film-layer sensitivities, and the mode-B fit from spectra to a 3x3 matrix (ADR-0002).

Everything is sampled on WL (nm). No external data tables are needed.
"""

from __future__ import annotations

import numpy as np

WL = np.arange(380.0, 781.0, 5.0)

# sRGB (linear, D65) -> XYZ, the same constants LibRaw uses.
SRGB_TO_XYZ = np.array(
    [
        [0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227],
    ]
)
XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)


def _lobe(wl: np.ndarray, mu: float, s_lo: float, s_hi: float) -> np.ndarray:
    s = np.where(wl < mu, s_lo, s_hi)
    return np.exp(-0.5 * ((wl - mu) / s) ** 2)


def cmf(wl: np.ndarray = WL) -> np.ndarray:
    """CIE 1931 2° observer, multi-lobe fit of Wyman, Sloan & Shirley (2013). Shape (3, N)."""
    x = 1.056 * _lobe(wl, 599.8, 37.9, 31.0) + 0.362 * _lobe(wl, 442.0, 16.0, 26.7) - 0.065 * _lobe(wl, 501.1, 20.4, 26.2)
    y = 0.821 * _lobe(wl, 568.8, 46.9, 40.5) + 0.286 * _lobe(wl, 530.9, 16.3, 31.1)
    z = 1.217 * _lobe(wl, 437.0, 11.8, 36.0) + 0.681 * _lobe(wl, 459.0, 26.0, 13.8)
    return np.stack([x, y, z])


def planck(kelvin: float, wl: np.ndarray = WL) -> np.ndarray:
    lam = wl * 1e-9
    c1, c2 = 3.741771852e-16, 1.438776877e-2
    return c1 / (lam**5 * (np.exp(c2 / (lam * kelvin)) - 1.0))


def illuminant(kelvin: float, wl: np.ndarray = WL) -> np.ndarray:
    """Blackbody illuminant normalised so a perfect white has Y = 1."""
    spd = planck(kelvin, wl)
    return spd / (cmf(wl)[1] @ spd)


def sensitivity(lobes: list[list[float]], wl: np.ndarray = WL) -> np.ndarray:
    """Layer spectral sensitivity from lobes [peak_nm, sigma_below, sigma_above, weight]."""
    out = np.zeros_like(wl)
    for peak, s_lo, s_hi, w in lobes:
        out += w * _lobe(wl, peak, s_lo, s_hi)
    return out


def white_xyz(kelvin: float) -> np.ndarray:
    return cmf() @ illuminant(kelvin)


def reflectance_set(n: int = 600, seed: int = 0, wl: np.ndarray = WL) -> np.ndarray:
    """Smooth, plausible reflectance spectra (plus a grey ramp) used for fitting."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        r = np.full_like(wl, rng.uniform(0.02, 0.4))
        for _ in range(rng.integers(1, 4)):
            r += rng.uniform(-0.3, 0.8) * np.exp(-0.5 * ((wl - rng.uniform(380, 780)) / rng.uniform(15, 120)) ** 2)
        out.append(np.clip(r, 0.01, 1.0))
    for g in np.linspace(0.03, 0.95, 24):
        out.append(np.full_like(wl, g))
    return np.array(out)


def fit_layer_matrix(
    sens: np.ndarray,
    balance_kelvin: float,
    fit_kelvins: tuple[float, ...] = (6500.0, 5500.0, 4300.0, 3200.0),
) -> np.ndarray:
    """Best 3x3 M with layer_exposure ≈ M @ XYZ.

    Layer sensitivities are balanced so a perfect white under the stock's balance
    illuminant (Y = 1) exposes every layer to exactly 1.
    """
    sens = sens / (sens @ illuminant(balance_kelvin))[:, None]
    refl = reflectance_set()
    xyz_rows, e_rows = [], []
    for k in fit_kelvins:
        spectra = refl * illuminant(k)[None, :]
        xyz_rows.append(spectra @ cmf().T)
        e_rows.append(spectra @ sens.T)
    xyz = np.concatenate(xyz_rows)
    e = np.concatenate(e_rows)
    m, *_ = np.linalg.lstsq(xyz, e, rcond=None)
    m = m.T
    # Enforce the balance exactly: white under the balance illuminant -> 1 in every layer.
    return m / (m @ white_xyz(balance_kelvin))[:, None]


def filter_layer_gains(
    sens: np.ndarray, balance_kelvin: float, mired_shift: float, ref_kelvin: float = 5500.0
) -> np.ndarray:
    """Per-layer gains of a colour-conversion filter (e.g. 85B = +131 mired).

    The filter's transmission is the ratio of two blackbody spectra. Gains are
    normalised to the middle (green) layer, i.e. TTL metering compensates the
    filter factor.
    """
    if mired_shift == 0:
        return np.ones(sens.shape[0])
    sens = sens / (sens @ illuminant(balance_kelvin))[:, None]
    target_k = 1e6 / (1e6 / ref_kelvin + mired_shift)
    t = planck(target_k) / planck(ref_kelvin)
    t /= t.max()
    base = illuminant(ref_kelvin)
    gains = (sens @ (base * t)) / (sens @ base)
    return gains / gains[len(gains) // 2]


# B&W contrast filters: (kind, params). Longpass = smooth edge at `cut` nm; the green
# X1 is a broad band-pass with a small red leak. Transmission floor ~0.3 %.
CONTRAST_FILTERS = {
    "yellow": ("longpass", 495.0, 9.0),  # K2 / #8
    "orange": ("longpass", 555.0, 8.0),  # #21
    "red": ("longpass", 595.0, 7.0),  # #25
    "green": ("bandpass", 535.0, 45.0),  # X1 / #11
}


def contrast_filter(name: str, wl: np.ndarray = WL) -> np.ndarray:
    kind, a, b = CONTRAST_FILTERS[name]
    if kind == "longpass":
        t = 1.0 / (1.0 + np.exp(-(wl - a) / b))
    else:
        t = np.exp(-0.5 * ((wl - a) / b) ** 2) + 0.15 / (1.0 + np.exp(-(wl - 690.0) / 10.0))
    return np.clip(t, 0.003, 1.0)


def kelvin_to_srgb_gains(kelvin: float) -> np.ndarray:
    """Linear sRGB multipliers that neutralise a blackbody of `kelvin` to D65-ish white."""
    src = XYZ_TO_SRGB @ white_xyz(kelvin)
    ref = XYZ_TO_SRGB @ white_xyz(6504.0)
    g = (ref / src)
    return g / g[1]
