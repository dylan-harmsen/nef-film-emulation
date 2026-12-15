"""Mode C, the spectral engine (SPEC §2, ADR-0002).

Expose: each pixel's colour becomes a smooth spectrum (Jakob & Hanika 2019: a sigmoid of
a quadratic in wavelength, fitted per colour), lit by the scene's illuminant, filtered by
the lens filter, and integrated against every film layer's spectral sensitivity.
Scan: layer densities become a transmission spectrum through spectral dye densities and
the base/mask, integrated against the scanner's channel sensitivities.

Both are fixed functions of three numbers, so they are precomputed as lookup tables
(2D per brightest channel for exposure, 3D for the scan) and applied per pixel on the GPU
by interpolation. Spectra are reconstructed from three camera channels, which bounds
the realism: colours that no smooth reflectance can produce are approximated.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from . import spectral
from . import stock as stocks
from .ops import device

# Linear Rec.2020 (D65) -> XYZ: a wide working gamut, so saturated LED light survives.
REC2020_TO_XYZ = np.array(
    [[0.636958, 0.144617, 0.168881], [0.262700, 0.677998, 0.059302], [0.000000, 0.028073, 1.060985]]
)
XYZ_TO_REC2020 = np.linalg.inv(REC2020_TO_XYZ)
TABLE_N = 48  # upsampling table resolution per axis
DYE_DMIN, DYE_DMAX = -0.5, 4.5  # layer density range covered by the scan table (grain can dip below 0)
DYE_N = 41
FIT_ITERS = 60

# Scanner channel sensitivities (peak nm, sigma nm): narrow LED/CCD bands close to Status M.
SCANNER_BANDS = ((650.0, 18.0), (545.0, 22.0), (450.0, 18.0))
# Unit dye absorption lobes (peak, sigma below, sigma above) for [cyan, magenta, yellow].
DYE_LOBES = ((685.0, 50.0, 40.0), (548.0, 38.0, 38.0), (445.0, 30.0, 28.0))
SIDE_SIGMA = 30.0  # unwanted (secondary) absorptions


def _t(a, dev=None, dtype=torch.float64):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev or device())


# --- illuminant -------------------------------------------------------------------------


def cct(xyz: np.ndarray) -> float:
    """Correlated colour temperature of a white (McCamy 1992), clamped to 1800–12000 K and
    rounded to 50 K so lookup tables are reused."""
    x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
    n = (x - 0.3320) / (0.1858 - y)
    k = 449 * n**3 + 3525 * n**2 + 6823.3 * n + 5520.33
    return float(round(min(12000.0, max(1800.0, k)) / 50.0) * 50.0)


# --- spectral upsampling (Jakob & Hanika 2019) ------------------------------------------


def _sigmoid(x):
    return 0.5 + x / (2.0 * torch.sqrt(1.0 + x * x))


def _basis(dev) -> torch.Tensor:
    ln = (_t(spectral.WL, dev) - 380.0) / 400.0
    return torch.stack([ln * ln, ln, torch.ones_like(ln)])  # (3, W)


def _lab(xyz: torch.Tensor, white: torch.Tensor) -> torch.Tensor:
    def f(t):
        return torch.where(t > (6 / 29) ** 3, t.clamp_min(1e-12) ** (1 / 3), t / (3 * (6 / 29) ** 2) + 4 / 29)

    fx, fy, fz = (f(xyz[:, i] / white[i]) for i in range(3))
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], 1)


def _table_rgb(n: int, dev) -> torch.Tensor:
    """Working-RGB targets at brightness 0.5, indexed [brightest channel k, a, b], where a
    and b are the other two channels (in order) relative to channel k."""
    g = torch.linspace(0, 1, n, device=dev, dtype=torch.float64)
    a, b = torch.meshgrid(g, g, indexing="ij")
    out = []
    for k in range(3):
        rgb = torch.zeros(n, n, 3, dtype=torch.float64, device=dev)
        o = [i for i in range(3) if i != k]
        rgb[..., k], rgb[..., o[0]], rgb[..., o[1]] = 1.0, a, b
        out.append(rgb * 0.5)
    return torch.stack(out)  # (3, n, n, 3)


@lru_cache(maxsize=16)
def upsampling_table(kelvin: float, n: int = TABLE_N) -> np.ndarray:
    """Sigmoid-polynomial coefficients (3, n, n, 3) whose spectra, lit by a blackbody of
    `kelvin`, match the table's working-RGB colours (relative to that light's white).
    Levenberg–Marquardt in CIELAB, all entries at once on the GPU."""
    dev = device()
    light = _t(spectral.illuminant(kelvin), dev)
    cmf = _t(spectral.cmf(), dev)
    white = cmf @ light
    w_rgb = _t(XYZ_TO_REC2020, dev) @ white
    rgb = _table_rgb(n, dev).reshape(-1, 3)
    target = _lab((rgb * w_rgb) @ _t(REC2020_TO_XYZ, dev).T, white)
    basis = _basis(dev)
    eye = torch.eye(3, dtype=torch.float64, device=dev)

    def residual(c):
        return _lab((_sigmoid(c @ basis) * light) @ cmf.T, white) - target

    c = torch.zeros(rgb.shape[0], 3, dtype=torch.float64, device=dev)
    r = residual(c)
    mu = torch.full((c.shape[0],), 1e-3, dtype=torch.float64, device=dev)
    for _ in range(FIT_ITERS):
        jac = torch.stack([(residual(c + 1e-6 * eye[k]) - r) / 1e-6 for k in range(3)], 2)
        jt = jac.transpose(1, 2)
        step = torch.linalg.solve(jt @ jac + mu[:, None, None] * eye, -(jt @ r[..., None]))[..., 0]
        cn = (c + step).clamp(-1e4, 1e4)
        rn = residual(cn)
        better = (rn**2).sum(1) < (r**2).sum(1)
        c = torch.where(better[:, None], cn, c)
        r = torch.where(better[:, None], rn, r)
        mu = torch.where(better, mu * 0.3, mu * 10.0).clamp(1e-9, 1e9)
    return c.reshape(3, n, n, 3).cpu().numpy()


def reflectance(coeffs: np.ndarray) -> np.ndarray:
    """Spectra (…, W) from sigmoid-polynomial coefficients (…, 3)."""
    ln = (spectral.WL - 380.0) / 400.0
    x = coeffs @ np.stack([ln * ln, ln, np.ones_like(ln)])
    return 0.5 + x / (2.0 * np.sqrt(1.0 + x * x))


# --- exposure ---------------------------------------------------------------------------


def filter_transmission(lens_filter: str) -> np.ndarray:
    """Spectral transmission of a lens filter (colour conversion or B&W contrast)."""
    from .process import LENS_FILTERS

    if lens_filter in spectral.CONTRAST_FILTERS:
        return spectral.contrast_filter(lens_filter)
    shift = LENS_FILTERS.get(lens_filter, 0.0)
    if not shift:
        return np.ones_like(spectral.WL)
    t = spectral.planck(1e6 / (1e6 / 5500.0 + shift)) / spectral.planck(5500.0)
    return t / t.max()


@lru_cache(maxsize=64)
def exposure_table(stock_id: str, lens_filter: str, kelvin: float) -> np.ndarray:
    """Layer exposure per unit brightness (L, 3, n, n) for the upsampling table's colours.

    Sensitivities are balanced like mode B (white under the stock's balance illuminant
    exposes every layer to 1) and the meter compensates the filter factor (the middle
    layer sees white under the balance illuminant at 1 through the filter)."""
    st = stocks.load(stock_id)
    bal = spectral.illuminant(st.balance_kelvin)
    sens = st.sensitivity / (st.sensitivity @ bal)[:, None]
    trans = filter_transmission(lens_filter)
    mid = st.layers // 2
    trans = trans * (sens[mid] @ bal) / (sens[mid] @ (bal * trans))
    spectra = reflectance(upsampling_table(kelvin)) * (spectral.illuminant(kelvin) * trans)  # (3, n, n, W)
    # ×2: the table holds colours at brightness 0.5; a pixel's brightness is its own scale.
    return np.moveaxis(2.0 * spectra @ sens.T, -1, 0).astype(np.float32)  # (L, 3, n, n)


def expose(xyz: torch.Tensor, st: stocks.Stock, lens_filter: str, kelvin: float, rows: int = 1024) -> torch.Tensor:
    """Scene XYZ (3, H, W) -> layer exposure (L, H, W), white under the balance light = 1."""
    dev = xyz.device
    table = torch.as_tensor(exposure_table(st.id, lens_filter, kelvin), device=dev)  # (L, 3, n, n)
    layers = table.shape[0]
    tabs = table.permute(1, 0, 2, 3).contiguous()  # (3, L, n, n): one table per brightest channel
    to_rgb = torch.as_tensor(XYZ_TO_REC2020, dtype=xyz.dtype, device=dev)
    w = to_rgb @ torch.as_tensor(spectral.white_xyz(kelvin), dtype=xyz.dtype, device=dev)
    others = ((1, 2), (0, 2), (0, 1))
    out = torch.empty((layers, *xyz.shape[1:]), dtype=xyz.dtype, device=dev)
    for r0 in range(0, xyz.shape[1], rows):
        rgb = (torch.einsum("ij,jhw->ihw", to_rgb, xyz[:, r0 : r0 + rows]) / w.view(3, 1, 1)).clamp_min(0.0)
        m, k = rgb.max(0)
        rel = rgb / m.clamp_min(1e-12)
        grid = torch.stack([torch.stack([rel[o[1]], rel[o[0]]], -1) for o in others]) * 2.0 - 1.0  # (3, h, w, 2): x=b, y=a
        sampled = F.grid_sample(tabs, grid, mode="bilinear", padding_mode="border", align_corners=True)  # (3, L, h, w)
        pick = torch.gather(sampled, 0, k[None, None].expand(1, layers, -1, -1))[0]
        out[:, r0 : r0 + rows] = pick * m
    return out


# --- scan -------------------------------------------------------------------------------


def _band(peak: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((spectral.WL - peak) / sigma) ** 2)


def _band_density(spec: np.ndarray, c: int) -> float:
    """Density a scanner channel reads for a (weak) absorption spectrum."""
    b = _band(*SCANNER_BANDS[c])
    return float(b @ spec / b.sum())


@lru_cache(maxsize=16)
def dye_spectra(stock_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Unit-density spectra of the three dyes (3, W) and the base + orange mask (W).

    Built so the scanner reads the stock's measured crosstalk (its Status M dye density
    matrix) and base densities: each dye is its main absorption lobe plus unwanted side
    absorptions under the other channels, sized by a few fixed-point iterations."""
    st = stocks.load(stock_id)
    x = st.crosstalk
    dyes = []
    for lay, (peak, lo, hi) in enumerate(DYE_LOBES):
        main = spectral._lobe(spectral.WL, peak, lo, hi)
        side = np.zeros(3)
        for _ in range(6):
            spec = main + sum(side[c] * _band(SCANNER_BANDS[c][0], SIDE_SIGMA) for c in range(3) if c != lay)
            own = _band_density(spec, lay)
            for c in range(3):
                if c != lay:
                    side[c] = max(0.0, side[c] + (x[c, lay] - _band_density(spec, c) / own))
        spec = main + sum(side[c] * _band(SCANNER_BANDS[c][0], SIDE_SIGMA) for c in range(3) if c != lay)
        dyes.append(spec / _band_density(spec, lay))
    dmin = np.array([c.dmin for c in st.curves])
    amp = dmin.copy()
    lobes = [_band(SCANNER_BANDS[c][0], 45.0) for c in range(3)]
    for _ in range(8):
        base = sum(amp[c] * lobes[c] for c in range(3))
        amp = amp * dmin / np.array([_band_density(base, c) for c in range(3)])
    return np.stack(dyes), sum(amp[c] * lobes[c] for c in range(3))


@lru_cache(maxsize=16)
def scan_table(stock_id: str) -> np.ndarray:
    """(6, n, n, n) over layer densities DYE_DMIN..DYE_DMAX: scanner channel densities (0–2) and
    the negative on a D65 light table in linear sRGB (3–5).

    A finite scanner band reads a dense dye lower than its peak density (light leaks
    through the dye's flanks). The stock's curves are datasheet densities, measured the
    same way, so each channel is recalibrated along the neutral axis to read exactly what
    the datasheet (base + crosstalk) says; off-neutral colours keep the spectral dye
    interactions."""
    dev = device()
    dyes, base = (_t(a, dev) for a in dye_spectra(stock_id))
    g = torch.linspace(DYE_DMIN, DYE_DMAX, DYE_N, dtype=torch.float64, device=dev)
    d = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    trans = 10.0 ** -(base + d @ dyes)  # (N³, W)
    bands = torch.stack([_t(_band(*b), dev) for b in SCANNER_BANDS])  # (3, W)
    channel = -torch.log10((trans @ bands.T) / bands.sum(1))
    st = stocks.load(stock_id)
    idx = torch.arange(DYE_N, device=dev)
    raw = channel.reshape(DYE_N, DYE_N, DYE_N, 3)[idx, idx, idx].cpu().numpy()  # neutral axis (N, 3)
    gn = g.cpu().numpy()
    want = np.array([c.dmin for c in st.curves]) + gn[:, None] * st.crosstalk.sum(1)[None, :]
    ch = channel.cpu().numpy()
    for c in range(3):  # each channel rises monotonically along the axis, so this is a 1D remap
        ch[:, c] = np.interp(ch[:, c], raw[:, c], want[:, c])
    channel = torch.as_tensor(ch, device=dev)
    d65 = _t(spectral.illuminant(6504.0), dev)
    view = (trans * d65) @ _t(spectral.cmf(), dev).T @ _t(spectral.XYZ_TO_SRGB, dev).T
    out = torch.cat([channel, view], 1).T.reshape(6, DYE_N, DYE_N, DYE_N)
    return out.float().cpu().numpy()


def _lookup(dd: torch.Tensor, stock_id: str, sl: slice) -> torch.Tensor:
    table = torch.as_tensor(scan_table(stock_id)[sl], device=dd.device)[None]  # (1, C, D0, D1, D2)
    coords = ((dd.clamp(DYE_DMIN, DYE_DMAX) - DYE_DMIN) / (DYE_DMAX - DYE_DMIN) * 2.0 - 1.0).to(table.dtype)
    grid = torch.stack([coords[2], coords[1], coords[0]], -1)[None, None]  # x->D2, y->D1, z->D0
    return F.grid_sample(table, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].to(dd.dtype)


def channel_density(dd: torch.Tensor, st: stocks.Stock) -> torch.Tensor:
    """Layer densities (3, H, W) -> scanner channel densities, spectrally."""
    return _lookup(dd, st.id, slice(0, 3))


def light_table_view(dd: torch.Tensor, st: stocks.Stock) -> torch.Tensor:
    """The negative on a D65 light table, linear sRGB (orange mask included)."""
    return _lookup(dd, st.id, slice(3, 6))
