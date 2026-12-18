"""Film stock definitions, loaded from TOML files in ./stocks (SPEC §4, ADR-0002).

Layer order everywhere is [red-sensitive, green-sensitive, blue-sensitive], so layer i
forms the dye scanned by output channel i (cyan, magenta, yellow).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import spectral

STOCK_DIR = Path(__file__).parent / "stocks"


@dataclass(frozen=True)
class Curve:
    dmin: float
    gamma: float
    toe: float  # log10 exposure of the toe knee, relative to metered grey at box speed
    toe_width: float
    range: float  # maximum density above base
    shoulder: float  # shoulder sharpness


@dataclass(frozen=True)
class Grain:
    rms: float  # target RMS granularity ×1000 at net density 1.0, 48 µm aperture
    model: str = "dye_cloud"  # "dye_cloud" (colour) | "silver" (opaque grains, B&W)
    # Dye clouds only:
    fast_sigma_um: float = 0.0
    slow_sigma_um: float = 0.0
    fast_saturation_density: float = 1.0
    fast_amplitude_ratio: float = 1.0


@dataclass(frozen=True)
class Stock:
    id: str
    name: str
    kind: str  # "color_negative" | "bw_negative"
    box_speed: float
    balance_kelvin: float
    sensitivity: np.ndarray  # (L, N) spectral sensitivity per layer
    curves: tuple[Curve, ...]
    push_gamma_per_stop: float
    push_fog_per_stop: float
    push_speed_per_stop: float
    interlayer: float
    crosstalk: np.ndarray  # (L, L) scanner channel density from layer density
    grain: Grain
    halation_strength: np.ndarray  # (L,)
    halation_radius_mm: tuple[float, ...]
    halation_weights: tuple[float, ...]
    bloom_strength: float
    bloom_radius_mm: float
    notes: str
    lab_warmth_mired: float = 0.0  # lab film-term colour balance in auto inversion (+ = warmer)
    lab_tint: float = 0.0  # ... and green–magenta (+ = magenta), same units as the scan tint
    lab_exposure_ev: float = 0.0  # ... and brightness, with auto exposure
    engine: str = "physical"  # "physical" (mode B) | "spectral" (mode C); set per render, not in TOML

    @property
    def layers(self) -> int:
        return len(self.curves)

    @property
    def is_bw(self) -> bool:
        return self.kind == "bw_negative"

    @property
    def xyz_to_layers(self) -> np.ndarray:
        return _matrix(self.id, "none")

    def layer_matrix(self, lens_filter: str = "none") -> np.ndarray:
        """XYZ -> layer exposure, with a B&W contrast filter (yellow/orange/red/green) on
        the lens if given. The meter compensates the filter factor: white under the
        balance illuminant still exposes every layer to 1."""
        return _matrix(self.id, lens_filter if lens_filter in spectral.CONTRAST_FILTERS else "none")

    def filter_gains(self, mired_shift: float) -> np.ndarray:
        return spectral.filter_layer_gains(self.sensitivity, self.balance_kelvin, mired_shift)


def _parse(data: dict, stock_id: str) -> Stock:
    sp = data["spectral"]
    layer_names = ["red", "green", "blue"] if data["kind"] == "color_negative" else ["pan"]
    sens = np.stack([spectral.sensitivity(sp[n]) for n in layer_names])
    c = data["curves"]
    curves = tuple(
        Curve(c["dmin"][i], c["gamma"][i], c["toe"][i], c["toe_width"][i], c["range"][i], c["shoulder"][i])
        for i in range(len(layer_names))
    )
    d, s, g, h, b = data["develop"], data["scan"], data["grain"], data["halation"], data["bloom"]
    return Stock(
        id=stock_id,
        name=data["name"],
        kind=data["kind"],
        box_speed=float(data["box_speed"]),
        balance_kelvin=float(data["balance_kelvin"]),
        sensitivity=sens,
        curves=curves,
        push_gamma_per_stop=d["push_gamma_per_stop"],
        push_fog_per_stop=d["push_fog_per_stop"],
        push_speed_per_stop=d["push_speed_per_stop"],
        interlayer=d["interlayer"],
        crosstalk=np.array(s["crosstalk"], dtype=np.float64),
        grain=Grain(**g),
        halation_strength=np.array(h["strength"], dtype=np.float64),
        halation_radius_mm=tuple(h["radius_mm"]),
        halation_weights=tuple(h["weights"]),
        bloom_strength=b["strength"],
        bloom_radius_mm=b["radius_mm"],
        notes=data.get("notes", ""),
        lab_warmth_mired=float(s.get("lab_warmth_mired", 0.0)),
        lab_tint=float(s.get("lab_tint", 0.0)),
        lab_exposure_ev=float(s.get("lab_exposure_ev", 0.0)),
    )


@lru_cache(maxsize=None)
def load(stock_id: str) -> Stock:
    path = STOCK_DIR / f"{stock_id}.toml"
    if not path.exists():
        raise KeyError(f"Unknown stock '{stock_id}'. Available: {', '.join(available())}")
    with path.open("rb") as f:
        return _parse(tomllib.load(f), stock_id)


@lru_cache(maxsize=None)
def _matrix(stock_id: str, contrast_filter: str) -> np.ndarray:
    st = load(stock_id)
    sens = st.sensitivity
    if contrast_filter != "none":
        sens = sens * spectral.contrast_filter(contrast_filter)[None, :]
    return spectral.fit_layer_matrix(sens, st.balance_kelvin)


def available() -> list[str]:
    return sorted(p.stem for p in STOCK_DIR.glob("*.toml"))
