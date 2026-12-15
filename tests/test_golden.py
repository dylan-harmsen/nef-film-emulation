"""Golden-image regression on the personal sample NEFs (git-ignored; skipped if absent).

Regenerate after an intended look change with:  FILMSIM_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py
"""

import os
from pathlib import Path

import numpy as np
import pytest

from filmsim.decode import decode
from filmsim.pipeline import Settings, run
from filmsim.process import ScanParams

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "samples").glob("*.NEF"))
GOLDEN = ROOT / "samples" / "golden"
CASES = [
    ("portra400", "fixed"),
    ("cinestill800t", "auto"),
]

pytestmark = pytest.mark.skipif(not SAMPLES, reason="no sample NEFs in samples/")


@pytest.mark.parametrize("sid,inversion", CASES)
@pytest.mark.parametrize("src", SAMPLES, ids=lambda p: p.stem)
def test_golden(src, sid, inversion):
    dec = decode(src, half_size=True)
    out = run(dec, Settings(stock=sid, grain="true", seed=3, scan=ScanParams(inversion=inversion)), long_edge=600).positive
    path = GOLDEN / f"{src.stem}_{sid}_{inversion}.npy"
    if os.environ.get("FILMSIM_UPDATE_GOLDEN") or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out.astype(np.float16))
        pytest.skip("golden image written")
    ref = np.load(path).astype(np.float32)
    assert out.shape == ref.shape
    assert float(np.abs(out - ref).mean()) < 1.0 / 255
