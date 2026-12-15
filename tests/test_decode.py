"""JPG/PNG/TIFF input: orientation, bit depth, greyscale and alpha (SPEC §3.1)."""

import numpy as np
import pytest
import tifffile
from PIL import Image

from filmsim.decode import decode


@pytest.fixture
def gradient():
    """16-bit RGB gradient, 40 rows × 60 columns, brighter to the right."""
    x = np.linspace(0.05, 0.95, 60)
    img = np.stack([np.tile(x, (40, 1))] * 3, axis=-1)
    return (img * 65535).astype(np.uint16)


def test_jpeg_exif_orientation_is_applied(tmp_path, gradient):
    im = Image.fromarray((gradient // 257).astype(np.uint8))
    exif = im.getexif()
    exif[0x0112] = 6  # rotate 90° clockwise to display
    im.save(tmp_path / "rot.jpg", exif=exif, quality=95)
    d = decode(tmp_path / "rot.jpg")
    assert d.xyz.shape == (3, 60, 40)
    # After a clockwise turn the bright right edge is at the bottom.
    assert d.xyz[1, -1].mean() > 4 * d.xyz[1, 0].mean()
    assert not d.is_raw and "Limited dynamic range" in d.notes[0]


def test_16_bit_tiff_keeps_depth_and_orientation(tmp_path, gradient):
    fine = gradient.copy()
    fine[:, :, :] += np.arange(60, dtype=np.uint16)[None, :, None] % 200  # sub-8-bit detail
    tifffile.imwrite(tmp_path / "a.tif", fine, extratags=[(274, "H", 1, 3, True)])  # 180°
    d = decode(tmp_path / "a.tif")
    assert d.xyz.shape == (3, 40, 60)
    assert d.xyz[1, :, 0].mean() > d.xyz[1, :, -1].mean()  # turned around
    assert len(np.unique(d.xyz[1, 0])) == 60  # no 8-bit banding


def test_greyscale_and_alpha_pngs_become_rgb(tmp_path, gradient):
    Image.fromarray(gradient[..., 0]).save(tmp_path / "g16.png")
    Image.fromarray((gradient[..., 0] // 257).astype(np.uint8)).convert("LA").save(tmp_path / "ga.png")
    a, b = decode(tmp_path / "g16.png"), decode(tmp_path / "ga.png")
    assert a.xyz.shape == b.xyz.shape == (3, 40, 60)
    assert np.allclose(a.xyz[1], b.xyz[1], atol=0.01)
    assert a.xyz[1, :, -1].mean() > 0.5  # 16-bit greyscale not clipped or crushed
