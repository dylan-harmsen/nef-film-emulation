"""Write developed images with colour profile and metadata (SPEC §3.6)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import piexif
import tifffile
from PIL import Image, ImageCms

SOFTWARE = "filmsim 0.1"


def _srgb_icc() -> bytes:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _exif_from(source: Path, width: int, height: int, description: str) -> bytes | None:
    try:
        exif = piexif.load(str(source))
    except Exception:
        exif = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
    exif["thumbnail"] = None
    exif["1st"] = {}
    exif.get("Exif", {}).pop(piexif.ExifIFD.MakerNote, None)
    zeroth = exif.setdefault("0th", {})
    # Keep only simple descriptive tags from IFD0; RAW-specific strip/subIFD tags don't apply.
    keep = {piexif.ImageIFD.Make, piexif.ImageIFD.Model, piexif.ImageIFD.DateTime, piexif.ImageIFD.Artist, piexif.ImageIFD.Copyright}
    for tag in list(zeroth):
        if tag not in keep:
            zeroth.pop(tag)
    zeroth[piexif.ImageIFD.Orientation] = 1
    zeroth[piexif.ImageIFD.Software] = SOFTWARE.encode()
    zeroth[piexif.ImageIFD.ImageDescription] = description.encode("utf-8")
    ex = exif.setdefault("Exif", {})
    ex[piexif.ExifIFD.PixelXDimension] = width
    ex[piexif.ExifIFD.PixelYDimension] = height
    try:
        return piexif.dump(exif)
    except Exception:
        return piexif.dump({"0th": {piexif.ImageIFD.Software: SOFTWARE.encode(), piexif.ImageIFD.ImageDescription: description.encode()}})


def save(img: np.ndarray, path: str | Path, source: Path | None, meta: dict, quality: int = 95) -> Path:
    """img: (H, W, 3) float32 sRGB-encoded in 0..1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]
    description = json.dumps({"filmsim": meta}, separators=(",", ":"))
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        data = np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16)
        tifffile.imwrite(path, data, photometric="rgb", iccprofile=_srgb_icc(), description=description, software=SOFTWARE, compression="zlib")
        return path
    data = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(data, "RGB")
    exif = _exif_from(source, w, h, description) if source else None
    kwargs = {"icc_profile": _srgb_icc()}
    if exif:
        kwargs["exif"] = exif
    if ext in (".jpg", ".jpeg"):
        im.save(path, quality=quality, subsampling=0, **kwargs)
    elif ext == ".png":
        im.save(path, **kwargs)
    else:
        raise ValueError(f"Unsupported output type: {ext}")
    return path


def to_jpeg_bytes(img: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()
