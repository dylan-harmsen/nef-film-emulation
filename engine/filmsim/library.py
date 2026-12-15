"""Files on disk: folder browsing, thumbnails, sidecar settings (ADR-0005)."""

from __future__ import annotations

import io
import json
import os
import string
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rawpy
from PIL import Image, ImageOps

from . import video
from .decode import RASTER_EXTS, RAW_EXTS
from .pipeline import Settings

SUPPORTED = RAW_EXTS | RASTER_EXTS | video.VIDEO_EXTS
SIDECAR_SUFFIX = ".film.json"
SIDECAR_VERSION = 1
THUMB_PX = 360


def is_image(p: Path) -> bool:
    return p.suffix.lower() in SUPPORTED and not p.name.endswith(SIDECAR_SUFFIX)


def sidecar_path(src: Path) -> Path:
    return src.with_name(src.name + SIDECAR_SUFFIX)


def read_sidecar(src: Path) -> Settings | None:
    p = sidecar_path(src)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return Settings.from_dict(data.get("settings", {}))
    except (ValueError, TypeError, OSError):
        return None


def write_sidecar(src: Path, s: Settings) -> None:
    data = {
        "filmsim": SIDECAR_VERSION,
        "source": src.name,
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": s.to_dict(),
    }
    tmp = sidecar_path(src).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, sidecar_path(src))


def delete_sidecar(src: Path) -> None:
    sidecar_path(src).unlink(missing_ok=True)


def roots() -> list[dict]:
    home = Path.home()
    out = [{"name": "Home", "path": str(home)}]
    for name in ("Pictures", "Desktop", "Downloads", "Documents"):
        p = home / name
        if p.is_dir():
            out.append({"name": name, "path": str(p)})
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:/")
            if drive.exists():
                out.append({"name": f"{letter}:", "path": str(drive)})
    else:
        out.append({"name": "/", "path": "/"})
    return out


def browse(path: str | None) -> dict:
    p = Path(path).expanduser() if path else Path.home() / "Pictures"
    if not p.is_dir():
        p = Path.home()
    p = p.resolve()
    dirs, images = [], []
    try:
        entries = sorted(p.iterdir(), key=lambda e: e.name.lower())
    except PermissionError:
        entries = []
    for e in entries:
        if e.name.startswith((".", "$")):
            continue
        try:
            if e.is_dir():
                dirs.append({"name": e.name, "path": str(e)})
            elif is_image(e):
                sc = read_sidecar(e)
                images.append(
                    {
                        "name": e.name,
                        "path": str(e),
                        "raw": e.suffix.lower() in RAW_EXTS,
                        "video": e.suffix.lower() in video.VIDEO_EXTS,
                        "size": e.stat().st_size,
                        "stock": sc.stock if sc else None,
                    }
                )
        except OSError:
            continue
    parent = str(p.parent) if p.parent != p else None
    return {"path": str(p), "parent": parent, "dirs": dirs, "images": images, "roots": roots()}


# --- thumbnails ---------------------------------------------------------------------------

_FLIP_TO_TRANSPOSE = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}


class ThumbCache:
    def __init__(self, capacity: int = 3000):
        self._d: OrderedDict[tuple[str, float], bytes] = OrderedDict()
        self._cap = capacity
        self._lock = threading.Lock()

    def get(self, path: Path) -> bytes:
        key = (str(path), path.stat().st_mtime)
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        data = make_thumb(path)
        with self._lock:
            self._d[key] = data
            while len(self._d) > self._cap:
                self._d.popitem(last=False)
        return data


def make_thumb(path: Path) -> bytes:
    if video.is_video(path):
        im = Image.fromarray((video.thumbnail(path) * 255 + 0.5).astype(np.uint8))
    elif path.suffix.lower() in RAW_EXTS:
        with rawpy.imread(str(path)) as raw:
            flip = raw.sizes.flip
            try:
                th = raw.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(th.data))
                else:
                    im = Image.fromarray(th.data)
            except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
                im = Image.fromarray(raw.postprocess(half_size=True, use_camera_wb=True))
                flip = 0  # postprocess already rotates
        if flip in _FLIP_TO_TRANSPOSE:
            im = im.transpose(_FLIP_TO_TRANSPOSE[flip])
    else:
        im = ImageOps.exif_transpose(Image.open(path))
        if im.mode not in ("RGB", "RGBA", "L", "LA", "P", "CMYK") or path.suffix.lower() in (".tif", ".tiff"):
            # 16-bit / float images: Pillow's own conversion would clip them.
            from .decode import _read_raster

            arr, _ = _read_raster(path)
            im = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
    im = im.convert("RGB")
    im.thumbnail((THUMB_PX, THUMB_PX))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return buf.getvalue()
