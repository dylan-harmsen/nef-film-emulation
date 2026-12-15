"""Decode source images to scene-linear XYZ (D65), ignoring the camera's white balance.

See SPEC §3.1 and ADR-0004.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageCms, ImageOps

from .spectral import SRGB_TO_XYZ

D65_WHITE = SRGB_TO_XYZ @ np.ones(3)

RAW_EXTS = {".nef", ".nrw", ".dng", ".cr2", ".cr3", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw"}
RASTER_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Fraction of the sensor clip where a camera-metered 18 % grey lands. Saturation-based
# ISO puts metered grey about 3 stops below clip; 0.125 is that, and is checked against
# the daylight samples.
METERED_GREY_RAW = 0.125
CLIP_THRESHOLD = 0.985


@dataclass
class Decoded:
    xyz: np.ndarray  # (3, H, W) float32, scene-linear, metered grey ≈ 0.18
    clipped: np.ndarray  # (3, H, W) uint8, per camera channel: 1 where the sensor clipped
    is_raw: bool
    source: Path
    cam_to_xyz: np.ndarray = field(default_factory=lambda: SRGB_TO_XYZ.copy())  # camera RGB -> XYZ
    clip_level: float = 1.0  # camera-RGB value (in xyz scale) where channels clip
    # XYZ of a neutral surface under the scene light, as the camera's auto white balance
    # estimated it. Auto inversion uses it to neutralise the light's cast like a lab would.
    scene_white_xyz: np.ndarray = field(default_factory=lambda: D65_WHITE.copy())
    notes: list[str] = field(default_factory=list)


def _camera_to_xyz(cam_xyz: np.ndarray) -> np.ndarray:
    """LibRaw convention: cam_xyz maps XYZ -> camera. Build camera(WB'd) -> XYZ."""
    cam_rgb = cam_xyz[:3] @ SRGB_TO_XYZ
    cam_rgb = cam_rgb / cam_rgb.sum(axis=1, keepdims=True)
    rgb_cam = np.linalg.inv(cam_rgb)
    return SRGB_TO_XYZ @ rgb_cam


def decode_raw(path: Path, half_size: bool = False) -> Decoded:
    with rawpy.imread(str(path)) as raw:
        wb = [float(v) for v in raw.daylight_whitebalance]
        if wb[3] == 0:
            wb[3] = wb[1]
        cam = raw.postprocess(
            output_color=rawpy.ColorSpace.raw,
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            user_wb=wb,
            half_size=half_size,
            highlight_mode=rawpy.HighlightMode.Clip,
        )
        m = _camera_to_xyz(np.asarray(raw.rgb_xyz_matrix, dtype=np.float64))
        as_shot = np.asarray(raw.camera_whitebalance[:3], dtype=np.float64)
    cam = cam.astype(np.float32) / 65535.0
    clipped = np.ascontiguousarray((cam >= CLIP_THRESHOLD).transpose(2, 0, 1)).astype(np.uint8)
    xyz = np.einsum("ij,hwj->ihw", m.astype(np.float32), cam)
    xyz *= 0.18 / METERED_GREY_RAW
    white = D65_WHITE.copy()
    if np.all(as_shot > 0):
        # Raw neutral = 1/as_shot; after the daylight multipliers it is wb/as_shot.
        neutral_cam = np.asarray(wb[:3]) / as_shot
        white = m @ (neutral_cam / neutral_cam[1])
        white = white / white[1]
    return Decoded(
        xyz=xyz,
        clipped=clipped,
        is_raw=True,
        source=path,
        cam_to_xyz=m,
        clip_level=CLIP_THRESHOLD * 0.18 / METERED_GREY_RAW,
        scene_white_xyz=white,
    )


def _srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _orient(arr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation (1–8) to an (H, W, C) array."""
    ops = {
        2: lambda a: a[:, ::-1],
        3: lambda a: a[::-1, ::-1],
        4: lambda a: a[::-1],
        5: lambda a: np.swapaxes(a, 0, 1),
        6: lambda a: np.rot90(a, -1),
        7: lambda a: np.rot90(a, 1)[::-1],
        8: lambda a: np.rot90(a, 1),
    }
    return np.ascontiguousarray(ops[orientation](arr)) if orientation in ops else arr


_SRGB_PROFILE = None


def _to_srgb_profile(img: Image.Image) -> tuple[Image.Image, str | None]:
    """Convert 8-bit images with an embedded non-sRGB ICC profile (Display P3 from
    phones, Adobe RGB) to sRGB. Returns the image and a note when converted."""
    global _SRGB_PROFILE
    icc = img.info.get("icc_profile")
    if not icc or img.mode not in ("RGB", "RGBA", "L"):
        return img, None
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        name = ImageCms.getProfileDescription(src).strip()
        if "srgb" in name.lower().replace(" ", ""):
            return img, None
        _SRGB_PROFILE = _SRGB_PROFILE or ImageCms.createProfile("sRGB")
        return ImageCms.profileToProfile(img.convert("RGB"), src, _SRGB_PROFILE, outputMode="RGB"), f"Converted from {name} to sRGB."
    except (OSError, ImageCms.PyCMSError):
        return img, None


def _read_raster(path: Path) -> tuple[np.ndarray, list[str]]:
    """(H, W, 3) float32 sRGB-encoded 0..1, upright. 16-bit TIFFs and 16-bit greyscale
    PNGs keep their depth (Pillow reduces 16-bit RGB PNGs to 8 bits)."""
    notes: list[str] = []
    orientation = 1
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            arr = page.asarray()
            tag = page.tags.get("Orientation")
            orientation = int(tag.value) if tag else 1
            if page.planarconfig == tifffile.PLANARCONFIG.SEPARATE and arr.ndim == 3:
                arr = np.moveaxis(arr, 0, -1)
    else:
        with Image.open(path) as im:
            if im.mode.startswith("I;16") or im.mode in ("I", "F"):
                orientation = int(im.getexif().get(0x0112, 1) or 1)
                arr = np.asarray(im)
                if im.mode == "I":
                    arr = np.clip(arr, 0, 65535).astype(np.uint16)
            else:
                im = ImageOps.exif_transpose(im)
                im, note = _to_srgb_profile(im)
                if note:
                    notes.append(note)
                return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0, notes
    if np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.shape[-1] in (2, 4):  # drop alpha
        arr = arr[..., :-1]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return _orient(arr[..., :3], orientation), notes


# Camera JPEGs carry a tone curve that is ~15–20 % more contrasty through the mid-tones
# than plain sRGB (measured: D3400 NEFs against their embedded JPEGs). Film then adds its
# own curve, so undo that much around grey before exposing.
RASTER_CONTRAST = 0.85


def _unrender(lin: np.ndarray) -> np.ndarray:
    return 0.18 * (np.maximum(lin, 0.0) / 0.18) ** RASTER_CONTRAST


RASTER_NOTE = "Limited dynamic range: JPG/PNG input has clipped highlights and the camera's white balance baked in."


def decode_raster(path: Path, half_size: bool = False) -> Decoded:
    arr, notes = _read_raster(path)
    return decode_rgb(arr, path, [RASTER_NOTE, *notes], half_size)


def decode_rgb(arr: np.ndarray, source: Path, notes: list[str], half_size: bool = False) -> Decoded:
    """Display-referred sRGB-encoded (H, W, 3) float 0..1 (camera JPEG, video frame) ->
    scene-linear estimate."""
    if half_size:
        h, w = arr.shape[:2]
        arr = arr[: h - h % 2, : w - w % 2].reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    lin = _unrender(_srgb_to_linear(arr)).astype(np.float32)
    clipped = np.ascontiguousarray((arr >= CLIP_THRESHOLD).transpose(2, 0, 1)).astype(np.uint8)
    xyz = np.einsum("ij,hwj->ihw", SRGB_TO_XYZ.astype(np.float32), lin)
    # An sRGB-encoded metered grey sits at ~0.46 code value (0.18 linear) already.
    return Decoded(
        xyz=xyz,
        clipped=clipped,
        is_raw=False,
        source=source,
        clip_level=float(_unrender(_srgb_to_linear(np.float32(CLIP_THRESHOLD)))),
        notes=notes,
    )


def decode(path: str | Path, half_size: bool = False) -> Decoded:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        return decode_raw(path, half_size)
    if ext in RASTER_EXTS:
        return decode_raster(path, half_size)
    from . import video

    if ext in video.VIDEO_EXTS:
        return video.decode_frame(path, None, half_size)
    raise ValueError(f"Unsupported file type: {ext}")
