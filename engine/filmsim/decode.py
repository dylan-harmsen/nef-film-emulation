"""Decode source images to scene-linear XYZ (D65), ignoring the camera's white balance.

See SPEC §3.1 and ADR-0004.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rawpy
from PIL import Image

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


def decode_raster(path: Path, half_size: bool = False) -> Decoded:
    img = Image.open(path)
    img = img.convert("RGB") if img.mode not in ("RGB", "I;16", "I;16B") else img
    arr = np.asarray(img)
    scale = 65535.0 if arr.dtype == np.uint16 else 255.0
    arr = arr.astype(np.float32) / scale
    if half_size:
        h, w = arr.shape[:2]
        arr = arr[: h - h % 2, : w - w % 2].reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    lin = _srgb_to_linear(arr)
    clipped = np.ascontiguousarray((arr >= CLIP_THRESHOLD).transpose(2, 0, 1)).astype(np.uint8)
    xyz = np.einsum("ij,hwj->ihw", SRGB_TO_XYZ.astype(np.float32), lin)
    # An sRGB-encoded metered grey sits at ~0.46 code value (0.18 linear) already.
    return Decoded(
        xyz=xyz,
        clipped=clipped,
        is_raw=False,
        source=path,
        clip_level=float(_srgb_to_linear(np.float32(CLIP_THRESHOLD))),
        notes=["Limited dynamic range: JPG/PNG input has clipped highlights and the camera's white balance baked in."],
    )


def decode(path: str | Path, half_size: bool = False) -> Decoded:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in RAW_EXTS:
        return decode_raw(path, half_size)
    if ext in RASTER_EXTS:
        return decode_raster(path, half_size)
    raise ValueError(f"Unsupported file type: {ext}")
