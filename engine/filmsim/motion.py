"""Film-camera motion for video: frame rate (with the shutter's motion blur), gate weave
and exposure flicker.

Gate weave: frame-to-frame unsteadiness of film moving through a camera gate.

The film never sits in exactly the same place twice. Side to side it wanders slowly as
the strip drifts against the gate's edge guide; up and down it jumps from frame to frame
because the claw that pulls the film down registers each frame slightly differently. The
displacement is a physical distance on the film, so it is large relative to a Super 8
frame and nearly invisible on 35 mm, as in real footage.

Flicker: small motor-driven cameras never run at exactly the same speed, so each
frame's exposure time differs a little: brightness jitters from frame to frame.

Frame rate: a film camera samples the scene at its own rate (Super 8: 18 or 24 fps) with
a rotary shutter open for half of each frame (180°). Converting video averages the
source frames that fall inside each shutter opening, giving the rate's motion blur.

All per-frame values are deterministic per (seed, output frame), so a preview of frame N
matches the render.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# RMS displacement on the film at gate_weave = 1: a typical Super 8 camera, about 0.25 %
# of the frame width side to side and 0.45 % of the height up and down.
WEAVE_RMS_UM = (14.0, 18.0)  # (horizontal, vertical)
ROTATION_EDGE_UM = 1.5  # RMS rotation as displacement at the frame's side edge (~0.03° on Super 8)
SUPER8_MM = 5.79
SLOW_HZ = (0.3, 1.6)  # band of the slow side-to-side wander
OVERSCAN_SIGMA = 3.0  # zoom in just enough to hide the frame edge up to this many σ


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng([seed & 0x7FFFFFFF, *key])


def _slow(seed: int, axis: int, t: float) -> float:
    """Smooth random wander with unit RMS: a few sinusoids with random rates and phases."""
    r = _rng(seed, 101, axis)
    k = 4
    freqs = r.uniform(*SLOW_HZ, size=k)
    phases = r.uniform(0.0, 2.0 * math.pi, size=k)
    return float(np.sqrt(2.0 / k) * np.sin(2.0 * math.pi * freqs * t + phases).sum())


def _rotation_rms_deg(long_edge_mm: float) -> float:
    return math.degrees(ROTATION_EDGE_UM / (long_edge_mm * 500.0))


def offset(seed: int, frame: int, fps: float, amount: float, long_edge_mm: float = SUPER8_MM) -> tuple[float, float, float]:
    """Displacement of one frame: (dx µm, dy µm, rotation °) on the film."""
    if amount <= 0:
        return 0.0, 0.0, 0.0
    t = frame / max(fps, 1e-3)
    jump = _rng(seed, 202, frame).standard_normal(3)  # this frame's registration error
    sx, sy = WEAVE_RMS_UM
    # Side to side: mostly the slow wander. Up and down: mostly the claw's per-frame jump.
    dx = sx * (0.9 * _slow(seed, 0, t) + 0.44 * jump[0])
    dy = sy * (0.44 * _slow(seed, 1, t) + 0.9 * jump[1])
    rot = _rotation_rms_deg(long_edge_mm) * (0.7 * _slow(seed, 2, t) + 0.7 * jump[2])
    return amount * dx, amount * dy, amount * rot


def overscan(amount: float, frame_w_um: float, frame_h_um: float) -> float:
    """Zoom factor that keeps the shifted frame's edge outside the picture."""
    if amount <= 0:
        return 1.0
    sx, sy = WEAVE_RMS_UM
    rot = math.radians(_rotation_rms_deg(max(frame_w_um, frame_h_um) / 1000.0) * OVERSCAN_SIGMA * amount)
    mx = OVERSCAN_SIGMA * amount * sx + rot * frame_h_um / 2
    my = OVERSCAN_SIGMA * amount * sy + rot * frame_w_um / 2
    return 1.0 + max(2 * mx / frame_w_um, 2 * my / frame_h_um)


def apply(img: torch.Tensor, amount: float, seed: int, frame: int, fps: float, long_edge_mm: float) -> torch.Tensor:
    """Shift, rotate and slightly zoom an (H, W, 3) frame for its gate weave."""
    if amount <= 0:
        return img
    h, w = img.shape[:2]
    um_per_px = long_edge_mm * 1000.0 / max(h, w)
    dx, dy, rot = offset(seed, frame, fps, amount, long_edge_mm)
    z = overscan(amount, w * um_per_px, h * um_per_px)
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    # Output -> input sampling in normalised coordinates, corrected for the aspect ratio.
    theta = torch.tensor(
        [[c / z, -s / z * h / w, 2 * dx / um_per_px / w], [s / z * w / h, c / z, 2 * dy / um_per_px / h]],
        dtype=img.dtype,
        device=img.device,
    )
    x = img.permute(2, 0, 1).unsqueeze(0)
    grid = F.affine_grid(theta.unsqueeze(0), list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=False)
    return out[0].permute(1, 2, 0).clamp(0.0, 1.0)


# --- flicker -------------------------------------------------------------------------

FLICKER_RMS_STOPS = 0.05  # at flicker = 1: a typical spring/battery Super 8 camera


def flicker_ev(seed: int, frame: int, fps: float, amount: float) -> float:
    """Exposure offset of one frame in stops: mostly per-frame, plus a slow drift."""
    if amount <= 0:
        return 0.0
    t = frame / max(fps, 1e-3)
    jump = float(_rng(seed, 303, frame).standard_normal())
    return amount * FLICKER_RMS_STOPS * (0.85 * jump + 0.53 * _slow(seed, 3, t))


# --- frame rate ----------------------------------------------------------------------

FRAME_RATES = (0.0, 24.0, 18.0, 16.0)  # 0 = keep the source's rate; Super 8: 24/18, 8 mm: 16
SHUTTER = 0.5  # 180° rotary shutter: open for half of each frame


def output_fps(src_fps: float, target: float) -> float:
    """The developed clip's frame rate: the target, unless 0 or not below the source."""
    return target if 0 < target < src_fps - 0.01 else src_fps


def shutter_window(k: int, out_fps: float, src_fps: float, n_src: int | None = None) -> list[int]:
    """Source frames (indices) exposed during output frame k's shutter opening; the
    nearest one if none falls inside (source slower than twice the output rate)."""
    t0 = k / out_fps
    t1 = t0 + SHUTTER / out_fps
    first = math.ceil(t0 * src_fps - 1e-6)
    js = [j for j in range(first, math.ceil(t1 * src_fps - 1e-6)) if n_src is None or j < n_src]
    if not js:
        j = round((t0 + t1) / 2 * src_fps)
        js = [min(j, n_src - 1) if n_src else j]
    return js


def frame_count(duration: float, out_fps: float) -> int:
    return max(1, math.floor(duration * out_fps + 1e-6))
