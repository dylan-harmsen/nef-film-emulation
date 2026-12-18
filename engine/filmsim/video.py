"""Video (M2, SPEC §5.4): every frame goes through the same film pipeline.

ffmpeg (bundled via imageio-ffmpeg) decodes frames as 16-bit RGB into a pipe and
encodes the developed frames from another, with the source's audio muxed back in. One
set of settings per clip; exposure and colour are measured once over the whole clip so
nothing flickers; grain is fresh every frame. Decoding, the GPU and encoding run in
parallel threads.
"""

from __future__ import annotations

import dataclasses
import math
import queue
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .decode import CLIP_THRESHOLD, D65_WHITE, RASTER_CONTRAST, Decoded, decode_rgb
from .ops import device
from . import motion
from .pipeline import FORMATS_LONG_EDGE_MM, STATS_LONG_EDGE, FrameStats, Settings, measure, run
from .process import ScanStats
from .spectral import SRGB_TO_XYZ

VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".mts", ".m2ts", ".webm", ".mpg", ".mpeg"}
CODECS = {"h264": ".mp4", "prores": ".mov"}
MP4_AUDIO_OK = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}
STATS_SAMPLES = 6
VIDEO_NOTE = "Video: limited dynamic range and the camera's white balance baked in; exposure and colour are measured over the whole clip."
HDR_NOTE = "HDR video (HLG/PQ) is read as standard video: expect flat, desaturated colour."

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flashes from the .exe


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


@dataclass(frozen=True)
class VideoInfo:
    width: int  # as displayed (rotation applied)
    height: int
    fps: float
    rate: str  # exact frame rate for the encoder, e.g. "60000/1001"
    duration: float
    frames: int
    rotation: int  # degrees clockwise the player rotates the coded frames
    video_codec: str
    audio_codec: str | None
    hdr: bool
    bit_depth: int = 8

    def public(self) -> dict:
        return dataclasses.asdict(self)


def _exact_rate(fps: float) -> str:
    for k in (24, 30, 48, 60, 120, 240):
        if abs(fps - k * 1000 / 1001) < 0.005:
            return f"{k * 1000}/1001"
    if abs(fps - round(fps)) < 0.005:
        return str(int(round(fps)))
    from fractions import Fraction

    f = Fraction(fps).limit_denominator(1001)
    return f"{f.numerator}/{f.denominator}"


def _strip_parens(s: str) -> str:
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\([^()]*\)", "", s)
    return s


def probe(path: str | Path) -> VideoInfo:
    """Read stream info from ffmpeg's header dump (the bundled ffmpeg has no ffprobe)."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True, errors="replace", creationflags=_NO_WINDOW)
    text = r.stderr
    vline = next((ln for ln in text.splitlines() if re.search(r"Stream #\d+:\d+.*: Video:", ln) and "attached pic" not in ln), None)
    if vline is None:
        raise ValueError(f"no video stream in {path}")
    plain = _strip_parens(vline.split("Video:", 1)[1])
    parts = [x.strip() for x in plain.split(",")]
    codec = parts[0].split()[0]
    pix_fmt = parts[1].split()[0] if len(parts) > 1 else ""
    depth_m = re.search(r"p(9|1[0-6])(le|be)?$", pix_fmt)
    size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", plain)
    if not size:
        raise ValueError(f"could not read the video size of {path}")
    cw, ch = int(size.group(1)), int(size.group(2))
    fps_m = re.search(r"([\d.]+) fps", vline) or re.search(r"([\d.]+) tbr", vline)
    fps = float(fps_m.group(1)) if fps_m else 30.0
    dur_m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    duration = int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60 + float(dur_m.group(3)) if dur_m else 0.0
    rot = 0
    rot_m = re.search(r"rotation of (-?[\d.]+) degrees", text)
    if rot_m:
        rot = int(round(-float(rot_m.group(1)))) % 360
    else:
        tag = re.search(r"^\s*rotate\s*:\s*(-?\d+)", text, re.M)
        rot = int(tag.group(1)) % 360 if tag else 0
    a_m = re.search(r"Stream #\d+:\d+.*: Audio: (\w+)", text)
    hdr = bool(re.search(r"arib-std-b67|smpte2084", vline))
    w, h = (ch, cw) if rot in (90, 270) else (cw, ch)
    return VideoInfo(
        width=w,
        height=h,
        fps=fps,
        rate=_exact_rate(fps),
        duration=duration,
        frames=max(1, int(round(duration * fps))),
        rotation=rot,
        video_codec=codec,
        audio_codec=a_m.group(1) if a_m else None,
        hdr=hdr,
        bit_depth=int(depth_m.group(1)) if depth_m else 8,
    )


def default_time(info: VideoInfo) -> float:
    return round(info.duration * 0.2, 3)


def read_frame(
    path: str | Path, t: float | None = None, info: VideoInfo | None = None, bits: int = 16, long_edge: int | None = None
) -> np.ndarray:
    """One frame at time t (seconds) as (H, W, 3) float32 0..1, rotated for display;
    downscaled by ffmpeg to `long_edge` if given (much less data to move)."""
    info = info or probe(path)
    t = default_time(info) if t is None else min(max(0.0, t), max(0.0, info.duration - 0.5 / info.fps))
    pix = "rgb48le" if bits == 16 else "rgb24"
    w, h = info.width, info.height
    scale: list[str] = []
    if long_edge and max(w, h) > long_edge:
        f = long_edge / max(w, h)
        w, h = max(2, round(w * f / 2) * 2), max(2, round(h * f / 2) * 2)
        scale = ["-vf", f"scale={w}:{h}:flags=area"]
    cmd = [ffmpeg_exe(), "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-map", "0:v:0", *scale, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", pix, "-"]
    data = subprocess.run(cmd, capture_output=True, check=True, creationflags=_NO_WINDOW).stdout
    n = w * h * 3
    if len(data) < n * (2 if bits == 16 else 1):  # seek past the end: take the last frame
        cmd[3:5] = ["-sseof", "-1"]
        data = subprocess.run(cmd, capture_output=True, check=True, creationflags=_NO_WINDOW).stdout
    arr = np.frombuffer(data, dtype=np.uint16 if bits == 16 else np.uint8, count=n).reshape(h, w, 3)
    return arr.astype(np.float32) / (65535.0 if bits == 16 else 255.0)


def decode_frame(path: str | Path, t: float | None = None, half_size: bool = False, info: VideoInfo | None = None) -> Decoded:
    info = info or probe(path)
    notes = [VIDEO_NOTE] + ([HDR_NOTE] if info.hdr else [])
    # Video frames are small; only halve 4K and up for previews.
    return decode_rgb(read_frame(path, t, info), Path(path), notes, half_size and info.width * info.height > 4_000_000)


def thumbnail(path: str | Path) -> np.ndarray:
    return read_frame(path, None, bits=8)


def clip_samples(path: str | Path, info: VideoInfo | None = None, samples: int = STATS_SAMPLES) -> list[Decoded]:
    """Small decodes of frames spread across the clip, for whole-clip measurements. They
    don't depend on the settings, so callers cache them: decoding is the slow part."""
    info = info or probe(path)
    times = [(i + 0.5) / samples * info.duration for i in range(samples)]
    notes = [VIDEO_NOTE] + ([HDR_NOTE] if info.hdr else [])
    with ThreadPoolExecutor(max_workers=samples) as pool:  # one ffmpeg seek each, in parallel
        frames = list(pool.map(lambda t: read_frame(path, t, info, long_edge=STATS_LONG_EDGE), times))
    return [decode_rgb(f, Path(path), notes) for f in frames]


def clip_stats(
    path: str | Path,
    s: Settings,
    info: VideoInfo | None = None,
    samples: list[Decoded] | None = None,
    proxies: list | None = None,
) -> FrameStats:
    """Meter and scan statistics averaged over frames spread across the clip, so the
    whole clip (and its preview) is developed and scanned identically. samples /
    proxies: cached `clip_samples` and their uploads."""
    samples = samples or clip_samples(path, info)
    proxies = proxies or [None] * len(samples)
    got = [measure(dec, s, proxy=px) for dec, px in zip(samples, proxies)]
    geo = lambda xs: float(math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs)))  # noqa: E731
    blacks = np.mean([g.scan.blacks for g in got], axis=0).tolist()
    return FrameStats(
        meter_gain=geo([g.meter_gain for g in got]),
        cast_gains=got[0].cast_gains,
        scan=ScanStats(blacks=blacks, exposure_gain=geo([g.scan.exposure_gain for g in got])),
    )


# --- rendering --------------------------------------------------------------------------


def _to_device(buf: bytes, h: int, w: int, dev: torch.device, bits: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """rgb48le / rgb24 frame -> (xyz, clipped) on the GPU, same maths as decode.decode_rgb."""
    if bits == 16:
        raw = torch.frombuffer(bytearray(buf), dtype=torch.int16).to(dev)
        enc = ((raw.to(torch.int32) & 0xFFFF).to(torch.float32) / 65535.0).view(h, w, 3).permute(2, 0, 1)
    else:
        raw = torch.frombuffer(bytearray(buf), dtype=torch.uint8).to(dev)
        enc = (raw.to(torch.float32) / 255.0).view(h, w, 3).permute(2, 0, 1)
    lin = torch.where(enc <= 0.04045, enc / 12.92, ((enc + 0.055) / 1.055) ** 2.4)
    lin = 0.18 * (lin.clamp_min(0.0) / 0.18) ** RASTER_CONTRAST
    xyz = torch.einsum("ij,jhw->ihw", torch.tensor(SRGB_TO_XYZ, dtype=torch.float32, device=dev), lin).contiguous()
    clipped = (enc >= CLIP_THRESHOLD).float()
    return xyz, clipped


def output_path(src: Path, out_dir: Path, stock: str, codec: str) -> Path:
    return out_dir / f"{src.stem}_{stock}{CODECS[codec]}"


class Cancelled(Exception):
    pass


def render(
    src: str | Path,
    s: Settings,
    out: str | Path,
    *,
    codec: str = "h264",
    grain: str = "fast",
    stats: FrameStats | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    gpu_lock: threading.Lock | None = None,
    crf: int = 15,
) -> Path:
    """Develop a whole clip to `out` (.mp4 H.264 or .mov ProRes 422 HQ)."""
    if codec not in CODECS:
        raise ValueError(f"codec must be one of {list(CODECS)}")
    src, out = Path(src), Path(out)
    info = probe(src)
    out_fps = motion.output_fps(info.fps, s.video_fps)
    out_rate = info.rate if out_fps == info.fps else f"{out_fps:g}"
    stats = stats or clip_stats(src, s, info)
    out.parent.mkdir(parents=True, exist_ok=True)
    dev = device()
    w, h = info.width, info.height
    in_bits = 16 if info.bit_depth > 8 else 8
    frame_bytes = w * h * 3 * (2 if in_bits == 16 else 1)
    lock = gpu_lock or threading.Lock()
    clip_level = float(0.18 * (((CLIP_THRESHOLD + 0.055) / 1.055) ** 2.4 / 0.18) ** RASTER_CONTRAST)
    stub = Decoded(
        xyz=np.broadcast_to(np.float32(0), (3, h, w)),
        clipped=np.broadcast_to(np.uint8(0), (3, h, w)),
        is_raw=False,
        source=src,
        clip_level=clip_level,
        scene_white_xyz=D65_WHITE / D65_WHITE[1],
    )

    ff = ffmpeg_exe()
    reader = subprocess.Popen(
        [ff, "-v", "error", "-i", str(src), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb48le" if in_bits == 16 else "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=_NO_WINDOW,
    )
    if codec == "h264":
        # "medium": grain is noise to an encoder and "slow" runs at a third of the speed.
        in_pix, vcodec = "rgb24", ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        acodec = ["-c:a", "copy"] if info.audio_codec in MP4_AUDIO_OK else ["-c:a", "aac", "-b:a", "320k"]
    else:
        in_pix, vcodec = "rgb48le", ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"]
        acodec = ["-c:a", "copy"]
    errlog = tempfile.TemporaryFile()
    enc_cmd = [
        ff, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", in_pix, "-s", f"{w}x{h}", "-r", out_rate, "-i", "-",
        "-i", str(src),
        "-map", "0:v:0", "-map", "1:a?", "-map_metadata", "1",
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
        *vcodec,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        *acodec,
        "-metadata", f"comment=filmsim {s.stock}",
        str(out),
    ]  # fmt: skip
    encoder = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=errlog, creationflags=_NO_WINDOW)

    inq: queue.Queue = queue.Queue(maxsize=4)
    outq: queue.Queue = queue.Queue(maxsize=4)
    failure: list[BaseException] = []

    def read_loop():
        try:
            while True:
                buf = reader.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                inq.put(buf)
        finally:
            inq.put(None)

    def write_loop():
        try:
            while (data := outq.get()) is not None:
                encoder.stdin.write(data)
        except (BrokenPipeError, OSError) as exc:
            failure.append(exc)
            while outq.get() is not None:  # drain so the producer never blocks
                pass
        finally:
            try:
                encoder.stdin.close()
            except OSError:
                pass

    threads = [threading.Thread(target=read_loop, daemon=True), threading.Thread(target=write_loop, daemon=True)]
    for t in threads:
        t.start()
    total = info.frames if out_fps == info.fps else motion.frame_count(info.duration, out_fps)
    long_edge_mm = FORMATS_LONG_EDGE_MM[s.film_format]
    i = 0  # output frames written
    j = 0  # source frames read
    acc: list = []  # source frames inside output frame i's shutter opening
    prev = None  # (time, frame) of the last source frame

    def emit(k: int, source) -> None:
        nonlocal i
        fs = dataclasses.replace(
            s,
            seed=(s.seed * 1_000_003 + k) & 0x7FFFFFFF,
            exposure_ev=s.exposure_ev + motion.flicker_ev(s.seed, k, out_fps, s.flicker),
        )
        with lock, torch.no_grad():
            pos = run(stub, fs, stats=stats, grain_mode=grain, source=source, as_tensor=True).positive.clamp(0, 1)
            pos = motion.apply(pos, s.gate_weave, s.seed, k, out_fps, long_edge_mm)
            if in_pix == "rgb24":
                data = (pos * 255.0).round().to(torch.uint8).cpu().numpy().tobytes()
            else:
                data = (pos * 65535.0).round().to(torch.int32).cpu().numpy().astype("<u2").tobytes()
        outq.put(data)
        i += 1
        if progress:
            progress(i, max(total, i))

    def exposed(frames: list):
        """The light of several source frames during one shutter opening, averaged."""
        if len(frames) == 1:
            return frames[0]
        xyz = torch.stack([f[0] for f in frames]).mean(0)
        clipped = torch.stack([f[1] for f in frames]).amax(0)
        return xyz, clipped

    try:
        while (buf := inq.get()) is not None:
            if should_cancel and should_cancel():
                raise Cancelled()
            tj = j / info.fps
            with lock, torch.no_grad():
                cur = _to_device(buf, h, w, dev, in_bits)
            # Output frames whose shutter closed before this source frame: develop them.
            while (i + motion.SHUTTER) / out_fps <= tj + 1e-9:
                if acc:
                    emit(i, exposed(acc))
                else:  # no source frame inside the opening: the nearest one
                    mid = (i + motion.SHUTTER / 2) / out_fps
                    emit(i, prev[1] if prev is not None and mid - prev[0] < tj - mid else cur)
                acc = []
            if tj >= i / out_fps - 1e-9:
                acc.append(cur)
            prev = (tj, cur)
            j += 1
        if acc:
            emit(i, exposed(acc))
        outq.put(None)
        threads[1].join()
        if encoder.wait() != 0 or failure:
            errlog.seek(0)
            raise RuntimeError("ffmpeg encoding failed: " + errlog.read().decode("utf-8", "replace")[-800:])
        if i == 0:
            raise RuntimeError("no frames could be decoded")
        return out
    except BaseException:
        reader.kill()
        encoder.kill()
        outq.put(None)
        for _ in range(3):  # let the threads finish before removing the partial file
            if not any(t.is_alive() for t in threads):
                break
            time.sleep(0.2)
            while not inq.empty():
                inq.get_nowait()
        encoder.wait()
        out.unlink(missing_ok=True)
        raise
    finally:
        reader.stdout.close()
        reader.wait()
        errlog.close()
