"""Long-lived engine service for the GUI: decode caches, a GPU lock, previews, loupe
crops and a background render queue."""

from __future__ import annotations

import dataclasses
import io
import math
import itertools
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import export, motion, video
from .decode import Decoded, decode
from .ops import device
from .pipeline import FORMATS_LONG_EDGE_MM, STATS_LONG_EDGE, FrameStats, Settings, measure, run, stats_key, upload

PREVIEW_LONG_EDGE = 1600


class _LRU:
    def __init__(self, capacity: int):
        self.cap = capacity
        self.d: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
        return None

    def put(self, key, value):
        with self.lock:
            self.d[key] = value
            self.d.move_to_end(key)
            while len(self.d) > self.cap:
                self.d.popitem(last=False)


def jpeg(img: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


@dataclass
class Job:
    id: int
    path: str
    name: str
    settings: dict
    output_dir: str
    file_type: str
    quality: int
    long_edge: int | None
    video_codec: str = "h264"  # videos only: h264 (.mp4) | prores (.mov)
    video_grain: str = "fast"
    state: str = "queued"  # queued | running | done | error | cancelled
    stage: str = ""
    progress: float = 0.0
    output: str | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("settings")
        return d


class Darkroom:
    def __init__(self):
        self.gpu = threading.Lock()
        self._half = _LRU(8)
        self._full = _LRU(2)
        self._stats = _LRU(64)
        self._gpu = _LRU(4)  # downscaled frames already on the GPU
        self._vinfo = _LRU(64)  # video stream info
        self._clips = _LRU(4)  # videos: decoded frames for whole-clip measurements, on the GPU
        self._decode_locks: dict[tuple, threading.Lock] = {}
        self._decode_locks_guard = threading.Lock()
        self._latest: dict[str, int] = {}
        self.jobs: list[Job] = []
        self._job_ids = itertools.count(1)
        self._jobs_cv = threading.Condition()
        threading.Thread(target=self._worker, daemon=True, name="render-queue").start()

    # --- decoding -----------------------------------------------------------------

    def video_info(self, path: str) -> video.VideoInfo:
        p = Path(path)
        key = (str(p), p.stat().st_mtime)
        hit = self._vinfo.get(key)
        if hit is None:
            hit = video.probe(p)
            self._vinfo.put(key, hit)
        return hit

    def _frame_time(self, path: str, t: float | None) -> float | None:
        """Videos: the frame to show (default: 20 % in), rounded so caches hit."""
        if not video.is_video(path):
            return None
        return round(video.default_time(self.video_info(path)) if t is None else max(0.0, t), 3)

    def _decoded(self, path: str, half: bool, t: float | None = None) -> Decoded:
        p = Path(path)
        t = self._frame_time(path, t)
        key = (str(p), p.stat().st_mtime, half, t)
        cache = self._half if half else self._full
        hit = cache.get(key)
        if hit is not None:
            return hit
        with self._decode_locks_guard:
            lock = self._decode_locks.setdefault(key, threading.Lock())
        with lock:  # don't decode the same file twice concurrently
            hit = cache.get(key)
            if hit is None:
                if t is None:
                    hit = decode(p, half_size=half)
                else:
                    hit = video.decode_frame(p, t, half_size=half, info=self.video_info(path))
                cache.put(key, hit)
        return hit

    def _on_device(self, path: str, long_edge: int, t: float | None = None):
        p = Path(path)
        t = self._frame_time(path, t)
        key = (str(p), p.stat().st_mtime, long_edge, t)
        hit = self._gpu.get(key)
        if hit is None:
            hit = upload(self._decoded(path, half=True, t=t), long_edge)
            self._gpu.put(key, hit)
        return hit

    def _video_frame(self, path: str, s: Settings, long_edge: int, t: float | None):
        """Videos: the developed clip's frame at time t (at the chosen camera frame rate):
        (index, fps, its first source frame's time, source averaged over the shutter)."""
        vi = self.video_info(path)
        out_fps = motion.output_fps(vi.fps, s.video_fps)
        t = self._frame_time(path, t) or 0.0
        k = math.floor(t * out_fps + 0.05)  # t is rounded to the millisecond
        js = motion.shutter_window(k, out_fps, vi.fps, vi.frames or None)
        # Floor to the millisecond: still at or after the frame's start, before the next one.
        times = [math.floor(j / vi.fps * 1000.0) / 1000.0 for j in js]
        srcs = [self._on_device(path, long_edge, tt) for tt in times]
        if len(srcs) == 1:
            return k, out_fps, times[0], srcs[0]
        xyz = torch.stack([x for x, _ in srcs]).mean(0)
        clipped = torch.stack([c for _, c in srcs]).amax(0)
        return k, out_fps, times[0], (xyz, clipped)

    def _clip_samples(self, path: str):
        """Videos: frames across the clip for whole-clip measurements, decoded once and
        kept on the GPU, so a settings change only re-measures (milliseconds)."""
        p = Path(path)
        key = (str(p), p.stat().st_mtime)
        hit = self._clips.get(key)
        if hit is not None:
            return hit
        with self._decode_locks_guard:
            lock = self._decode_locks.setdefault(("clip", *key), threading.Lock())
        with lock:  # a prefetch may already be decoding them
            hit = self._clips.get(key)
            if hit is None:
                samples = video.clip_samples(p, self.video_info(path))
                with self.gpu:
                    hit = (samples, [upload(d, STATS_LONG_EDGE) for d in samples])
                self._clips.put(key, hit)
        return hit

    def prefetch_clip(self, path: str) -> None:
        """Start decoding a video's measurement frames in the background (on selection),
        so the first preview doesn't wait for them."""
        def work():
            try:
                self._clip_samples(path)
            except Exception:  # the preview will report a real error itself
                pass

        threading.Thread(target=work, daemon=True, name="clip-prefetch").start()

    def stats(self, path: str, s: Settings) -> FrameStats:
        """Whole-frame measurements, always from the half-size decode so every view agrees.
        Videos: measured over the whole clip, so the preview matches the render."""
        key = (path, stats_key(s))
        hit = self._stats.get(key)
        if hit is None and video.is_video(path):
            samples, proxies = self._clip_samples(path)
            with self.gpu:
                hit = video.clip_stats(path, s, samples=samples, proxies=proxies)
            self._stats.put(key, hit)
        if hit is None:
            dec = self._decoded(path, half=True)
            with self.gpu:
                hit = measure(dec, s, proxy=self._on_device(path, STATS_LONG_EDGE))
            self._stats.put(key, hit)
        return hit

    # --- interactive ----------------------------------------------------------------

    def is_stale(self, channel: str, seq: int) -> bool:
        return seq < self._latest.get(channel, -1)

    def claim(self, channel: str, seq: int) -> None:
        if seq > self._latest.get(channel, -1):
            self._latest[channel] = seq

    def preview(
        self, path: str, s: Settings, view: str, long_edge: int, channel: str = "", seq: int = 0, t: float | None = None
    ) -> tuple[bytes, dict] | None:
        self.claim(channel, seq)
        stats = self.stats(path, s)  # whole-clip measurements: from the plain settings
        frame = None
        if video.is_video(path):  # the output frame at t: shutter-averaged, with its flicker
            frame, out_fps, t, source = self._video_frame(path, s, long_edge, t)
            run_s = dataclasses.replace(s, exposure_ev=s.exposure_ev + motion.flicker_ev(s.seed, frame, out_fps, s.flicker))
        else:
            source, run_s = None, s
        dec = self._decoded(path, half=True, t=t)
        with self.gpu:
            if channel and self.is_stale(channel, seq):
                return None  # a newer request for this view is already waiting
            res = run(
                dec,
                run_s,
                long_edge=long_edge,
                source=source or self._on_device(path, long_edge, t),
                want_negative=view == "negative",
                want_digital=view == "digital",
                stats=stats,
                grain_mode="fast" if s.grain != "off" else "off",
            )
        img = {"positive": res.positive, "negative": res.negative, "digital": res.digital}[view]
        if view == "positive" and frame is not None and s.gate_weave > 0:
            with self.gpu:
                moved = motion.apply(torch.from_numpy(img).to(device()), s.gate_weave, s.seed, frame, out_fps, FORMATS_LONG_EDGE_MM[s.film_format])
                img = moved.cpu().numpy()
        info = {
            "timings": {k: round(v * 1000) for k, v in res.timings.items()},
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "full_width": int(dec.xyz.shape[2] * 2),
            "full_height": int(dec.xyz.shape[1] * 2),
            "notes": dec.notes,
        }
        if video.is_video(path):
            vi = self.video_info(path)
            info.update(full_width=vi.width, full_height=vi.height, time=round(frame / out_fps, 3) if frame is not None else self._frame_time(path, t))
        return jpeg(img, 85), info

    def loupe(self, path: str, s: Settings, cx: float, cy: float, size: int, zoom: int, t: float | None = None) -> tuple[bytes, dict]:
        """A 100 % (or zoomed) crop with true grain, centred on (cx, cy) in 0..1 image coords."""
        dec = self._decoded(path, half=False, t=t)
        stats = self.stats(path, s)
        h, w = dec.xyz.shape[1:]
        cs = max(16, size // zoom)
        y0 = int(np.clip(cy * h - cs / 2, 0, h - cs))
        x0 = int(np.clip(cx * w - cs / 2, 0, w - cs))
        with self.gpu:
            res = run(dec, s, crop=(y0, x0, cs, cs), zoom=zoom, stats=stats)
        info = {"x0": x0, "y0": y0, "size": cs, "zoom": zoom, "pixel_um": round(res.pixel_um, 2)}
        return jpeg(res.positive, 92), info

    # --- render queue -----------------------------------------------------------------

    def enqueue(self, items: list[dict], output: dict) -> list[Job]:
        new = []
        for it in items:
            src = Path(it["path"])
            out_dir = output.get("dir") or str(src.parent / "developed")
            vopt = output.get("video") or {}
            codec = vopt.get("codec", "h264")
            job = Job(
                id=next(self._job_ids),
                path=str(src),
                name=src.name,
                settings=it["settings"],
                output_dir=out_dir,
                file_type=video.CODECS[codec][1:] if video.is_video(src) else output.get("type", "jpg"),
                quality=int(output.get("quality", 95)),
                long_edge=output.get("long_edge") or None,
                video_codec=codec,
                video_grain=vopt.get("grain", "fast"),
            )
            new.append(job)
        with self._jobs_cv:
            self.jobs.extend(new)
            self._jobs_cv.notify()
        return new

    def cancel(self, job_id: int) -> None:
        with self._jobs_cv:
            for j in self.jobs:
                if j.id == job_id and j.state in ("queued", "running"):
                    j.state = "cancelled" if j.state == "queued" else j.state
                    j.error = "cancel requested"

    def clear_finished(self) -> None:
        with self._jobs_cv:
            self.jobs = [j for j in self.jobs if j.state in ("queued", "running")]

    def _next_job(self) -> Job:
        with self._jobs_cv:
            while True:
                for j in self.jobs:
                    if j.state == "queued":
                        j.state = "running"
                        return j
                self._jobs_cv.wait()

    def _worker(self) -> None:
        while True:
            job = self._next_job()
            try:
                self._render(job)
            except Exception as exc:  # report, keep the queue alive
                job.state = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()

    def _render(self, job: Job) -> None:
        def step(stage: str, progress: float):
            if job.error == "cancel requested":
                raise _Cancelled()
            job.stage, job.progress = stage, progress

        try:
            s = Settings.from_dict(job.settings)
            if video.is_video(job.path):
                self._render_video(job, s, step)
                return
            step("loading", 0.05)
            dec = self._decoded(job.path, half=False)
            step("metering", 0.3)
            stats = self.stats(job.path, s)
            step("developing", 0.4)
            with self.gpu:
                res = run(dec, s, long_edge=job.long_edge, stats=stats)
            step("saving", 0.9)
            stem = Path(job.path).stem
            out = Path(job.output_dir) / f"{stem}_{s.stock}.{job.file_type}"
            export.save(res.positive, out, Path(job.path), s.to_dict(), job.quality)
            job.output, job.progress, job.stage, job.state = str(out), 1.0, "done", "done"
        except _Cancelled:
            job.state, job.stage = "cancelled", "cancelled"

    def _render_video(self, job: Job, s: Settings, step) -> None:
        step("metering the clip", 0.01)
        stats = self.stats(job.path, s)
        out = video.output_path(Path(job.path), Path(job.output_dir), s.stock, job.video_codec)
        started = time.time()

        def progress(i: int, n: int):
            fps = i / max(1e-6, time.time() - started)
            step(f"frame {i}/{n} · {fps:.0f} fps", 0.02 + 0.98 * min(1.0, i / n))

        video.render(job.path, s, out, codec=job.video_codec, grain=job.video_grain, stats=stats, progress=progress, gpu_lock=self.gpu)
        job.output, job.progress, job.stage, job.state = str(out), 1.0, "done", "done"

    def info(self) -> dict:
        dev = device()
        name = "CPU"
        if dev.type == "cuda":
            import torch

            name = torch.cuda.get_device_name(0)
        return {"device": dev.type, "device_name": name}


class _Cancelled(Exception):
    pass
