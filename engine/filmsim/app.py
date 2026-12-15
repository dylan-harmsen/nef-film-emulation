"""Desktop app (M1.6): the local server plus a native window (pywebview, WebView2).

Run from source with `uv run filmsim app`; the packaged `filmsim.exe` starts here too.
`--self-test REPORT.json` checks the engine, GPU and server without opening a window
(used to verify a fresh build).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser

from . import paths

PREFERRED_PORT = 47651  # fixed, so the window's saved state (last folder) survives restarts
log = logging.getLogger("filmsim")


def _setup_logging() -> None:
    """A windowed .exe has no console (sys.stdout is None), which breaks print and
    uvicorn's log setup. Send everything to a log file in that case."""
    log_path = paths.data_dir() / "filmsim.log"
    if sys.stdout is None or sys.stderr is None:
        f = open(log_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives for the process
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stderr)],
    )


def _free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("no free port")


def _start_server(port: int):
    import uvicorn

    from . import server

    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning", log_config=None))
    t = threading.Thread(target=srv.run, daemon=True, name="http")
    t.start()
    deadline = time.time() + 30
    while not srv.started:
        if not t.is_alive() or time.time() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    threading.Thread(target=server.room, daemon=True, name="warmup").start()  # CUDA init in the background
    return srv, server


def _pending_renders(server) -> int:
    if server.darkroom is None:
        return 0
    return sum(j.state in ("queued", "running") for j in server.darkroom.jobs)


def run_window(port: int | None = None) -> int:
    srv, server = _start_server(port or _free_port(PREFERRED_PORT))
    url = f"http://127.0.0.1:{srv.config.port}/"
    log.info("server on %s", url)
    try:
        import webview
    except ImportError:
        webview = None
    if webview is None:
        log.warning("pywebview not available, opening the browser instead")
        webbrowser.open(url)
        srv_thread_wait(srv)
        return 0

    window = webview.create_window(
        "filmsim", url, width=1600, height=1000, min_size=(1100, 700), background_color="#141414", text_select=False
    )

    def on_closing():
        n = _pending_renders(server)
        if n and not window.create_confirmation_dialog("filmsim", f"{n} render{'s are' if n > 1 else ' is'} still running. Quit anyway?"):
            return False  # keep the window open
        return True

    window.events.closing += on_closing
    try:
        webview.start(private_mode=False, storage_path=str(paths.data_dir() / "webview"))
    except Exception:  # no WebView2 runtime etc.: fall back to the browser
        log.exception("app window failed, opening the browser instead")
        webbrowser.open(url)
        srv_thread_wait(srv)
    srv.should_exit = True
    return 0


def srv_thread_wait(srv) -> None:
    try:
        while not srv.should_exit:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


def self_test(report_path: str, sample: str | None = None) -> int:
    """Engine, GPU and HTTP checks without a window; writes a JSON report."""
    report: dict = {"frozen": paths.frozen(), "ui_dist": str(paths.ui_dist()), "ok": False}
    try:
        import numpy as np
        import torch

        from . import stock as stocks
        from .decode import D65_WHITE, Decoded, decode
        from .pipeline import Settings, run
        from .spectral import SRGB_TO_XYZ

        report["torch"] = torch.__version__
        report["cuda"] = torch.cuda.is_available()
        report["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        report["ui_built"] = (paths.ui_dist() / "index.html").exists()

        rgb = np.random.default_rng(0).uniform(0.02, 0.6, (3, 300, 450)).astype(np.float32)
        xyz = np.einsum("ij,jhw->ihw", SRGB_TO_XYZ.astype(np.float32), rgb)
        dec = Decoded(xyz=xyz, clipped=np.zeros((3, 300, 450), np.uint8), is_raw=True, source=None, scene_white_xyz=D65_WHITE / D65_WHITE[1])  # type: ignore[arg-type]
        report["stocks"] = {}
        for sid in stocks.available():
            t = time.perf_counter()
            img = run(dec, Settings(stock=sid, grain="true")).positive
            report["stocks"][sid] = {"mean": round(float(img.mean()), 4), "ms": round((time.perf_counter() - t) * 1000)}
            t = time.perf_counter()
            img = run(dec, Settings(stock=sid, grain="fast", engine="spectral")).positive
            report["stocks"][sid]["spectral_mean"] = round(float(img.mean()), 4)
            report["stocks"][sid]["spectral_ms"] = round((time.perf_counter() - t) * 1000)
        # Video: the bundled ffmpeg can decode, and encode H.264 with audio.
        import subprocess
        import tempfile
        from pathlib import Path

        from . import video

        with tempfile.TemporaryDirectory() as tmp:
            clip, out = Path(tmp) / "clip.mov", Path(tmp) / "out.mp4"
            subprocess.run(
                [video.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25", "-f", "lavfi",
                 "-i", "sine=frequency=440", "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(clip)],
                check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )  # fmt: skip
            t = time.perf_counter()
            video.render(clip, Settings(stock="cinestill800t"), out)
            info = video.probe(out)
            report["video"] = {"frames": info.frames, "audio": info.audio_codec, "ms": round((time.perf_counter() - t) * 1000)}
        if sample:
            t = time.perf_counter()
            img = run(decode(sample, half_size=True), Settings(stock="cinestill800t"), long_edge=1200).positive
            report["sample"] = {"shape": list(img.shape), "mean": round(float(img.mean()), 4), "ms": round((time.perf_counter() - t) * 1000)}

        srv, server = _start_server(_free_port(0))
        req = urllib.request.Request(f"http://127.0.0.1:{srv.config.port}/api/info", headers={"X-Filmsim-Token": server.TOKEN})
        with urllib.request.urlopen(req, timeout=60) as r:
            info = json.load(r)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.config.port}/", timeout=30) as r:
            report["index_has_token"] = server.TOKEN in r.read().decode("utf-8")
        report["api_stocks"] = [s["id"] for s in info["stocks"]]
        srv.should_exit = True
        report["ok"] = bool(
            report["ui_built"]
            and report["index_has_token"]
            and len(report["api_stocks"]) == len(report["stocks"])
            and report["video"]["frames"] == 25
            and report["video"]["audio"] == "aac"
        )
    except Exception:
        report["error"] = traceback.format_exc()
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    _setup_logging()
    p = argparse.ArgumentParser(prog="filmsim-app")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--self-test", metavar="REPORT", default=None)
    p.add_argument("--sample", default=None, help="with --self-test: also develop this file")
    args, _ = p.parse_known_args(argv)
    log.info("filmsim app starting (frozen=%s, pid=%s)", paths.frozen(), os.getpid())
    if args.self_test:
        return self_test(args.self_test, args.sample)
    return run_window(args.port)


if __name__ == "__main__":
    sys.exit(main())
