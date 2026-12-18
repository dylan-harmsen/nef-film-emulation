"""Command line: `filmsim develop <files> --stock cinestill800t ...` (milestone M0)."""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

from . import stock as stocks
from . import video
from .decode import decode
from .export import save
from .ops import device
from .pipeline import FORMATS_LONG_EDGE_MM, Settings
from .pipeline import run as run_pipeline
from .process import ALL_FILTERS, HALATION_COLORS, SCANNERS, ScanParams


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="filmsim", description="Analog film emulation for RAW, JPG/PNG/TIFF and video.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stocks", help="list film stocks")
    app = sub.add_parser("app", help="start the desktop app (own window)")
    app.add_argument("--port", type=int, default=None)
    gui = sub.add_parser("gui", help="start the graphical app in your web browser")
    gui.add_argument("--port", type=int, default=8765)
    gui.add_argument("--no-browser", action="store_true")

    d = sub.add_parser("develop", help="develop one or more files")
    d.add_argument("inputs", nargs="+", type=Path)
    d.add_argument("--stock", default="portra400", choices=stocks.available())
    d.add_argument("--format", dest="film_format", default="35mm", choices=list(FORMATS_LONG_EDGE_MM))
    d.add_argument("--engine", default="physical", choices=["physical", "spectral"],
                   help="physical (mode B, fitted matrices) or spectral (mode C, per-pixel spectra)")
    g = d.add_argument_group("expose")
    g.add_argument("--ev", type=float, default=0.0, help="exposure offset in stops")
    g.add_argument("--ei", type=float, default=None, help="rated speed (default: box speed)")
    g.add_argument("--filter", dest="lens_filter", default="none", choices=ALL_FILTERS,
                   help="colour film: 85B/80A etc. (colour conversion); B&W film: yellow/orange/red/green (contrast)")
    g.add_argument("--auto-meter", action="store_true")
    g.add_argument("--highlight-boost", type=float, default=12.0, help="how much brighter than the sensor clip light sources are assumed to be")
    g.add_argument("--halation", type=float, default=1.0, help="halation strength multiplier")
    g.add_argument("--halation-size", type=float, default=1.0, help="halation radius multiplier")
    g.add_argument("--halation-threshold", type=float, default=0.0, help="only light this many stops over grey causes halation (0 = all)")
    g.add_argument("--halation-color", default="stock", choices=list(HALATION_COLORS),
                   help="which layers the reflected light re-exposes: stock, red, orange, yellow, white (physical); pink, green, blue (creative)")
    g.add_argument("--halation-layers", type=float, nargs=3, metavar=("R", "G", "B"), default=None,
                   help="custom per-layer halation weights 0..1 (implies --halation-color custom)")
    g.add_argument("--bloom", type=float, default=1.0)
    g = d.add_argument_group("develop")
    g.add_argument("--push", type=float, default=0.0, help="push (+) / pull (-) in stops")
    g = d.add_argument_group("grain")
    g.add_argument("--grain", default=None, choices=["true", "fast", "off"], help="default: true for photos, fast for video")
    g.add_argument("--seed", type=int, default=1)
    g = d.add_argument_group("scan")
    g.add_argument("--scanner", default="neutral", choices=list(SCANNERS), help="lab scanner look")
    g.add_argument("--inversion", default="auto", choices=["fixed", "auto"],
                   help="auto = lab-style neutral colour (default); fixed = keep the film's physical cast")
    g.add_argument("--no-auto-exposure", action="store_true", help="keep the negative's density as-is instead of normalising brightness like a lab")
    g.add_argument("--scan-ev", type=float, default=0.0)
    g.add_argument("--wb", type=float, default=6504.0, help="light colour (K) to neutralise in the scan")
    g.add_argument("--tint", type=float, default=0.0)
    g.add_argument("--contrast", type=float, default=1.0)
    g.add_argument("--saturation", type=float, default=1.0)
    g = d.add_argument_group("output")
    g.add_argument("--out", type=Path, default=Path("out"))
    g.add_argument("--type", default="jpg", choices=["jpg", "tiff", "png"])
    g.add_argument("--quality", type=int, default=95)
    g.add_argument("--size", type=int, default=None, help="long edge in px (default: full resolution)")
    g.add_argument("--negative", action="store_true", help="also save the negative")
    g.add_argument("--gate-weave", type=float, default=0.0,
                   help="video: frame jitter as film moves through the gate; 1 = a typical Super 8 camera (scaled by --format)")
    g.add_argument("--flicker", type=float, default=0.0, help="video: frame-to-frame brightness jitter; 1 = a typical Super 8 camera")
    g.add_argument("--fps", dest="video_fps", type=float, default=0.0,
                   help="video: film camera frame rate, e.g. 18 or 24 (Super 8), 16 (Regular 8); 0 = keep the source's")
    g.add_argument("--video-codec", default="h264", choices=["h264", "prores"], help="video: H.264 .mp4 or ProRes 422 HQ .mov")
    return p


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = _parser().parse_args(argv)
    if args.cmd == "app":
        from .app import main as app_main

        return app_main(["--port", str(args.port)] if args.port else [])
    if args.cmd == "gui":
        from .server import serve

        serve(port=args.port, open_browser=not args.no_browser)
        return 0
    if args.cmd == "stocks":
        for sid in stocks.available():
            st = stocks.load(sid)
            print(f"{sid:16} {st.name} (ISO {st.box_speed:g}, {st.balance_kelvin:g} K) - {st.notes}")
        return 0

    settings = Settings(
        stock=args.stock,
        film_format=args.film_format,
        engine=args.engine,
        exposure_ev=args.ev,
        ei=args.ei,
        lens_filter=args.lens_filter,
        auto_meter=args.auto_meter,
        highlight_boost=args.highlight_boost,
        halation=args.halation,
        halation_size=args.halation_size,
        halation_threshold=args.halation_threshold,
        halation_color="custom" if args.halation_layers else args.halation_color,
        halation_layers=list(args.halation_layers) if args.halation_layers else None,
        bloom=args.bloom,
        push=args.push,
        grain=args.grain or "true",
        seed=args.seed,
        gate_weave=args.gate_weave,
        flicker=args.flicker,
        video_fps=args.video_fps,
        scan=ScanParams(
            scanner=args.scanner,
            inversion=args.inversion,
            auto_exposure=not args.no_auto_exposure,
            exposure_ev=args.scan_ev,
            wb_kelvin=args.wb,
            tint=args.tint,
            contrast=args.contrast,
            saturation=args.saturation,
        ),
    )
    print(f"device: {device()}")
    for src in args.inputs:
        t0 = time.perf_counter()
        if video.is_video(src):
            out = video.output_path(src, args.out, args.stock, args.video_codec)

            def progress(i, n, src=src):
                if i % 25 == 0 or i == n:
                    print(f"\r  {src.name}: frame {i}/{n}", end="", flush=True)

            video.render(src, settings, out, codec=args.video_codec, grain=args.grain or "fast", progress=progress)
            print(f"\n{src.name} -> {out}  ({time.perf_counter() - t0:.1f}s)")
            continue
        dec = decode(src, half_size=bool(args.size and args.size <= 3000))
        for note in dec.notes:
            print(f"  note: {note}")
        t_dec = time.perf_counter() - t0
        res = run_pipeline(dec, settings, long_edge=args.size, want_negative=args.negative)
        stem = f"{src.stem}_{args.stock}"
        out = save(res.positive, args.out / f"{stem}.{args.type}", src, settings.to_dict(), args.quality)
        if res.negative is not None:
            save(res.negative, args.out / f"{stem}_negative.{args.type}", src, settings.to_dict(), args.quality)
        timings = " ".join(f"{k}={v:.2f}s" for k, v in res.timings.items())
        print(f"{src.name} -> {out}  (decode={t_dec:.2f}s {timings})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
