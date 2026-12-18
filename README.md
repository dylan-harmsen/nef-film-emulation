# filmsim

Analog film emulation for RAW photos (Nikon NEF first): a physically inspired simulation
of exposing, developing and scanning real film stocks — Kodak Portra 400 and Cinestill
800T, Kodak Gold 200 and Ilford HP5 Plus. Individual dye clouds (colour) and opaque
silver grains (B&W) are simulated as grain; Cinestill gets its red halation from the
missing remjet layer.

- Spec: [docs/SPEC.md](docs/SPEC.md) · Glossary: [docs/GLOSSARY.md](docs/GLOSSARY.md) · Decisions: [docs/adr/](docs/adr/)
- Status: **M3 — spectral engine.** v1 complete. Next candidate: film borders.

## Setup

Requires [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is used when present; CPU works too.

```sh
uv sync
cd ui && npm install && npm run build && cd ..   # GUI only; needs Node 20+
```

## GUI

```sh
uv run filmsim app            # desktop window
uv run filmsim gui            # or: in your browser at http://127.0.0.1:8765
```

Open a folder of NEFs (or JPG/PNG/TIFF, or MOV/MP4 videos), pick a stock and work through **Expose → Develop →
Grain → Scan** on the right. Each frame's settings are saved next to it as
`<file>.film.json`, so you can close and come back. Export renders at full resolution with
true per-grain simulation in the background (queue at the top right); output goes to a
`developed/` folder beside the originals unless you choose another.

**Engine** (under Film): *Physical* (mode B) maps colours to film layers with matrices
fitted to each stock's spectral sensitivities. *Spectral* (mode C) turns every pixel
into a light spectrum under the scene's light, passes it through the lens filter and
the film's layers, and scans spectral dyes through the scanner's colour bands. The two
agree on everyday colours; they differ on saturated and narrow-band light (stage LEDs,
neon), where mode C follows the film's real spectral response. Mode C can only
reconstruct spectra from the camera's three channels, so it picks the smoothest
spectrum that matches each colour.

| Key | Action |
|---|---|
| Space (hold) | Before: the camera's own rendering |
| ← → | Previous / next frame |
| Ctrl+A, click/Shift-click in the strip | Select frames; edits then apply to all of them |
| Ctrl+C / Ctrl+V | Copy / paste settings between frames |
| N | Negative view |
| L | Loupe: 100 % crop with true grain (click the image to aim) |
| B | Before/after split |
| G | Light table (grid of the whole roll) |
| D | Develop (export) the selected frames |
| , / . | Video: previous / next frame (or drag the timeline under the picture) |

The server only listens on 127.0.0.1 and requires a per-launch token, so other
machines and web pages can't reach it. For UI development run `npm run dev` in `ui/`
alongside `FILMSIM_TOKEN=dev uv run filmsim gui --no-browser`.

## Desktop app (.exe)

```sh
uv run --group package python packaging/build.py
```

Builds the UI, freezes everything with PyInstaller and runs the result's self-test.
The app lands in `dist/filmsim/` (several GB, mostly PyTorch's CUDA libraries); start
`dist/filmsim/filmsim.exe`, or pin it to the taskbar / Start. Copy the whole folder, not
just the `.exe`. It needs the Microsoft Edge WebView2 runtime (part of Windows 11) and,
for speed, an NVIDIA GPU; without one it runs on the CPU. Logs go to
`%LOCALAPPDATA%\filmsim\filmsim.log`. `filmsim.exe --self-test report.json` checks
the engine, GPU and server without opening a window.

## Video

Videos (MOV, MP4, MKV, …) show up next to photos. Pick the preview frame on the
timeline; the whole clip is developed with the same settings, exposure and colour are
measured over the whole clip (no flicker), and grain is fresh every frame. Output keeps
the resolution, frame rate and audio: H.264 MP4 (camera PCM audio becomes AAC) or ProRes
422 HQ MOV. 1080p60 develops at roughly 15 fps on an RTX 3060 Ti.

For a home-movie look, pick **Super 8** (or 16mm) under Film, then under **Motion**:
- **Frame rate** 18 or 24 fps (Super 8), 16 fps (Regular 8): each frame averages the
  video frames during the camera's 180° shutter opening, so motion blurs and stutters
  like film. Playback speed and sound stay the same.
- **Gate weave**: the frame wanders and jumps the way film does in a camera gate.
- **Flicker**: brightness jitters from frame to frame, like a small camera's motor.

```sh
uv run filmsim develop clip.MOV --stock cinestill800t --video-codec prores
uv run filmsim develop clip.MOV --stock portra400 --format super8 --fps 18 --gate-weave 1 --flicker 1
```

## Command line

```sh
uv run filmsim stocks
uv run filmsim develop photo.NEF --stock cinestill800t --inversion auto
uv run filmsim develop *.NEF --stock portra400 --ev +1 --out out/roll1 --type tiff
uv run filmsim develop photo.NEF --stock hp5 --filter red --push 2 --ei 1600 --scanner noritsu
uv run filmsim develop stage.NEF --stock cinestill800t --engine spectral
```

Useful options (`uv run filmsim develop -h` for all):

| Stage | Option | Meaning |
|---|---|---|
| Film | `--engine physical\|spectral` | Mode B (fitted matrices, default) or mode C (per-pixel spectra) |
| Expose | `--ev`, `--ei` | Exposure offset in stops; rated speed (default: box speed) |
| | `--filter 85B` | Lens filter: colour film 85B/80A etc. (85B warms daylight for tungsten film); B&W film `yellow`/`orange`/`red`/`green` |
| | `--auto-meter` | Re-meter frames that were badly exposed in camera |
| | `--halation`, `--highlight-boost` | Halation strength; how bright fully clipped light sources are assumed to be |
| | `--halation-size`, `--halation-threshold` | Halo radius multiplier; only light this many stops over grey glows (0 = all) |
| | `--halation-color red\|orange\|yellow\|white\|pink\|green\|blue`, `--halation-layers R G B` | Which layers the halo re-exposes: a preset, or custom weights 0–1 |
| Develop | `--push 1` | Push (+) or pull (−) processing in stops |
| Grain | `--grain true\|fast\|off`, `--seed` | Grain renderer (default: true for photos, fast for video) and repeatable grain pattern |
| Scan | `--scanner neutral\|frontier\|noritsu` | Lab scanner look |
| | `--inversion auto\|fixed` | Colour: auto (default) = lab-style neutralising with the lab's per-film colour; fixed = physical colour casts kept |
| | `--no-auto-exposure` | Keep the negative's density instead of normalising brightness like a lab |
| | `--wb`, `--tint`, `--contrast`, `--saturation`, `--scan-ev` | Scanner corrections |
| Output | `--type jpg\|tiff\|png`, `--size`, `--negative` | Format, long edge in px, also save the negative |
| | `--video-codec h264\|prores` | Video output: H.264 `.mp4` or ProRes 422 HQ `.mov` |
| | `--gate-weave 1` | Video: frame jitter from film moving through the gate; 1 = a typical Super 8 camera, scaled by `--format` |
| | `--flicker 1` | Video: frame-to-frame brightness jitter; 1 = a typical Super 8 camera |
| | `--fps 18` | Video: film camera frame rate (24/18 Super 8, 16 Regular 8), with 180° shutter motion blur |

The camera's white balance is deliberately ignored (ADR-0004): on the negative, tungsten
film in daylight is blue, as on real film. The default lab-style scan (`--inversion auto`)
corrects most of that like a lab would; use `--inversion fixed` to see the film's raw
cast, or `--wb` / `--filter` to correct it yourself.

## Tests

```sh
uv run pytest
```

Golden-image tests use the personal sample NEFs in `samples/` (git-ignored) and are
skipped without them. Regenerate after an intended look change with
`FILMSIM_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py`.
