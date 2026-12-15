# filmsim

Analog film emulation for RAW photos (Nikon NEF first): a physically inspired simulation
of exposing, developing and scanning real film stocks — Kodak Portra 400 and Cinestill
800T, Kodak Gold 200 and Ilford HP5 Plus. Individual dye clouds (colour) and opaque
silver grains (B&W) are simulated as grain; Cinestill gets its red halation from the
missing remjet layer.

- Spec: [docs/SPEC.md](docs/SPEC.md) · Glossary: [docs/GLOSSARY.md](docs/GLOSSARY.md) · Decisions: [docs/adr/](docs/adr/)
- Status: **M1.5 — four stocks, scanner presets, JPG/PNG/TIFF input.** Next: a `.exe` (M1.6), then video (M2).

## Setup

Requires [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is used when present; CPU works too.

```sh
uv sync
cd ui && npm install && npm run build && cd ..   # GUI only; needs Node 20+
```

## GUI

```sh
uv run filmsim gui            # opens http://127.0.0.1:8765 in your browser
```

Open a folder of NEFs (or JPG/PNG/TIFF), pick a stock and work through **Expose → Develop →
Grain → Scan** on the right. Each frame's settings are saved next to it as
`<file>.film.json`, so you can close and come back. Export renders at full resolution with
true per-grain simulation in the background (queue at the top right); output goes to a
`developed/` folder beside the originals unless you choose another.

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

The server only listens on 127.0.0.1 and requires a per-launch token, so other
machines and web pages can't reach it. For UI development run `npm run dev` in `ui/`
alongside `FILMSIM_TOKEN=dev uv run filmsim gui --no-browser`.

## Command line

```sh
uv run filmsim stocks
uv run filmsim develop photo.NEF --stock cinestill800t --inversion auto
uv run filmsim develop *.NEF --stock portra400 --ev +1 --out out/roll1 --type tiff
uv run filmsim develop photo.NEF --stock hp5 --filter red --push 2 --ei 1600 --scanner noritsu
```

Useful options (`uv run filmsim develop -h` for all):

| Stage | Option | Meaning |
|---|---|---|
| Expose | `--ev`, `--ei` | Exposure offset in stops; rated speed (default: box speed) |
| | `--filter 85B` | Lens filter: colour film 85B/80A etc. (85B warms daylight for tungsten film); B&W film `yellow`/`orange`/`red`/`green` |
| | `--auto-meter` | Re-meter frames that were badly exposed in camera |
| | `--halation`, `--highlight-boost` | Halation strength; how bright fully clipped light sources are assumed to be |
| Develop | `--push 1` | Push (+) or pull (−) processing in stops |
| Grain | `--grain true\|fast\|off`, `--seed` | Grain renderer and repeatable grain pattern |
| Scan | `--scanner neutral\|frontier\|noritsu` | Lab scanner look |
| | `--inversion fixed\|auto` | Colour: fixed = physical colour casts kept; auto = lab-style neutralising |
| | `--no-auto-exposure` | Keep the negative's density instead of normalising brightness like a lab |
| | `--wb`, `--tint`, `--contrast`, `--saturation`, `--scan-ev` | Scanner corrections |
| Output | `--type jpg\|tiff\|png`, `--size`, `--negative` | Format, long edge in px, also save the negative |

The camera's white balance is deliberately ignored (ADR-0004): tungsten film in daylight
comes out blue, as it does on real film. Use `--inversion auto`, `--wb` or `--filter`
to correct it the way a lab or film shooter would.

## Tests

```sh
uv run pytest
```

Golden-image tests use the personal sample NEFs in `samples/` (git-ignored) and are
skipped without them. Regenerate after an intended look change with
`FILMSIM_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py`.
