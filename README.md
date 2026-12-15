# filmsim

Analog film emulation for RAW photos (Nikon NEF first): a physically inspired simulation
of exposing, developing and scanning real film stocks — Kodak Portra 400 and Cinestill
800T today, Gold 200 and HP5 next. Individual dye clouds are simulated as grain;
Cinestill gets its red halation from the missing remjet layer.

- Spec: [docs/SPEC.md](docs/SPEC.md) · Glossary: [docs/GLOSSARY.md](docs/GLOSSARY.md) · Decisions: [docs/adr/](docs/adr/)
- Status: **M0 — engine + command line.** The GUI is milestone M1.

## Setup

Requires [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is used when present; CPU works too.

```sh
uv sync
```

## Usage

```sh
uv run filmsim stocks
uv run filmsim develop photo.NEF --stock cinestill800t --inversion auto
uv run filmsim develop *.NEF --stock portra400 --ev +1 --out out/roll1 --type tiff
```

Useful options (`uv run filmsim develop -h` for all):

| Stage | Option | Meaning |
|---|---|---|
| Expose | `--ev`, `--ei` | Exposure offset in stops; rated speed (default: box speed) |
| | `--filter 85B` | Lens colour filter (85B warms daylight for tungsten film, 80A the reverse) |
| | `--auto-meter` | Re-meter frames that were badly exposed in camera |
| | `--halation`, `--highlight-boost` | Halation strength; how bright fully clipped light sources are assumed to be |
| Develop | `--push 1` | Push (+) or pull (−) processing in stops |
| Grain | `--grain true\|fast\|off`, `--seed` | Grain renderer and repeatable grain pattern |
| Scan | `--inversion fixed\|auto` | Colour: fixed = physical colour casts kept; auto = lab-style neutralising |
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
