# filmsim — Specification

A local application that takes a RAW photo (primarily Nikon NEF), runs it through a
simulation of the analog film process — **Expose → Develop → Scan** — for a chosen film
stock, and exports the result. Inspired by AaronFilm's idea of simulating how light
exposes film, how each grain develops, and how a scanner reads the negative.

Terms used here are defined in [GLOSSARY.md](GLOSSARY.md). Major decisions are recorded
in [adr/](adr/).

## 1. Scope

| Area | Decision |
|---|---|
| Users | Single user (the author), one Windows 11 machine with an RTX 3060 Ti (8 GB). No installer, licensing or multi-hardware support. |
| Platform | Python engine + React UI in a browser on localhost; later wrapped in pywebview and packaged as `.exe` with PyInstaller (ADR-0001). |
| Compute | CUDA via PyTorch. Everything also runs on CPU (slower), so the app never fails for lack of a GPU. |
| Inputs | RAW via LibRaw/rawpy (NEF primary; DNG/CR3/ARW etc. come free). JPG/PNG supported with a "limited dynamic range" notice. Video (MP4/MOV) in M2. |
| Outputs | JPEG (quality setting), 16-bit TIFF, PNG. sRGB by default; TIFF optionally Display P3 / Adobe RGB with embedded ICC. EXIF copied from source; film settings added to metadata. |
| Stocks | M0: Kodak Portra 400, Cinestill 800T. M1.5: Kodak Gold 200, Ilford HP5 Plus. Stocks are data files; adding one is not a code change. |
| Formats | Super 8, 16mm cine, 110, half frame, 35mm (default), 120 6×4.5, 6×6, 6×7. Format sets physical frame size → grain and halation scale (no crop). |

Reference camera: Nikon D3400 (6000×4000, APS-C). All 264 NEFs on the machine are from it.

### Out of scope for v1 (parked)
Lens emulation (vignetting, softness), light leaks, dust & scratches, film borders /
edge print (first candidate after v1), RA-4 print stage.

## 2. Engine modes

- **Mode B — physically inspired (default, M0).** Per-layer 3×3 spectral response,
  per-layer characteristic curves, halation in exposure space, stochastic grain,
  dye negative, scanner inversion.
- **Mode C — fully spectral (M3).** Same stages; exposure and scan are carried per
  wavelength. Camera RGB → XYZ (LibRaw matrix) → linear Rec.2020 relative to the scene
  white → a smooth reflectance spectrum via Jakob & Hanika (2019) sigmoid-polynomial
  upsampling, lit by a blackbody at the scene white's correlated colour temperature
  (McCamy), passed through the lens filter's spectral transmission and integrated
  against each layer's sensitivity. On the scan side, layer densities scale spectral
  dye densities plus the base/orange mask; the scanner integrates the transmitted
  light over narrow red/green/blue bands. The light table shows that spectrum under
  D65. The UI states that C's realism is bounded by spectrum reconstruction from 3
  channels (narrow-band light — LEDs, neon — is approximated by the smoothest
  spectrum with the same colour).

  *Implementation.* Both spectral steps are fixed functions of three numbers, so they
  are precomputed as lookup tables and applied per pixel on the GPU:
  - Upsampling: three 48×48 coefficient tables per scene temperature (indexed by the
    brightest channel and the other two relative to it), fitted by Levenberg–Marquardt
    in CIELAB (~0.5 s, cached; 50 K steps). Exposure tables (layer exposure per unit
    brightness) are derived per stock, filter and temperature and sampled bilinearly.
  - Scan: a 41³ table over layer densities −0.5…4.5 holds the scanner's channel
    densities and the light-table colour.
  - Dye spectra are built from the stock's crosstalk matrix: each dye is a main
    absorption lobe plus side absorptions sized so the scanner reads the datasheet
    crosstalk; the base/mask reads the datasheet minimum densities. A finite band
    reads a dense dye lower than its peak, so each channel is recalibrated along the
    neutral axis to read exactly the datasheet density; off-neutral colours keep the
    spectral interactions.
  - Halation, bloom, development, grain and scanner tone are shared with mode B.
    B&W film uses the spectral exposure (panchromatic sensitivity, contrast filters
    as spectra) and mode B's scan (one silver channel).
  - Cost: a few milliseconds per preview; ~0.25 s extra at 24 MP.

Both modes read the **same stock files** (ADR-0002). The stock's spectral data is the
source of truth; mode B derives its matrices from it by fitting.

## 3. Pipeline (mode B)

All internal data is scene-linear floating point.

### 3.1 Decode
- RAW: rawpy, linear 16-bit, no auto-brightening, camera matrix → XYZ (D65).
  **The camera's as-shot white balance is ignored** (ADR-0004): sensor data is
  converted with the camera's daylight calibration, so the image represents the light
  that reached the sensor. Orientation from the file is applied.
- Normalisation: scale so that a camera-metered middle grey maps to scene-linear
  0.18 (the camera's metering is trusted; see 3.2). Clipped highlights are flagged.
- **Highlight reconstruction:** per camera channel. Where only some channels clipped,
  the colour of the unclipped glow around the area and the unclipped channels' values
  give the clipped channels' true level (a blue beam stays blue). Where every channel
  clipped (the light source itself), brightness is unknown: it is multiplied by the
  **light source brightness** (default ×12), because real light sources are far brighter
  than the sensor clip and halation/bloom depend on that headroom.
- JPG/PNG/TIFF: inverse sRGB transfer → linear → XYZ, EXIF orientation applied,
  embedded non-sRGB ICC profiles (Display P3, Adobe RGB) converted to sRGB, 16-bit TIFF
  and 16-bit greyscale PNG kept at full depth. The camera's JPEG tone curve is ~15–20 %
  more contrasty than sRGB through the mid-tones (measured on the D3400's embedded
  JPEGs), so that much is undone around grey before exposing. Highlight reconstruction
  runs as for RAW. White balance is baked in by the camera; dynamic range is limited.
  The UI says so.
- Preview decode uses half-size demosaic, cached per file.

### 3.2 Expose
Controls: **exposure offset** (stops relative to meter), **rated speed / EI**,
**lens filter**, **auto-meter** toggle, **highlight extension**.

- Lens filters: colour stocks get colour-conversion filters (85B … 80A), modelled as
  mired shifts. B&W stocks get contrast filters (yellow K2, orange, red 25, green X1)
  with spectral transmission curves: the layer matrix is refitted with
  `sensitivity × transmission`, and the meter compensates the filter factor.

- Film exposure `H = scene_linear × 2^ev × filter_transmission` with metered grey
  landing at log₁₀H = log₁₀(10 / EI). Shooting a stock above its box speed (e.g.
  800T at EI 1600) under-exposes it by the difference — pair with push processing.
- Auto-meter: centre-weighted average of log luminance re-anchored to grey, for NEFs
  that were badly exposed in-camera.
- Layer exposures: `E_layer = M_stock · XYZ` where `M_stock` (3×3) is the
  least-squares fit of the stock's spectral sensitivities over a set of smooth
  reflectance spectra lit by a reference daylight (ADR-0002). Layers are balanced for
  the stock's illuminant (D55 for daylight stocks, 3200 K for 800T), so 800T in daylight
  renders blue unless an 85-series filter is used or the scan corrects it.
- **Halation** (exposure space, before the curve): light passing through the emulsion
  reflects off the base back into the red-sensitive (bottom) layer most strongly.
  `E_l += k_l · (PSF_halation ∗ E_src)`, where the PSF radius comes from base thickness
  in mm (scaled by format) and `k_l` per layer comes from the stock (strong for
  Cinestill — no remjet; weak for Portra/Gold — anti-halation layer; ~0 for HP5).
  User controls (Halation panel):
  - *Amount* (0–500 %) scales the stock's strength.
  - *Size* (×0.25–×4) scales the PSF radii.
  - *Threshold* (creative, 0–6 stops): only light above `0.18·(2^t − 1)` feeds the halo,
    so it stays around light sources and off bright walls and skies (0 = all light).
  - *Colour*: which layers the reflected light re-exposes. Light returns from the base
    and reaches the red layer first, so red → orange → yellow → white are physical
    (thinner or missing filter layers); pink, green and blue are creative; custom sets
    per-layer weights. Presets are scaled by the stock's strongest layer. B&W film has
    one layer and ignores the colour.
- **Bloom**: a subtle, smaller PSF for scattering within the emulsion, all layers.

### 3.3 Develop
Controls: **push/pull** (−2…+3 stops), with the equivalent development time shown.

- Each layer has a parametric characteristic curve fitted to the datasheet:
  `D(logH)` with D-min (base + fog), toe, straight-line gamma, shoulder, D-max.
- Push/pull modifies gamma, fog and toe position per the stock's push parameters
  (taken from datasheet development-time curves where published).
- Interlayer (DIR coupler) effects: a density-domain matrix that raises colour
  saturation, from the stock file.
- Output: mean density per layer (dye or silver).

### 3.4 Grain
Two renderers producing the same statistics (ADR-0003):

- **True grain** (final render, grain loupe): grain-level Monte Carlo. Each pixel
  draws the number of grains that land in it (Poisson, mean from local density) from a
  hash of (absolute pixel position, layer, population, frame seed), so grain is
  repeatable and a loupe crop matches the full render exactly.
  - Colour stocks: **dye clouds** — each developed crystal is a soft Gaussian dye
    blob; density is the sum of clouds (shot-noise field). Two populations (large
    "fast" clouds dominating low densities, small "slow" clouds).
  - B&W stocks: **silver grains** — opaque discs, Boolean model (Newson et al. 2017);
    density = −log₁₀(1 − covered fraction).
  - Pure PyTorch; runs on CUDA or CPU.
- **Fast grain** (live preview, video): the same model with Gaussian counts from the
  GPU random generator (statistically equivalent, not crop-consistent).
- Grain amplitude is calibrated so RMS granularity at a 48 µm aperture matches the
  stock's target value. Grain size is in µm, so the format (35mm vs 120) changes
  how grainy the picture looks.
- Each frame stores a **grain seed**; "re-roll grain" changes it.

### 3.5 Scan
Controls: **scanner** (Neutral, Frontier-ish, Noritsu-ish presets — taste, not
physics), **colour** (Lab auto — default / As film), **auto exposure** (on by default), **white balance**
(temperature, tint), **contrast**, **saturation**, **black point**.

- The scanner's optics blur transmitted light (not density) before inversion; this
  matters where single silver grains are resolved.
- Scanner presets: contrast and saturation factors, a hue matrix (rows sum to 1, so
  greys stay grey), shadow/highlight tints, white point and a shadow-only black lift.
  Frontier-ish: punchier, cyan-leaning greens and skies, cool-green shadows, warm
  highlights. Noritsu-ish: neutral-warm, softer contrast, later highlight roll-off,
  slightly matte blacks.

- Scanner channel densities = dye crosstalk matrix · layer densities + base (orange
  mask for colour negative).
- Inversion: per-channel `positive = 0.18 · 10^((D − D_ref)/γ_c)`. `D_ref` is the
  stock's metered grey at the chosen push; `γ_c` is the stock's *unpushed* channel
  slope × `SCAN_GAMMA / mean layer gamma` (0.62), as a scanner with one standard
  conversion for all film of a kind: channels stay in step at grey, but a contrastier
  stock or a pushed roll scans contrastier. Base fog is removed as the black point.
- Colour:
  - Fixed: the film's colour cast is kept (tungsten film in daylight stays blue).
  - Auto (lab-style): per-channel black points, and most (85 %) of the scene light's
    cast removed. The light's colour comes from the camera's own auto white balance
    estimate, pushed through the simulation as a grey card — so scene colours (an
    orange wall) are not mistaken for a cast. The auto black point is capped at 0.3 ×
    the channel median so a flat or foggy frame isn't stretched into grain.
  - Lab film terms (auto only): labs set a colour balance and density per film type, so
    each stock file can give `lab_warmth_mired`, `lab_tint` and `lab_exposure_ev`
    (Portra warm-yellow and bright, Gold yellow-golden, Cinestill a cool cyan-green
    residue). A look, not physics.
- Every scanner preset lifts the deepest blacks slightly (lab scans don't crush black);
  B&W gets less of the lift (silver scans keep deeper blacks).
- Auto exposure (independent of colour): centre-weighted log-mean brightness normalised
  like a lab scan, held back when it would push the frame's bright areas far past the
  scanner white point.
- Tone: blend of per-channel and hue-preserving tone mapping, so bright coloured lights
  keep their colour, with a gentle roll-off to white.
- Then white balance, tone curve, output colour space encoding.
- B&W stocks scan to greyscale: colour, white balance, tint and saturation don't apply
  (hidden in the UI); scanner presets change contrast, white point and black lift only.

### 3.6 Output
Encode to the target colour space, 8-bit (JPEG/PNG) or 16-bit (TIFF/PNG). Metadata:
source EXIF + `filmsim` stock, EI, push, scanner and grain seed.

## 4. Film stock data

One TOML file per stock in `engine/filmsim/stocks/`. Contains:
identity (name, maker, type colour-negative/BW, box speed, balance illuminant),
per-layer spectral sensitivity (Gaussian-mixture fit to datasheet curves),
per-layer characteristic curve parameters, push/pull parameters, dye crosstalk and
base densities, interlayer matrix, grain (cloud/grain size µm, size spread, target RMS
granularity), halation and bloom parameters, base thickness.

Initial values are **approximations digitised from published datasheets**
(Kodak E-4050 Portra 400, E-7022 Gold 200, Vision3 5219 for Cinestill 800T minus remjet,
Ilford HP5 Plus). Where datasheets don't publish a value (e.g. RMS granularity for
Portra), the value is estimated and marked `# estimated` in the file. Tuning against
real scans happens later, if scans become available.

## 5. Application

### 5.1 Workflow
- Single file or batch, the user's choice. Batch = several files sharing a stock and
  development; exposure and scan can be tweaked per frame.
- Settings are **non-destructive**, stored in a sidecar `<file>.film.json` next to the
  source. Sources are never modified.
- Copy/paste settings between frames.

### 5.2 GUI (M1)
Editor-style layout with darkroom touches:
file strip / light table grid; large preview with zoom & pan; Expose / Develop / Scan
panels; histogram; before/after split slider; negative/positive toggle; grain loupe
(100 % crop with true grain, rendered on demand); development animation while a full
render runs; render queue with progress; dark theme; keyboard shortcuts (space =
before/after, arrows = prev/next frame).

### 5.3 Preview vs render
- Live preview ~2–3 MP with fast grain, target < 200 ms per slider change on GPU.
- "Develop" renders full resolution with true grain.

### 5.4 Video (M2)
Same engine per frame. Output keeps source resolution, frame rate and audio. Fresh
grain every frame. One set of settings per clip (no keyframes). Export H.264 MP4 or
ProRes 422 HQ MOV. Preview a single frame; full render as a background, cancellable job
with progress. Fast grain by default.

- ffmpeg comes bundled (imageio-ffmpeg). Frames are decoded to RGB (16-bit for 10-bit+
  sources), rotated for display, and treated like camera JPEGs (§3.1): the video's
  tone curve is partly undone and clipped highlights are reconstructed.
- **No flicker:** metering and scanner statistics are measured once per clip, from six
  frames spread across it, and reused for every frame and for the preview.
- **Grain:** a fresh seed per frame (seed × 1000003 + frame number).
- **Encoding:** H.264 High, CRF 15, preset medium (grain is noise to an encoder; "slow"
  runs at a third of the speed), BT.709 tags, `+faststart`. ProRes 422 HQ, 10-bit
  4:2:2. Audio is copied untouched, except for audio an MP4 can't hold (camera PCM),
  which becomes AAC 320 kb/s; ProRes MOV always copies it.
- Pipeline: decoding, the GPU and encoding run in parallel threads. 1080p60 develops at
  ~15 fps on the RTX 3060 Ti (H.264 encoding of grainy frames is the limit).
- HDR (HLG/PQ) video is read as SDR, with a notice.

## 6. Tech stack

Python 3.12 (uv), PyTorch (CUDA 12.6), rawpy, numpy, tifffile, Pillow, piexif; FastAPI server; React + TypeScript + Vite UI; pywebview + PyInstaller for the
`.exe`; ffmpeg for video.

## 7. Verification

- **Datasheet checks:** a metered grey patch lands on the stock's density curve;
  push changes contrast as the datasheet describes.
- **Grain statistics:** measured RMS granularity matches the stock target; fast and
  true grain agree statistically.
- **Golden-image regression tests** on the sample NEFs (`samples/`, git-ignored) so
  changes can't silently alter the look.
- **Review rounds** with the user for subjective looks.

## 8. Milestones

| | Contents |
|---|---|
| **M0** | Engine core, CLI only: NEF in, mode B, Portra 400 + Cinestill 800T with halation, fast + true grain, TIFF/JPEG out. |
| **M1** | GUI: FastAPI + React, live preview, Expose/Develop/Scan panels, grain loupe, sidecars, single/batch, light table, development animation. |
| **M1.5** | Gold 200, HP5 (silver grain path), JPG/PNG input, scanner presets. |
| **M1.6** | `.exe` packaging (pywebview + PyInstaller): one-folder build (CUDA libraries are too large for a one-file exe), native window on WebView2 with browser fallback, fixed local port so window state persists, close guard while renders run, log file in `%LOCALAPPDATA%\filmsim`, `--self-test` for build verification. |
| **M2** | Video: MP4/MOV in, H.264 MP4 or ProRes MOV out, audio kept, clip-level metering, timeline scrubber in the GUI. |
| **M3** | Spectral mode C: Jakob–Hanika upsampling under the scene's blackbody, spectral lens filters, spectral dyes and scanner bands, all as GPU lookup tables; engine switch in the GUI (saved in sidecars) and `--engine` on the CLI. |
| **v1.1** | Lab auto by default; halation size, threshold and colour (per-layer) controls; fixed-gamma scanner conversion (stock and push contrast show); lab film terms; slightly lifted scan blacks; stocks tuned against reference scans by matching tone and colour statistics per tonal range (black/mid/white L*, chroma, a*/b* casts in shadows, mid-tones and highlights): Portra bright, warm-yellow and natural; Gold yellow-golden and punchy; Cinestill contrastier, cyan-green and less saturated with stronger halation; HP5 punchier (γ 0.66) with deep blacks. |
| **v1.2** | Smaller formats (Super 8, 16mm, 110, half frame). Video motion (`motion.py`, deterministic per seed and output frame, so previews match renders): gate weave — per-frame shift and rotation in µm on the film (slow side-to-side wander + per-frame claw jumps) with a minimal zoom to hide the moving edge, scaling with the format; flicker — per-frame exposure offset (RMS 0.05 stop at 100 %) applied before development, so it passes through the film's curve; camera frame rate (24/18/16 fps) — each output frame averages the source frames inside a 180° shutter opening (nearest frame if none), duration and audio kept. |
| Later | Film borders, then other parked items. |
