# Glossary

**Anti-halation layer** — A light-absorbing layer (or remjet backing) that stops light
reflecting off the film base back into the emulsion. Portra and Gold have one;
Cinestill removes it.

**Auto-meter** — Option to ignore the camera's exposure and re-meter the frame
(centre-weighted) so middle grey is re-anchored.

**Base + fog / D-min** — The density of unexposed, developed film: the film base plus
chemical fog. On colour negative it includes the orange mask.

**Bloom** — Light scattered sideways inside the emulsion itself; softer and smaller than
halation, affects all layers.

**Box speed** — The ISO the manufacturer rates the film at (Portra 400 → 400).

**Characteristic curve (H&D curve)** — Density versus log₁₀ exposure for each layer. It
has a toe (shadows), a straight line (slope = gamma) and a shoulder (highlights).

**Colour negative** — Film where each of three layers forms a dye complementary to the
light it recorded: red → cyan, green → magenta, blue → yellow.

**DIR couplers / interlayer effects** — Chemistry where development in one layer
inhibits neighbouring layers, raising colour saturation and edge sharpness.

**Dye cloud** — The blob of dye formed around a developed silver halide crystal in
colour film. Colour film's visible grain is dye clouds, not silver.

**EI (exposure index)** — The speed the film is actually rated at when shooting. EI
above box speed means underexposure, usually compensated by pushing.

**Flicker** — Frame-to-frame brightness jitter in film footage: a small camera's motor never
runs at exactly the same speed, so each frame's exposure time differs a little.

**Format** — Physical frame size: Super 8 (5.8×4 mm), 16mm cine (10.3×7.5 mm), 110 (17×13 mm), half frame (24×18 mm), 35mm (36×24 mm), 120 (6×4.5, 6×6, 6×7). Larger formats
make the same grain smaller relative to the picture.

**Frame** — One image (one source file, or one video frame) in the app.

**Gamma (γ)** — Slope of the straight-line part of the characteristic curve. Colour
negative has γ ≈ 0.6.

**Gate weave** — Frame-to-frame unsteadiness of film in the camera gate: a slow side-to-side
wander and small vertical jumps from the pull-down claw. A distance on the film, so it
shows most on Super 8.

**Grain seed** — Number fixing the random grain pattern of a frame so re-renders are
identical.

**Halation** — Light that passes through the emulsion, reflects off the film base and
re-exposes the emulsion from behind, mostly the red-sensitive bottom layer. Seen as a red
or orange glow around bright highlights, strongest on Cinestill.

**Highlight extension** — Boosting clipped sensor areas before simulated exposure, since
real light sources are much brighter than the sensor clip.

**Layer** — One light-sensitive emulsion: blue-, green- or red-sensitive in colour film;
one panchromatic layer in B&W.

**Lens filter** — Filter in front of the lens. On colour film: colour-conversion filters
(85/85B warm daylight for tungsten film; 80A/80B cool tungsten light for daylight film).
On B&W film: **contrast filters** (yellow, orange, red, green) that change which
colours turn light or dark — a red filter darkens blue sky and lightens skin.

**Metered grey** — An 18 % reflectance surface exposed exactly as the light meter asks.
Its film exposure is log₁₀H = log₁₀(10/EI).

**Mode B / Mode C** — The physically inspired engine (3×3 per-layer responses) and the
fully spectral engine (per wavelength). See SPEC §2.

**Orange mask** — Coloured couplers in colour negative that correct for the dyes'
unwanted absorptions; the reason negatives look orange.

**Push / pull** — Developing longer (push) or shorter (pull) than normal. Push raises
contrast and fog and recovers some shadow speed after underexposure.

**Remjet** — A black carbon backing on motion-picture film (Vision3) that prevents
halation. Cinestill 800T is Vision3 500T with remjet removed.

**RMS granularity** — Standard measure of grain: standard deviation of density measured
with a 48 µm aperture at a given density, × 1000.

**Roll / batch** — Several frames processed together with a shared stock and development.

**Scan** — Reading the developed negative with a scanner and inverting it to a positive.

**Scanner preset** — The rendering taste of a lab scanner: Neutral, Frontier-ish (Fuji:
punchy, cool greens) or Noritsu-ish (neutral-warm, softer). A look, not physics.

**Scene light** — In mode C, the illuminant a frame was lit by: a blackbody at the
correlated colour temperature of the camera's as-shot white. Reflectance spectra are
reconstructed relative to it.

**Shutter (180°)** — A film camera's rotary shutter is open for half of each frame. At a
lower frame rate (18 fps) that gives longer exposures and more motion blur per frame.

**Silver grain** — In B&W film the image is metallic silver: opaque grains, simulated as
randomly placed discs (the Boolean model). Sharper and crisper than colour's dye clouds.

**Sidecar** — `<file>.film.json` next to a source file, holding its settings.

**Spectral upsampling** — Turning a three-number colour into a plausible spectrum. Mode C
uses Jakob & Hanika (2019): the smoothest sigmoid-of-a-quadratic reflectance that gives
the colour. Narrow-band light (LEDs, neon) is approximated by it.

**Stock** — A specific film emulsion (Portra 400, Cinestill 800T, Gold 200, HP5 Plus),
defined by a data file.

**True grain / fast grain** — The grain-level Monte Carlo renderer, and the statistically
equivalent correlated-noise approximation.
