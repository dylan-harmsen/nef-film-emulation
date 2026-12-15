# ADR-0003: Grain as counted dye clouds / silver grains, with a fast analytic twin

Status: accepted (2026-12-15)

## Context
Simulating individual grains (as AaronFilm advertises) is the core of the project, but
it must stay fast enough for final renders in seconds, and must have a cheaper variant
for live preview and video.

## Decision
- **True grain (colour):** each layer's developed density is a sum of discrete dye
  clouds. The number of clouds landing in a pixel is Poisson-distributed with mean
  `density × pixel_area / cloud_strength`; a sum of independent Poisson cells is itself
  Poisson, so drawing one count per pixel is exact for pixel-integrated density. The
  count image is then blurred by the cloud's physical size (µm → px via the format).
  Two populations per layer — large "fast" clouds that dominate at low density and
  small "slow" clouds — give polydisperse grain.
- Counts are drawn from a **counter-based hash of the absolute pixel position, layer,
  population and frame seed**, so grain is deterministic: a loupe crop renders exactly
  the same grain as the full frame.
- **True grain (B&W):** Boolean model of opaque silver discs (Newson et al. 2017),
  density = −log₁₀(1 − covered fraction). Implemented on the pixel grid: a pixel's
  transmission is Π(1 − overlap) over the grains near it, so its density is the count
  image filtered with the kernel −log₁₀(1 − overlap), where overlap is a disc averaged
  over centre positions within a pixel. Mean *transmission* (not density) is exact at
  any pixel size, so the loupe and the preview agree in brightness; below ~1 µm per pixel
  single grains show. The disc radius follows from the RMS target (HP5 Plus: 0.62 µm).
- **Fast grain:** the Poisson draw is replaced by its Gaussian approximation (same mean
  and variance), used for live preview and video. Its noise comes from the GPU's own
  random generator seeded by (seed, origin) rather than the per-pixel hash: ~15× faster,
  repeatable for a frame and seed, but not crop-consistent. That's acceptable because
  crops (the loupe) always use true grain.
- Amplitude is calibrated analytically so RMS granularity at a 48 µm aperture and net
  density 1.0 matches the stock's target value.
- Pure PyTorch: runs on CUDA, and also on CPU (slowly) with no separate code path.

Rejected: a CUDA kernel placing grains at continuous positions (CuPy/NVRTC). It works
on this machine but adds a dependency and a second code path for almost no visible
difference once grains are integrated over pixels.

## Consequences
- Grain is visibly clumpy/non-Gaussian where few clouds exist (low negative density =
  scene shadows), and Gaussian-like elsewhere — as with real film.
- Zooming beyond 100 % (grain microscope) renders on a finer sub-pixel grid; the pattern
  there is statistically identical but not pixel-identical to the 100 % render.
- Tests must check fast vs true agreement and the RMS calibration.
