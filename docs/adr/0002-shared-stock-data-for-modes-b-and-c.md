# ADR-0002: Modes B and C share one spectral stock format

Status: accepted (2026-12-15)

## Context
The user wants both a physically inspired engine (B) and a fully spectral engine (C),
selectable in the GUI. If each mode had its own film data, switching modes would
compare different film data rather than different engines.

## Decision
Each stock file stores spectral data: per-layer spectral sensitivity curves and
(for C) dye spectral densities, plus curve, grain and halation parameters. Mode B
derives its 3×3 XYZ→layer-exposure matrix by least-squares fitting the spectral model
over a set of smooth reflectance spectra under a reference daylight. Mode C uses the
curves directly.

Spectral illuminants and CIE colour-matching functions are computed analytically
(Planck's law, Wyman–Sloan–Shirley 2013 CMF fit), so no external data tables are needed.

## Consequences
- B is built first (M0); C (M3) reuses the stock files unchanged.
- Datasheet sensitivity curves are fitted as Gaussian mixtures — an approximation.
- C still needs RGB→spectrum upsampling (Jakob & Hanika 2019); no D3400 spectral
  sensitivities are published, so C's realism is bounded by that reconstruction.

## Addendum (M3, 2026-12-15)
Dye spectral densities are *not* stored in the stock files after all. Datasheets
publish dye density curves only as pictures, while the crosstalk matrix (Status M
densities of each dye) is already in every file. Mode C builds each dye from a
generic absorption lobe (cyan/magenta/yellow) plus side absorptions sized so a
scanner reading reproduces that matrix, and the base/mask so it reproduces the
minimum densities. Neutrals are calibrated to read the datasheet densities exactly.
So switching engines still compares engines, not data; a stock can later gain
measured dye spectra (an optional `[dyes]` table) without changing mode B.
