# ADR-0004: Ignore the camera's white balance (physical white balance)

Status: accepted (2026-12-15)

## Context
Film has a fixed colour balance (daylight or tungsten). Applying the camera's as-shot
white balance first would erase the defining behaviour of e.g. Cinestill 800T in daylight.

## Decision
RAW data is converted to XYZ with the camera's daylight calibration only, so the
simulated film sees the light that actually reached the sensor. Correction happens the
way film shooters do it: a lens filter in Expose (85B, 80A, …) and white balance /
auto-inversion in Scan.

## Consequences
- Tungsten-lit scenes on daylight film come out warm; daylight on 800T comes out blue —
  as on real film.
- JPG/PNG inputs already have the camera's white balance baked in; the UI notes this.
