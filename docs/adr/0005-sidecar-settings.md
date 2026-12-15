# ADR-0005: Settings in sidecars next to source files

Status: accepted (2026-12-15)

## Decision
Per-frame settings are stored in `<source>.film.json` next to the source file. Sources
are never modified. No central library database.

## Consequences
Settings travel with the photos when folders are moved or renamed; there is no
cross-folder catalogue or search.
