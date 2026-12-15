# ADR-0001: Local Python engine with a web UI, packaged later as .exe

Status: accepted (2026-12-15)

## Context
The app must decode 24 MP NEFs, run per-grain simulation and eventually process video.
Options were a pure browser app (LibRaw→WASM, WebGPU), a native desktop app (Qt/Electron
with a native engine), or a local Python engine with a browser UI.

## Decision
A Python engine (rawpy, PyTorch on CUDA with CPU fallback) served by FastAPI on localhost,
with a React + TypeScript UI. At M1.6 it is wrapped in a pywebview window and packaged
with PyInstaller as an `.exe`. Until then it runs from a terminal shortcut.

## Consequences
- Full use of the RTX 3060 Ti and ffmpeg; no browser memory limits for big files or video.
- Single-user only; distributing to other machines would need CUDA-less paths and an
  installer (not a goal).
- The UI can be developed with normal web tooling and hot reload.
