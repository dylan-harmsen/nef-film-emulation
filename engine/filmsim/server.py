"""Local HTTP API + static UI (ADR-0001). Binds to 127.0.0.1 only.

Every API request must carry the per-launch token (header `X-Filmsim-Token` or query
`t`), and the Host header must be localhost, so other web pages open in the browser
cannot drive the app or read files through it.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import library, paths, video
from . import stock as stocks
from .darkroom import PREVIEW_LONG_EDGE, Darkroom
from .pipeline import FORMATS_LONG_EDGE_MM, Settings, load_stock
from .process import BW_FILTERS, HALATION_COLORS, LENS_FILTERS, SCANNERS, halation_strengths

UI_DIST = paths.ui_dist()
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}

TOKEN = os.environ.get("FILMSIM_TOKEN") or secrets.token_urlsafe(24)
darkroom: Darkroom | None = None
thumbs = library.ThumbCache()
app = FastAPI(title="filmsim", docs_url=None, redoc_url=None)


def room() -> Darkroom:
    global darkroom
    if darkroom is None:
        darkroom = Darkroom()
    return darkroom


@app.middleware("http")
async def guard(request: Request, call_next):
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
    if host not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "forbidden host"}, status_code=403)
    if request.url.path.startswith("/api/"):
        token = request.headers.get("x-filmsim-token") or request.query_params.get("t")
        if not token or not secrets.compare_digest(token, TOKEN):
            return JSONResponse({"detail": "missing or wrong token"}, status_code=401)
    return await call_next(request)


def _image_path(path: str) -> Path:
    p = Path(path)
    if not p.is_file() or not library.is_image(p):
        raise HTTPException(404, f"not a supported image: {path}")
    return p


def _settings(d: dict | None) -> Settings:
    try:
        s = Settings.from_dict(d or {})
        halation_strengths(load_stock(s), s.halation_color, s.halation_layers)
        if min(s.gate_weave, s.flicker, s.video_fps, s.halation_size) < 0:
            raise ValueError("gate_weave, flicker, video_fps and halation_size can't be negative")
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(400, f"bad settings: {exc}") from exc
    return s


# --- info & files ---------------------------------------------------------------------


@app.get("/api/info")
def info():
    stock_list = []
    for sid in stocks.available():
        st = stocks.load(sid)
        stock_list.append(
            {
                "id": sid,
                "name": st.name,
                "kind": st.kind,
                "box_speed": st.box_speed,
                "balance_kelvin": st.balance_kelvin,
                "notes": st.notes,
            }
        )
    return {
        **room().info(),
        "stocks": stock_list,
        "formats": list(FORMATS_LONG_EDGE_MM),
        "filters": {"color_negative": list(LENS_FILTERS), "bw_negative": ["none", *BW_FILTERS]},
        "scanners": list(SCANNERS),
        "engines": ["physical", "spectral"],
        "halation_colors": list(HALATION_COLORS),
        "defaults": Settings().to_dict(),
    }


@app.get("/api/browse")
def browse(path: str | None = None):
    return library.browse(path)


@app.get("/api/thumb")
def thumb(path: str):
    p = _image_path(path)
    return Response(thumbs.get(p), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/video_info")
def video_info(path: str):
    p = _image_path(path)
    if not video.is_video(p):
        raise HTTPException(400, "not a video")
    vi = room().video_info(str(p))
    room().prefetch_clip(str(p))  # decode the whole-clip measurement frames meanwhile
    return {**vi.public(), "default_time": video.default_time(vi)}


@app.get("/api/settings")
def get_settings(path: str):
    p = _image_path(path)
    s = library.read_sidecar(p)
    return {"settings": (s or Settings()).to_dict(), "saved": s is not None}


class SaveBody(BaseModel):
    path: str
    settings: dict


@app.put("/api/settings")
def put_settings(body: SaveBody):
    p = _image_path(body.path)
    library.write_sidecar(p, _settings(body.settings))
    return {"ok": True}


@app.delete("/api/settings")
def delete_settings(path: str):
    library.delete_sidecar(_image_path(path))
    return {"ok": True}


# --- rendering --------------------------------------------------------------------------


class PreviewBody(BaseModel):
    path: str
    settings: dict
    view: str = "positive"  # positive | negative | digital
    long_edge: int = PREVIEW_LONG_EDGE
    channel: str = "main"
    seq: int = 0
    t: float | None = None  # videos: frame time in seconds


@app.post("/api/preview")
def preview(body: PreviewBody):
    if body.view not in ("positive", "negative", "digital"):
        raise HTTPException(400, "bad view")
    p = _image_path(body.path)
    out = room().preview(str(p), _settings(body.settings), body.view, min(max(body.long_edge, 256), 4000), body.channel, body.seq, body.t)
    if out is None:
        return Response(status_code=204)
    data, meta = out
    return Response(data, media_type="image/jpeg", headers={"X-Meta": json.dumps(meta)})


class LoupeBody(BaseModel):
    path: str
    settings: dict
    cx: float
    cy: float
    size: int = 384
    zoom: int = 1
    t: float | None = None


@app.post("/api/loupe")
def loupe(body: LoupeBody):
    if body.zoom not in (1, 2, 4):
        raise HTTPException(400, "zoom must be 1, 2 or 4")
    p = _image_path(body.path)
    data, meta = room().loupe(str(p), _settings(body.settings), body.cx, body.cy, min(max(body.size, 64), 1024), body.zoom, body.t)
    return Response(data, media_type="image/jpeg", headers={"X-Meta": json.dumps(meta)})


class RenderItem(BaseModel):
    path: str
    settings: dict


class RenderBody(BaseModel):
    items: list[RenderItem]
    output: dict = {}


@app.post("/api/render")
def render(body: RenderBody):
    items = []
    for it in body.items:
        p = _image_path(it.path)
        s = _settings(it.settings)
        library.write_sidecar(p, s)
        items.append({"path": str(p), "settings": s.to_dict()})
    out = dict(body.output)
    if out.get("type") not in (None, "jpg", "tiff", "png"):
        raise HTTPException(400, "bad output type")
    vopt = out.get("video") or {}
    if vopt.get("codec", "h264") not in video.CODECS or vopt.get("grain", "fast") not in ("fast", "true", "off"):
        raise HTTPException(400, "bad video options")
    jobs = room().enqueue(items, out)
    return {"jobs": [j.public() for j in jobs]}


@app.get("/api/jobs")
def jobs():
    return {"jobs": [j.public() for j in room().jobs]}


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: int):
    room().cancel(job_id)
    return {"ok": True}


@app.post("/api/jobs/clear")
def clear_jobs():
    room().clear_finished()
    return {"ok": True}


@app.get("/api/output")
def output(path: str):
    p = Path(path)
    if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".mp4", ".mov"):
        raise HTTPException(404)
    return FileResponse(p)


# --- UI ---------------------------------------------------------------------------------


def _index_html() -> str:
    html = (UI_DIST / "index.html").read_text(encoding="utf-8")
    return html.replace("</head>", f'<script>window.__FILMSIM_TOKEN__="{TOKEN}"</script></head>', 1)


@app.get("/", response_class=HTMLResponse)
def index():
    if not (UI_DIST / "index.html").exists():
        return HTMLResponse("<h1>UI not built</h1><p>Run <code>npm install && npm run build</code> in <code>ui/</code>.</p>", 500)
    return HTMLResponse(_index_html(), headers={"Cache-Control": "no-store"})


if (UI_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")


def serve(port: int = 8765, open_browser: bool = True) -> None:
    import threading
    import webbrowser

    import uvicorn

    url = f"http://127.0.0.1:{port}/"
    print(f"filmsim GUI on {url}")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    room()  # warm up
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
