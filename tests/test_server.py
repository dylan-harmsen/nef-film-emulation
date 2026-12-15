"""API smoke tests: auth guard, browsing, sidecars, preview and loupe."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from filmsim import server

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = next(iter(sorted((ROOT / "samples").glob("*.NEF"))), None)


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app, base_url="http://127.0.0.1", headers={"X-Filmsim-Token": server.TOKEN})


def test_rejects_missing_token():
    c = TestClient(server.app, base_url="http://127.0.0.1")
    assert c.get("/api/info").status_code == 401


def test_rejects_foreign_host():
    c = TestClient(server.app, base_url="http://evil.example", headers={"X-Filmsim-Token": server.TOKEN})
    assert c.get("/api/info").status_code == 403


def test_info_lists_stocks(client):
    r = client.get("/api/info").json()
    assert {s["id"] for s in r["stocks"]} >= {"portra400", "cinestill800t"}
    assert r["defaults"]["stock"] == "portra400"


@pytest.fixture
def frame(tmp_path):
    if SAMPLE is None:
        pytest.skip("no sample NEFs")
    dst = tmp_path / SAMPLE.name
    shutil.copy(SAMPLE, dst)
    return dst


def test_browse_and_sidecar_roundtrip(client, frame):
    listing = client.get("/api/browse", params={"path": str(frame.parent)}).json()
    assert [i["name"] for i in listing["images"]] == [frame.name]
    s = client.get("/api/settings", params={"path": str(frame)}).json()
    assert s["saved"] is False
    s["settings"]["stock"] = "cinestill800t"
    assert client.put("/api/settings", json={"path": str(frame), "settings": s["settings"]}).status_code == 200
    assert (frame.parent / (frame.name + ".film.json")).exists()
    again = client.get("/api/settings", params={"path": str(frame)}).json()
    assert again["saved"] and again["settings"]["stock"] == "cinestill800t"
    assert client.get("/api/browse", params={"path": str(frame.parent)}).json()["images"][0]["stock"] == "cinestill800t"


def test_preview_loupe_and_thumb(client, frame):
    settings = client.get("/api/info").json()["defaults"]
    r = client.post("/api/preview", json={"path": str(frame), "settings": settings, "long_edge": 800})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert json.loads(r.headers["x-meta"])["width"] in (800, 534, 533)
    r = client.post("/api/loupe", json={"path": str(frame), "settings": settings, "cx": 0.5, "cy": 0.5, "size": 256, "zoom": 2})
    assert r.status_code == 200
    assert client.get("/api/thumb", params={"path": str(frame)}).status_code == 200


def test_spectral_engine_preview_and_bad_engine(client, frame):
    info = client.get("/api/info").json()
    assert info["engines"] == ["physical", "spectral"] and info["defaults"]["engine"] == "physical"
    settings = {**info["defaults"], "engine": "spectral"}
    r = client.post("/api/preview", json={"path": str(frame), "settings": settings, "long_edge": 400})
    assert r.status_code == 200
    settings["engine"] = "quantum"
    r = client.post("/api/preview", json={"path": str(frame), "settings": settings, "long_edge": 400})
    assert r.status_code == 400
