"""Desktop app plumbing: the self-test used to verify packaged builds (M1.6)."""

import json

import pytest

from filmsim import app, paths


@pytest.mark.skipif(not (paths.ui_dist() / "index.html").exists(), reason="UI not built")
def test_self_test_passes_from_source(tmp_path):
    report = tmp_path / "report.json"
    assert app.self_test(str(report)) == 0
    r = json.loads(report.read_text(encoding="utf-8"))
    assert r["ok"] and r["index_has_token"]
    assert set(r["api_stocks"]) == set(r["stocks"]) >= {"portra400", "cinestill800t", "gold200", "hp5"}


def test_free_port_falls_back_when_taken():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        taken = s.getsockname()[1]
        assert app._free_port(taken) != taken
