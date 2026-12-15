"""Build dist/filmsim/filmsim.exe: UI, then PyInstaller, then a self-test of the result.

    uv run --group package python packaging/build.py [--skip-ui]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "ui"
DIST = ROOT / "dist"


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, shell=sys.platform == "win32" and cmd[0] == "npm")


def folder_size(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ui", action="store_true", help="reuse the existing ui/dist")
    args = ap.parse_args()

    if not args.skip_ui:
        if not (UI / "node_modules").is_dir():
            run(["npm", "ci"], UI)
        run(["npm", "run", "build"], UI)
    if not (UI / "dist" / "index.html").exists():
        sys.exit("ui/dist is missing: build the UI first")
    if not (ROOT / "packaging" / "filmsim.ico").exists():
        run([sys.executable, str(ROOT / "packaging" / "make_icon.py")])

    run([sys.executable, "-m", "PyInstaller", str(ROOT / "packaging" / "filmsim.spec"), "--noconfirm",
         "--distpath", str(DIST), "--workpath", str(ROOT / "build" / "pyinstaller")])

    exe = DIST / "filmsim" / "filmsim.exe"
    print(f"\nbuilt {exe}  ({folder_size(exe.parent):.2f} GB)")

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "self-test.json"
        code = subprocess.run([str(exe), "--self-test", str(report)], timeout=600).returncode
        result = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {"error": "no report"}
    print(json.dumps({k: v for k, v in result.items() if k != "stocks"}, indent=2))
    print("stocks:", result.get("stocks"))
    if code != 0 or not result.get("ok"):
        print("SELF-TEST FAILED", file=sys.stderr)
        return 1
    print("self-test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
