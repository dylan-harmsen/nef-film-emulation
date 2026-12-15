# PyInstaller spec for filmsim.exe (M1.6). Build with: uv run --group package python packaging/build.py
# One-folder build: PyTorch's CUDA libraries are gigabytes, so a one-file .exe would
# unpack them to a temp folder on every launch.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent

datas = [(str(ROOT / "ui" / "dist"), "ui/dist")] + collect_data_files("filmsim")
hiddenimports = collect_submodules("uvicorn") + collect_submodules("filmsim")

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "engine")],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "matplotlib", "IPython", "pytest", "tensorboard", "torchvision"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="filmsim",
    icon=str(ROOT / "packaging" / "filmsim.ico"),
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="filmsim")
