# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller-Spec für die Desktop-App: eigenständiger Ordner dist/TLV-AI/ mit TLV-AI.exe.

Bauen:  .\\scripts\\build_exe.ps1   (oder: uv run pyinstaller packaging/tlv_desktop.spec --noconfirm)
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 – von PyInstaller bereitgestellt

# Alle tlv_ai-Module außer der optionalen HTTP-API und der Terminal-CLI (brauchen FastAPI/uvicorn/typer)
hidden = collect_submodules(
    "tlv_ai",
    filter=lambda name: not (name.startswith("tlv_ai.server.app") or name.startswith("tlv_ai.cli")),
)

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "tlv_desktop_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[(str(ROOT / "tlv_ai" / "desktop" / "tlv.ico"), "tlv_ai/desktop")] + collect_data_files("qfluentwidgets"),
    hiddenimports=hidden
    + collect_submodules("qfluentwidgets")
    + collect_submodules("qframelesswindow")
    + ["PySide6.QtCharts", "PySide6.QtSvg", "PySide6.QtXml", "win32api", "win32con", "win32gui"],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "fastapi",
        "uvicorn",
        "starlette",
        "typer",
        "tkinter",
        "matplotlib",
        "pytest",
        "IPython",
        "jupyter",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.Qt3DCore",
        "PySide6.QtQuick",
        "PySide6.QtQml",
        "PySide6.QtMultimedia",
        "PySide6.QtPdf",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TLV-AI",
    console=False,
    icon=str(ROOT / "tlv_ai" / "desktop" / "tlv.ico"),
    upx=False,
)

coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="TLV-AI",
)
