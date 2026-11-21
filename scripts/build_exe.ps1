# Baut die Desktop-App als eigenstaendigen Ordner: <DistPath>\TLV-AI\TLV-AI.exe (Standard: dist)
# Aufruf aus dem Projektordner:  .\scripts\build_exe.ps1 [-DistPath <Ordner>]

param([string]$DistPath = "dist")

# Native Tools (uv, PyInstaller) schreiben Fortschritt auf stderr - Fehler werden ueber $LASTEXITCODE geprueft
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "1/2  Abhaengigkeiten synchronisieren (inkl. PySide6 und PyInstaller) ..." -ForegroundColor Cyan
uv sync --all-extras
if ($LASTEXITCODE -ne 0) { throw "uv sync fehlgeschlagen" }

Write-Host "2/2  TLV-AI.exe bauen (dauert einige Minuten, ca. 3 GB inkl. PyTorch/CUDA) ..." -ForegroundColor Cyan
uv run pyinstaller packaging\tlv_desktop.spec --noconfirm --clean --distpath $DistPath --workpath build\pyinstaller
if ($LASTEXITCODE -ne 0) { throw "PyInstaller fehlgeschlagen" }

$exe = Join-Path (Get-Location) "$DistPath\TLV-AI\TLV-AI.exe"
$size = (Get-ChildItem "$DistPath\TLV-AI" -Recurse | Measure-Object -Property Length -Sum).Sum / 1GB
Write-Host ""
Write-Host ("Fertig: {0}  ({1:N2} GB)" -f $exe, $size) -ForegroundColor Green
Write-Host "Den Ordner $DistPath\TLV-AI kannst du beliebig verschieben oder auf einen anderen PC kopieren."
