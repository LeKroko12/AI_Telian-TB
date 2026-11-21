# Baut den Offline-Installer: dist\installer\TLV-Setup-<Version>-<Modell>.exe
# Enthaelt die Desktop-App (inkl. PyTorch/CUDA) und das aktuell aktive Modell.
#
# Aufruf aus dem Projektordner:
#   .\scripts\build_installer.ps1                       # aktives Modell, vorhandene exe wiederverwenden
#   .\scripts\build_installer.ps1 -Checkpoint sft-xxxx  # anderes Modell
#   .\scripts\build_installer.ps1 -RebuildExe           # exe vorher neu bauen

param(
    [string]$Checkpoint = "",
    [switch]$RebuildExe
)

# Native Tools (uv, PyInstaller) schreiben Fortschritt auf stderr - Fehler werden ueber $LASTEXITCODE geprueft
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)

$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 nicht gefunden. Installieren mit: winget install JRSoftware.InnoSetup" }

if ($RebuildExe) {
    # Eigener Ausgabeordner, damit eine gerade laufende dist\TLV-AI\TLV-AI.exe nicht stoert
    Write-Host "1/3  TLV-AI.exe neu bauen (nach build\installer_app) ..." -ForegroundColor Cyan
    & .\scripts\build_exe.ps1 -DistPath "build\installer_app"
    $distDir = "build\installer_app\TLV-AI"
} elseif (Test-Path "dist\TLV-AI\TLV-AI.exe") {
    Write-Host "1/3  Vorhandene dist\TLV-AI\TLV-AI.exe wird verwendet (-RebuildExe zum Neubauen)." -ForegroundColor Cyan
    $distDir = "dist\TLV-AI"
} else {
    Write-Host "1/3  TLV-AI.exe bauen ..." -ForegroundColor Cyan
    & .\scripts\build_exe.ps1
    $distDir = "dist\TLV-AI"
}
if (-not (Test-Path "$distDir\TLV-AI.exe")) { throw "TLV-AI.exe fehlt in $distDir" }
$distAbs = (Resolve-Path $distDir).Path
$payloadAbs = Join-Path (Get-Location) "build\installer_payload"

Write-Host "2/3  Modell und Startdaten zusammenstellen ..." -ForegroundColor Cyan
$stageArgs = @("run", "python", "packaging\stage_installer.py")
if ($Checkpoint) { $stageArgs += @("--checkpoint", $Checkpoint) }
$out = & uv @stageArgs
if ($LASTEXITCODE -ne 0) { throw "Zusammenstellen fehlgeschlagen" }
$info = ($out | Where-Object { $_ -like '{*' } | Select-Object -Last 1) | ConvertFrom-Json
$version = (& uv run python -c "import tlv_ai; print(tlv_ai.__version__)" | Select-Object -Last 1).Trim()

Write-Host "3/3  Installer bauen (Modell $($info.MODEL), Version $version) - dauert einige Minuten ..." -ForegroundColor Cyan
& $iscc /Qp "/DAppVersion=$version" "/DModelName=$($info.MODEL)" "/DDistDir=$distAbs" "/DPayloadDir=$payloadAbs" "packaging\installer.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup fehlgeschlagen" }

$setup = Get-ChildItem "dist\installer\TLV-Setup-$version-$($info.MODEL)*.exe" | Select-Object -First 1
Write-Host ""
Write-Host ("Fertig: {0}  ({1:N2} GB)" -f $setup.FullName, ($setup.Length / 1GB)) -ForegroundColor Green
