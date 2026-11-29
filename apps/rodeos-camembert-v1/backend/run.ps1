$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "===================================="
Write-Host "       RodeOS Camembert v1"
Write-Host "===================================="
Write-Host ""

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (!(Test-Path $Python)) {
    Write-Host "ERROR: RodeOS Python environment not found."
    exit 1
}

Write-Host "Python environment found."
& $Python --version

Write-Host ""
Write-Host "Starting RodeOS backend..."
Write-Host ""

& $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8001