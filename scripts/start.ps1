param([ValidateRange(1, 65535)][int]$Port = 8765)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..')))
$python = Join-Path (Get-Location).Path '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Run powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 first.'
}
& $python -c 'import sys; print(sys.version.split()[0])'
if ($LASTEXITCODE -ne 0) { throw 'Run powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 to repair the environment.' }
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
& $python -m uvicorn animal_metrology.api:app --env-file .env --host 127.0.0.1 --port $Port --workers 1
exit $LASTEXITCODE
