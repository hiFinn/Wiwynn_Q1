param(
    [ValidateSet('cpu', 'cuda124')]
    [string]$Device = 'cpu'
)

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
Set-Location -LiteralPath $projectRoot
$uvCommand = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCommand) {
    throw 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'
}
$uvExecutable = $uvCommand.Source
foreach ($managedDirectory in @('.cache', '.python')) {
    $managedPath = Join-Path $projectRoot $managedDirectory
    if ((Test-Path -LiteralPath $managedPath) -and
        ((Get-Item -LiteralPath $managedPath -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Refusing a linked managed directory: $managedPath"
    }
}
$env:UV_CACHE_DIR = Join-Path $projectRoot '.cache/uv'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot '.python'
$env:SAM2_BUILD_CUDA = '0'

function Invoke-Uv {
    & $uvExecutable @args
    if ($LASTEXITCODE -ne 0) { throw "uv failed with exit code $LASTEXITCODE" }
}

function Assert-ProjectPath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if (-not $absolute.StartsWith($projectRoot + [IO.Path]::DirectorySeparatorChar,
            [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside the project: $absolute"
    }
    return $absolute
}

# A project-owned interpreter survives desktop application runtime upgrades.
Invoke-Uv python install 3.12.13 --no-bin --no-registry
$basePython = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.12.13-windows-x86_64-none/python.exe'
if (-not (Test-Path -LiteralPath $basePython)) {
    throw 'This setup script requires Windows x64. See README for manual installation.'
}
$venvPath = Assert-ProjectPath (Join-Path $projectRoot '.venv')
$python = Join-Path $venvPath 'Scripts/python.exe'
if (Test-Path -LiteralPath $venvPath) {
    $venvItem = Get-Item -LiteralPath $venvPath -Force
    if ($venvItem.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw 'Refusing to move a linked .venv directory. Select a regular project directory.'
    }
    $healthy = $false
    if (Test-Path -LiteralPath $python) {
        try {
            $probe = & $python -c 'import sys; print(sys.base_prefix)' 2>$null
            $healthy = $LASTEXITCODE -eq 0 -and $probe -eq (Split-Path $basePython)
        } catch {
            $healthy = $false
        }
    }
    if (-not $healthy) {
        $backup = Assert-ProjectPath (Join-Path $projectRoot (
            '.cache/venv-backup-' + [DateTime]::Now.ToString('yyyyMMdd-HHmmss-fff')))
        New-Item -ItemType Directory -Force -Path (Split-Path $backup) | Out-Null
        # Validate resolved source and destination immediately before moving.
        $resolvedVenv = Assert-ProjectPath (Resolve-Path -LiteralPath $venvPath).Path
        $null = Assert-ProjectPath $backup
        if (Test-Path -LiteralPath $backup) { throw "Backup already exists: $backup" }
        Move-Item -LiteralPath $resolvedVenv -Destination $backup
        Write-Host "Previous environment preserved at $backup"
    }
}
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-Uv venv --python $basePython $venvPath
}
$wheelSuffix = if ($Device -eq 'cpu') { 'cpu' } else { 'cu124' }
Invoke-Uv pip install --python $python pip 'setuptools>=75' wheel
Invoke-Uv pip install --python $python "torch==2.6.0+$wheelSuffix" "torchvision==0.21.0+$wheelSuffix" --index-url "https://download.pytorch.org/whl/$wheelSuffix"
Invoke-Uv pip install --python $python --no-build-isolation -r requirements.txt -r requirements-dev.txt
Invoke-Uv pip install --python $python --no-build-isolation --no-deps -e .
Invoke-Uv pip check --python $python
& $python scripts/download_models.py
if ($LASTEXITCODE -ne 0) { throw 'Model download or checksum validation failed.' }
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
Write-Host 'Setup complete. Start with: powershell -ExecutionPolicy Bypass -File scripts/start.ps1'
