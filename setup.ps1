# One-time setup on Windows. From the repo folder, in PowerShell:
#
#     powershell -ExecutionPolicy Bypass -File setup.ps1
#
# Installs hockey-vision and everything it needs (detector, jersey reader, rink tools), the GPU
# build of PyTorch when there's an NVIDIA card, and makes the hv-* commands work in any new
# terminal. Safe to run again: it only installs what's missing.
#
#     -NoGpu    keep the CPU build of PyTorch
param([switch]$NoGpu)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }

# --- Python ----------------------------------------------------------------------------------
Step "Checking Python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python 3.10 or newer is needed. Install Python 3.11 (Microsoft Store or python.org), then run this again." -ForegroundColor Red
    exit 1
}
python -c "import sys; sys.exit(sys.version_info < (3, 10))"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Python 3.10 or newer is needed (found $(python --version))." -ForegroundColor Red
    exit 1
}
Write-Host (python --version)

# --- Packages --------------------------------------------------------------------------------
Step "Installing hockey-vision and its dependencies (first time takes a few minutes)"
python -m pip install --upgrade pip -q
python -m pip install -e ".[dev,ocr]" -q
if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed (see above)." -ForegroundColor Red; exit 1 }

# --- GPU -------------------------------------------------------------------------------------
Step "Checking for an NVIDIA GPU"
$hasNvidia = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi -L | Out-Null
    $hasNvidia = ($LASTEXITCODE -eq 0)
}
$torchCuda = (python -c "import torch; print(torch.cuda.is_available())" 2>$null)
if ($NoGpu) {
    Write-Host "Skipping GPU setup (-NoGpu)."
} elseif (-not $hasNvidia) {
    Write-Host "No NVIDIA GPU found: everything runs on the CPU (about 10x slower)."
} elseif ($torchCuda -eq "True") {
    Write-Host "PyTorch already uses the GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
} else {
    # The CUDA 12.6 build still supports older cards (Pascal, e.g. TITAN Xp / GTX 10xx); newer builds don't.
    Write-Host "Installing the GPU build of PyTorch (about 2.5 GB)..."
    python -m pip install --force-reinstall --no-deps -q torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE -ne 0) { Write-Host "GPU PyTorch install failed; the CPU build still works." -ForegroundColor Yellow }
    else {
        $gpuName = (python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')")
        Write-Host "GPU: $gpuName"
    }
}

# --- hv-* commands on PATH -------------------------------------------------------------------
Step "Making the hv-* commands available in new terminals"
$scripts = @(
    (python -c "import sysconfig; print(sysconfig.get_path('scripts', 'nt_user'))"),
    (python -c "import sysconfig; print(sysconfig.get_path('scripts'))")
) | Where-Object { $_ -and (Test-Path (Join-Path $_ "hv-game.exe")) } | Select-Object -First 1
if (-not $scripts) {
    Write-Host "Could not find hv-game.exe; use 'python -m game.cli' instead of 'hv-game'." -ForegroundColor Yellow
} else {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (($userPath -split ";") -notcontains $scripts) {
        [Environment]::SetEnvironmentVariable("Path", ($userPath.TrimEnd(";") + ";" + $scripts), "User")
        Write-Host "Added $scripts to your PATH. Open a NEW terminal for it to take effect."
    } else {
        Write-Host "Already on PATH: $scripts"
    }
    $env:Path = $env:Path + ";" + $scripts  # so the check below works in this window too
}

# --- Folders and final check -----------------------------------------------------------------
New-Item -ItemType Directory -Force data, models, calibrations, out | Out-Null
Step "Checking what's in place"
python -m game.cli check
Write-Host "`nNext: see docs/GUIDE.md (put videos in data/ and the team's weights in models/)."
