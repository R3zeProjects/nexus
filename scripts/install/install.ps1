<#
.SYNOPSIS
    Friendly Windows installer for Nexus AI v0.7.4.
    - Creates a clean isolated .venv automatically (safe for your system Python)
    - Lets you choose a simple preset: Standard, Light, or Full NVIDIA GPU
    - Automatically detects your CPU (AVX2 / AVX / SSE4.2), downloads the verified
      static nexus-engine.exe (SHA-256 + hardware smoke test), and creates
      double-click shortcuts (Start-Nexus-Studio.bat & Nexus-Doctor.bat).

.EXAMPLE
    .\install.ps1
    .\install.ps1 -Preset standard -NonInteractive
    .\install.ps1 -Preset gpu
    .\install.ps1 -Isa avx2 -NoVenv
#>
param(
    [string]$Version = "v0.7.4",
    [ValidateSet("auto", "avx512", "avx2", "avx", "sse42")]
    [string]$Isa = "auto",
    [ValidateSet("", "standard", "light", "gpu")]
    [string]$Preset = "",
    [string]$Extras = "",
    [string]$Python = "",
    [switch]$NoVenv,
    [switch]$SkipEngine,
    [switch]$InstallTriton,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"
$Repo = "R3zeProjects/nexus"
$Root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$VenvDir = Join-Path $Root ".venv"
$BinDir = Join-Path $Root "bin"
$EnginePath = Join-Path $BinDir "nexus-engine.exe"

function Write-Step([string]$Step, [string]$Text) {
    Write-Host ""
    Write-Host "[$Step] $Text" -ForegroundColor Cyan
}

Write-Host "============================================================" -ForegroundColor DarkCyan
Write-Host "  Nexus AI $Version — Guided Windows Setup" -ForegroundColor White
Write-Host "  Local Memory · Native LLM · Image Gen · Multimodal Studio" -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor DarkCyan

# --- Step 1: Locate Python 3.10+ ---
Write-Step "1/5" "Checking Python 3.10+..."
$PyExe = $Python
if ([string]::IsNullOrWhiteSpace($PyExe)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $PyExe = (py -3 -c "import sys; print(sys.executable)" 2>$null).Trim()
    }
    if ([string]::IsNullOrWhiteSpace($PyExe) -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $PyExe = (python -c "import sys; print(sys.executable)" 2>$null).Trim()
    }
}
if ([string]::IsNullOrWhiteSpace($PyExe)) {
    throw "Python 3.10+ not found. Download from https://www.python.org/downloads/ (check 'Add python.exe to PATH')."
}
$PyVer = (& $PyExe -c "import sys; assert sys.version_info >= (3, 10), f'{sys.version_info.major}.{sys.version_info.minor}'; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')").Trim()
Write-Host "    Found Python $PyVer ($PyExe)" -ForegroundColor Green

# Check NVIDIA GPU for smart recommendation
$HasNvidia = $false
$GpuLabel = "CPU only"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $smi = (nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
    if ($smi) {
        $HasNvidia = $true
        $GpuLabel = $smi.Trim()
    }
}
Write-Host "    Detected GPU: $GpuLabel" -ForegroundColor Gray

# --- Step 2: Choose user-friendly installation preset ---
Write-Step "2/5" "Selecting installation preset..."
if ([string]::IsNullOrWhiteSpace($Preset)) {
    if ($NonInteractive -or -not [Environment]::UserInteractive) {
        $Preset = "standard"
    } else {
        Write-Host ""
        Write-Host "  Choose how you want to install Nexus AI:" -ForegroundColor White
        Write-Host "    [1] Standard (Recommended) — Memory + Native LLM + Image & Studio UI" -ForegroundColor Green
        Write-Host "    [2] Light (Fastest)        — Infinite Memory + Native LLM only" -ForegroundColor Yellow
        if ($HasNvidia) {
            Write-Host "    [3] Full NVIDIA GPU        — Standard + PyTorch CUDA 12.4 + Diffusers + Triton" -ForegroundColor Cyan
        } else {
            Write-Host "    [3] Full NVIDIA GPU        — (for PCs with an NVIDIA RTX/GTX GPU)" -ForegroundColor DarkGray
        }
        Write-Host ""
        $choice = Read-Host "  Enter 1, 2, or 3 [default: 1]"
        switch ($choice.Trim()) {
            "2" { $Preset = "light" }
            "3" { $Preset = "gpu" }
            default { $Preset = "standard" }
        }
    }
}

if ([string]::IsNullOrWhiteSpace($Extras)) {
    switch ($Preset) {
        "light"    { $Extras = "native" }
        "gpu"      { $Extras = "native,image,studio" }
        default    { $Extras = "native,image,studio" }
    }
}
if ($Preset -eq "gpu") { $InstallTriton = $true }
Write-Host "    Selected preset: $Preset (extras: $Extras)" -ForegroundColor Green

# --- Step 3: Prepare isolated .venv & install Nexus AI ---
Write-Step "3/5" "Installing Nexus AI packages..."
$TargetPy = $PyExe
if (-not $NoVenv) {
    if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
        Write-Host "    Creating clean virtual environment in .venv..." -ForegroundColor Gray
        & $PyExe -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv (exit code $LASTEXITCODE)" }
    }
    $TargetPy = Join-Path $VenvDir "Scripts\python.exe"
    Write-Host "    Using virtual environment: $TargetPy" -ForegroundColor Green
}

& $TargetPy -m pip install --upgrade pip -q
if ([string]::IsNullOrWhiteSpace($Extras)) {
    & $TargetPy -m pip install -e $Root
} else {
    & $TargetPy -m pip install -e "${Root}[${Extras}]"
}
if ($LASTEXITCODE -ne 0) {
    throw "pip install failed with exit code $LASTEXITCODE"
}

if ($Preset -eq "gpu") {
    Write-Host "    Installing PyTorch CUDA 12.4 + Diffusers + Transformers + Accelerate..." -ForegroundColor Cyan
    & $TargetPy -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) { Write-Warning "PyTorch CUDA install returned code $LASTEXITCODE." }
    & $TargetPy -m pip install diffusers transformers accelerate
}

if ($InstallTriton) {
    Write-Host "    Installing triton-windows for NF3/NF4 -> FP8 GPU acceleration..." -ForegroundColor Cyan
    & $TargetPy -m pip install "triton-windows>=3.2.0"
    if ($LASTEXITCODE -ne 0) { Write-Warning "triton-windows install returned code $LASTEXITCODE (optional)." }
}

# --- Step 4: Download SHA-256 verified CPU-matched native engine ---
Write-Step "4/5" "Detecting your CPU & downloading verified nexus-engine ($Version)..."
if (-not $SkipEngine) {
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    & $TargetPy -m nexus_simple.nexus_cli download-engine --version $Version --isa $Isa --repo $Repo --dest $EnginePath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to download/verify nexus-engine binary (exit code $LASTEXITCODE). Check internet connection or run 'python start.py build'."
    }
} else {
    Write-Host "    Skipped engine download (-SkipEngine)." -ForegroundColor Yellow
}

# --- Step 5: Create user-friendly double-click launchers & run doctor ---
Write-Step "5/5" "Creating double-click launchers & verifying setup..."
$StudioBat = Join-Path $Root "Start-Nexus-Studio.bat"
@"
@echo off
chcp 65001 >nul
title Nexus Studio
cd /d "%~dp0"
"$TargetPy" -m nexus_simple.nexus_cli studio %*
pause
"@ | Set-Content -Encoding ASCII $StudioBat

$DoctorBat = Join-Path $Root "Nexus-Doctor.bat"
@"
@echo off
chcp 65001 >nul
title Nexus AI — Environment Doctor
cd /d "%~dp0"
"$TargetPy" -m nexus_simple.nexus_cli doctor
echo.
pause
"@ | Set-Content -Encoding ASCII $DoctorBat

Write-Host "    Created quick launchers:" -ForegroundColor Green
Write-Host "      * Start-Nexus-Studio.bat  (double-click to open Nexus Studio)" -ForegroundColor White
Write-Host "      * Nexus-Doctor.bat        (double-click to inspect GPU/CPU status)" -ForegroundColor White
Write-Host ""

& $TargetPy -m nexus_simple.nexus_cli doctor

Write-Host ""
Write-Host "Ready! Quick commands (inside .venv or via the .bat launchers):" -ForegroundColor Green
Write-Host "  1. Open Web Studio :  double-click Start-Nexus-Studio.bat" -ForegroundColor White
Write-Host "  2. Check hardware  :  double-click Nexus-Doctor.bat" -ForegroundColor White
Write-Host "  3. Draw an image   :  .\.venv\Scripts\nexus draw `"cyberpunk lighthouse`" -o out.png" -ForegroundColor White
Write-Host "  4. Run local GGUF  :  .\.venv\Scripts\nexus native --model model.gguf `"Hello!`"" -ForegroundColor White
