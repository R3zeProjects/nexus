<#
.SYNOPSIS
    One-command Windows installer for Nexus AI v0.7.3 with automatic CPU ISA selection.
    Installs the unified Python package (nexus_simple + nexus_image + nexus_studio),
    probes host CPU capabilities (AVX-512 / AVX2 / AVX / SSE4.2), downloads the optimal
    prebuilt static nexus-engine binary, verifies SHA256, and hardware smoke-tests it
    with automatic fallback down the ISA ladder.

.EXAMPLE
    .\install.ps1
    .\install.ps1 -Isa avx2
    .\install.ps1 -Extras "all" -InstallTriton
    .\install.ps1 -SkipEngine
#>
param(
    [string]$Version = "v0.7.3",
    [ValidateSet("auto", "avx512", "avx2", "avx", "sse42")]
    [string]$Isa = "auto",
    [string]$Extras = "native,image,studio",
    [string]$Python = "python",
    [switch]$SkipEngine,
    [switch]$InstallTriton
)

$ErrorActionPreference = "Stop"
$Repo = "R3zeProjects/nexus"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir = Join-Path $Root "bin"
$EnginePath = Join-Path $BinDir "nexus-engine.exe"

Write-Host "==> Installing Nexus AI ($Version, isa=$Isa) from $Root" -ForegroundColor Cyan

if ([string]::IsNullOrWhiteSpace($Extras)) {
    & $Python -m pip install -e $Root
} else {
    & $Python -m pip install -e "${Root}[${Extras}]"
}
if ($LASTEXITCODE -ne 0) {
    throw "pip install failed with exit code $LASTEXITCODE"
}

if ($InstallTriton) {
    Write-Host "==> Installing triton-windows for NF3/NF4 -> FP8 acceleration..." -ForegroundColor Cyan
    & $Python -m pip install "triton-windows>=3.2.0"
}

if (-not $SkipEngine) {
    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    Write-Host "==> Probing CPU instruction sets & downloading optimal nexus-engine ($Version)..." -ForegroundColor Cyan
    & $Python -m nexus_simple.nexus_cli download-engine --version $Version --isa $Isa --repo $Repo --dest $EnginePath
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install matching nexus-engine binary (exit code $LASTEXITCODE)"
    }
}

Write-Host ""
Write-Host "==> Running nexus doctor..." -ForegroundColor Cyan
& $Python -m nexus_simple.nexus_cli doctor
