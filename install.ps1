<#
.SYNOPSIS
    One-command Windows installer for Nexus AI v0.7.1.
    Installs the unified Python package (nexus_simple + nexus_image + nexus_studio)
    and downloads the prebuilt static nexus-engine-win64-avx2.exe binary (no MSVC needed).

.EXAMPLE
    .\install.ps1
    .\install.ps1 -Extras "all"
    .\install.ps1 -SkipEngine
#>
param(
    [string]$Version = "v0.7.1",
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

Write-Host "==> Installing Nexus AI ($Version) from $Root" -ForegroundColor Cyan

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
    $AssetUrl = "https://github.com/$Repo/releases/download/$Version/nexus-engine-win64-avx2.exe"
    $SumUrl = "https://github.com/$Repo/releases/download/$Version/SHA256SUMS.txt"

    Write-Host "==> Downloading prebuilt nexus-engine ($Version)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $AssetUrl -OutFile $EnginePath -UseBasicParsing

    try {
        $SumsText = (Invoke-WebRequest -Uri $SumUrl -UseBasicParsing).Content
        $ExpectedLine = ($SumsText -split "`r?`n") | Where-Object { $_ -match "nexus-engine-win64-avx2\.exe" } | Select-Object -First 1
        if ($ExpectedLine) {
            $ExpectedHash = ($ExpectedLine.Trim() -split "\s+")[0].ToUpperInvariant()
            $ActualHash = (Get-FileHash -Algorithm SHA256 -Path $EnginePath).Hash.ToUpperInvariant()
            if ($ActualHash -ne $ExpectedHash) {
                Remove-Item -Force $EnginePath -ErrorAction SilentlyContinue
                throw "SHA256 mismatch! Expected $ExpectedHash, got $ActualHash"
            }
            Write-Host "    SHA256 verified: $ActualHash" -ForegroundColor Green
        }
    } catch {
        Write-Warning "Could not verify SHA256SUMS.txt automatically: $_"
    }
    Write-Host "    Installed native engine to $EnginePath" -ForegroundColor Green
}

Write-Host ""
Write-Host "==> Running nexus doctor..." -ForegroundColor Cyan
& $Python -m nexus_simple.nexus_cli doctor
