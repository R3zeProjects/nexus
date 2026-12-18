@echo off
chcp 65001 >nul
title Nexus AI v0.7.4 — Installer
cd /d "%~dp0"

echo ============================================================
echo   Nexus AI v0.7.4 — Easy Windows Installer
echo   Local AI: Memory + LLM + Image Generation + Studio
echo ============================================================
echo.

REM Check if Python 3.10+ is available
set "PY_CMD="
where py >nul 2>&1
if %ERRORLEVEL%==0 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if %ERRORLEVEL%==0 set "PY_CMD=py -3"
)
if "%PY_CMD%"=="" (
    where python >nul 2>&1
    if %ERRORLEVEL%==0 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
        if %ERRORLEVEL%==0 set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [!] Python 3.10 or newer was not found on this PC.
    echo.
    where winget >nul 2>&1
    if %ERRORLEVEL%==0 (
        set /p INSTALL_PY="Install Python 3.12 automatically via Windows winget? [Y/n]: "
        if /i not "%INSTALL_PY%"=="n" (
            echo Installing Python 3.12...
            winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
            echo.
            echo Python installed! Please CLOSE this window and double-click Install-Nexus.bat again.
            pause
            exit /b 0
        )
    )
    echo Please download Python 3.12 from: https://www.python.org/downloads/
    echo IMPORTANT: Check the box "Add python.exe to PATH" during Python setup!
    echo Then double-click Install-Nexus.bat again.
    pause
    exit /b 1
)

echo Launching PowerShell installer (bypassing script policy safely)...
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RC=%ERRORLEVEL%"

echo.
if %RC%==0 (
    echo ============================================================
    echo   Installation finished successfully!
    echo   You can now double-click Start-Nexus-Studio.bat to begin.
    echo ============================================================
) else (
    echo ============================================================
    echo   Installation stopped with error code %RC%.
    echo   Scroll up to see the exact message, or check docs\USAGE-GUIDE-RU.md
    echo ============================================================
)
pause
exit /b %RC%
