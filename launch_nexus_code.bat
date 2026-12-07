@echo off
title Nexus Code (nexus-studio)
cd /d "%~dp0"
if exist "C:\Users\r3ze\.venvs\svyaz_cuda\Scripts\python.exe" (
    "C:\Users\r3ze\.venvs\svyaz_cuda\Scripts\python.exe" -m nexus_studio --workspace "%~dp0" %*
) else (
    python -m nexus_studio --workspace "%~dp0" %*
)
pause
