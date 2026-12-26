@echo off
REM One GO Plus watchdog for every phone (tools/watchdog.py)
if not defined WD_RELAUNCHED (
    set WD_RELAUNCHED=1
    start "Go Plus - all phones" conhost.exe cmd /c "%~f0"
    exit /b
)
title Go Plus - all phones
mode con: cols=130 lines=16
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m tools.watchdog
pause
