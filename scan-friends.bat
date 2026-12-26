@echo off
REM Friends-list roster scan (only ever scrolls, never taps a friend or a gift). Asks which phone; the account is read off the screen.
if not defined WD_RELAUNCHED (
    set WD_RELAUNCHED=1
    start "Scan Friends" conhost.exe cmd /c "%~f0"
    exit /b
)
title Scan Friends
mode con: cols=120 lines=12
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m tools.launch scan
pause
