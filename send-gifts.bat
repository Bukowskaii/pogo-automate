@echo off
REM Send gifts routine. Asks which phone; the account is read off the screen.
if not defined WD_RELAUNCHED (
    set WD_RELAUNCHED=1
    start "Send Gifts" conhost.exe cmd /c "%~f0"
    exit /b
)
title Send Gifts
mode con: cols=120 lines=12
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m tools.launch gifts
pause
