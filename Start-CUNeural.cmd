@echo off
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\start_windows.ps1"
set "result=%errorlevel%"
if not "%result%"=="0" if not "%result%"=="130" pause
exit /b %result%
