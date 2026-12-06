@echo off
cd /d "%~dp0\.."
if not exist .venv\Scripts\python.exe (
  echo Existing CUNeural venv not found. Run windows\install.ps1 first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\run_survival_repair.py %*
pause
