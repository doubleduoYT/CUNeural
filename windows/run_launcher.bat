@echo off
rem CUNeural launcher. Pause/Break or Ctrl+Shift+X = emergency stop (releases all inputs).
cd /d "%~dp0\.."
if not exist .venv\Scripts\python.exe (
  echo Run windows\install.ps1 first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m cuneural.launcher
