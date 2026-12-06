# CUNeural Windows install: Python venv + dependencies (no game files are downloaded or bundled).
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File windows\install.ps1 [-Cuda]
param([switch]$Cuda, [string]$Python = "py -3.11")
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Write-Host "Creating .venv with $Python (Python 3.11 recommended; PyTorch wheels may lag behind newer Pythons)"
Invoke-Expression "$Python -m venv .venv"
$py = Join-Path $root ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($Cuda) { & $py -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 }
else       { & $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 }
& $py -m pip install -r requirements.txt
& $py -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"
Write-Host "Done. Next: windows\install_bridge.ps1 -Game <path to CasualtiesUnknown.exe>, then windows\run_launcher.bat"
