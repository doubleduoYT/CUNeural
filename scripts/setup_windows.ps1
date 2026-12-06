$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (-not (Test-Path '.venv\Scripts\python.exe')) {
        if ($env:CUNEURAL_BASE_PYTHON) {
            & $env:CUNEURAL_BASE_PYTHON -m venv .venv
        } else {
            py -3.11 -m venv .venv
        }
        if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.11 with the Windows py launcher first.' }
    }
    $python = '.\.venv\Scripts\python.exe'
    & $python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1'
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
} finally {
    Pop-Location
}
