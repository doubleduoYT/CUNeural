param(
    [string]$GameExe,
    [double]$Hours = 8,
    [int]$MaxSteps = 0,
    [int]$ChunkSteps = 1024,
    [int]$SaveEvery = 256,
    [string]$Out = 'runs/local-exploration',
    [string]$Checkpoint = 'starter/latest.zip',
    [string]$PpoOverrides,
    [switch]$ChooseGame,
    [switch]$AllowExistingProfile
)

$ErrorActionPreference = 'Stop'
$interactive = $PSBoundParameters.Count -eq 0 -or $ChooseGame
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ($Hours -le 0 -or $MaxSteps -lt 0) { throw 'Supply a positive duration and a nonnegative step limit.' }
    $settings = Join-Path $Out 'launcher-game.txt'
    if (-not $GameExe -and -not $ChooseGame -and (Test-Path -LiteralPath $settings -PathType Leaf)) {
        $saved = (Get-Content -LiteralPath $settings -Raw).Trim()
        if ($saved -and (Test-Path -LiteralPath $saved -PathType Leaf)) { $GameExe = $saved }
    }
    if (-not $GameExe -or $ChooseGame) {
        Add-Type -AssemblyName System.Windows.Forms
        $picker = New-Object System.Windows.Forms.OpenFileDialog
        try {
            $picker.Title = 'Choose your Casualties: Unknown v1.0.1 executable'
            $picker.Filter = 'Casualties Unknown (CasualtiesUnknown.exe)|CasualtiesUnknown.exe|Windows executables (*.exe)|*.exe'
            if ($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { return }
            $GameExe = $picker.FileName
        } finally {
            $picker.Dispose()
        }
    }
    $game = Get-Item -LiteralPath $GameExe
    if ($game.PSIsContainer -or $game.Extension -ne '.exe') { throw 'Choose the extracted Windows game executable.' }
    if (-not ((Test-Path -LiteralPath (Join-Path $Out 'latest.zip') -PathType Leaf) -or
              (Test-Path -LiteralPath $Checkpoint -PathType Leaf))) {
        throw 'The starter checkpoint is missing. Extract the whole Windows training package first.'
    }

    if ($interactive -and -not $AllowExistingProfile) {
        $profilePath = Join-Path $env:USERPROFILE 'AppData\LocalLow\Orsoniks\CasualtiesUnknown'
        $marker = Join-Path $Out 'game_profile.json'
        $knownProfile = if (Test-Path -LiteralPath $marker -PathType Leaf) {
            Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json
        }
        if ($knownProfile -ne $profilePath -and ((Test-Path -LiteralPath $profilePath) -or
            (Test-Path -LiteralPath 'HKCU:\Software\Orsoniks\CasualtiesUnknown'))) {
            Add-Type -AssemblyName System.Windows.Forms
            $answer = [System.Windows.Forms.MessageBox]::Show(
                'This Windows account has C:U save data. Training starts new expeditions and can change this data. Back up the profile and continue?',
                'CUNeural game profile',
                [System.Windows.Forms.MessageBoxButtons]::YesNo,
                [System.Windows.Forms.MessageBoxIcon]::Warning,
                [System.Windows.Forms.MessageBoxDefaultButton]::Button2)
            if ($answer -ne [System.Windows.Forms.DialogResult]::Yes) { return }
            $AllowExistingProfile = $true
        }
    }

    $python = '.\.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        & "$PSScriptRoot\setup_windows.ps1"
    } else {
        & $python -c 'import torch, sb3_contrib, cv2, mss, pyautogui, psutil, tensorboard'
        if ($LASTEXITCODE -ne 0) { & "$PSScriptRoot\setup_windows.ps1" }
    }
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Set-Content -LiteralPath $settings -Value $game.FullName -Encoding UTF8
    $arguments = @('-m', 'scripts.train_local', '--game-exe', $game.FullName, '--out', $Out,
                   '--checkpoint', $Checkpoint, '--hours',
                   $Hours.ToString([Globalization.CultureInfo]::InvariantCulture),
                   '--chunk-steps', $ChunkSteps, '--save-every', $SaveEvery)
    if ($PpoOverrides) { $arguments += @('--ppo-overrides', $PpoOverrides) }
    if ($MaxSteps) { $arguments += @('--max-steps', $MaxSteps) }
    if ($AllowExistingProfile) { $arguments += '--allow-existing-profile' }
    & $python @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
