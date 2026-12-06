# Backs up the game's save data before training (Unity saves under LocalLow by default).
param([string]$Out = "$env:USERPROFILE\CUNeural\save-backups")
$ErrorActionPreference = 'Stop'
$candidates = Get-ChildItem "$env:USERPROFILE\AppData\LocalLow" -Directory -ErrorAction SilentlyContinue |
  ForEach-Object { Get-ChildItem $_.FullName -Directory -ErrorAction SilentlyContinue } |
  Where-Object { $_.Name -like '*Casualties*' }
if (-not $candidates) { Write-Host "No save folder found under LocalLow; nothing to back up."; exit 0 }
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
foreach ($c in $candidates) {
  $dst = Join-Path $Out "$($c.Name)-$stamp.zip"
  New-Item -ItemType Directory -Force $Out | Out-Null
  Compress-Archive -Path "$($c.FullName)\*" -DestinationPath $dst
  Write-Host "Backed up $($c.FullName) -> $dst"
}
