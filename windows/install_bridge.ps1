# Installs BepInEx 5 + the CUNeural bridge into a RESEARCH COPY of the game.
# The original game folder is never modified: it is copied to -Dest first.
# Usage: powershell -ExecutionPolicy Bypass -File windows\install_bridge.ps1 -Game "C:\...\CasualtiesUnknown.exe" [-Dest "C:\CUNeural\game"]
param([Parameter(Mandatory)][string]$Game, [string]$Dest = "$env:USERPROFILE\CUNeural\research-game")
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$src = Split-Path -Parent (Resolve-Path $Game)
if ((Resolve-Path $src).Path -eq (Resolve-Path -ErrorAction SilentlyContinue $Dest).Path) { throw "Dest must differ from the original game folder" }
Write-Host "Copying game to research copy: $Dest"
New-Item -ItemType Directory -Force $Dest | Out-Null
Copy-Item "$src\*" $Dest -Recurse -Force
$bepUrl = "https://github.com/BepInEx/BepInEx/releases/download/v5.4.23.2/BepInEx_win_x64_5.4.23.2.zip"
$bepSha = "f752ce4e838f4c305b9da1404b6745f2cff23b8bfd494f79f0c84d0a01f59b46"
$zip = Join-Path $env:TEMP "bepinex_5.4.23.2.zip"
Invoke-WebRequest $bepUrl -OutFile $zip
if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $bepSha) { throw "BepInEx sha256 mismatch" }
Expand-Archive $zip -DestinationPath $Dest -Force
New-Item -ItemType Directory -Force "$Dest\BepInEx\config", "$Dest\BepInEx\plugins" | Out-Null
# The game destroys stray scene objects, including BepInEx's manager object.
Set-Content "$Dest\BepInEx\config\BepInEx.cfg" "[Chainloader]`r`nHideManagerGameObject = true`r`n"
$m = "$Dest\CasualtiesUnknown_Data\Managed"; $core = "$Dest\BepInEx\core"
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
  $vs = & $vswhere -latest -property installationPath
  if ($vs) { $r = Get-ChildItem "$vs\MSBuild" -Recurse -Filter csc.exe -ErrorAction SilentlyContinue | Where-Object FullName -like '*Roslyn*' | Select-Object -First 1; if ($r) { $csc = $r.FullName } }
}
Write-Host "Compiling bridge with $csc"
& $csc /nologo /noconfig /nostdlib /target:library /langversion:7.3 `
  "/r:$m\mscorlib.dll" "/r:$m\System.dll" "/r:$m\System.Core.dll" "/r:$m\netstandard.dll" `
  "/r:$m\UnityEngine.dll" "/r:$m\UnityEngine.CoreModule.dll" "/r:$m\UnityEngine.InputLegacyModule.dll" `
  "/r:$core\BepInEx.dll" "/r:$core\0Harmony.dll" `
  "/out:$Dest\BepInEx\plugins\CUNeuralBridge.dll" "$root\mod\CUNeuralBridge\Plugin.cs"
if ($LASTEXITCODE) { throw "bridge compile failed" }
Write-Host "Bridge installed. Use this exe in the launcher: $Dest\CasualtiesUnknown.exe"
