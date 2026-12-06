# Compile the updated read-only terrain bridge into the existing research copy.
# No game copy or download. Back up the current bridge DLL before replacement.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$s = Get-Content "$env:USERPROFILE\.cuneural_launcher.json" -Raw | ConvertFrom-Json
$exe = (Resolve-Path $s.game).Path
$dest = Split-Path -Parent $exe
$research = (Resolve-Path "$env:USERPROFILE\CUNeural\research-game").Path
if ($dest -ne $research) { throw "This installer only accepts the existing CUNeural research-game folder." }
if (Get-Process CasualtiesUnknown -ErrorAction SilentlyContinue) { throw "Close all C:U instances before installing." }
$m = Join-Path $dest "CasualtiesUnknown_Data\Managed"
$core = Join-Path $dest "BepInEx\core"
$plugins = Join-Path $dest "BepInEx\plugins"
if (!(Test-Path "$plugins\CUNeuralBridge.dll")) { throw "Existing research bridge missing." }
$csc = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
$vswhere = "$([Environment]::GetEnvironmentVariable('ProgramFiles(x86)'))\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
  $vs = & $vswhere -latest -property installationPath
  if ($vs) {
    $r = Get-ChildItem "$vs\MSBuild" -Recurse -Filter csc.exe -ErrorAction SilentlyContinue | Where-Object FullName -like '*Roslyn*' | Select-Object -First 1
    if ($r) { $csc = $r.FullName }
  }
}
$refs = @("mscorlib.dll","System.dll","System.Core.dll","netstandard.dll","UnityEngine.dll","UnityEngine.CoreModule.dll","UnityEngine.InputLegacyModule.dll","UnityEngine.ScreenCaptureModule.dll","UnityEngine.ImageConversionModule.dll")
$argsList = @("/nologo","/noconfig","/nostdlib","/target:library","/langversion:7.3")
foreach ($ref in $refs) {
  if (!(Test-Path "$m\$ref")) { throw "Missing Unity reference: $ref" }
  $argsList += "/r:$m\$ref"
}
$argsList += "/r:$core\BepInEx.dll"
$argsList += "/r:$core\0Harmony.dll"
$tmp = Join-Path $env:TEMP ("CUNeuralDepthBridge-" + [guid]::NewGuid() + ".dll")
$argsList += "/out:$tmp"
$argsList += "$root\mod\CUNeuralBridge\Plugin.cs"
& $csc @argsList
if ($LASTEXITCODE -ne 0 -or !(Test-Path $tmp)) { throw "Terrain bridge compile failed. Existing bridge unchanged." }
Copy-Item "$plugins\CUNeuralBridge.dll" "$dest\BepInEx\CUNeuralBridge-before-depth-$([guid]::NewGuid()).dll.bak"
Move-Item $tmp "$plugins\CUNeuralBridge.dll" -Force
Write-Host "Updated terrain bridge installed; previous DLL backed up."
