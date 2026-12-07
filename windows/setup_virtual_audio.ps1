# Give a headless Windows runner a sound device so the game's audio can be captured.
# Hosted runners have no audio endpoint, so the game is silent and ffmpeg has nothing to record.
# This installs the VB-CABLE virtual audio driver (downloaded at run time from its publisher,
# never stored in the repository), makes "CABLE Input" the default playback device and prints
# the DirectShow capture device that carries the sound ("CABLE Output ...").
# Output: the last line is the dshow audio device name, or "none" when anything failed.
# Runner-only: it changes system audio settings, so do not run it on your own PC.
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
$work = Join-Path $env:RUNNER_TEMP 'vbcable'
New-Item -ItemType Directory -Force -Path $work | Out-Null

foreach ($s in 'AudioEndpointBuilder', 'Audiosrv') {
    Set-Service -Name $s -StartupType Automatic -ErrorAction SilentlyContinue
    Start-Service -Name $s -ErrorAction SilentlyContinue
    Write-Host "service ${s}: $((Get-Service $s -ErrorAction SilentlyContinue).Status)"
}

$zip = Join-Path $work 'vbcable.zip'
$ok = $false
foreach ($v in '45', '44', '43', '42') {
    try {
        Invoke-WebRequest -UseBasicParsing -Uri "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack$v.zip" -OutFile $zip
        $ok = $true; Write-Host "downloaded driver pack $v"; break
    } catch { Write-Host "pack $v not available" }
}
if (-not $ok) { Write-Host 'driver download failed'; 'none'; exit 0 }
Expand-Archive -Force $zip -DestinationPath $work

# Trust the driver publisher first, so the silent install shows no confirmation prompt.
$cat = Get-ChildItem $work -Recurse -Filter *.cat | Select-Object -First 1
if ($cat) {
    $cert = (Get-AuthenticodeSignature $cat.FullName).SignerCertificate
    if ($cert) {
        $store = New-Object System.Security.Cryptography.X509Certificates.X509Store('TrustedPublisher', 'LocalMachine')
        $store.Open('ReadWrite'); $store.Add($cert); $store.Close()
        Write-Host "trusted publisher: $($cert.Subject)"
    }
}
$setup = Get-ChildItem $work -Recurse -Filter 'VBCABLE_Setup_x64.exe' | Select-Object -First 1
if (-not $setup) { Write-Host 'setup exe missing'; 'none'; exit 0 }
$p = Start-Process -FilePath $setup.FullName -ArgumentList '-i', '-h' -Wait -PassThru
Write-Host "driver setup exit $($p.ExitCode)"
Start-Sleep -Seconds 5
Restart-Service -Name Audiosrv -Force -ErrorAction SilentlyContinue

# Capture privacy: Windows blocks recording devices for desktop apps unless microphone access is allowed
# (ffmpeg's dshow then fails with "Could not find output pin from audio only capture device").
$cs = 'SOFTWARE\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone'
foreach ($k in "HKLM:\$cs", "HKCU:\$cs", "HKCU:\$cs\NonPackaged") {
    New-Item -Path $k -Force | Out-Null
    Set-ItemProperty -Path $k -Name Value -Value 'Allow'
}
$pol = 'HKLM:\SOFTWARE\Policies\Microsoft\Windows\AppPrivacy'
New-Item -Path $pol -Force | Out-Null
Set-ItemProperty -Path $pol -Name LetAppsAccessMicrophone -Value 1 -Type DWord
Restart-Service -Name Audiosrv -Force -ErrorAction SilentlyContinue
Write-Host 'microphone access allowed (capture privacy)'

Get-PnpDevice -Class AudioEndpoint -ErrorAction SilentlyContinue |
    ForEach-Object { Write-Host "endpoint: $($_.FriendlyName) [$($_.Status)]" }

# Default playback device -> CABLE Input (so the game plays into the cable).
try {
    if (-not (Get-Module -ListAvailable AudioDeviceCmdlets)) {
        Install-PackageProvider -Name NuGet -Force -Scope CurrentUser | Out-Null
        Install-Module AudioDeviceCmdlets -Force -Scope CurrentUser -AllowClobber
    }
    Import-Module AudioDeviceCmdlets
    $play = Get-AudioDevice -List | Where-Object { $_.Type -eq 'Playback' -and $_.Name -like '*CABLE Input*' } | Select-Object -First 1
    if ($play) { Set-AudioDevice -ID $play.ID | Out-Null; Write-Host "default playback: $($play.Name)" }
    else { Write-Host 'no CABLE Input playback device' }
} catch { Write-Host "could not set the default device: $($_.Exception.Message)" }

$ff = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $ff) { $ff = 'C:\ProgramData\chocolatey\bin\ffmpeg.exe' }
$list = & $ff -hide_banner -list_devices true -f dshow -i dummy 2>&1 | Out-String
$dev = ([regex]::Matches($list, '"([^"]*CABLE Output[^"]*)"\s*\(audio\)') | Select-Object -First 1)
if ($dev) { $dev.Groups[1].Value } else { Write-Host 'no CABLE Output capture device'; 'none' }
