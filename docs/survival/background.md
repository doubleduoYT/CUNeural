# Experimental background mode

Separate BepInEx plugin; enabled only when the new runner provides a fresh local
temporary directory. It redirects supported Unity legacy input calls in
Assembly-CSharp, not Windows desktop input. The existing bridge and original
game are untouched. No focus spoofing or arbitrary game method execution.
Capture uses Unity's end-of-frame screenshot API, not MSS desktop grabs.

Close C:U and the old launcher. In the already installed project:
```powershell
powershell -ExecutionPolicy Bypass -File windows\install_background.ps1
.\.venv\Scripts\python.exe scripts\run_background.py
```
Enter YES, manually enter a normal expedition on open terrain, then switch to
another application without minimizing the game. The runner checks actual
unfocused rendering, advancing frame IDs, virtual key reads and directional
world-position changes for BOTH left and right. Failure stops without training.
If the probe passes, repeat with `--train --steps 256 --seconds 900`.
The runner requires the same checks each session. Mouse, jump and UI are
masked in background training until separately verified. This is a movement
experiment, not proof of learned mining or survival. Leave the game open
behind other windows; minimized rendering may stall. Stop with Pause/Break,
Ctrl+Shift+X, Ctrl+C in console or a STOP file. Virtual action leases expire
in at most three seconds; idle virtual-input mode expires five seconds later.
The game remains open for normal exit.

Limitations: C# build, Harmony interception coverage, Unity background capture,
and actual gameplay have not been tested on Windows by ChatGPT. Legacy input
calls through other assemblies, axis APIs or game focus-dependent logic may
not be handled. Do not remove the foreground safety gate from old runner.
No game binary, screenshot or checkpoint is committed. Local temporary frame
files may remain after interruption; do not publish them.
