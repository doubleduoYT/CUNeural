# Local repair runner (experimental)

The existing launcher and model are untouched. Use the already installed
research copy and existing Python 3.11 venv. Close old C:U/launcher runs, copy
scripts/run_survival_repair.py and windows/run_survival_repair.bat into the
matching folders of your existing project, and run the new BAT.

The runner reads game/config paths from ~/.cuneural_launcher.json. Default:
MaskablePPO, CPU, 256 requested steps, 900 seconds. Use the exact calibrated
1024x768 fullscreen game, primary display origin (0,0), 100% scaling.

* Type YES. Manually enter a normal expedition. Once a character is present,
  press F8 while the game owns foreground. The bridge verifies unique player,
  position, render size, client geometry and advancing frames. Tutorial
  forced-alive and unknown states are rejected.
* First 20 steps report intended and executed input, world-coordinate delta
  and observed Unity input counts; later every 20 steps. These logs are local.
* Focus loss interrupts the action, releases inputs, discards the incomplete
  PPO rollout, and waits for F8 in the game again. No stale observation is
  reused. Existing exploration history is retained in the same world.
* Pause/Break or Ctrl+Shift+X requests cooperative stop, or create STOP in the
  run folder. Keys are polled; stop is not guaranteed instantaneous during
  socket calls/optimizer work. The game remains open for normal save/exit.
* New completed updates only are saved to a fresh runs/repair_* folder.
  --steps 1024 --seconds 1800 or --model path.zip can be used from CMD.

Manual setup is not learned behavior. This does not implement a fresh-world
reset or prove real-world movement/mining. Synthetic tests do not verify
Windows APIs, actual game timing, DPI or the owner's local modified code.
Do not use untrusted checkpoints. No automatic workflow dispatch, game
files or model redistribution are included.
