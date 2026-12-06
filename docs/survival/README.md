# Survival agent (PPO-002 upgrade) — status and usage

Branch: `claude/survival-upgrade`. Everything here is **work in progress**; the
verification column says what has actually been shown on the real game.

## Pieces

| Module | What it does | Verified how |
| --- | --- | --- |
| `cuneural/actions.py` | Factorized `MultiDiscrete` actions (`cu-actions-v2`): move, jump, hold, aim (grid relative to the player), mouse button, UI key. Unverified sub-actions are masked; the executor always releases inputs | unit tests; MaskablePPO respects the mask |
| `cuneural/survival_reward.py` | Fail-closed reward from bridge world positions (never camera motion): first-visit 2-D cells, stall, wall-push, escape-after-stall, dead-end flag, teleport latch; mining / vitals / fall / death only when their signals are verified | unit tests |
| `cuneural/tileworld.py` | **Mock** seeded tile world (dirt to mine, rock steps to jump, walls with plugs) with the bridge state schema | unit tests; results labelled `mock` |
| `cuneural/survival_env.py` | Gym env: pixels in, factorized actions out, reward from bridge state (not observed by the policy). Backends `tileworld` and `game` | unit tests (mock); real-game smoke in `bridge-windows` CI |
| `cuneural/curriculum.py` | Stages 0–12, blocked while their controls/signals are unverified; promotion needs ≥5 seeds and the same data source | unit tests |
| `scripts/train_survival.py` | Equal-condition comparison: random, PPO, MaskablePPO, RecurrentPPO (CNN, same obs/actions/reward), eval over 8 seeds | mock only so far |
| `scripts/run_survival.py` | Train/play runner: checkpoints, resume, pause/resume/stop, Pause / Ctrl+Shift+X emergency stop, STOP file, input release on every exit path, foreground check | mock locally; real game in CI |
| `cuneural/launcher.py` | Windows GUI (tkinter): pickers, mode/algo/device/steps/time, live action + reward components, return graph, checkpoints, emergency stop | command builder unit-tested; window smoke in CI |
| `windows/*.ps1`, `windows/run_launcher.bat` | venv install (CPU or CUDA torch), research-copy bridge install (original game untouched, BepInEx sha256-pinned), save backup | `install_bridge.ps1` runs in CI |

## Run (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File windows\install.ps1            # add -Cuda for an NVIDIA GPU
powershell -ExecutionPolicy Bypass -File windows\install_bridge.ps1 -Game "C:\...\CasualtiesUnknown.exe"
powershell -ExecutionPolicy Bypass -File windows\backup_saves.ps1
windows\run_launcher.bat
```

In the launcher choose the research-copy exe printed by `install_bridge.ps1`, the
config `configs/cu-1.0.1-windows-survival.json`, mode, algorithm and device.
**Pause/Break**, **Ctrl+Shift+X** or the red button stops everything and releases all keys and buttons.
Input is sent only while the game window has focus.

Mock (any OS): `python scripts/train_survival.py --config configs/mock-survival.json`.

## What is NOT done / not verified (honest list)

* Mining on the real game: the **control** is verified (left button held on an
  aimed adjacent block removes it, 3/3 scripted trials) and enabled in the game
  config; the removal counter used for the mining **reward** is verified (3/3) and the
  reward term is on (capped). No policy has learned to mine on the real game yet.
* Open-floor jump (unknown condition), death (not observable in Basic Training),
  vitals rewards (need controlled tests), UI panel use (open/closed state unread).
* No trained policy beats the random reference on the mock yet at 30k steps.
* No real-game training beyond CI smoke runs; no gameplay video published
  (`publish_actual_media` stays false without owner approval).
