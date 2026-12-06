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

## Results so far (kept separate by data source)

**Actual game, scripted checks** (`docs/bridge/signals.md`)
- Mining control verified, and so is the block-removal counter.
- Open-floor jump verified: holding space ≥0.4 s worked 18/18 over 6 runs.
- Block damage persistence: partial evidence.
- Wall climb / wall jump: **not verified**. The probe found no natural wall ≥7 blocks tall with headroom (caves are 4–6 blocks high), so it now digs its own shaft and compares plain jumps against climb and kick attempts inside it.

**Actual game, PPO** (early policy, no learned skill claimed)
- Run 47628277671: MaskablePPO, 3,300 steps in 120 min. Each episode ended in a crashing template reset, fixed by the soft reset (094e44a).
- Training resumes in `train-game` runs requested through `train-requests/request.json`.
- Run 47650229678: MaskablePPO, 4,420 steps in 120 min (0.62 steps/s). The soft reset removed the crash: 7 full 600-step episodes.
  - Finding 1: the run did **not** resume. The artifact unpacks under `runs/resume/train/checkpoints/` and the loop searched elsewhere. All earlier "resumed" game runs also started fresh. Fixed in 1668f6e.
  - Finding 2 (reward hacking): almost every episode hit the 30-block mining cap while visiting only 1–2 exploration cells. The policy farmed mining in place inside the pod area and did not escape. Fixed with `mining_per_cell: 3`: at most 3 paid blocks per exploration cell, so only digging that goes somewhere keeps paying (test `test_mining_per_cell_cap_stops_farming_in_place`).
  - The 120-step evaluation reached 9 cells, but that is one short episode and not a skill claim.
  - Launcher self-test with the **trained model on the real game** passed: 20 steps shown in the GUI, then the emergency stop killed both the child process and the game.
- Run 47662951255: 3 Windows runners in parallel, 270 min each. MaskablePPO resumed from 47650229678; recurrent_dynmask and recurrent_masked start fresh. Both fixes are in.

**Mock tile world, mining curriculum** (`scripts/compare_report.py`)
- Setup: 400k steps, stochastic evaluation on 8 held-out seeds, gate left_start≥0.7 and passed_mined≥1.
- 4-level curriculum, by arm:

| arm | seeds clearing level 1 | mean steps to level 1 | furthest |
| --- | --- | --- | --- |
| random | 0/2 | – | – |
| MaskablePPO | 2/2 | 125k | level 1 |
| MaskablePPO + RND | 2/2 | 325k | level 2 (seed 1) |
| Recurrent + mask (reduced actions) | 1/2 | 350k (seed 0) | level 1 |
| RecurrentPPO | in progress | | |

- A rerun on the 5-level curriculum with replay is in progress.
- Recurrent + mask: SB3-Contrib has no single algorithm for this. `cuneural/reduced.py` removes the statically masked sub-actions exactly, so RecurrentPPO only sees allowed actions.

## What is NOT done / not verified (honest list)

* Mining on the real game: the **control** is verified (left button held on an
  aimed adjacent block removes it, 3/3 scripted trials) and enabled in the game
  config; the removal counter used for the mining **reward** is verified (3/3) and the
  reward term is on (capped). No policy has learned to mine on the real game yet.
* Wall climb / wall jump, death (not observable in Basic Training), UI panel use
  (open/closed state unread). Vitals reward counts deterioration only.
* Mock policies learn to mine through 1-block and (one seed) 2–3-block plugs; this
  is mock evidence only and does not transfer automatically to the real game.
* Real-game training so far is short (thousands of steps); no gameplay video published
  (`publish_actual_media` stays false without owner approval).
