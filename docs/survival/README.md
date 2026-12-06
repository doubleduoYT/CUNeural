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
- Run 47662951255: 3 Windows runners in parallel, 270 min each. MaskablePPO really resumed from 47650229678; recurrent_dynmask and recurrent_masked started fresh.
  - Steps: MaskablePPO 12,960, recurrent_masked 10,460, recurrent_dynmask 9,300. The recurrent policies are slower per step.
  - Behaviour, from the first 14 episodes per algorithm (the log summary is truncated):

| algo | cells, first 3 eps | cells, last 3 eps | max distance, first 3 | max distance, last 3 | unpaid blocks mined in place per episode |
| --- | --- | --- | --- | --- | --- |
| MaskablePPO | 8.7 | 2.3 | 17.3 | 2.8 | 61 |
| recurrent_masked | 10.7 | 1.7 | 19.0 | 0.4 | 31 |
| recurrent_dynmask | 6.3 | 1.0 | 9.4 | 0.1 | 51 |

  - Reading: every policy drifted towards **standing still** while still clicking blocks that no longer pay. No pod escape was learned.
    - Likely cause: consciousness loss after falls cost up to −1 per step (vitals cap 20 × 0.05). In the sampled MaskablePPO rewards that summed to −4.96, against +1.0 for novelty.
    - Fix (1e897f1): vitals cap 2, novelty 0.4; the one-off fall penalty is unchanged. Next run 47691657074 resumes all three.
  - Launcher self-test with each trained model on the real game: **passed for all 3**. Steps were shown in the GUI, and the emergency stop killed the agent process and the game.
  - Windows packages: 73 whitelisted files each, no game files, plus a `MODEL_CARD.json` that labels the model as an early real-game policy with no skill claim.
    - [maskable](https://github.com/doubleduoYT/CUNeural/actions/runs/47662951255/artifacts/16005087150)
    - [recurrent_dynmask](https://github.com/doubleduoYT/CUNeural/actions/runs/47662951255/artifacts/16004981750)
    - [recurrent_masked](https://github.com/doubleduoYT/CUNeural/actions/runs/47662951255/artifacts/16004842015)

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

- **Phase 1** (run 47652600159): 5-level curriculum with 25 % replay, 3 seeds per arm, time-boxed at 300 min per job. The steps reached differ by speed: about 5M for the feed-forward arms, 2.6–3.0M for the recurrent ones.
  - Per-seed numbers are from the job logs. The left_start value is the stochastic evaluation on 8 held-out seeds at the arm's level when training stopped.

| arm | seeds reaching level 5 (step) | at the end of training | final eval on all levels (finished arms) |
| --- | --- | --- | --- |
| random | 0/3 | – | nothing solved |
| PPO (env refuses masked actions) | 0/3 | all 3 collapsed at level 4 (left_start 0) | only level 1 (and level 2 for seed 2) retained |
| MaskablePPO | 1/3 (0.9M) | seed 1: level 5, left_start 1.0; seeds 0 and 2 collapsed at levels 3 and 4 | seed 1 solves levels 1–5 (left_start 1, 1, 1, 0.875, 1); seeds 0 and 2 fewer |
| MaskablePPO + RND | 3/3 (0.9M, 2.4M, 2.9M) | level 5, left_start 0.0 / 0.5 / 0.0 (2 of 3 collapsed) | seed 1: levels 1, 2 and 4 |
| RecurrentPPO | 2/3 (2.4M, 2.6M) | level 5 left_start 0.63 (seed 0); seed 2 just promoted; seed 1 collapsed at level 4 | time-boxed before the final eval |
| **Recurrent + static mask** | **3/3 (1.8M, 2.2M, 1.2M)** | level 5, left_start 0.5 / 1.0 / 0.75; **no seed collapsed** | time-boxed before the final eval |

- Selection, mock only:
  - **Strongest arm across seeds:** recurrent + static mask (`recurrent_masked`). It is the only arm where every seed reached the hardest level, it got there in the fewest steps, and no seed collapsed.
  - **Strongest single checkpoint for retention:** MaskablePPO seed 1, the only policy with a measured pass on all 5 levels.
  - The all-level retention of the recurrent arms is still unmeasured. Phase 2 measures it.
- Main problem found: **collapse after promotion**. 7 of 15 learned runs ended in a do-nothing policy that stays in the start chamber (cells 7.25, mined 0, stalled), even with 25 % replay, and forgot levels they had passed.
- **Phase 2** (run 47669611472): every arm resumes on the 7-level curriculum (adds the climb-then-mine level 6 and the mixed level 7) up to 10M steps. recurrent_dynmask starts fresh and is compared at equal step counts. Each arm also records a labelled mock video.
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
