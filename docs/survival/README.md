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

- Run 47691657074 (rebalanced reward, all three resumed). MaskablePPO, from its job log:
  - Episode 1: 28 cells, 70 units of distance, and it **dug 56 units down** (21 paid and 96 unpaid blocks).
  - All 13 later logged episodes: 1 cell, max_dist < 1, 561 of 600 steps stalled, still clicking blocks.
  - Reading: soft resets keep the same expedition, so every later episode started at the bottom of that pit. The "standing still" in 47662951255 is probably the same trap and not a learned choice; that is not confirmed for 47662951255.
  - Fix (fd899d2): after 2 trapped episodes in a row (≤1 cell, max_dist < 1), training checkpoints, relaunches the game (a fresh expedition) and resumes. The GUI launcher does the same unless the emergency stop was used. The bridge only decides when; nothing moves the player.
  - The launcher self-test with this model on the real game passed again.
  - The recurrent jobs show the same pattern. recurrent_masked dug 126 units down in episode 1 (26 cells, 48 units of distance), then 12 of the next 13 episodes had 1–2 cells. recurrent_dynmask moved 13 and 21 units in two of the first three episodes, then mostly 1–3 cells.
  - Cumulative real-game steps: MaskablePPO 21,560, recurrent_masked 20,600, recurrent_dynmask 18,960. The launcher self-test passed for all 3.
  - Each fresh expedition started with a long dig downward (48–70 units). That is one episode per run, so it is not claimed as a learned skill. The restart gives many fresh-pod episodes to measure it.
  - Windows packages (no game files): [maskable](https://github.com/doubleduoYT/CUNeural/actions/runs/47691657074/artifacts/16016239404), [recurrent_masked](https://github.com/doubleduoYT/CUNeural/actions/runs/47691657074/artifacts/16017334952), [recurrent_dynmask](https://github.com/doubleduoYT/CUNeural/actions/runs/47691657074/artifacts/16020897748)

- Run 47720961321 (all three resumed, with trapped-expedition restarts):
  - Cumulative steps: MaskablePPO 30,060, recurrent_masked 31,460, recurrent_dynmask 27,520. The launcher self-test with each trained model on the real game passed for all 3.
  - The restarts work: 2–4 game launches per job.
  - Every fresh expedition again began with a long dig or fall downward. MaskablePPO's fresh launches reached 31–263 units of distance (max_down 30–316), and recurrent_masked reached 12–58.
  - After that the episodes went back to 1–3 cells, with the trapped episodes in between.
  - Is that first dig learned, or would any policy do it? The answer needs a baseline, so run 47761765872 (`eval-game`) runs 8 fresh expeditions per policy, relaunching the game each time with the same seeds. It compares the three trained checkpoints with an untrained MaskablePPO policy.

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
- **Phase 2** (run 47684121229; the first attempt 47669611472 was cancelled because it ran stale code): every arm resumes on the 7-level curriculum, which adds the climb-then-mine level 6 and the mixed level 7, with a 10M-step budget. recurrent_dynmask starts fresh. Regression guard: after 5 evaluations in a row with nothing left or mined, the arm drops a level.
  - The recurrent arms were time-boxed again (about 160 steps/s). Measured progression:

| arm | furthest level per seed | steps to reach level 7 | at the end (left_start at the current level) | final all-level eval |
| --- | --- | --- | --- | --- |
| random | – | – | – | nothing solved |
| PPO | 4 / 3 / 3 | – | stuck; seed 0 sat on level 4 from 5M to 10M steps | seed 0: L1 only; seed 2: L1–3 (0.875), L5 and L7 (0.375) |
| MaskablePPO | 4 / 7 / 5 | 8.5M (seed 1) | seed 1 at L7 | seed 1: L1–3 and L6 = 1.0, L7 0.625, L5 0.5, L4 0; seeds 0 and 2 keep L1–2 only |
| MaskablePPO + RND | 5 / 6 / 5 | – | 0.0 / 0.5 / 0.0; seeds 0 and 2 were demoted once (collapse) | seed 2: almost nothing |
| RecurrentPPO | 7 / 5 / 7 | 3.2M, 3.3M | L7 1.0 (seed 0), L5 0.5, L7 0.0 (seed 2) | time-boxed (5.5–5.8M) |
| Recurrent + static mask | 6 / 7 / 7 | 2.9M, 3.3M | L6 0.5; **L7 1.0 and 0.875**, mining about 8 blocks per escape | time-boxed (5.7–6.8M) |
| **Recurrent + per-step mask (dynmask), fresh** | **6 / 7 / 6** | **2.4M** (seed 1) | L6 0.5, L7 1.0, L6 0.5 | time-boxed (2.6–5.0M) |

  - Reading, mock only: **memory matters on the harder levels.** 5 of 9 recurrent runs reached level 7, against 1 of 9 feed-forward runs, with less than half the steps. recurrent_dynmask, starting from zero, cleared levels 1–4 within 0.2–1.3M steps and reached level 7 fastest. Recurrent + static mask is still the most consistent across seeds.
  - Fairness caveat: the recurrent arms stopped at 2.6–6.8M steps against 10M for the others, and none of them got the all-level evaluation (retention is unmeasured). Fixed in 8cb07d2: a time-boxed arm now also runs the all-level evaluation. Phase 3 (run 47717034576) continues the recurrent and RND arms to the same 10M steps under the same rules.
  - New guard, `--stuck-after N` (ed3cf9a): demote after N evaluations without leaving the chamber. PPO seed 0's stagnation never tripped the collapse guard because it mined a little. It stays off in phase 3 so all arms keep one protocol, and will be tested separately.
- **Phase 3** (run 47717034576): the recurrent and RND arms continue under the same protocol toward the 10M budget. The recurrent arms are time-boxed again, at 5.8–10M steps, which is at most the budget of the feed-forward arms. The **final all-level evaluation is now measured for every arm** (left_start per level, 8 held-out seeds, stochastic):

| arm | steps | L1 | L2 | L3 | L4 | L5 | L6 | L7 | mean over levels and seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO (phase 2) | 10M × 3 | 1/1/1 | 0/0/.875 | 0/0/.875 | 0/0/0 | 0/0/.375 | 0/.125/0 | 0/0/.375 | 0.27 |
| MaskablePPO (phase 2) | 10M × 3 | 1/1/1 | 1/1/1 | .125/1/.125 | 0/0/0 | 0/.5/0 | 0/1/0 | 0/.625/0 | 0.45 |
| MaskablePPO + RND | 10M × 3 | 1/1/0 | 1/1/.125 | .25/0/.125 | 0/0/0 | 0/0/0 | 0/.5/0 | 0/0/0 | 0.24 |
| RecurrentPPO | 8.1M, 9.6M, 9.5M | 1/1/1 | 1/1/1 | 1/1/.625 | 1/.875/0 | 1/.75/.5 | .75/.625/.5 | .875/.875/.375 | **0.80** |
| Recurrent + static mask | 7.9M, 10M, 9.6M | 1/1/1 | 0/1/1 | 0/1/1 | 0/1/1 | 0/1/1 | .5/.875/1 | .25/1/1 | 0.74 |
| Recurrent + per-step mask | 8.3M, 5.8M, 7.8M | 1/1/1 | 1/1/1 | .25/1/1 | 0/1/1 | 0/1/1 | .5/.875/1 | .25/.75/1 | **0.79** |

  - **Selection, mock only.** The recurrent arms win on every measure: progression, retention, and steps used. In 8 of 9 runs they hold most levels, while the feed-forward arms forget levels 3–5.
    - Best single checkpoints: **recurrent_dynmask seed 2** (7.8M steps) and **recurrent_masked seed 2** (9.6M steps) each escape every level, 1–7, on all 8 held-out seeds. recurrent_dynmask seed 1 nearly matches them with only 5.8M steps.
    - Recommended algorithm: **recurrent memory + action masking**. Per-step masking (`recurrent_dynmask`, cuneural/masked_recurrent.py) is as good as static masking and needs no static action reduction.
    - Each arm has one weak seed (static mask seed 0, per-step mask seed 0, recurrent seed 2), so seeds matter.
  - Labelled mock evaluation videos (held-out seed 100, levels 1–7; "MOCK tile world - not the game" on every frame) are inside the run artifacts. For example: [recurrent_dynmask seed 2](https://github.com/doubleduoYT/CUNeural/actions/runs/47717034576/artifacts/16032139467) escapes all 7 levels in 2–22 steps each, mining 1–5 blocks. [recurrent_masked seed 2](https://github.com/doubleduoYT/CUNeural/actions/runs/47717034576/artifacts/16032438338) escapes all 7.
  - This is mock evidence only. The mock observations and physics differ from the game, so nothing transfers automatically.
- **Phase 4** (run 47761942069, mock only; a separate ablation): fresh PPO, MaskablePPO and recurrent_dynmask on the 7-level curriculum with the stagnation guard on (`--stuck-after 10`: demote after 10 evaluations = 1M steps without leaving the chamber). 3 seeds each, time-boxed at 300 min. Comparison job summary:

| arm | steps done (mean) | levels cleared (mean of 3) | steps to clear L1 | final: levels solved | final left_start at current level |
| --- | --- | --- | --- | --- | --- |
| PPO | 6.8M | 2.00 | 467k | 1.33 | 0.19 |
| MaskablePPO | 7.0M | 3.67 | 200k | 1.00 | 0.18 |
| recurrent_dynmask | 3.9M | **5.67** | 467k | **2.67** | **0.46** |

  - Reading: with the guard, the feed-forward arms still stall well below level 7 (PPO 2.0 and MaskablePPO 3.7 levels cleared). Recurrent + per-step mask clears the most levels with about half the steps, the same ranking as phases 2–3. The guard does **not** fix the feed-forward stall.
  - The per-level all-level evaluation is in the `mock-comparison` artifact, which this session's network cannot download, so it is not reported here.

- Recurrent + mask: SB3-Contrib has no single algorithm for this. `cuneural/reduced.py` removes the statically masked sub-actions exactly, so RecurrentPPO only sees allowed actions.

### Real game: fresh-expedition evaluation (eval-game run 47761765872, actual data; answers the baseline question above)

Each episode is a new expedition (game relaunched, seed 1000+i), 600 steps, stochastic policy, 8 episodes per arm. The trained policies are the run-8 game checkpoints (47720961321); the baseline is an untrained MaskablePPO. Means:

| policy | cells visited | blocks mined | max distance | max depth | stall steps (of 600) |
| --- | --- | --- | --- | --- | --- |
| untrained MaskablePPO | 22.1 | 19.6 | 35.9 | 66.4 | 397.5 |
| MaskablePPO (trained) | 21.6 | 19.9 | 59.4 | 100.7 | 362.3 |
| recurrent + static mask (trained) | 19.9 | 19.3 | 49.9 | 51.8 | 288.0 |
| recurrent + per-step mask (trained) | 14.1 | 17.9 | 33.9 | 69.5 | 402.6 |

- **No learned real-game skill is shown.** Exact two-sided permutation tests against the untrained policy (8 vs 8): trained MaskablePPO max distance p = 0.11; recurrent + static mask stall steps p = 0.10; recurrent + per-step mask visits *fewer* cells (p = 0.06). None reaches p < 0.05, and the variance between expeditions is large.
- The long downward digs and falls seen on video happen with the untrained policy too (depth 66 on average). They come from the action space and the terrain, not from training.
- What is still missing for real learning: many more real-game steps (the evaluated checkpoints had 27–31k real-game steps each) and the interaction signals (pick-up, eating) that the reward cannot use yet. The learning long play (play-game, checkpoints every 5 minutes since 842898d) adds steps; it does not by itself show learning, so the same fresh-expedition evaluation will be repeated on its checkpoints.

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
