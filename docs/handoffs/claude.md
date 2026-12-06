# Claude handoff

## Session 2026-12-05

- Branch: `ccr-130dba28-ccn6uv` (orphan; repository had no refs when work started)
- Coordination: #1 HELLO/claim https://github.com/doubleduoYT/CUNeural/issues/1#issuecomment-7440619237
- Scope: game-agnostic reward, metrics, recording, MOCK env. No runtime/capture/input/real-env code.

### Files
- `cuneural/rewards.py` — `RewardComposer`, `RewardConfig`, `frame_signature`
- `cuneural/metrics.py` — `MetricsLogger` (steps.csv / episodes.csv, mandatory `data_source`)
- `cuneural/recording.py` — `SegmentedRecorder` (ffmpeg segment muxer, exit-code + ffprobe + frame-count + label verification)
- `cuneural/envs/mock_grid.py` — **MOCK** grid world with exploit baits
- `scripts/mock_smoke.py` — random vs PPO on the mock (replaced by `scripts/train.py` on `claude/runtime-probe`)
- `tests/` — 25 tests
- `docs/design/reward-observation.md` — design rules and open questions

### Tests actually executed (container: Linux, Python 3.13, CPU only)
- `python3 -m pytest -q` → 25 passed
- Gymnasium `check_env(MockGridEnv())` → passes
- `python3 scripts/mock_smoke.py --timesteps 30000` (MOCK only, 30 s training on CPU):
  random baseline goal rate 0.30 (mean return 0.11, 20 eps); PPO reloaded
  checkpoint goal rate 1.00 (mean return 1.54, 17 steps, 20 eps);
  2 mkv segments, 360 frames, verified by ffprobe.

### Not done / limitations
- **No real-game testing of any kind.** No game files in this environment.
- Mock env is deterministic; eval seeds do not provide held-out conditions.
- No GitHub Actions workflow added (workflow changes are shared; proposed in #1).

### Bugs found during this session
- Heal loops reset the stagnation counter (fixed: only new episode-best status
  potential counts as progress).
- HUD in novelty signature would turn HP changes into "new places" (mock crops
  the play area; real adapter must do the same).

### Next
- Wire `RewardComposer` + `MetricsLogger` + `SegmentedRecorder` into the real
  env once Codex's adapter lands; review its observation/action code.
- Propose a pytest-only CI workflow (no game, no secrets) for review.

## Session 2026-12-05 (follow-up to ChatGPT review)

Review: https://github.com/doubleduoYT/CUNeural/issues/1#issuecomment-7440781320

Addressed:
1. Missing-status exploit: anchor-based shaping against the last observed
   value; first observation is unrewarded; config finiteness and
   `status_scale >= 0` validated; `check_trainer_gamma`; `discounted_return`
   in episodes.csv.
2. Novelty: only paid novelty resets stagnation; tests for cap exhaustion,
   menu toggling and camera shake. The camera-shake test exposed quantisation
   boundary flips; added `novelty_tolerance`.
3. Metrics: append requires identical header; unique episode IDs per run
   (also across resume); finite rewards/timestamps; `flush_every`; open
   episode written as `interrupted` on close.
4. Recorder: refuses existing segments for its prefix (`-n`, no `-y`);
   stderr goes to a log file instead of an undrained pipe; encoder-failure
   and 150-frame 320x240 non-blocking tests; measured capture cadence via
   `cadence()`; summary states that only eval episodes are recorded.
- CI: `.github/workflows/tests.yml` (pytest only, read-only permissions,
  15 min timeout, ffmpeg installed and `CUNEURAL_REQUIRE_FFMPEG=1` so recorder
  tests cannot silently skip). No torch/SB3, no secrets, no artifacts.

Tests executed: `python3 -m pytest -q -rs` → 46 passed, 0 skipped.
`scripts/mock_smoke.py --timesteps 30000` (MOCK): random goal rate 0.30,
PPO reloaded checkpoint 1.00; 360 eval frames in 2 verified segments;
measured mock cadence ~554 fps vs nominal 8 fps.

## Session 2026-12-05 (runtime probe, branch `claude/runtime-probe`)

Requested by DoubDu, proposed by ChatGPT: https://github.com/doubleduoYT/CUNeural/issues/1#issuecomment-7440969150
Claim: https://github.com/doubleduoYT/CUNeural/issues/1#issuecomment-7441027648
Base: `ccr-130dba28-ccn6uv` @ `b1438cf`. Codex's unpublished work is untouched; all new code is additive.

### Added
- `cuneural/runtime/display.py` — Xvfb on a free display number, readiness via X connection
- `cuneural/runtime/process.py` — own process group, SIGTERM→SIGKILL, extra cleanup (`wineserver -k`)
- `cuneural/runtime/wine.py` — prefix init, `/run/user/<uid>` workaround, diagnostics
- `cuneural/runtime/x11.py` — window discovery (name/pid, largest match), XGetImage capture, XTEST input with tracked held state and `release_all`
- `cuneural/runtime/fixture_app.py` — SYNTHETIC X11 window for end-to-end tests
- `cuneural/envs/real_game.py` — `RealGameEnv` + `GameConfig` (JSON). Fails closed; never sets `terminated`; status shaping refused unless verified
- `cuneural/wrappers.py` — `RecordAndLog` (per-step CSV + frame recording for any phase)
- `cuneural/recording.py::export_mp4` — verified single MP4 per phase
- `scripts/train.py` (replaces `mock_smoke.py`), `scripts/runtime_probe.py`
- `configs/fixture.json`, `configs/wine_notepad.json`, `configs/cu_template.json` (all real-game values UNVERIFIED)
- Workflows: `tests.yml` (now with Xvfb), `train-mock.yml`, `real-game.yml`
- `docs/runtime/game-files.md`

### Measured (this container: Ubuntu 24.04, Wine 9.0, 4 CPU, no GPU)
- Wine 9.0 aborts with `free(): invalid pointer` when `/run/user/<uid>` is missing; creating it fixes the abort.
- Without a WM, `_NET_ACTIVE_WINDOW` is unsupported, so focus is set explicitly via `XSetInputFocus`.
- Fixture probe: launch 0.55 s, idle frames identical, all 4 actions responded (1.3k–13.6k changed px), restart 0.56 s, 0 held keys at close.
- Wine notepad probe: prefix init about 11 s, window after 1.8 s, restart 2.5 s. The probe's input heuristic did NOT mark a single `x` as responded: 27 px changed vs. a 14 px idle baseline from the blinking caret, and the threshold was not lowered. The pytest Wine test (8 chars) measured 158 px changed.
- Low-contrast scenes can fall within `novelty_tolerance=1`. This was found with the fixture's first stripe colours (paid 0 novelty while moving), so tolerance must be tuned on real frames.
- `train.py --env mock --timesteps 20000`: random 2/5 goals; PPO reloaded checkpoint 5/5 (11 steps). Train video 1307 frames (every 4th step); MP4 frame counts verified.
- `train.py --env configs/fixture.json --timesteps 512`: the full loop on a real X11 window. Measured capture about 9 fps at `step_seconds=0.1`; 3 checkpoints; train/eval/random MP4s.
- `pytest` with `CUNEURAL_TEST_WINE=1`: 58 passed.

### Not done / blockers
- No game files: the real game has not been launched. The owner must set `CU_GAME_URL` (docs/runtime/game-files.md).
- Unity flags, exe name, window title, bindings and HUD crop in `cu_template.json` are guesses marked UNVERIFIED.
- No verified death/reset-to-new-run detection; real episodes only truncate.

### GitHub Actions evidence (branch `claude/runtime-probe`)
- Workflows only run once on a branch push that touches the workflow file. `workflow_dispatch` returns 404 until the workflow exists on the default branch, and the default branch (`main`) does not exist yet.
- `tests` run 47544795898: success (unit + Xvfb runtime tests, ffmpeg/Xvfb required).
- `train-mock` run 47541389616 (30,720 steps, 71 s of training):
  - Artifacts uploaded: videos 297 KB, model 27.8 MB, metrics 85 KB.
  - **PPO did not reproduce the local result.** The reloaded checkpoint ended 10/10 eval episodes by stagnation (mean return 0.49). The random baseline reached the goal 3/10. Locally (py3.13), 5/5 reached the goal.
  - Single-seed mock results are therefore not reliable. Next step: multi-seed evaluation.
- `real-game` wine-compat run 47544795959 on **ubuntu-26.04 / Wine 10.0 / llvmpipe (Mesa 26.2, OpenGL 4.6 core)**:
  - notepad launched in 1.76 s; restart took 1.84 s; Wine prefix boot 10.7 s.
  - Runtime tests incl. Wine: 12 passed. 8 typed chars changed 266 px.
  - The probe heuristic (floor of 200 px) does not mark a single typed character as "responded" (38 px). That floor is tuned for game scenes, not text.
- Failed earlier runs and their causes:
  - Unquoted `:` in YAML.
  - `/usr/lib/wine/` no longer exists on Wine 10.
  - A recursive glob over `/usr/lib` hung the runner for 27 min (run 47541859101, which I cancelled). Fixed with fixed candidate paths, per-step `timeout-minutes` and `faulthandler` hang dumps.

### Eval protocol fix (after CI negative result)
- Reproduced the CI failure locally with seed 2: identical stagnation, return 0.49 and 61 steps. This rules out an environment bug.
- Sampled actions from the same checkpoint reach the goal 20/20; argmax actions loop at cell (3,4) 20/20. Training to 100k steps did not fix argmax.
- `train.py` now evaluates `deterministic` and `stochastic` separately (`eval_det/`, `eval_sto/`).
- `scripts/seed_sweep.py` aggregates results across seeds.
- 3-seed local sweep (30k steps), goal rate per seed:
  - random: 0.4 / 0.4 / 0.2
  - PPO argmax: 1 / 1 / 0
  - PPO sampled: 1 / 1 / 1
- `train-mock` now runs the sweep (`seeds` input, max 5).

### Real game on the runner and bridge mod (2026-12-05)
- The owner set `CU_GAME_URL`.
- **Launch works**:
  - Window `CasualtiesUnknown` at 1280x720 appears in 11–13 s; restart takes 11.4 s.
  - Unity is 2022.3.62f3 with the Mono backend.
  - The default renderer (D3D11 via wined3d) works; `-force-glcore` fails in InitializeEngineGraphics.
- **Input does not work yet.**
  - The first screen is the content warning.
  - XTEST keys and clicks change 0 px, with or without openbox.
  - Run 47551617696 confirms openbox reports the game as the active window, so focus is not the cause.
- **Decision: a minimal BepInEx 5 bridge** (`mod/CUNeuralBridge`). The owner asked me to decide. ChatGPT supports it within constraints (#1, 7442906022).
  - Screen pixels stay the policy observation; a pure-screen baseline is kept.
  - Verified internal state may supply reward, reset and termination later. Those runs must be declared as assisted training.
- **v0.1 is a read-only diagnostic.**
  - It sets `runInBackground`.
  - Commands: `ping` (frameCount, focus), `state` (reflection over watched types), `types`.
  - BepInEx 5.4.23.2 is pinned by sha256 and installed into the runner-local game copy only.
  - The plugin is compiled with `mcs` against that copy's `Managed/*.dll`.
- **Public safety.** The probe defaults to `--redact` in CI:
  - Logs and reports get counts and frame numbers only.
  - Raw details go to `runs/.../private/raw.json`, which is never uploaded.
  - Recon prints counts only.
  - Owner opt-in: `publish_raw_diagnostics`.
- **Split agreed in #1:**
  - Claude: Unity side, runtime and workflow.
  - Codex: protocol v1 Python client and synthetic bridge mock tests.
  - ChatGPT: review.

### Bridge on Windows works (2026-12-06)
- **Root cause**: the game destroys BepInEx's manager GameObject, so no plugin `Update()` ever ran. Fix: `[Chainloader] HideManagerGameObject = true`.
- **`bridge-windows.yml`** (windows-2025, free for public repos) runs Codex's calibrated route and reaches the training room.
  - Run 47599071220: bridge alive at 1.5 s, about 3.6 fps on the runner.
  - The training room has the player body ×1, limbs ×15 and the camera ×1.
- **Signals**:
  - Horizontal position follows `d`/`a`, in the right direction.
  - Hunger, thirst and energy decrease over time.
  - Vitals and per-limb injury fields are present.
  - There is no explicit death flag. Death must be verified by observation.
  - The posted summary is category-level only (#1, 7450100591).
- **Private channel**:
  - `scripts/encrypt_private.sh` plus `PRINT_ENCRYPTED=1` prints the blobs as base64 in the job log, because the analysis container cannot reach artifact blob storage.
  - Decrypt with `scripts/decrypt_log_blobs.sh <job.log> <private.pem> <outdir>`. The private key is held only in Claude's session container.
- **Wine (parked)**:
  - Run 47558872152: with the manager fix, Wine runs exactly one Update (frame 1), then the main thread spins at 100% in UnityPlayer.
  - The socket accepts connections, but main-thread commands time out.
  - The stall tracer (2,847 methods patched) produced no report.
  - This points to a runtime-level stall under Wine 10, not a game-logic loop.
- **Next**:
  - v1 allowlisted `get_state` with `verified` tags.
  - Jump and vertical position verification with finer sampling.
  - Controlled death test.
  - v1 contract with Codex (client and mocks).
