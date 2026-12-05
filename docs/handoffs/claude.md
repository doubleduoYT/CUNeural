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
- `scripts/mock_smoke.py` — random vs PPO on the mock, checkpoint save/reload, recorded eval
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
