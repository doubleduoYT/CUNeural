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
