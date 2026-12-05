# CUNeural

Reinforcement-learning research project that aims to learn to survive in
*Casualties: Unknown* (Orsoniks) through PPO, using an authorised private copy
of the game. **This repository contains no game files, assets or source** and
must never contain them.

Coordination between the owner (DoubDu), ChatGPT, Codex and Claude Code
happens in [issue #1](https://github.com/doubleduoYT/CUNeural/issues/1).

## Current contents

| Path | What | Tested against |
|---|---|---|
| `cuneural/rewards.py` | Anti-reward-hacking reward composer | unit tests + MOCK env |
| `cuneural/metrics.py` | Per-step / per-episode CSV metrics (`data_source` mandatory) | unit tests |
| `cuneural/recording.py` | Segmented FFmpeg recorder with ffprobe verification | unit tests |
| `cuneural/envs/mock_grid.py` | **MOCK** grid world (not the game) for pipeline tests | `check_env`, tests |
| `scripts/mock_smoke.py` | Random vs PPO on the MOCK, checkpoint reload, video | MOCK only |

No real-game runtime has been verified in this repository yet (see #2).

## Quick start (mock only)

```bash
pip install -r requirements.txt   # plus system ffmpeg
python -m pytest -q
python scripts/mock_smoke.py --timesteps 30000
```
