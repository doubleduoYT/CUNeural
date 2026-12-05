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
| `cuneural/recording.py` | Segmented FFmpeg recorder + verified MP4 export | unit tests |
| `cuneural/runtime/` | Xvfb, Wine prefix, process-group lifecycle, X11 capture, XTEST input | synthetic fixture + Wine notepad |
| `cuneural/envs/real_game.py` | Gymnasium env over a real window (fail-closed, restart reset) | synthetic fixture |
| `cuneural/envs/mock_grid.py` | **MOCK** grid world (not the game) | `check_env`, tests |
| `scripts/train.py` | Random baseline → PPO → reloaded-checkpoint eval, recording train + eval | MOCK + fixture |
| `scripts/runtime_probe.py` | RUNTIME-001 acceptance probe (launch, frames, input, reset, cleanup) | fixture + Wine notepad |
| `.github/workflows/` | `tests` (push), `train-mock` and `real-game` (manual, bounded) | see #1 |

**No real-game run has been verified yet.** The game is fetched privately at
run time; see [docs/runtime/game-files.md](docs/runtime/game-files.md).

## Quick start

```bash
sudo apt-get install ffmpeg xvfb wine64     # wine only for Windows builds
pip install -r requirements.txt
python -m pytest -q
python scripts/train.py --env mock --timesteps 30000          # MOCK
python scripts/train.py --env configs/fixture.json --timesteps 512 --n-steps 128   # synthetic window
CU_GAME_DIR=/private/game python scripts/runtime_probe.py --config configs/cu_template.json
```
