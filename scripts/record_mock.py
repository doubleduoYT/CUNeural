#!/usr/bin/env python3
"""Record a short evaluation video of a trained policy in the MOCK tile world (not the game).

The same env stack, held-out seeds and seeded stochastic sampling as train_survival.py's
evaluation. Every frame carries a caption saying it is the mock world, plus arm, level, seed,
step, mined blocks and whether the start chamber was left (mock ground truth, for viewers
only). Writes <out>.mp4 and <out>.json (per-episode outcome).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_survival import level_config, make_env, model_cls  # noqa: E402

SCALE, BAR = 4, 50


def caption(img, lines):
    h, w = img.shape[:2]
    out = np.zeros((h + BAR, w, 3), np.uint8)
    out[BAR:] = img
    for i, t in enumerate(lines):
        cv2.putText(out, t, (4, 13 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mock-survival.json")
    ap.add_argument("--model", default="", help="model.zip (omit for an untrained policy)")
    ap.add_argument("--algo", required=True)
    ap.add_argument("--levels", default="1,2,3,4,5,6,7")
    ap.add_argument("--seed", type=int, default=100, help="held-out evaluation seed")
    ap.add_argument("--max-steps", type=int, default=300, help="per episode, to keep clips short")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    config = json.loads(Path(a.config).read_text())
    assert config["backend"] == "tileworld", "mock recorder only"
    cls, policy = model_cls(a.algo)
    writer, results = None, []
    for lvl in [int(x) for x in a.levels.split(",")]:
        cfg = level_config(config, lvl)
        env = make_env(cfg, a.algo, a.seed)().env
        obs, _ = env.reset(seed=a.seed)
        model = cls.load(a.model, device="cpu") if a.model else cls(policy, env, n_steps=32, seed=0, device="cpu")
        torch.manual_seed(a.seed)
        lstm, start, done, step, info = None, np.ones((1,), bool), False, 0, {}
        while not done and step < a.max_steps:
            if a.algo.startswith("maskable"):
                action, _ = model.predict(obs, deterministic=False, action_masks=env.action_masks())
            elif a.algo.startswith("recurrent"):
                action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=False)
                start = np.zeros((1,), bool)
            else:
                action, _ = model.predict(obs, deterministic=False)
            obs, _, term, trunc, info = env.step(action)
            done, step = term or trunc, step + 1
            truth = env.unwrapped.backend
            frame = cv2.resize(env.render()[:, :, ::-1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
            img = caption(frame, ["MOCK tile world - not the game", f"{a.algo} | level {lvl} | seed {a.seed}",
                                  f"step {step}  mined {truth.removed_total}  left start: {bool(truth.left_start())}"])
            if writer is None:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(a.out + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (img.shape[1], img.shape[0]))
            writer.write(img)
            if truth.left_start():          # hold the outcome on screen briefly, then next level
                for _ in range(int(a.fps)):
                    writer.write(img)
                break
        w = env.unwrapped.backend
        results.append({"level": lvl, "steps": step, "left_start": bool(w.left_start()), "mined": int(w.removed_total),
                        "passed_mined": len(w.passed)})
        env.close()
    if writer is not None:
        writer.release()
    Path(a.out + ".json").write_text(json.dumps({"data_source": "mock", "algo": a.algo, "model": a.model or None,
                                                 "seed": a.seed, "episodes": results}, indent=2))
    print(json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
