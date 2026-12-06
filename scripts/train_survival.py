#!/usr/bin/env python3
"""Train and compare survival agents under equal conditions.

Algorithms (all CNN on the same pixel observations and the same factorized actions):
  ppo        - PPO baseline (masked sub-actions are refused by the env -> no-op)
  maskable   - MaskablePPO (sb3-contrib), masks unverified sub-actions in the policy
  maskable_rnd - MaskablePPO + RND intrinsic reward on pixels (training only; eval uses extrinsic reward)
  recurrent  - RecurrentPPO with an LSTM (sb3-contrib), no masking
  random     - masked uniform random actions (reference, not learned)

Every report is labelled with its data source (``mock`` for the tile world, ``game``
for the real game). Mock numbers are never real-game numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.survival_env import SurvivalEnv  # noqa: E402

ALGOS = ("ppo", "maskable", "maskable_rnd", "recurrent", "random")


def build(algo, env, seed, device, n_steps):
    common = dict(n_steps=n_steps, batch_size=min(256, n_steps), learning_rate=2.5e-4, ent_coef=0.01,
                  seed=seed, device=device, verbose=0)
    if algo == "ppo":
        from stable_baselines3 import PPO
        return PPO("CnnPolicy", env, **common)
    if algo in ("maskable", "maskable_rnd"):
        from sb3_contrib import MaskablePPO
        return MaskablePPO("CnnPolicy", env, **common)
    if algo == "recurrent":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO("CnnLstmPolicy", env, **common)
    return None


def evaluate(model, algo, config, seeds, deterministic=True):
    rows = []
    for seed in seeds:
        env = SurvivalEnv(config)
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        lstm, start = None, np.ones((1,), dtype=bool)
        ret, done, info = 0.0, False, {}
        while not done:
            if algo == "random":
                mask, off, action = env.action_masks(), 0, []
                for n in env.action_space.nvec:
                    allowed = np.flatnonzero(mask[off:off + n])
                    action.append(int(rng.choice(allowed)))
                    off += n
                action = np.array(action)
            elif algo.startswith("maskable"):
                action, _ = model.predict(obs, deterministic=deterministic, action_masks=env.action_masks())
            elif algo == "recurrent":
                action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=deterministic)
                start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            done = term or trunc
        stats = info["episode_stats"]
        rows.append({"seed": seed, "return": round(ret, 3), "cells": stats["cells"], "mined": stats["mined"],
                     "escapes": stats["escapes"], "wall_push_steps": stats["wall_push_steps"],
                     "stall_steps": stats["stall_steps"], "dead_ends": stats["dead_ends"],
                     "masked_refusals": info["masked_refusals"], "source": info["source"]})
        env.close()
    keys = ("return", "cells", "mined", "escapes", "wall_push_steps", "stall_steps", "masked_refusals")
    return {"per_seed": rows, "mean": {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys},
            "std": {k: round(float(np.std([r[k] for r in rows])), 3) for k in keys}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mock-survival.json")
    ap.add_argument("--algos", default="random,ppo,maskable,recurrent")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--train-seeds", default="0")
    ap.add_argument("--eval-seeds", default="100,101,102,103,104,105,106,107")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--out", default="runs/survival")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eval_seeds = [int(s) for s in args.eval_seeds.split(",")]
    report = {"config": args.config, "data_source": "mock" if config["backend"] == "tileworld" else "game",
              "device": device, "train_steps": args.steps, "eval_seeds": eval_seeds, "results": {}}
    for algo in args.algos.split(","):
        assert algo in ALGOS, algo
        for train_seed in [int(s) for s in args.train_seeds.split(",")]:
            key = f"{algo}/seed{train_seed}"
            t0 = time.monotonic()
            model = None
            if algo != "random":
                from stable_baselines3.common.monitor import Monitor
                base_env = SurvivalEnv(config)
                if algo == "maskable_rnd":
                    from cuneural.intrinsic import RND
                    base_env = RND(base_env, seed=train_seed)
                env = Monitor(base_env)
                env.reset(seed=train_seed)
                model = build(algo, env, train_seed, device, args.n_steps)
                model.learn(total_timesteps=args.steps)
                path = out / f"{algo}_seed{train_seed}.zip"
                model.save(path)
                env.close()
            wall = time.monotonic() - t0
            res = evaluate(model, algo, config, eval_seeds)
            if model is not None:
                res["stochastic"] = evaluate(model, algo, config, eval_seeds, deterministic=False)["mean"]
            res.update(wall_seconds=round(wall, 1), steps_per_second=round(args.steps / max(wall, 1e-6), 1)
                       if model else None, learned=model is not None)
            report["results"][key] = res
            print(key, "det", json.dumps(res["mean"]), "sto", json.dumps(res.get("stochastic")), f"{wall:.0f}s",
                  flush=True)
            (out / "report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
