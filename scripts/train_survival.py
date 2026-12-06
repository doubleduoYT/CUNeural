#!/usr/bin/env python3
"""Train and compare survival agents under equal conditions.

Arms (same pixel observations, same factorized actions, same reward, same budget):
  random            masked uniform random actions (reference, not learned)
  ppo               PPO; masked sub-actions are refused by the env (no-op)
  maskable          MaskablePPO (masks in the policy, no memory)
  maskable_rnd      MaskablePPO + RND intrinsic reward (training only)
  recurrent         RecurrentPPO with LSTM (memory, no masks)
  recurrent_masked  RecurrentPPO on the exact static-mask reduction (memory + masks)
  recurrent_dynmask RecurrentPPO with per-step masks in the policy (memory + dynamic masks;
                    cuneural/masked_recurrent.py)

Mining curriculum (``--curriculum``): the tile world's sealed-chamber levels 1..7 (7 = mixed, incl. the climb-and-mine level 6).
Every ``--eval-every`` steps the arm is evaluated on held-out seeds at its current
level and promoted when the gate passes. Everything here is MOCK and labelled so.

Resumable: each arm checkpoints to <out>/<arm>/ (model + state.json); rerunning
the same command continues from the last checkpoint; finished arms are skipped.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.survival_env import SurvivalEnv  # noqa: E402

ALGOS = ("random", "ppo", "maskable", "maskable_rnd", "recurrent", "recurrent_masked", "recurrent_dynmask")
GATE = {"left_start": 0.7, "passed_mined": 1.0}   # curriculum promotion (means over eval seeds)
MAX_LEVEL = 7


def make_env(config, algo, seed):
    def thunk():
        from stable_baselines3.common.monitor import Monitor
        env = SurvivalEnv(config)
        if algo == "maskable_rnd":
            from cuneural.intrinsic import RND
            env = RND(env, seed=seed)
        if algo == "recurrent_masked":
            from cuneural.reduced import ReducedActions
            env = ReducedActions(env)
        if algo == "recurrent_dynmask":
            from cuneural.masked_recurrent import MaskInObs
            env = MaskInObs(env)
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return thunk


def model_cls(algo):
    if algo == "ppo":
        from stable_baselines3 import PPO
        return PPO, "CnnPolicy"
    if algo.startswith("maskable"):
        from sb3_contrib import MaskablePPO
        return MaskablePPO, "CnnPolicy"
    from sb3_contrib import RecurrentPPO
    if algo == "recurrent_dynmask":
        from cuneural.masked_recurrent import MaskedRecurrentPolicy
        return RecurrentPPO, MaskedRecurrentPolicy
    return RecurrentPPO, "CnnLstmPolicy"


def build(algo, venv, seed, device, n_steps, path=None):
    cls, policy = model_cls(algo)
    if path is not None and Path(path).is_file():
        return cls.load(path, env=venv, device=device)
    return cls(policy, venv, n_steps=n_steps, batch_size=256, learning_rate=2.5e-4, ent_coef=0.01,
               n_epochs=4, seed=seed, device=device, verbose=0)


def evaluate(model, algo, config, seeds, deterministic=True):
    rows = []
    for seed in seeds:
        env = make_env(config, algo, seed)().env      # unwrap Monitor
        obs, _ = env.reset(seed=seed)
        torch.manual_seed(seed)                       # reproducible stochastic evaluation
        rng = np.random.default_rng(seed)
        lstm, start = None, np.ones((1,), dtype=bool)
        ret, done, info = 0.0, False, {}
        while not done:
            if algo == "random":
                mask, off, action = env.action_masks(), 0, []
                for n in env.action_space.nvec:
                    action.append(int(rng.choice(np.flatnonzero(mask[off:off + n]))))
                    off += n
                action = np.array(action)
            elif algo.startswith("maskable"):
                action, _ = model.predict(obs, deterministic=deterministic, action_masks=env.action_masks())
            elif algo.startswith("recurrent"):
                action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=deterministic)
                start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(action)
            ret += r - info.get("reward_components", {}).get("rnd", 0.0)   # extrinsic return only
            done = term or trunc
        st = info["episode_stats"]
        rows.append({"seed": seed, "return": round(ret, 3), "cells": st["cells"], "mined": st["mined"],
                     "escapes": st["escapes"], "wall_push_steps": st["wall_push_steps"],
                     "stall_steps": st["stall_steps"], "left_start": float(st.get("mock_left_start", 0)),
                     "passed_mined": st.get("mock_passed_mined", 0), "masked_refusals": info["masked_refusals"]})
        env.close()
    keys = [k for k in rows[0] if k != "seed"]
    return {"per_seed": rows, "mean": {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys},
            "std": {k: round(float(np.std([r[k] for r in rows])), 3) for k in keys}}


def level_config(config, level):
    c = copy.deepcopy(config)
    c.setdefault("tileworld", {}).update(scenario="chambers", level=level)
    return c


def run_arm(algo, train_seed, args, config, out, device, eval_seeds):
    arm_dir = out / f"{algo}_seed{train_seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    state_path = arm_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"steps": 0, "level": args.start_level,
                                                                            "evals": [], "wall": 0.0}
    if state.get("done") and algo != "random" and state["steps"] < args.steps:
        state["done"] = False          # a larger budget continues a finished arm
    if state.get("done") and algo == "random" and args.curriculum and \
            len(state.get("final_all_levels") or {}) < MAX_LEVEL - args.start_level + 1:
        state.update(done=False, evals=[], final_all_levels={})   # new levels were added: re-evaluate all
    if state.get("done"):
        return state
    if algo == "random":
        levels = range(args.start_level, MAX_LEVEL + 1) if args.curriculum else [None]
        for lvl in levels:
            cfg = level_config(config, lvl) if lvl else config
            res = evaluate(None, algo, cfg, eval_seeds)
            state["evals"].append({"steps": 0, "level": lvl, "mean": res["mean"], "std": res["std"]})
            if lvl:
                state.setdefault("final_all_levels", {})[str(lvl)] = res["mean"]
            print(f"random level={lvl} det={res['mean']}", flush=True)
        state["done"] = True
        state_path.write_text(json.dumps(state, indent=2))
        return state
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def venv_for(level):
        cfg = level_config(config, level) if args.curriculum else config
        thunks = []
        for i in range(args.n_envs):
            lvl = level
            # replay: a share of the envs keeps earlier levels so promoted skills are not forgotten
            if args.curriculum and args.replay > 0 and level > 1 and i < round(args.n_envs * args.replay):
                lvl = 1 + i % (level - 1)
            thunks.append(make_env(level_config(config, lvl) if args.curriculum else config, algo,
                                   train_seed * 1000 + i))
        return (SubprocVecEnv(thunks) if args.subproc else DummyVecEnv(thunks)), cfg

    def final_all(model, state):
        # Fair final comparison: the same held-out seeds on every level, whatever level training reached.
        state["final_all_levels"], state["final_at_steps"] = {}, state["steps"]
        for lvl in range(1, MAX_LEVEL + 1):
            res = evaluate(model, algo, level_config(config, lvl), eval_seeds, deterministic=False)
            state["final_all_levels"][str(lvl)] = res["mean"]
            print(f"{algo}/seed{train_seed} final level={lvl} sto={res['mean']}", flush=True)

    venv, cfg = venv_for(state["level"])
    ckpt = arm_dir / "model.zip"
    model = build(algo, venv, train_seed, device, args.n_steps, ckpt if state["steps"] else None)
    t_start = time.monotonic()
    while state["steps"] < args.steps:
        if args.max_minutes and time.monotonic() - t_start > args.max_minutes * 60:
            print(f"{algo}/seed{train_seed} time budget reached at {state['steps']} steps (resumable)", flush=True)
            venv.close()
            if args.curriculum and args.final_eval_all:
                final_all(model, state)    # comparable all-level snapshot; the arm stays resumable
                state_path.write_text(json.dumps(state, indent=2))
            return state
        chunk = min(args.eval_every, args.steps - state["steps"])
        t = time.monotonic()
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        state["wall"] += time.monotonic() - t
        state["steps"] += chunk
        # Primary: the stochastic policy as trained (seeded); deterministic argmax reported alongside.
        res = evaluate(model, algo, cfg, eval_seeds, deterministic=False)
        det = evaluate(model, algo, cfg, eval_seeds, deterministic=True)["mean"]
        state["evals"].append({"steps": state["steps"], "level": state["level"] if args.curriculum else None,
                               "mean": res["mean"], "std": res["std"], "deterministic": det})
        model.save(ckpt)
        short = lambda m: {k: m[k] for k in ("left_start", "passed_mined", "mined", "cells", "wall_push_steps")}  # noqa: E731
        msg = (f"{algo}/seed{train_seed} steps={state['steps']} level={state['level']} "
               f"sto={short(res['mean'])} det={short(det)}")
        if args.curriculum:
            m = res["mean"]
            # regression guard: a policy that neither leaves the chamber nor mines in DEAD_EVALS
            # consecutive evaluations has collapsed; drop one level so it relearns (logged)
            dead = m["left_start"] == 0 and m["mined"] == 0
            state["dead_evals"] = state.get("dead_evals", 0) + 1 if dead else 0
            # stagnation guard: never leaving the chamber at this level for STUCK_AFTER evals
            # (mining a little does not count); drop a level, re-solve it, and come back
            state["stuck_evals"] = state.get("stuck_evals", 0) + 1 if m["left_start"] == 0 else 0
            collapsed = args.demote_after and state["dead_evals"] >= args.demote_after
            stuck = args.stuck_after and state["stuck_evals"] >= args.stuck_after
            if all(m[k] >= v for k, v in GATE.items()) and state["level"] < MAX_LEVEL:
                state["level"] += 1
                state["dead_evals"] = state["stuck_evals"] = 0
                msg += f"  -> PROMOTED to level {state['level']}"
                venv.close()
                venv, cfg = venv_for(state["level"])
                model.set_env(venv)
            elif (collapsed or stuck) and state["level"] > 1:
                state["level"] -= 1
                state["dead_evals"] = state["stuck_evals"] = 0
                state.setdefault("demotions", []).append(state["steps"])
                msg += f"  -> DEMOTED to level {state['level']} ({'collapsed' if collapsed else 'stuck'})"
                venv.close()
                venv, cfg = venv_for(state["level"])
                model.set_env(venv)
        state["fps"] = round(state["steps"] / max(state["wall"], 1e-6), 1)
        state_path.write_text(json.dumps(state, indent=2))
        print(msg, f"fps={state['fps']}", flush=True)
    venv.close()
    if args.curriculum and args.final_eval_all:
        final_all(model, state)
    state["done"] = True
    state_path.write_text(json.dumps(state, indent=2))
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mock-survival.json")
    ap.add_argument("--algos", default="random,maskable,recurrent,recurrent_masked")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--n-steps", type=int, default=128, help="rollout length per env")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--subproc", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="torch threads (0 = all cores)")
    ap.add_argument("--train-seeds", default="0,1")
    ap.add_argument("--eval-seeds", default="100,101,102,103,104,105,106,107")
    ap.add_argument("--eval-every", type=int, default=20000)
    ap.add_argument("--curriculum", action="store_true", help="mining curriculum (chambers levels 1..7)")
    ap.add_argument("--start-level", type=int, default=1)
    ap.add_argument("--demote-after", type=int, default=0,
                    help="curriculum: drop a level after this many consecutive collapsed evals (0 = off)")
    ap.add_argument("--stuck-after", type=int, default=0,
                    help="curriculum: drop a level after this many consecutive evals without leaving the chamber (0 = off)")
    ap.add_argument("--replay", type=float, default=0.0, help="share of envs on earlier levels (curriculum)")
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--out", default="runs/survival")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (resumable) after this wall time")
    ap.add_argument("--final-eval-all", action="store_true", help="when done, evaluate on every curriculum level")
    args = ap.parse_args()
    torch.set_num_threads(args.threads or os.cpu_count() or 1)
    config = json.loads(Path(args.config).read_text())
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eval_seeds = [int(s) for s in args.eval_seeds.split(",")]
    report = {"config": args.config, "data_source": "mock" if config["backend"] == "tileworld" else "game",
              "curriculum": args.curriculum, "device": device, "train_steps": args.steps, "eval_seeds": eval_seeds,
              "n_envs": args.n_envs, "replay": args.replay, "results": {}}
    for algo in args.algos.split(","):
        assert algo in ALGOS, algo
        for train_seed in [int(s) for s in args.train_seeds.split(",")]:
            st = run_arm(algo, train_seed, args, config, out, device, eval_seeds)
            report["results"][f"{algo}/seed{train_seed}"] = st
            (out / "report.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
