#!/usr/bin/env python3
"""MOCK pipeline smoke test: random baseline vs PPO on MockGridEnv.

Everything this script produces is labelled data_source=mock. It proves the
reward / metrics / recording / checkpoint plumbing works; it says NOTHING about
the real game. Outputs go to runs/mock_smoke/<run_id>/ (gitignored):

  steps.csv, episodes.csv   per-step / per-episode metrics (eval episodes)
  ppo_mock.zip              checkpoint, reloaded before evaluation
  video/*.mkv               segmented recording of evaluation episodes
  summary.json              baseline vs PPO comparison
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.envs.mock_grid import MockGridEnv, default_reward_config  # noqa: E402
from cuneural.metrics import MetricsLogger  # noqa: E402
from cuneural.recording import SegmentedRecorder, ffmpeg_available  # noqa: E402
from cuneural.rewards import COMPONENT_NAMES, check_trainer_gamma  # noqa: E402


def run_episodes(env, policy, n, log: MetricsLogger, tag: str, rec=None, seed0=10_000):
    results = []
    for i in range(n):
        obs, info = env.reset(seed=seed0 + i)
        log.begin_episode(f"{tag}-{i}", info["reset_reason"])
        done, ret, steps = False, 0.0, 0
        if rec:
            rec.write(env.render())
        while not done:
            action = policy(obs)
            obs, r, term, trunc, info = env.step(action)
            log.log_step(time.time(), info["requested_action"], info["executed_action"], r,
                         info["reward_components"], term, trunc, info["end_reason"])
            if rec:
                rec.write(env.render())
            ret += r
            steps += 1
            done = term or trunc
        log.end_episode(term, trunc, info["end_reason"])
        results.append({"return": ret, "steps": steps, "end_reason": info["end_reason"]})
    return results


def summarise(rs):
    reasons = {}
    for r in rs:
        reasons[r["end_reason"]] = reasons.get(r["end_reason"], 0) + 1
    return {
        "episodes": len(rs),
        "mean_return": float(np.mean([r["return"] for r in rs])),
        "mean_steps": float(np.mean([r["steps"] for r in rs])),
        "goal_rate": reasons.get("goal", 0) / len(rs),
        "end_reasons": reasons,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=30_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/mock_smoke")
    ap.add_argument("--gamma", type=float, default=0.99)
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) / run_id
    out.mkdir(parents=True, exist_ok=True)

    # Shaping gamma must equal the PPO discount (policy invariance of PBRS).
    reward_cfg = default_reward_config()
    reward_cfg.gamma = args.gamma
    check_trainer_gamma(reward_cfg, args.gamma)
    env = MockGridEnv(reward_config=reward_cfg)
    rng = np.random.default_rng(args.seed)
    log = MetricsLogger(out, run_id, "mock", COMPONENT_NAMES, gamma=args.gamma)

    t0 = time.time()
    random_res = run_episodes(env, lambda o: int(rng.integers(env.action_space.n)),
                              args.eval_episodes, log, "random")

    vec = make_vec_env(MockGridEnv, n_envs=4, seed=args.seed, env_kwargs={"reward_config": reward_cfg})
    model = PPO("CnnPolicy", vec, n_steps=256, batch_size=256, n_epochs=4, gamma=args.gamma,
                learning_rate=3e-4, ent_coef=0.01, seed=args.seed, verbose=0, device="cpu",
                policy_kwargs={"normalize_images": True})
    t_train = time.time()
    model.learn(total_timesteps=args.timesteps)
    train_s = time.time() - t_train
    ckpt = out / "ppo_mock.zip"
    model.save(ckpt)
    del model
    model = PPO.load(ckpt, device="cpu")  # evaluate the reloaded checkpoint

    rec = None
    if ffmpeg_available():
        rec = SegmentedRecorder(out / "video", env.width, env.height, fps=8, data_source="mock",
                                prefix="ppo_eval", segment_seconds=30)
    ppo_res = run_episodes(env, lambda o: int(model.predict(o, deterministic=True)[0]),
                           args.eval_episodes, log, "ppo", rec=rec)
    cadence = rec.cadence() if rec else None
    segs = rec.close() if rec else []
    log.close()

    summary = {
        "data_source": "mock",
        "warning": "MOCK grid world, not Casualties: Unknown. Says nothing about real-game performance.",
        "run_id": run_id,
        "timesteps": args.timesteps,
        "train_seconds": round(train_s, 1),
        "total_seconds": round(time.time() - t0, 1),
        "random": summarise(random_res),
        "ppo_reloaded_checkpoint": summarise(ppo_res),
        "gamma": args.gamma,
        "recording_scope": "evaluation episodes only (training frames are not recorded)",
        "capture_cadence": None if cadence is None else {
            "frames": cadence.frames, "measured_fps": round(cadence.measured_fps, 1),
            "nominal_fps": cadence.nominal_fps,
            "note": "mock renders faster than real time; video plays at nominal fps"},
        "video_segments": [{"file": s.path.name, "frames": s.frames, "duration_s": s.duration_s} for s in segs],
        "note": "MockGridEnv is deterministic; eval seeds do not change the layout (no held-out generalisation).",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"outputs: {out}")


if __name__ == "__main__":
    main()
