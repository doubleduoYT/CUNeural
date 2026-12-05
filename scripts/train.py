#!/usr/bin/env python3
"""Bounded PPO training with full recording, for the MOCK env, the synthetic
X11 fixture, or the real game (via a JSON GameConfig).

Phases and outputs under <out>/<run_id>/:
  random/  seeded random-policy baseline   (metrics + video)
  train/   PPO training on env 0           (metrics + video of every Nth step)
  eval_det/ reloaded final checkpoint, argmax actions      (metrics + video)
  eval_sto/ reloaded final checkpoint, sampled actions      (metrics + video)

Both eval modes are reported because a policy that has learned the task can
still loop forever under argmax (measured on the mock: seed 2 reached the
goal 20/20 sampled vs 0/20 argmax).
  checkpoints/*.zip, media/*.mp4, summary.json

Everything carries data_source (mock/actual). Training stops at --timesteps
or --max-train-minutes, whichever is first (bounded for CI).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.metrics import MetricsLogger  # noqa: E402
from cuneural.recording import RecordingError, export_mp4  # noqa: E402
from cuneural.rewards import COMPONENT_NAMES, check_trainer_gamma  # noqa: E402
from cuneural.wrappers import RecordAndLog  # noqa: E402


def make_base_env(spec: str, gamma: float):
    if spec == "mock":
        from cuneural.envs.mock_grid import MockGridEnv, default_reward_config
        cfg = default_reward_config()
        cfg.gamma = gamma
        return MockGridEnv(reward_config=cfg)
    from cuneural.envs.real_game import GameConfig, RealGameEnv
    cfg = GameConfig.load(spec)
    cfg.reward = dict(cfg.reward, gamma=gamma)
    return RealGameEnv(cfg)


def summarise(eps: list[dict]) -> dict:
    if not eps:
        return {"episodes": 0}
    reasons: dict = {}
    for e in eps:
        reasons[e["end_reason"]] = reasons.get(e["end_reason"], 0) + 1
    rets = [e["return"] for e in eps]
    return {"episodes": len(eps), "mean_return": float(np.mean(rets)), "std_return": float(np.std(rets)),
            "mean_steps": float(np.mean([e["steps"] for e in eps])), "end_reasons": reasons}


def run_policy(env: RecordAndLog, policy, episodes: int, seed0: int, frame_stack: int) -> list[dict]:
    out = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed0 + i)
        stack = [obs] * frame_stack
        done, ret, steps, info = False, 0.0, 0, {}
        while not done:
            a = policy(np.concatenate(stack, axis=-1))
            obs, r, term, trunc, info = env.step(a)
            stack = stack[1:] + [obs]
            ret += r
            steps += 1
            done = term or trunc
        out.append({"return": ret, "steps": steps, "end_reason": info.get("end_reason", "")})
    return out


def export(env: RecordAndLog, media: Path, name: str, scale: int, report: dict) -> None:
    try:
        segs = env.finish()
        report[name] = {"segments": [{"file": s.path.name, "frames": s.frames, "seconds": s.duration_s}
                                     for s in segs]}
        cad = getattr(env, "cadence", None)
        if cad:
            report[name]["measured_capture_fps"] = round(cad.measured_fps, 2)
            report[name]["nominal_fps"] = cad.nominal_fps
        if segs:
            mp4 = export_mp4(segs, media / f"{name}_{segs[0].data_source}.mp4", scale=scale)
            report[name]["mp4"] = {"file": mp4.path.name, "frames": mp4.frames, "seconds": mp4.duration_s}
    except RecordingError as e:
        report[name] = {"error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="mock", help="'mock' or path to a GameConfig JSON")
    ap.add_argument("--timesteps", type=int, default=30_000)
    ap.add_argument("--max-train-minutes", type=float, default=30.0)
    ap.add_argument("--n-envs", type=int, default=4, help="mock only; real windows use 1")
    ap.add_argument("--frame-stack", type=int, default=1)
    ap.add_argument("--n-steps", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline-episodes", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--eval-modes", default="deterministic,stochastic")
    ap.add_argument("--record-train-every", type=int, default=1, help="record every Nth training frame")
    ap.add_argument("--checkpoint-every", type=int, default=10_000)
    ap.add_argument("--video-fps", type=float, default=10.0)
    ap.add_argument("--video-scale", type=int, default=0, help="0 = auto (upscale tiny frames)")
    ap.add_argument("--resume", default=None, help="checkpoint .zip to continue from")
    ap.add_argument("--out", default="runs/train")
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) / run_id
    media, ckpt_dir = out / "media", out / "checkpoints"
    media.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    is_mock = args.env == "mock"
    n_envs = args.n_envs if is_mock else 1

    def wrapped(tag: str, record_every: int = 1, log: bool = True) -> RecordAndLog:
        base = make_base_env(args.env, args.gamma)
        check_trainer_gamma(base.rewards.config, args.gamma)
        logger = MetricsLogger(out / tag, run_id, base.data_source, COMPONENT_NAMES, gamma=args.gamma) \
            if log else None
        return RecordAndLog(base, logger, out / "video", tag, fps=args.video_fps, record_every=record_every)

    report: dict = {}
    # 1) random baseline -----------------------------------------------------
    rng = np.random.default_rng(args.seed)
    base_env = wrapped("random")
    data_source = base_env.data_source
    scale = args.video_scale or (4 if is_mock else 1)
    n_actions = base_env.action_space.n
    random_res = run_policy(base_env, lambda o: int(rng.integers(n_actions)), args.baseline_episodes,
                            10_000, args.frame_stack)
    export(base_env, media, "random", scale, report)
    base_env.close()
    base_env.logger.close()

    # 2) training ------------------------------------------------------------
    train_wrappers: list[RecordAndLog] = []

    def factory(i: int):
        def _f():
            if i == 0:
                w = wrapped("train", record_every=args.record_train_every)
                train_wrappers.append(w)
                return w
            return wrapped(f"train_env{i}", log=False) if is_mock else None
        return _f

    vec = DummyVecEnv([factory(i) for i in range(n_envs)])
    vec.seed(args.seed)
    if args.frame_stack > 1:
        vec = VecFrameStack(vec, args.frame_stack)

    class WallClock(BaseCallback):
        def __init__(self, minutes: float):
            super().__init__()
            self.deadline = time.time() + minutes * 60
            self.hit = False

        def _on_step(self) -> bool:
            if time.time() > self.deadline:
                self.hit = True
                return False
            return True

    wall = WallClock(args.max_train_minutes)
    ckpt_cb = CheckpointCallback(max(1, args.checkpoint_every // n_envs), str(ckpt_dir), name_prefix="ppo")
    if args.resume:
        model = PPO.load(args.resume, env=vec, device="cpu")
    else:
        model = PPO("CnnPolicy", vec, n_steps=args.n_steps, batch_size=min(256, args.n_steps * n_envs),
                    n_epochs=4, gamma=args.gamma, learning_rate=3e-4, ent_coef=0.01, seed=args.seed,
                    verbose=0, device="cpu")
    t_train = time.time()
    model.learn(total_timesteps=args.timesteps, callback=CallbackList([ckpt_cb, wall]),
                reset_num_timesteps=not args.resume)
    train_s = time.time() - t_train
    final = ckpt_dir / "ppo_final.zip"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(final)
    trained_steps = int(model.num_timesteps)
    for w in train_wrappers:
        export(w, media, "train", scale, report)
    vec.close()
    for w in train_wrappers:
        if w.logger:
            w.logger.close()
    del model

    # 3) evaluate the reloaded checkpoint ---------------------------------------
    model = PPO.load(final, device="cpu")
    model.set_random_seed(args.seed + 777)
    ppo_eval: dict = {}
    for mode in [m.strip() for m in args.eval_modes.split(",") if m.strip()]:
        if mode not in ("deterministic", "stochastic"):
            raise SystemExit(f"unknown eval mode {mode}")
        det = mode == "deterministic"
        tag = "eval_det" if det else "eval_sto"
        ev = wrapped(tag)
        res = run_policy(ev, lambda o, d=det: int(model.predict(o, deterministic=d)[0]), args.eval_episodes,
                         20_000, args.frame_stack)
        export(ev, media, tag, scale, report)
        ev.close()
        ev.logger.close()
        ppo_eval[mode] = summarise(res)

    summary = {
        "data_source": data_source,
        "warning": ("MOCK/synthetic environment, not Casualties: Unknown." if data_source == "mock"
                    else "Real game run. Rewards are screen-novelty only; no verified status/death signals."),
        "env": args.env if is_mock else Path(args.env).name,
        "run_id": run_id,
        "gamma": args.gamma,
        "timesteps_requested": args.timesteps,
        "timesteps_trained": trained_steps,
        "stopped_by_wall_clock": wall.hit,
        "train_seconds": round(train_s, 1),
        "total_seconds": round(time.time() - t0, 1),
        "random_baseline": summarise(random_res),
        "ppo_reloaded_checkpoint": ppo_eval,
        "media": report,
        "checkpoints": sorted(p.name for p in ckpt_dir.glob("*.zip")),
        "notes": ["train video shows env 0 only" + (f" (of {n_envs})" if n_envs > 1 else ""),
                  "eval seeds differ from training seeds; MockGridEnv layout is fixed regardless"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"OUTPUT_DIR={out}")


if __name__ == "__main__":
    main()
