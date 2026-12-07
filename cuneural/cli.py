import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter, deque
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .backends import RESET_TIMEOUT_EXIT, ResetTimeout
from .env import Survivor
from .exploration import with_red_progress_guard


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def fingerprint(config, base):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name, item in sorted(config.get("vision", {}).get("templates", {}).items()):
        digest.update(name.encode())
        if "file" in item:
            digest.update(hashlib.sha256((base / item["file"]).read_bytes()).digest())
    return digest.hexdigest()


def make_env(config, base, stop_on_capture_loss=False):
    return Monitor(Survivor(config, base, stop_on_capture_loss))


def save_latest(agent, folder, metadata):
    # The previous checkpoint stays readable during an interrupted ZIP write.
    manifest = folder / "latest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Output folder contains a different checkpoint profile.")
    if not manifest.exists():
        write_json(manifest, metadata)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        checkpoint = Path(temp) / "latest.zip"
        agent.save(checkpoint)
        os.replace(checkpoint, folder / "latest.zip")



class Telemetry(BaseCallback):
    def __init__(self, path, seconds, stop_on_capture_loss=False):
        super().__init__()
        self.path = path
        self.seconds = seconds
        self.stop_on_capture_loss = stop_on_capture_loss
        self.capture_lost = False
        self.returns = deque(maxlen=30)
        self.lengths = deque(maxlen=30)
        self.starts = 0
        self.episodes = 0
        self.goals = 0
        self.last_log = -float("inf")
        self.process = psutil.Process()
        self.process.cpu_percent()

    def _on_training_start(self):
        self.start = time.monotonic()
        self.starts = self.num_timesteps

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes += 1
                self.goals += int(info.get("goal", False))
                self.returns.append(info["episode"]["r"])
                self.lengths.append(info["episode"]["l"])
        elapsed = time.monotonic() - self.start
        if elapsed - self.last_log >= 5:
            self.last_log = elapsed
            info = self.locals["infos"][0]
            data = {
                "steps": self.num_timesteps, "seconds": round(elapsed, 2),
                "steps_per_second": round((self.num_timesteps - self.starts) / max(elapsed, 0.001), 2),
                "action": info["action"], "distance": info.get("distance"),
                "camera_cells": info.get("camera_cells"), "camera_calibrated": info.get("camera_calibrated"),
                "death_cause": info.get("death_cause"),
                "episodes": self.episodes, "goal_rate": self.goals / max(self.episodes, 1),
                "mean_return": float(np.mean(self.returns)) if self.returns else None,
                "mean_survival_steps": float(np.mean(self.lengths)) if self.lengths else None,
                "cpu_percent": self.process.cpu_percent(),
                "ram_mib": round(self.process.memory_info().rss / 2**20, 1),
                "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
            }
            print(json.dumps(data), flush=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(data) + "\n")
        self.capture_lost = self.stop_on_capture_loss and any(
            info.get("capture_lost") for info in self.locals["infos"]
        )
        return not self.capture_lost and (not self.seconds or elapsed < self.seconds)


ALGORITHMS = {
    "mlp": (PPO, "MlpPolicy"),
    "cnn": (PPO, "CnnPolicy"),
    "lstm": (RecurrentPPO, "CnnLstmPolicy"),
}


def load_ppo_overrides(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or settings.keys() != {"learning_rate", "target_kl"}:
        raise ValueError("PPO overrides must define learning_rate and target_kl.")
    for name, value in settings.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"PPO {name} must be a positive finite number.")
    return settings


def train(args, config, base, metadata):
    algorithm, policy = ALGORITHMS[args.model]
    settings = config["ppo"].copy()
    overrides = load_ppo_overrides(args.ppo_overrides) if args.ppo_overrides else {}
    settings.update(overrides)
    count = settings.pop("n_envs")
    policy_settings = {"net_arch": settings.pop("net_arch")}
    hidden_size = settings.pop("lstm_hidden_size", 64)
    if args.model == "lstm":
        policy_settings["lstm_hidden_size"] = hidden_size
    if config["backend"] == "vision" and count != 1:
        raise ValueError("Vision uses one dedicated display per process.")
    env = DummyVecEnv([partial(make_env, config, base, args.rolling) for _ in range(count)])
    validation = None
    try:
        if args.checkpoint:
            previous = json.loads(args.checkpoint.with_suffix(".json").read_text())
            seed_metadata = getattr(args, "unguarded_seed_metadata", None)
            if previous != metadata and (seed_metadata is None or previous != seed_metadata):
                raise ValueError("Checkpoint and profile differ.")
            agent = algorithm.load(
                args.checkpoint, env=env, device=args.device,
                tensorboard_log=str(args.out / "tb"), **overrides,
            )
            env.seed((config["seed"] + agent.num_timesteps) % 2**32)
        else:
            agent = algorithm(
                policy, env, **settings, policy_kwargs=policy_settings,
                tensorboard_log=str(args.out / "tb"), device=args.device, seed=config["seed"],
            )
        class ProfileCheckpoint(CheckpointCallback):
            def _on_step(self):
                if not self.model._n_updates:
                    return True
                result = super()._on_step()
                if self.n_calls % self.save_freq == 0:
                    write_json(Path(self._checkpoint_path(extension="json")), metadata)
                return result

        periodic = ProfileCheckpoint(max(1, args.save_every // count), str(args.out), name_prefix="checkpoint")
        class RollingCheckpoint(BaseCallback):
            def _on_training_start(self):
                self.last_save = self.num_timesteps

            def _on_rollout_start(self):
                if self.model._n_updates and self.num_timesteps - self.last_save >= args.save_every:
                    save_latest(self.model, args.out, metadata)
                    self.last_save = self.num_timesteps

            def _on_step(self):
                return True

        callbacks = [RollingCheckpoint() if args.rolling else periodic]
        if config["backend"] == "mock":
            validation = DummyVecEnv([partial(make_env, config, base)])
            validation.seed(config["seed"] + 1_000_000)
            best = args.out / "validation"
            best.mkdir(exist_ok=True)
            write_json(best / "best_model.json", metadata)
            class TrainedEval(EvalCallback):
                def _on_step(self):
                    return super()._on_step() if self.model._n_updates else True

            callbacks.append(TrainedEval(
                validation, eval_freq=periodic.save_freq, n_eval_episodes=10,
                best_model_save_path=str(best), log_path=str(best), deterministic=False,
            ))
        print(json.dumps({"ppo": {"learning_rate": agent.learning_rate, "target_kl": agent.target_kl}}), flush=True)
        telemetry = Telemetry(args.out / "training.jsonl", args.seconds, args.rolling)
        callbacks.append(telemetry)
        start_updates = agent._n_updates
        agent.learn(
            total_timesteps=args.steps, reset_num_timesteps=not bool(args.checkpoint),
            callback=callbacks,
        )
        if not agent._n_updates:
            raise RuntimeError("No PPO optimizer update completed. Increase the time budget.")
        if not args.rolling or agent._n_updates > start_updates:
            save_latest(agent, args.out, metadata)
        losses = {key: float(value) for key, value in agent.logger.name_to_value.items() if key.startswith("train/")}
        write_json(args.out / "training_summary.json", {
            **metadata, "steps": agent.num_timesteps,
            "completed_optimizer_epochs": agent._n_updates, "last_train_metrics": losses,
            "ppo": {"learning_rate": agent.learning_rate, "target_kl": agent.target_kl},
            "updated": agent._n_updates > start_updates, "capture_lost": telemetry.capture_lost,
        })
    finally:
        if validation is not None:
            validation.close()
        env.close()


def video_writer(folder, env):
    fps = 1 / env.config.get("tick_seconds", 0.17)
    width, height = env.render().shape[1::-1]
    size = (width, height + 56)
    writer = cv2.VideoWriter(str(folder / "capture.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Could not create replay.")
    return Replay(writer, fps, folder / "replay_actions.jsonl")


class Replay:
    def __init__(self, writer, fps, actions_path):
        self.writer = writer
        self.actions = actions_path.open("w", encoding="utf-8")
        self.fps = fps
        self.start = time.monotonic()
        self.count = 0
        self.last = None
        self.last_log = -float("inf")

    def write(self, frame):
        target = int((time.monotonic() - self.start) * self.fps)
        previous = frame if self.last is None else self.last
        while self.count < target:
            self.writer.write(previous)
            self.count += 1
        self.last = frame

    def log_action(self, action, probability, reward, components, detected):
        row = {
            "seconds": round(time.monotonic() - self.start, 4),
            "action": action, "probabilities": [float(value) for value in probability],
            "reward": reward, "reward_components": components, "detected": detected,
        }
        self.actions.write(json.dumps(row) + "\n")

    def release(self):
        if self.last is not None:
            self.write(self.last)
        self.writer.release()
        self.actions.close()


def action_probabilities(agent, observation, state, first):
    tensor = agent.policy.obs_to_tensor(observation)[0]
    with torch.no_grad():
        if isinstance(agent, RecurrentPPO):
            lstm = agent.policy.lstm_actor
            carried = state or tuple(
                np.zeros((lstm.num_layers, 1, lstm.hidden_size), dtype=np.float32) for _ in range(2)
            )
            distribution, _ = agent.policy.get_distribution(
                tensor, tuple(torch.as_tensor(item, device=agent.device) for item in carried),
                torch.as_tensor(first, dtype=torch.float32, device=agent.device),
            )
        else:
            distribution = agent.policy.get_distribution(tensor)
    return distribution.distribution.probs.cpu().numpy()[0]


def run_episode(env, agent, seed, writer=None, until=None, model_label="random"):
    started = time.monotonic()
    rng = np.random.default_rng(seed)
    observation, _ = env.reset(seed=seed)
    ended = False
    total = 0.0
    elapsed_inference = []
    history = deque(maxlen=4)
    state = None
    first = np.ones(1, dtype=bool)
    reward = 0.0
    info = {}
    action_counts = Counter()
    tracked_steps = stalls = 0
    right_actions = {entry["name"] for entry in env.actions if "d" in entry.get("keys", [])}
    right_streak = longest_right_streak = 0
    while not ended and (until is None or time.monotonic() < until):
        inference = time.perf_counter()
        if agent:
            probabilities = action_probabilities(agent, observation, state, first) if writer else None
            action, state = agent.predict(observation, state=state, episode_start=first, deterministic=False)
        else:
            action = rng.integers(env.action_space.n)
            probabilities = np.full(env.action_space.n, 1 / env.action_space.n)
        first[:] = False
        elapsed_inference.append(time.perf_counter() - inference)
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        ended = terminated or truncated
        name = info["action"]
        history.append(name)
        action_counts[name] += 1
        tracked_steps += int(info.get("camera_calibrated", False))
        stalls += int(info.get("stall", False))
        right_streak = right_streak + 1 if name in right_actions else 0
        longest_right_streak = max(longest_right_streak, right_streak)
        if writer:
            frame = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
            frame = cv2.copyMakeBorder(frame, 0, 56, 0, 0, cv2.BORDER_CONSTANT)
            y = frame.shape[0] - 35
            scores = " ".join(
                f'{item["name"]}={prob:.2f}' for item, prob in zip(env.actions, probabilities)
            )
            lines = [
                f'{env.config.get("scenario", env.config["backend"])} | stage {env.config["stage"]} | {model_label} | {info["action"]} | {reward:+.3f}',
                scores + " | " + " ".join(history),
            ]
            for index, line in enumerate(lines):
                cv2.putText(frame, line, (4, y + 20 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1)
            writer.write(frame)
            writer.log_action(info["action"], probabilities, reward, info["reward_components"], info.get("detected"))
            now = time.monotonic()
            if now - writer.last_log >= 5:
                writer.last_log = now
                print(json.dumps({"action": info["action"], "reward": reward, "detected": info.get("detected")}), flush=True)
    return {
        "record_offset": time.monotonic() - writer.start if writer else None,
        "seed": seed, "return": total, "steps": len(elapsed_inference),
        "action_counts": dict(action_counts),
        "camera_cells": info.get("camera_cells"), "camera_tracked_steps": tracked_steps, "stall_steps": stalls,
        "right_input_fraction": sum(action_counts[name] for name in right_actions) / max(1, len(elapsed_inference))
        if right_actions else None,
        "longest_right_streak": longest_right_streak if right_actions else None,
        "seconds": time.monotonic() - started,
        "inference_ms": 1000 * float(np.mean(elapsed_inference)) if elapsed_inference else None,
        "goal": info.get("goal", False), "death_cause": info.get("death_cause"),
        "distance": info.get("distance"), "terminal": ended,
        "capture_lost": info.get("capture_lost", False),
    }


def evaluate(args, config, base, metadata):
    expected = metadata.copy()
    if args.checkpoint_profile:
        source = json.loads(args.checkpoint_profile.read_text())
        for key in ("backend", "actions", "frame_size", "stack", "tick_seconds"):
            if source.get(key) != config.get(key):
                raise ValueError(f"Checkpoint profile has incompatible {key}.")
        expected.update(stage=source["stage"],
                        profile_sha256=fingerprint(source, args.checkpoint_profile.resolve().parent))

    def load(checkpoint):
        if json.loads(checkpoint.with_suffix(".json").read_text()) != expected:
            raise ValueError("Checkpoint and profile differ.")
        policy = ALGORITHMS[args.model][0].load(checkpoint, device=args.device)
        policy.set_random_seed(args.seed)
        return policy

    agent = load(args.checkpoint) if args.checkpoint else None
    env = Survivor(config, base)
    writer = None
    try:
        if args.command == "record":
            env.reset(seed=args.seed)
            writer = video_writer(args.out, env)
            until = time.monotonic() + args.seconds
            rows = []
            while time.monotonic() < until:
                row = run_episode(env, agent, args.seed + len(rows), writer, until, args.model if agent else "random")
                rows.append(row)
                if args.single_episode:
                    break
        else:
            policies = {"random": None}
            if agent:
                policies[args.model] = agent
            if args.previous:
                policies["previous"] = load(args.previous)
            rows = [
                {"policy": name, **run_episode(env, selected, args.seed + index)}
                for name, selected in policies.items() for index in range(args.episodes)
            ]
    finally:
        if writer:
            writer.release()
        env.close()
    groups = {}
    for name in {row.get("policy", args.model if agent else "random") for row in rows}:
        group = [row for row in rows if row.get("policy", args.model if agent else "random") == name]
        groups[name] = {
            "mean_return": float(np.mean([row["return"] for row in group])),
            "std_return": float(np.std([row["return"] for row in group])),
            "goal_rate": float(np.mean([row["goal"] for row in group])),
            "mean_episode_seconds": float(np.mean([row["seconds"] for row in group])),
            "mean_episode_steps": float(np.mean([row["steps"] for row in group])),
            "mean_inference_ms": float(np.mean([row["inference_ms"] for row in group if row["inference_ms"] is not None]))
            if any(row["inference_ms"] is not None for row in group) else None,
        }
    write_json(args.out / "evaluation.json", {**metadata, "scenario": config.get("scenario"),
                                              "checkpoint_profile": expected if agent else None,
                                              "summary": groups, "episodes": rows})
    print(json.dumps(groups), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["preflight", "train", "evaluate", "record"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=ALGORITHMS, default="cnn")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1024)
    parser.add_argument("--guard-red-progress", action="store_true", help="Pause camera coverage during a calibrated red overlay.")
    parser.add_argument("--ppo-overrides", type=Path, help="Training-only JSON with learning_rate and target_kl.")
    parser.add_argument("--rolling", action="store_true", help="Maintain one checkpoint and end the training session on capture loss.")
    parser.add_argument("--single-episode", action="store_true", help="End a recording at the first episode boundary.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-profile", type=Path, help="Identity of the source profile for a cross-scenario recording.")
    parser.add_argument("--previous", type=Path, help="Compare a previous checkpoint on the same evaluation seeds.")
    args = parser.parse_args()
    if min(args.steps, args.threads, args.episodes, args.save_every) < 1 or args.seconds < 0:
        parser.error("Invalid limits.")
    if (args.rolling or args.ppo_overrides) and args.command != "train":
        parser.error("--rolling and --ppo-overrides are available for train only.")
    if args.previous and args.command != "evaluate":
        parser.error("--previous is available for evaluate only.")
    if args.checkpoint_profile and (args.command != "record" or not args.checkpoint):
        parser.error("--checkpoint-profile requires record with a checkpoint.")
    if args.command == "record" and args.seconds <= 0:
        parser.error("record requires --seconds > 0.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    config = json.loads(args.config.read_text())
    base = args.config.resolve().parent
    metadata = {
        "backend": config["backend"], "stage": config["stage"], "model": args.model,
        "profile_sha256": fingerprint(config, base),
    }
    args.unguarded_seed_metadata = None
    if args.guard_red_progress:
        if config["backend"] != "vision" or config.get("scenario") != "exploration":
            parser.error("--guard-red-progress requires the calibrated exploration profile.")
        args.unguarded_seed_metadata = metadata.copy()
        config = with_red_progress_guard(config)
        metadata["profile_sha256"] = fingerprint(config, base)
    if args.command == "preflight":
        env = Survivor(config, base)
        try:
            _, info = env.reset(seed=args.seed)
            cv2.imwrite(str(args.out / "gameplay.png"), cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
            write_json(args.out / "preflight.json", {**metadata, "reset": info})
        finally:
            env.close()
    elif args.command == "train":
        try:
            train(args, config, base, metadata)
        except ResetTimeout as error:
            if not args.rolling:
                raise
            print(str(error), flush=True)
            raise SystemExit(RESET_TIMEOUT_EXIT) from error
    else:
        evaluate(args, config, base, metadata)


if __name__ == "__main__":
    main()
