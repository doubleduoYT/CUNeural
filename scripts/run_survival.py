#!/usr/bin/env python3
"""Train or play the survival agent; used by the GUI launcher and from the command line.

Prints one JSON status line per event on stdout (``{"event": ...}``) and accepts
``pause`` / ``resume`` / ``stop`` lines on stdin. Safety:
  * input only goes to the launched game window (foreground check every step);
  * every key/button is released after each step, on pause, stop, error and exit;
  * emergency stop: Pause/Break or Ctrl+Shift+X (global hotkeys on Windows; F12 is reserved by
    Windows for debuggers) or a ``STOP`` file in the run folder.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.survival_env import SurvivalEnv  # noqa: E402

ALL_KEYS = ("a", "d", "w", "s", "space", "tab", "e", "f", "q", "r", "c", "esc")


def emit(**kw):
    print(json.dumps(kw, default=str), flush=True)


def release_everything():
    if sys.platform != "win32":
        return
    try:
        import pyautogui
        for b in ("left", "right", "middle"):
            pyautogui.mouseUp(button=b, _pause=False)
        for k in ALL_KEYS:
            pyautogui.keyUp(k, _pause=False)
    except Exception:  # noqa: BLE001
        pass


class Control:
    def __init__(self, run_dir: Path):
        self.paused = threading.Event()
        self.stopped = threading.Event()
        self.stop_file = run_dir / "STOP"
        threading.Thread(target=self._stdin, daemon=True).start()
        if sys.platform == "win32":
            threading.Thread(target=self._hotkey, daemon=True).start()

    def _stdin(self):
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd == "pause":
                self.paused.set()
            elif cmd == "resume":
                self.paused.clear()
            elif cmd == "stop":
                self.stopped.set()

    def _hotkey(self):
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        ok = [user32.RegisterHotKey(None, 1, 0x4000, 0x13),        # Pause/Break (MOD_NOREPEAT)
              user32.RegisterHotKey(None, 2, 0x4000 | 0x2 | 0x4, 0x58)]  # Ctrl+Shift+X
        emit(event="hotkeys", pause_break=bool(ok[0]), ctrl_shift_x=bool(ok[1]))
        if not any(ok):
            emit(event="warning", message="no global hotkey available; use the Stop button or a STOP file")
            return
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                self.stopped.set()
                release_everything()
                emit(event="emergency_stop", source="hotkey")

    def check(self):
        if self.stop_file.exists():
            self.stopped.set()
        while self.paused.is_set() and not self.stopped.is_set():
            release_everything()
            time.sleep(0.2)
        return not self.stopped.is_set()


def launch_game(exe: str, width: int, height: int, port: int):
    game = Path(exe)
    if not game.is_file():
        raise FileNotFoundError(f"game executable not found: {game}")
    env = dict(os.environ, CUNEURAL_BRIDGE_PORT=str(port))
    proc = subprocess.Popen([str(game), "-screen-fullscreen", "1", "-screen-width", str(width),
                             "-screen-height", str(height)], cwd=game.parent, env=env)
    os.environ["CUNEURAL_GAME_PID"] = str(proc.pid)
    return proc


def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text())
    if "vision_from" in cfg:  # reuse the calibrated capture section of another profile
        cfg["vision"] = json.loads((path.parent / cfg["vision_from"]).read_text())["vision"]
        cfg.setdefault("tick_seconds", json.loads((path.parent / cfg["vision_from"]).read_text())["tick_seconds"])
    cfg.get("vision", {}).update(cfg.get("vision_overrides", {}))
    return cfg


def make_model(algo, env, device, seed, resume):
    from sb3_contrib import MaskablePPO, RecurrentPPO
    from stable_baselines3 import PPO
    cls = {"ppo": PPO, "maskable": MaskablePPO, "recurrent": RecurrentPPO, "recurrent_masked": RecurrentPPO,
           "recurrent_dynmask": RecurrentPPO}[algo]
    policy = "CnnLstmPolicy" if algo.startswith("recurrent") else "CnnPolicy"
    if algo == "recurrent_dynmask":
        from cuneural.masked_recurrent import MaskedRecurrentPolicy
        policy = MaskedRecurrentPolicy
    if resume and Path(resume).is_file():
        # a newly verified sub-action widens the reduced (recurrent_masked) heads: keep the training
        from cuneural.expand import resume as resume_model
        model, expanded = resume_model(cls, resume, env, device=device)
        if expanded:
            emit(event="action_space_expanded", algo=algo, nvec=[int(n) for n in env.action_space.nvec])
        return model
    return cls(policy, env, n_steps=256, batch_size=64, learning_rate=2.5e-4, ent_coef=0.01,
               seed=seed, device=device, verbose=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mock-survival.json")
    ap.add_argument("--mode", choices=("train", "play"), default="train")
    ap.add_argument("--algo", choices=("ppo", "maskable", "recurrent", "recurrent_masked", "recurrent_dynmask"), default="maskable")
    ap.add_argument("--model", default="", help="checkpoint to resume (train) or run (play)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seconds", type=int, default=0, help="wall-clock limit (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--game", default="", help="game exe (research copy with the bridge mod)")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--run-dir", default="runs/survival_live")
    ap.add_argument("--checkpoint-every", type=int, default=2000)
    ap.add_argument("--checkpoint-minutes", type=float, default=0.0,
                    help="train: also checkpoint every N wall-clock minutes (0 = off), keeping the newest few, "
                         "so a cancelled long play keeps what it learned")
    ap.add_argument("--deterministic", action="store_true",
                    help="play with argmax actions (default: sample, as the policies are evaluated)")
    ap.add_argument("--long-play", action="store_true",
                    help="play: end this life with a 'restart' event (exit 3) on game exit, death, lost player or a trapped expedition")
    ap.add_argument("--record-steps", type=int, default=0, help="play: record only the first N steps (0 = all)")
    ap.add_argument("--record", default="", help="play mode: write an evaluation video (mp4). Game footage is "
                    "private: keep it under a private/ folder (CI encrypts those); publish only with owner approval")
    args = ap.parse_args()

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    run_dir = Path(args.run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = load_config(Path(args.config))
    ctl = Control(run_dir)
    proc = None
    env = None
    try:
        if cfg["backend"] == "game":
            if not args.game:
                raise SystemExit("--game is required for the game backend")
            proc = launch_game(args.game, args.width, args.height, cfg.get("bridge_port", 47800))
            from cuneural.bridge import BridgeClient
            BridgeClient(port=cfg.get("bridge_port", 47800), timeout=10).wait(timeout=120, poll=2, cmd="alive")
        env = SurvivalEnv(cfg, Path(args.config).parent)
        if args.algo == "recurrent_masked":   # exact static masking for the recurrent policy
            from cuneural.reduced import ReducedActions
            env = ReducedActions(env)
        if args.algo == "recurrent_dynmask":  # per-step masks inside the recurrent policy
            from cuneural.masked_recurrent import MaskInObs
            env = MaskInObs(env)
        emit(event="start", mode=args.mode, algo=args.algo, device=device, backend=cfg["backend"],
             source="mock" if cfg["backend"] == "tileworld" else "game")
        model = make_model(args.algo, env, device, args.seed, args.model)
        t0 = time.monotonic()
        if args.mode == "train":
            from stable_baselines3.common.callbacks import BaseCallback

            # Soft resets keep the same expedition, so a policy that digs itself into a pit starts
            # every later episode trapped there (run 47691657074: one 56-unit dig, then 13 episodes
            # of 1 cell). After N trapped episodes in a row, checkpoint and exit with "restart";
            # the caller relaunches the game, which starts a fresh expedition. Bridge data only
            # decides when; nothing moves the player.
            trap_n = int(cfg.get("trapped_restart_episodes", 0))
            trapped = {"n": 0, "restart": False, "reason": None, "lost": 0, "life_steps": 0, "episodes": 0,
                       "cells": 0, "mined": 0, "max_dist": 0.0, "max_down": 0.0}
            lost_steps_t = int(cfg.get("lost_restart_steps", 15))
            ck = {"t": time.monotonic()}

            class Cb(BaseCallback):
                def _on_step(self):
                    info = self.locals["infos"][0]
                    ep = info.get("episode_stats")
                    trapped["life_steps"] += 1
                    if trap_n and ep is not None:
                        stuck = (ep.get("cells") or 0) <= 1 and (ep.get("max_dist") or 0) < 1.0
                        trapped["n"] = trapped["n"] + 1 if stuck else 0
                        if trapped["n"] >= trap_n:
                            trapped["restart"], trapped["reason"] = True, trapped["reason"] or "trapped"
                    if ep is not None:
                        trapped["episodes"] += 1
                        trapped["cells"] += int(ep.get("cells") or 0)
                        trapped["mined"] += int(ep.get("mined") or 0)
                        trapped["max_dist"] = max(trapped["max_dist"], float(ep.get("max_dist") or 0))
                        trapped["max_down"] = max(trapped["max_down"], float(ep.get("max_down") or 0))
                    if args.long_play:
                        # learn while playing: the same liveness restarts as --long-play in play mode
                        sig = info.get("alive_signals") or {}
                        trapped["lost"] = trapped["lost"] + 1 if sig.get("player_found") is False else 0
                        why = ("game_exited" if proc is not None and proc.poll() is not None else
                               "dead" if sig.get("dead") is True else
                               "player_lost" if trapped["lost"] >= lost_steps_t else None)
                        if why:
                            trapped["restart"], trapped["reason"] = True, trapped["reason"] or why
                    if self.num_timesteps % 20 == 0 or "episode_stats" in info:
                        emit(event="step", steps=self.num_timesteps, action=info.get("action"),
                             reward=float(self.locals["rewards"][0]), components=info.get("reward_components"),
                             stats=info.get("stats"),
                             episode=info.get("episode_stats"), wall=round(time.monotonic() - t0, 1))
                    due = args.checkpoint_minutes and time.monotonic() - ck["t"] > 60 * args.checkpoint_minutes
                    if self.num_timesteps % args.checkpoint_every == 0 or due:
                        p = run_dir / "checkpoints" / f"{args.algo}_{self.num_timesteps}.zip"
                        self.model.save(p)
                        ck["t"] = time.monotonic()
                        emit(event="checkpoint", path=str(p), steps=self.num_timesteps)
                        if args.checkpoint_minutes:
                            # keep the newest 3 step checkpoints (disk on long runs)
                            old = sorted((run_dir / "checkpoints").glob(f"{args.algo}_[0-9]*.zip"),
                                         key=lambda f: f.stat().st_mtime)[:-3]
                            for f in old:
                                f.unlink(missing_ok=True)
                    if args.seconds and time.monotonic() - t0 > args.seconds:
                        return False
                    if trapped["restart"]:
                        return False
                    return ctl.check()

            model.learn(total_timesteps=args.steps, callback=Cb(), reset_num_timesteps=not args.model)
            if args.long_play:
                emit(event="life_end", reason=trapped["reason"] or ("stopped" if ctl.stopped.is_set() else "limit"),
                     steps=trapped["life_steps"], episodes=trapped["episodes"], cells=trapped["cells"],
                     mined=trapped["mined"], max_dist=trapped["max_dist"], max_down=trapped["max_down"])
            if trapped["restart"]:
                p = run_dir / "checkpoints" / f"{args.algo}_{model.num_timesteps}.zip"
                model.save(p)
                emit(event="checkpoint", path=str(p))
                emit(event="restart", reason=trapped["reason"], episodes=trapped["n"], steps=model.num_timesteps)
                return 3
            final = run_dir / "checkpoints" / f"{args.algo}_final.zip"
            model.save(final)
            emit(event="checkpoint", path=str(final))
        else:
            obs, _ = env.reset(seed=args.seed)
            lstm, start, steps = None, np.ones((1,), dtype=bool), 0
            writer = None
            # Long play: this process is one life. It ends with a "restart" event (exit 3) when
            # the game process exits, the bridge reports dead (liveness only, not reward), the
            # player is not found for LOST_STEPS steps in a row, or the expedition is trapped;
            # the caller (play-game workflow, GUI launcher) relaunches the game and continues.
            lost_steps = int(cfg.get("lost_restart_steps", 15))
            trap_n_play = int(cfg.get("trapped_restart_episodes", 0))
            lost = trapped_eps = episodes = 0
            restart = None
            life = {"cells": 0, "mined": 0, "max_dist": 0.0, "max_down": 0.0}
            if args.record and cfg["backend"] == "game" and "private" not in Path(args.record).parts:
                raise SystemExit("game footage must be recorded under a private/ folder")
            while steps < args.steps and ctl.check() and not (args.seconds and time.monotonic() - t0 > args.seconds):
                if args.algo == "maskable":
                    action, _ = model.predict(obs, deterministic=args.deterministic, action_masks=env.action_masks())
                elif args.algo.startswith("recurrent"):
                    action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=args.deterministic)
                    start = np.zeros((1,), dtype=bool)
                else:
                    action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, r, term, trunc, info = env.step(action)
                steps += 1
                if args.long_play:
                    sig = info.get("alive_signals") or {}
                    lost = lost + 1 if sig.get("player_found") is False else 0
                    if proc is not None and proc.poll() is not None:
                        restart = "game_exited"
                    elif sig.get("dead") is True:
                        restart = "dead"
                    elif lost >= lost_steps:
                        restart = "player_lost"
                if args.record and (not args.record_steps or steps <= args.record_steps):
                    import cv2
                    f = env.unwrapped.frame
                    if writer is None:
                        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (f.shape[1], f.shape[0]))
                    writer.write(f)
                emit(event="step", steps=steps, action=info["action"], reward=r, components=info["reward_components"],
                     stats=info.get("stats"),
                     episode=info.get("episode_stats"), wall=round(time.monotonic() - t0, 1))
                ep = info.get("episode_stats")
                if ep is not None and args.long_play:
                    episodes += 1
                    life["cells"] += int(ep.get("cells") or 0)
                    life["mined"] += int(ep.get("mined") or 0)
                    life["max_dist"] = max(life["max_dist"], float(ep.get("max_dist") or 0))
                    life["max_down"] = max(life["max_down"], float(ep.get("max_down") or 0))
                    stuck = (ep.get("cells") or 0) <= 1 and (ep.get("max_dist") or 0) < 1.0
                    trapped_eps = trapped_eps + 1 if stuck else 0
                    if trap_n_play and trapped_eps >= trap_n_play and restart is None:
                        restart = "trapped"
                if restart:
                    break
                if term or trunc:
                    obs, _ = env.reset()
                    start = np.ones((1,), dtype=bool)
        if args.mode == "play" and args.record and writer is not None:
            writer.release()
            emit(event="recording", path=args.record, source="mock" if cfg["backend"] == "tileworld" else "game")
        if args.mode == "play" and args.long_play:
            emit(event="life_end", reason=restart or ("stopped" if ctl.stopped.is_set() else "limit"),
                 steps=steps, episodes=episodes, **life)
            if restart:
                emit(event="restart", reason=restart, steps=steps)
                return 3
        emit(event="done", stopped=ctl.stopped.is_set())
    except Exception as e:  # noqa: BLE001
        emit(event="error", message=f"{type(e).__name__}: {str(e)[:300]}")
        return 1
    finally:
        release_everything()
        if env is not None:
            env.close()
        if proc is not None:
            proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
