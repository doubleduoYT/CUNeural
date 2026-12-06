"""Experimental background-only probe and PPO runner; never sends desktop input."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def emit(**kw):
    print(json.dumps(kw, default=str), flush=True)


class Channel:
    def __init__(self, directory, stopped=lambda: False):
        self.dir = Path(directory)
        self.seq = 0
        self.stopped = stopped

    def send(self, command):
        self.seq += 1
        tmp = self.dir / "command.tmp"
        tmp.write_text(f"{self.seq} {command}", encoding="ascii")
        os.replace(tmp, self.dir / "command.txt")
        return self.seq

    def stop(self):
        self.send("stop")

    def call(self, command, timeout=15):
        import cv2
        seq = self.send(command)
        deadline = time.monotonic() + timeout
        reply = self.dir / f"reply_{seq}.json"
        image = self.dir / f"frame_{seq}.png"
        while time.monotonic() < deadline:
            if self.stopped():
                raise KeyboardInterrupt
            if reply.exists():
                data = json.loads(reply.read_text(encoding="utf-8"))
                if data.get("ok") is not True or data.get("seq") != seq:
                    raise RuntimeError("Game frame capture failed.")
                frame = cv2.imread(str(image))
                if frame is None or frame.shape[:2] != (768, 1024):
                    raise RuntimeError("In-game screenshot missing or not 1024x768.")
                reply.unlink()
                image.unlink()
                return frame, data
            time.sleep(.025)
        raise RuntimeError("Game render/input timeout. Keep the game open, not minimized.")

    def action(self, move, mouse, x, y, seconds):
        if move not in ("none", "left", "right") or mouse not in (0, 1):
            raise ValueError("Unsupported virtual action")
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y)):
            raise ValueError("Invalid normalized cursor")
        ms = round(seconds * 1000)
        if not 50 <= ms <= 3000:
            raise ValueError("Virtual action lease outside 50..3000ms")
        k = {"none": 0, "left": 1, "right": 2}[move]
        return self.call(f"step {k} {mouse} {x:.6f} {y:.6f} {ms}")


def main():
    if sys.platform != "win32":
        raise SystemExit("Windows research copy required.")
    import ctypes
    import numpy as np
    import torch
    from cuneural.bridge import BridgeClient
    from cuneural.survival_env import SurvivalEnv
    from scripts.run_survival import load_config, make_model
    from scripts.run_survival_repair import ready_reason
    from stable_baselines3.common.callbacks import BaseCallback

    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train only after background movement probe passes")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--model", default="")
    args = parser.parse_args()
    if not 1 <= args.steps <= 20000 or not 1 <= args.seconds <= 14400:
        parser.error("invalid limits")
    if args.model and not Path(args.model).is_file():
        parser.error("checkpoint not found")
    settings = json.loads((Path.home() / ".cuneural_launcher.json").read_text(encoding="utf-8"))
    game = Path(settings["game"]).resolve()
    if game.parent != (Path.home() / "CUNeural" / "research-game").resolve():
        raise RuntimeError("Only the existing research copy is supported.")
    if not (game.parent / "BepInEx/plugins/CUNeuralBackground.dll").is_file():
        raise RuntimeError("Install the experimental background plugin first.")
    config = Path(settings["config"])
    if not config.is_absolute():
        config = ROOT / config
    cfg = load_config(config)
    if cfg["backend"] != "game" or cfg["vision"]["region"] != [0, 0, 1024, 768]:
        raise RuntimeError("Use the calibrated real-game survival profile.")
    # Same action shape, but unverified background mining/jump/UI remain masked.
    cfg["actions"]["verified_mouse"] = ["none"]
    cfg["actions"]["aim_enabled"] = False
    cfg["actions"]["verified_jump"] = False
    cfg["actions"]["verified_keys"] = []
    cfg["reward"]["verified"] = ["pos_x", "pos_y"]
    cfg["episode_steps"] = max(600, args.steps + 512)
    port = cfg.get("bridge_port", 47800)
    with socket.socket() as sock:
        sock.settimeout(.3)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Close existing C:U instances first.")
    print("This experimental mode does not use your desktop keyboard/mouse.")
    print("Enter a normal expedition manually, then switch to another window.")
    print("Do not minimize the game. Stop: Pause/Break, Ctrl+Shift+X, or Ctrl+C in this console.")
    if input("Type YES to launch: ").strip() != "YES":
        return
    run = ROOT / "runs" / ("background_" + time.strftime("%Y%m%d_%H%M%S"))
    run.mkdir(parents=True, exist_ok=False)
    temp = Path(tempfile.mkdtemp(prefix="cuneural-bg-"))
    proc = None
    env = None
    bridge = None
    model = None
    initial_updates = 0
    user32 = ctypes.windll.user32
    def pressed(vk):
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)
    stop_latch = threading.Event()
    poll_done = threading.Event()
    def stop_pressed():
        return (run / "STOP").exists() or pressed(0x13) or (pressed(0x11) and pressed(0x10) and pressed(0x58))
    def poll_stop():
        while not poll_done.wait(.025):
            if stop_pressed():
                stop_latch.set()
                return
    def stopped():
        return stop_latch.is_set() or stop_pressed()
    threading.Thread(target=poll_stop, daemon=True).start()
    ch = Channel(temp, stopped)

    def state():
        response = bridge.call("get_state")
        s = response["state"]
        reason = ready_reason(s, (1024, 768))
        if reason:
            raise RuntimeError(reason)
        if not response.get("runInBackground") or response.get("timeScale", 0) <= 0:
            raise RuntimeError("Unity paused or runInBackground disabled")
        s["source"] = "game"
        s["terrain_removed_delta"] = None
        return s, response

    try:
        proc = subprocess.Popen([str(game), "-screen-fullscreen", "0", "-screen-width", "1024",
                                 "-screen-height", "768"], cwd=game.parent,
                                env=dict(os.environ, CUNEURAL_BG_DIR=str(temp), CUNEURAL_BRIDGE_PORT=str(port)))
        bridge = BridgeClient(port=port, timeout=3)
        deadline = time.monotonic() + 300
        ready = temp / "ready.json"
        while not ready.exists():
            if stopped():
                raise KeyboardInterrupt
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Background plugin startup timed out")
            time.sleep(.2)
        hooks = json.loads(ready.read_text())
        emit(event="hooks", **hooks)
        if hooks.get("patched", 0) <= 0:
            raise RuntimeError("No compatible Unity input calls were redirected.")
        bridge.wait(timeout=60, poll=1, cmd="alive")
        deadline = time.monotonic() + 300
        emit(event="phase", phase="enter_expedition_then_switch_window")
        while time.monotonic() < deadline:
            if stopped():
                raise KeyboardInterrupt
            if proc.poll() is not None:
                raise RuntimeError("Game exited")
            try:
                before, response = state()
                if response.get("focused") is False:
                    break
            except Exception:
                bridge.close()
            time.sleep(.5)
        else:
            raise RuntimeError("No ready background expedition; enter gameplay and switch windows.")
        _, first = ch.call("capture")
        if first.get("focused") is not False:
            raise RuntimeError("Probe requires actual background rendering.")
        verified_moves = set()
        previous_frame = first["frame"]
        for move in ("left", "right"):
            before, head = state()
            if head.get("focused") is not False:
                raise RuntimeError("Keep C:U in the background during the probe.")
            _, result = ch.action(move, 0, .5, .5, 1.5)
            after, head = state()
            dx = after["pos_x"] - before["pos_x"]
            advanced = result["frame"] > previous_frame
            previous_frame = result["frame"]
            expected = dx < -.05 if move == "left" else dx > .05
            verified = advanced and result.get("focused") is False and head.get("focused") is False and result.get("key_reads", 0) > 0 and expected
            if verified:
                verified_moves.add(move)
            emit(event="background_probe", move=move, dx=round(dx, 3), key_reads=result.get("key_reads"),
                 frame_advanced=advanced, focused=result.get("focused"), verified=verified)
        if verified_moves != {"left", "right"}:
            raise RuntimeError("Both directions must be verified. Try open terrain; no training started.")
        emit(event="probe_pass", scope="background movement and in-game screenshot only")
        if not args.train:
            return
        env = SurvivalEnv(cfg, config.parent)
        backend = env.backend
        last = None
        last_frame = previous_frame
        def reset_backend(rng):
            nonlocal last, last_frame
            image, info = ch.call("capture")
            last, _ = state()
            if info["frame"] <= last_frame:
                raise RuntimeError("Stale Unity frame")
            last_frame = info["frame"]
            return image, last
        def step_backend(d):
            nonlocal last, last_frame
            if stopped():
                raise KeyboardInterrupt
            # Query the live state before input; abort if game has left expedition.
            prior, _ = state()
            image, result = ch.action(d.move, 0, .5, .5, cfg["tick_seconds"] * d.hold_ticks)
            after, _ = state()
            if result["frame"] <= last_frame:
                raise RuntimeError("Game frame stalled")
            last_frame = result["frame"]
            last = after
            return image, after
        backend.reset = reset_backend
        backend.step = step_backend
        # Keep the bridge and screenshot data source independent of foreground desktop.
        model = make_model("maskable", env, "cuda" if torch.cuda.is_available() else "cpu", 0, args.model)
        initial_updates = model._n_updates
        start = time.monotonic()
        class Cb(BaseCallback):
            def _on_step(self):
                if self.n_calls <= 20 or self.n_calls % 20 == 0:
                    emit(event="step", steps=self.num_timesteps, action=self.locals["infos"][0].get("action"),
                         reward=float(self.locals["rewards"][0]))
                return not stopped() and time.monotonic() - start < args.seconds
        model.learn(total_timesteps=args.steps, reset_num_timesteps=not bool(args.model), callback=Cb())
    except KeyboardInterrupt:
        emit(event="stop", message="Stop requested.")
    finally:
        poll_done.set()
        try:
            ch.stop()
        except Exception:
            pass
        if model is not None and model._n_updates > initial_updates:
            model.save(run / "maskable_background")
            emit(event="checkpoint", path=str(run / "maskable_background.zip"))
        if env is not None:
            env.close()
        if bridge is not None:
            bridge.close()
        emit(event="exit", message="Virtual input lease expires within 3s. Close research game normally. Local temporary capture directory: " + str(temp))


if __name__ == "__main__":
    main()
