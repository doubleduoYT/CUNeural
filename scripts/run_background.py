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


def readiness(response):
    """Movement-only mode does not need screen-coordinate calibration."""
    if not isinstance(response, dict) or not isinstance(response.get("state"), dict):
        return "bridge state missing"
    s = response["state"]
    if s.get("player_found") is not True:
        return "enter expedition: unique player not found"
    if (s.get("context") or {}).get("forced_alive") is not False:
        return "normal expedition not verified; leave Basic Training"
    if not all(type(s.get(k)) in (int, float) and math.isfinite(s[k]) for k in ("pos_x", "pos_y")):
        return "player position unavailable"
    size = s.get("screen_px")
    if not isinstance(size, list) or len(size) != 2 or not all(type(x) is int and 84 <= x <= 16384 for x in size):
        return "game render dimensions unavailable"
    if response.get("runInBackground") is not True:
        return "Unity runInBackground is disabled"
    if not isinstance(response.get("timeScale"), (int, float)) or response["timeScale"] <= 0:
        return "game paused; close pause/menu before switching windows"
    return None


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
                if frame is None or min(frame.shape[:2]) < 84:
                    raise RuntimeError("In-game screenshot missing or too small.")
                # No absolute aim/click actions are enabled here. Preserve aspect
                # ratio and normalize to the existing pixel-observation pipeline.
                h, w = frame.shape[:2]
                data["capture_size"] = [w, h]
                if (w, h) != (1024, 768):
                    import numpy as np
                    scale = min(1024 / w, 768 / h)
                    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                    frame = np.zeros((768, 1024, 3), dtype=np.uint8)
                    left, top = (1024 - nw) // 2, (768 - nh) // 2
                    frame[top:top+nh, left:left+nw] = resized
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
    from stable_baselines3.common.callbacks import BaseCallback

    parser = argparse.ArgumentParser()
    parser.add_argument("--virtual-focus", action="store_true", help="Opt in to game-input-local focus emulation; real focus measurement unchanged")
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
    print("Enter a normal expedition, walk out of the pod to open ground, then switch to another window.")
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
        reason = readiness(response)
        if reason:
            raise RuntimeError(reason)
        s["source"] = "game"
        s["terrain_removed_delta"] = None
        return s, response

    try:
        proc = subprocess.Popen([str(game), "-screen-fullscreen", "0", "-screen-width", "1024",
                                 "-screen-height", "768"], cwd=game.parent,
                                env=dict(os.environ, CUNEURAL_BG_DIR=str(temp), CUNEURAL_BRIDGE_PORT=str(port),
                                         CUNEURAL_BG_VIRTUAL_FOCUS="1" if args.virtual_focus else "0"))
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
        last_reason = None
        last_report = 0.0
        while time.monotonic() < deadline:
            if stopped():
                raise KeyboardInterrupt
            if proc.poll() is not None:
                raise RuntimeError("Game exited")
            reason = None
            status = {}
            try:
                response = bridge.call("get_state")
                s = response.get("state") or {}
                status = {"focused": response.get("focused"), "frame": response.get("frame"),
                          "player_found": s.get("player_found"),
                          "forced_alive": (s.get("context") or {}).get("forced_alive"),
                          "screen_px": s.get("screen_px"), "timeScale": response.get("timeScale"),
                          "runInBackground": response.get("runInBackground")}
                reason = readiness(response)
                if reason is None:
                    if response.get("focused") is False:
                        emit(event="phase", phase="background_ready", **status)
                        break
                    reason = "expedition ready: walk to open ground, then Alt+Tab; do not minimize"
            except Exception as exc:
                reason = "bridge get_state: " + type(exc).__name__ + ": " + str(exc)[:200]
                bridge.close()
            now = time.monotonic()
            if reason != last_reason or now - last_report >= 3:
                emit(event="waiting", reason=reason, **status)
                last_reason, last_report = reason, now
            time.sleep(.5)
        else:
            raise RuntimeError("Background readiness timeout: " + str(last_reason))
        emit(event="phase", phase="capturing_background_frame")
        _, first = ch.call("capture")
        emit(event="capture_result", frame=first["frame"], size=first.get("capture_size"), focused=first.get("focused"))
        if first.get("focused") is not False:
            raise RuntimeError("Probe requires actual background rendering.")
        verified_moves = set()
        previous_frame = first["frame"]
        before_idle, _ = state()
        _, idle = ch.action("none", 0, .5, .5, 1.0)
        after_idle, _ = state()
        emit(event="idle_baseline", dx=round(after_idle["pos_x"]-before_idle["pos_x"], 4),
             dy=round(after_idle["pos_y"]-before_idle["pos_y"], 4), frame=idle["frame"])
        previous_frame = idle["frame"]
        # Start with the direction that previously worked on the owner's PC,
        # then reverse on the newly accessible ground. Retry boundedly; do not
        # mistake a blocked direction or missed render interval for a policy bug.
        for attempt, move in enumerate(("right", "left", "left", "right", "right", "left"), 1):
            if verified_moves == {"left", "right"}:
                break
            before, head = state()
            if head.get("focused") is not False:
                raise RuntimeError("Keep C:U in the background during the probe.")
            emit(event="phase", phase="virtual_input_probe", move=move, attempt=attempt)
            start_frame = head.get("frame")
            _, result = ch.action(move, 0, .5, .5, 2.5)
            after, head = state()
            dx = after["pos_x"] - before["pos_x"]
            advanced = result["frame"] > previous_frame
            previous_frame = result["frame"]
            expected = dx < -.05 if move == "left" else dx > .05
            reads = (result.get("key_reads") or 0) + (result.get("axis_reads") or 0)
            verified = advanced and result.get("focused") is False and head.get("focused") is False and reads > 0 and expected
            if verified:
                verified_moves.add(move)
            emit(event="background_probe", move=move, attempt=attempt, dx=round(dx, 4),
                 dy=round(after["pos_y"]-before["pos_y"], 4),
                 key_reads=result.get("key_reads"), axis_reads=result.get("axis_reads"),
                 focus_reads=result.get("focus_reads"), grounded=after.get("grounded"),
                 consciousness=after.get("consciousness"),
                 frames_elapsed=result["frame"]-start_frame if isinstance(start_frame, int) else None,
                 active_frames=result.get("active_frames"), action_started=result.get("action_started"),
                 frame_advanced=advanced, focused=result.get("focused"), verified=verified,
                 verified_directions=sorted(verified_moves))
            if verified_moves != {"left", "right"}:
                # A neutral interval avoids counting momentum from the previous
                # direction as successful movement in the next one.
                _, neutral = ch.action("none", 0, .5, .5, .75)
                previous_frame = neutral["frame"]
        if verified_moves != {"left", "right"}:
            raise RuntimeError("Bounded probe finished; verified directions: " + str(sorted(verified_moves)) + ". No training started.")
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
            if d.move != "none" and (result.get("key_reads", 0) + result.get("axis_reads", 0)) <= 0:
                raise RuntimeError("Virtual movement not read by game; refusing invalid training transition")
            last_frame = result["frame"]
            last = after
            return image, after
        backend.reset = reset_backend
        backend.step = step_backend
        # Keep the bridge and screenshot data source independent of foreground desktop.
        emit(event="phase", phase="model_initializing")
        model = make_model("maskable", env, "cuda" if torch.cuda.is_available() else "cpu", 0, args.model)
        initial_updates = model._n_updates
        emit(event="phase", phase="learning", mode="background")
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
