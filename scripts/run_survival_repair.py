"""Opt-in Windows survival runner for local startup/input diagnosis.

Uses the existing policy, action space and bridge; never edits the original
launcher, configuration or game. Manual entry into an expedition replaces
unreliable menu/HUD matching. Automatically starts when the foreground game
passes the bridge readiness checks. F8 is not required.
Pause/Break or Ctrl+Shift+X requests a cooperative stop. No actual game test
is implied by this module's unit tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Interrupted(RuntimeError):
    pass


class Stopped(RuntimeError):
    pass


def emit(**kw):
    print(json.dumps(kw, ensure_ascii=True, default=str), flush=True)


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def ready_reason(state, size):
    if not isinstance(state, dict) or state.get("player_found") is not True:
        return "unique player not found"
    if (state.get("context") or {}).get("forced_alive") is not False:
        return "normal expedition not verified"
    if not all(valid_number(state.get(k)) for k in ("pos_x", "pos_y")):
        return "position unavailable"
    if state.get("screen_px") != list(size):
        return "game render size does not match calibrated capture"
    p = state.get("player_screen")
    if not isinstance(p, list) or len(p) != 2 or not all(
        valid_number(x) and 0 <= x <= 1 for x in p
    ):
        return "player screen position unavailable"
    return None


class Gate:
    """Pure, injectable guard: never wait while holding a key."""
    def __init__(self, focused, stopped, sleep=time.sleep, clock=time.monotonic):
        self.focused, self.stopped, self.sleep, self.clock = focused, stopped, sleep, clock

    def check(self):
        if self.stopped():
            raise Stopped("stop requested")
        if not self.focused():
            raise Interrupted("game focus lost")

    def hold(self, seconds):
        end = self.clock() + seconds
        while True:
            self.check()
            left = end - self.clock()
            if left <= 0:
                return
            self.sleep(min(.025, left))


def main():
    if sys.platform != "win32":
        raise SystemExit("This repair runner requires Windows.")
    import ctypes
    from ctypes import wintypes
    import subprocess
    import numpy as np
    import pyautogui as pg
    from cuneural.actions import Executor, WindowsSink
    from cuneural.bridge import BridgeClient
    from cuneural.survival_env import SurvivalEnv
    from stable_baselines3.common.callbacks import BaseCallback
    from scripts.run_survival import load_config, make_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--seconds", type=int, default=900)
    ap.add_argument("--model", default="")
    ap.add_argument("--mode", choices=("train", "play"), default="train")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--algo", choices=("maskable",), default="maskable")
    args = ap.parse_args()
    if not 1 <= args.steps <= 20000 or not 1 <= args.seconds <= 14400:
        ap.error("steps must be 1..20000 and seconds 1..14400")
    settings = json.loads((Path.home() / ".cuneural_launcher.json").read_text(encoding="utf-8"))
    game = Path(settings["game"]).resolve()
    config = Path(settings.get("config", "configs/cu-1.0.1-windows-survival.json"))
    if not config.is_absolute():
        config = ROOT / config
    cfg = load_config(config)
    if cfg["backend"] != "game":
        raise RuntimeError("Use the real survival config in the existing launcher settings.")
    if game.name.lower() != "casualtiesunknown.exe" or not game.is_file() or not (game.parent / "BepInEx" / "plugins").is_dir():
        raise RuntimeError("Select your existing research copy with BepInEx, not the original.")
    if args.mode == "play" and not args.model:
        ap.error("play requires --model")
    if args.model and not Path(args.model).is_file():
        ap.error("checkpoint not found")
    region = cfg["vision"]["region"]
    if region != [0, 0, 1024, 768]:
        raise RuntimeError("Repair uses the calibrated 1024x768 primary-screen profile.")
    cfg["episode_steps"] = max(cfg.get("episode_steps", 600), args.steps + 512)
    port = cfg.get("bridge_port", 47800)
    with socket.socket() as sock:
        sock.settimeout(.3)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Bridge port already occupied. Close all C:U instances first.")
    run_dir = ROOT / "runs" / ("repair_" + time.strftime("%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=False)
    stop_file = run_dir / "STOP"
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    def down(vk):
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)
    proc = None
    env = None
    bridge = None
    model = None
    gate = None
    held = set()
    buttons = set()
    interrupted = False
    initial_updates = 0
    pg.FAILSAFE = False  # independent foreground/stop guard; release always permitted
    def release():
        for key in tuple(held):
            try:
                pg.keyUp(key, _pause=False)
                held.discard(key)
            except Exception:
                emit(event="warning", message="key release failed; stop and release manually")
        for button in tuple(buttons):
            try:
                pg.mouseUp(button=button, _pause=False)
                buttons.discard(button)
            except Exception:
                emit(event="warning", message="mouse release failed; stop and release manually")

    stop_latched = threading.Event()
    stop_poll_done = threading.Event()
    def poll_stop():
        while not stop_poll_done.wait(.025):
            if stop_file.exists() or down(0x13) or (down(0x11) and down(0x10) and down(0x58)):
                stop_latched.set()
                return

    def stopped():
        return stop_latched.is_set() or stop_file.exists() or down(0x13) or (down(0x11) and down(0x10) and down(0x58))

    def calibrated_window():
        hwnd = user32.GetForegroundWindow()
        rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
        if not hwnd or not user32.GetClientRect(hwnd, ctypes.byref(rect)) or not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
            return False
        return (origin.x, origin.y, rect.right-rect.left, rect.bottom-rect.top) == tuple(region)

    def focused():
        if proc is None or proc.poll() is not None:
            return False
        hwnd = user32.GetForegroundWindow()
        pid = wintypes.DWORD()
        if hwnd:
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value == proc.pid

    def state():
        try:
            s = bridge.call("get_state")["state"]
        except Exception as e:
            bridge.close()
            raise RuntimeError("Bridge get_state failed: " + type(e).__name__) from e
        reason = ready_reason(s, region[2:])
        if reason:
            raise RuntimeError(reason)
        s["source"] = "game"
        s["terrain_removed_delta"] = (s.get("since_last") or {}).get("blocks_removed")
        return s

    def await_ready():
        """Automatic readiness; no key press required and no background input."""
        release()
        emit(event="phase", phase="waiting_for_gameplay", message="Enter a normal expedition. AI starts automatically when ready.")
        end = time.monotonic() + 300
        last_report = 0
        last_reason = None
        while time.monotonic() < end:
            if stopped():
                raise Stopped("stop requested while waiting")
            if proc.poll() is not None:
                raise RuntimeError("Game exited while waiting")
            reason = None
            if not focused():
                reason = "game not foreground; input suspended"
            elif not calibrated_window():
                reason = "game client geometry mismatch; use 1024x768 fullscreen at origin (0,0)"
            else:
                try:
                    state()
                    gate.hold(.35)
                    s = state()
                    gate.check()
                    frames = (s.get("since_last") or {}).get("frames")
                    if not valid_number(frames) or frames <= 0:
                        raise RuntimeError("Unity frames did not advance")
                    emit(event="phase", phase="bridge_ready", player_found=True, frames=frames)
                    return s
                except Stopped:
                    raise
                except (RuntimeError, Interrupted) as e:
                    reason = str(e)
            now = time.monotonic()
            if reason != last_reason or now - last_report >= 5:
                emit(event="phase", phase="waiting_for_gameplay", reason=reason)
                last_reason, last_report = reason, now
            time.sleep(.2)
        raise RuntimeError("Ready timeout (300s): " + str(last_reason))

    class GuardedSink(WindowsSink):
        def key_down(self, key):
            gate.check()
            if not calibrated_window():
                raise Interrupted("game capture geometry changed")
            held.add(key)
            super().key_down(key)
        def key_up(self, key):
            super().key_up(key)
            held.discard(key)
        def mouse_down(self, button):
            gate.check()
            if not calibrated_window():
                raise Interrupted("game capture geometry changed")
            buttons.add(button)
            super().mouse_down(button)
        def mouse_up(self, button):
            super().mouse_up(button)
            buttons.discard(button)
        def move_to(self, x, y):
            gate.check()
            if not calibrated_window():
                raise Interrupted("game capture geometry changed")
            super().move_to(x, y)

    try:
        print("Research copy only. Back up saves first. Enter a NORMAL expedition yourself.")
        print("AI starts/resumes automatically in a ready foreground expedition. Pause/Break or Ctrl+Shift+X = stop.")
        if input("Type YES to launch: ").strip() != "YES":
            return 0
        emit(event="phase", phase="launch")
        proc = subprocess.Popen([str(game), "-screen-fullscreen", "1", "-screen-width", "1024",
                                 "-screen-height", "768"], cwd=game.parent,
                                env=dict(os.environ, CUNEURAL_BRIDGE_PORT=str(port)))
        os.environ["CUNEURAL_GAME_PID"] = str(proc.pid)
        gate = Gate(focused, stopped)
        threading.Thread(target=poll_stop, daemon=True).start()
        bridge = BridgeClient(port=port, timeout=3)
        emit(event="phase", phase="bridge_wait")
        deadline = time.monotonic() + 120
        while True:
            if stopped():
                raise Stopped("stop requested")
            if proc.poll() is not None:
                raise RuntimeError("Game exited before bridge ready")
            try:
                bridge.call("alive")
                break
            except Exception:
                bridge.close()
                if time.monotonic() >= deadline:
                    raise RuntimeError("Bridge alive timeout")
                time.sleep(.3)
        emit(event="phase", phase="bridge_alive")
        env = SurvivalEnv(cfg, config.parent)
        backend = env.backend
        sink = GuardedSink(region)
        executor = Executor(sink, env.action_cfg, cfg["tick_seconds"], sleep=gate.hold)
        backend.executor = executor

        def frame():
            gate.check()
            if not calibrated_window():
                raise Interrupted("game capture geometry changed")
            result = np.asarray(backend.vision.screen.grab(backend.vision.region))[:, :, :3].copy()
            gate.check()
            if result.shape[:2] != (768, 1024):
                raise RuntimeError("Capture dimensions mismatch")
            return result

        actions = 0
        last = None
        def reset_backend(rng):
            nonlocal last
            gate.check()
            last = state()
            image = frame()
            emit(event="phase", phase="reset_ready", player_found=True)
            return image, last

        def step_backend(d):
            nonlocal actions, last
            gate.check()
            if actions < 20:
                emit(event="phase", phase="before_input", action=d.name(), step=actions+1)
            before = last
            try:
                actual = executor.run(d, before.get("player_screen") if before else None)
            finally:
                release()
            gate.check()
            image = frame()
            after = state()
            gate.check()
            actions += 1
            if actions <= 20 or actions % 20 == 0:
                emit(event="input_result", step=actions, action=d.name(),
                     executed=actual, dx=round(after["pos_x"]-before["pos_x"], 3),
                     dy=round(after["pos_y"]-before["pos_y"], 3),
                     frames=(after.get("since_last") or {}).get("frames"),
                     unity_input=(after.get("since_last") or {}).get("legacy_input"))
            last = after
            return image, after

        backend.reset = reset_backend
        backend.step = step_backend
        emit(event="phase", phase="model_initializing")
        model = make_model(args.algo, env, args.device, 0, args.model)
        emit(event="phase", phase="model_ready")
        initial_steps = model.num_timesteps
        initial_updates = model._n_updates
        target = initial_steps + args.steps
        start = time.monotonic()
        def expired():
            return time.monotonic() - start >= args.seconds

        class Callback(BaseCallback):
            def _on_step(self):
                if self.num_timesteps <= initial_steps+20 or self.num_timesteps % 20 == 0:
                    emit(event="step", steps=self.num_timesteps, action=self.locals["infos"][0].get("action"),
                         reward=float(self.locals["rewards"][0]))
                return not expired() and not stopped()

        # A focus interruption invalidates the incomplete rollout. Do not
        # resume an old observation or invent a reward for the interrupted action.
        # Keep exploration history for the same world across the rebase.
        orig_reset = env.reset
        def reset_env(*a, **kw):
            saved = None
            if interrupted:
                r = env.reward
                saved = (set(r.visited), r.mined, r.dig_steps, dict(r.stats))
            obs, info = orig_reset(*a, **kw)
            if saved:
                r = env.reward
                r.visited |= saved[0]
                r.mined, r.dig_steps = saved[1:3]
                r.stats.update(saved[3])
                r.stats["cells"] = len(r.visited)
            return obs, info
        env.reset = reset_env
        while not stopped() and not expired() and model.num_timesteps < target:
            try:
                await_ready()
                if args.mode == "train":
                    model._last_obs = None
                    emit(event="phase", phase="learning", steps=model.num_timesteps)
                    model.learn(total_timesteps=target-model.num_timesteps,
                                reset_num_timesteps=False, callback=Callback())
                    break
                obs, _ = env.reset()
                while not stopped() and not expired() and actions < args.steps:
                    action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=False)
                    obs, reward, term, trunc, info = env.step(action)
                    emit(event="step", steps=actions, action=info["action"], reward=reward)
                    if term or trunc:
                        return 0
                break
            except Interrupted:
                interrupted = True
                release()
                emit(event="warning", message="Focus interrupted: partial rollout discarded. Waiting for C:U to return to foreground; automatic rebase.")
                # Never carry an old observation across a focus pause.
                model._last_obs = None
        if args.mode == "train" and model._n_updates > initial_updates:
            model.save(run_dir / "maskable_repair")
            emit(event="checkpoint", path=str(run_dir / "maskable_repair.zip"),
                 optimizer_epochs=model._n_updates-initial_updates)
        else:
            emit(event="done", message="No new completed optimizer update saved.")
    except Stopped:
        emit(event="done", message="Stop requested. No partial rollout is saved.")
        if model is not None and args.mode == "train" and model._n_updates > initial_updates:
            model.save(run_dir / "maskable_repair_stopped")
            emit(event="checkpoint", path=str(run_dir / "maskable_repair_stopped.zip"))
    finally:
        stop_poll_done.set()
        release()
        if env is not None:
            env.close()
        if bridge is not None:
            bridge.close()
        # Leave the research game open for normal save/exit by the owner.
        emit(event="exit", message="Input released. Close the research game normally before another run.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        import traceback
        emit(event="error", message=str(exc))
        traceback.print_exc()
        raise SystemExit(1)
