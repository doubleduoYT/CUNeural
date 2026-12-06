"""Experimental background-only probe and PPO runner; never sends desktop input."""
from __future__ import annotations
import argparse
import json
import hashlib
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
    """Readiness for game-local control; world aiming is resolved in Unity."""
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


class GameExited(RuntimeError):
    """The local game process ended, not necessarily death."""


class ExpeditionUnavailable(RuntimeError):
    """Readiness lost after manual entry; death itself is not verified."""


class Channel:
    def __init__(self, directory, stopped=lambda: False):
        self.dir = Path(directory)
        self.seq = 0
        self.stopped = stopped
        self.game_alive = lambda: True

    def send(self, command):
        self.seq += 1
        tmp = self.dir / "command.tmp"
        tmp.write_text(f"{self.seq} {command}", encoding="ascii")
        deadline = time.monotonic() + 2
        while True:
            try:
                os.replace(tmp, self.dir / "command.txt")
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.025)
        return self.seq

    def stop(self):
        self.send("stop")

    def call(self, command, timeout=30):
        import cv2
        import numpy as np
        seq = self.send(command)
        deadline = time.monotonic() + timeout
        reply = self.dir / f"reply_{seq}.json"
        image = self.dir / f"frame_{seq}.png"
        last_io = None
        retries = 0
        while time.monotonic() < deadline:
            if self.stopped():
                raise KeyboardInterrupt
            if not self.game_alive():
                raise GameExited("Game process closed while awaiting action result.")
            try:
                data = json.loads(reply.read_text(encoding="utf-8"))
            except FileNotFoundError:
                time.sleep(.025)
                continue
            except (PermissionError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                last_io = type(exc).__name__ + ": reply"
                retries += 1
                time.sleep(.05)
                continue
            else:
                if not isinstance(data, dict) or data.get("ok") is not True or data.get("seq") != seq:
                    raise RuntimeError("Game frame capture failed.")
                try:
                    frame = cv2.imdecode(np.frombuffer(image.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
                except (FileNotFoundError, PermissionError, cv2.error) as exc:
                    last_io = type(exc).__name__ + ": image"
                    retries += 1
                    time.sleep(.05)
                    continue
                if frame is None or min(frame.shape[:2]) < 84:
                    last_io = "image missing, incomplete or too small"
                    retries += 1
                    time.sleep(.05)
                    continue
                # World aiming is resolved inside Unity; capture resizing does not
                # change virtual input coordinates.
                h, w = frame.shape[:2]
                data["capture_size"] = [w, h]
                if (w, h) != (1024, 768):
                    scale = min(1024 / w, 768 / h)
                    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
                    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                    frame = np.zeros((768, 1024, 3), dtype=np.uint8)
                    left, top = (1024 - nw) // 2, (768 - nh) // 2
                    frame[top:top+nh, left:left+nw] = resized
                for path in (reply,image):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as exc:
                        emit(event="capture_cleanup_warning",seq=seq,error=type(exc).__name__)
                if retries:
                    emit(event="capture_io_recovered",seq=seq,retries=retries)
                return frame, data
        raise RuntimeError(f"Game render/input timeout (seq={seq}, io_retries={retries}, last_io={last_io}). Keep the game open, not minimized.")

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

    def extended_action(self, decoded, seconds):
        moves = {"none": 0, "left": 1, "right": 2}
        buttons = {"none": 0, "left_hold": 1, "left_click": 2, "right_hold": 3, "right_click": 4, "right_drag": 3}
        keys = {None: 0, "tab": 4, "r": 5, "c": 6, "w": 7, "s": 8, "x": 9, "q": 10, "t": 11, "f": 12, "ctrl": 13, "shift": 14}
        ms = round(seconds * 1000)
        if not 50 <= ms <= 3000:
            raise ValueError("Virtual action lease outside 50..3000ms")
        screen_target = getattr(decoded, "screen_target", None)
        drag_target = getattr(decoded, "drag_target", None)
        if screen_target is not None:
            x, y = screen_target
            aim = 0
        elif decoded.aim is not None or decoded.mouse != "none":
            ax, ay = decoded.aim or (0., 0.)
            # Original calibrated grid represents approximately +/-3 blocks.
            # Reproject a fixed world target in the plugin on each input read.
            x, y = ax * 1024 / 7.75, -ay * 768 / 7.75
            if not all(math.isfinite(v) and -4 <= v <= 4 for v in (x, y)):
                raise ValueError("World aim offset outside +/-4 blocks")
            aim = 1
        else:
            x, y, aim = .5, .5, 0
        payload = f"{moves[decoded.move]} {int(decoded.jump)} {buttons[decoded.mouse]} {keys[decoded.key]} {aim} {x:.6f} {y:.6f} {ms}"
        if drag_target is not None:
            return self.call(f"drag {payload} {drag_target[0]:.6f} {drag_target[1]:.6f}")
        return self.call("step2 " + payload)


def mining_evidence(before, after, decoded, result):
    """Conservative mining reward proxy, not a claim of learned mining."""
    if decoded.mouse not in ("left_hold", "left_click") or not result.get("mouse_reads") or not result.get("cursor_reads"):
        return 0
    a, b = before.get("terrain") or {}, after.get("terrain") or {}
    prev, curr = a.get("removed_total"), b.get("removed_total")
    old_damage, new_damage = a.get("damage_calls_total"), b.get("damage_calls_total")
    removed = (after.get("since_last") or {}).get("blocks_removed")
    if not all(type(v) is int for v in (prev, curr, old_damage, new_damage, removed)):
        return 0
    if new_damage <= old_damage or not 0 < curr-prev == removed <= 30:
        return 0
    return removed


def main():
    if sys.platform != "win32":
        raise SystemExit("Windows research copy required.")
    import ctypes
    import numpy as np
    import torch
    from cuneural.bridge import BridgeClient, BridgeError
    from cuneural.survival_env import SurvivalEnv
    from cuneural.depth_frontier import DepthFrontier
    from cuneural.terrain_memory import TerrainMemory, material_map, local_mining_candidates
    from cuneural.structured_survival import StaminaControl, observations, STATE_SIZE, TERRAIN_SIZE, BODY_FIELDS
    from cuneural.water_safety import WaterSafety, WATER_FIELDS, WATER_FEATURES
    from cuneural.adaptive_navigation import Navigator, FEATURES as NAV_FEATURES
    from cuneural.adaptive_features import AdaptiveExtractor
    from cuneural.actions import ActionConfig, decode
    from cuneural.demonstrations import DemoWriter, DemoContinuity, label_interval, load_chunks, offline_model, behavior_clone, adaptive_kwargs, read_chunk
    from gymnasium import spaces
    from scripts.run_survival import load_config, make_model
    from stable_baselines3.common.callbacks import BaseCallback

    parser = argparse.ArgumentParser()
    parser.add_argument("--virtual-focus", action="store_true", help="Opt in to game-input-local focus emulation; real focus measurement unchanged")
    parser.add_argument("--demo-interval",type=float,default=.30,help="Manual recording delay between captures, .12 to 1.0 seconds")
    parser.add_argument("--record-demo",action="store_true",help="Capture focused manual gameplay only; no virtual input")
    parser.add_argument("--imitate-demo",action="append",default=[],metavar="DIRECTORY",help="Offline behavior cloning from private demonstration folders")
    parser.add_argument("--bc-epochs",type=int,default=5,choices=range(1,21))
    parser.add_argument("--adaptive-navigation", action="store_true", help="Experimental spatial memory, route planning and dedicated hybrid feature extractor")
    parser.add_argument("--structured-survival", action="store_true", help="Experimental hybrid policy: structured body/terrain observations, stamina/rest control and useful-mining rewards")
    parser.add_argument("--water-signal", choices=("auto","off",*WATER_FIELDS),default="auto",help="Tentative water candidate mapping; inspect dry/wet samples before relying on it")
    parser.add_argument("--stamina-max", type=float, choices=(1.,100.), default=100., help="Experimental bridge stamina scale; verify on v1.0.1")
    parser.add_argument("--state-json", action="store_true", help="Write the latest allowlisted observation locally, never upload it")
    parser.add_argument("--depth-survival", action="store_true", help="Experimental new depth/terrain observation and expanded controls; requires fresh model")
    parser.add_argument("--all-actions", action="store_true", help="Experimental: expose all existing movement, jump, aim, mouse and UI action heads")
    parser.add_argument("--train", action="store_true", help="Train only after background movement probe passes")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--model", default="")
    parser.add_argument("--rollout-steps", type=int, default=32, choices=(32,64,128,256))
    parser.add_argument("--navigation-first", type=int, default=0, help="Depth mode: limit UI actions during the first N cumulative steps; 0 keeps all actions available.")
    parser.add_argument("--keep-checkpoints", type=int, default=3, choices=(2,3,5,10))
    args = parser.parse_args()
    if not .12 <= args.demo_interval <= 1.0:
        parser.error("--demo-interval must be .12 to 1.0 seconds")
    if args.record_demo or args.imitate_demo:
        if (args.record_demo and args.imitate_demo) or args.train or (args.record_demo and args.model):
            parser.error("Record, offline imitation and live PPO are separate modes")
        args.adaptive_navigation = True
    if args.adaptive_navigation:
        args.structured_survival = True
    if args.structured_survival:
        args.depth_survival = True
    if args.state_json and not args.structured_survival:
        parser.error("--state-json requires --structured-survival")
    if not 0 <= args.navigation_first <= 20000 or (args.navigation_first and not args.depth_survival):
        parser.error("--navigation-first requires depth-survival and a value from 0 to 20000")
    if args.depth_survival:
        args.all_actions = True
        if args.model and not Path(args.model).with_suffix(".profile.json").is_file():
            parser.error("Depth resume requires a matching profile sidecar from this runner.")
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
    if args.all_actions:
        cfg["actions"]["verified_moves"] = ["none", "left", "right"]
        cfg["actions"]["verified_jump"] = True
        cfg["actions"]["verified_mouse"] = ["none", "left_click", "left_hold", "right_click", "right_hold"]
        cfg["actions"]["aim_enabled"] = True
        cfg["actions"]["verified_keys"] = [k for k in cfg["actions"].get("keys", []) if k in ("tab", "r", "c")]
        cfg["reward"]["verified"].append("terrain_removed")
        emit(event="experimental_actions", message="All existing action heads exposed; effects other than movement remain unverified. Mining reward uses conservative block-removal evidence.")
    if args.depth_survival:
        cfg["actions"].update(screen_aim=True, drag_enabled=True,
            keys=["tab","r","c","w","s","x","q","t","f","ctrl","shift"],
            verified_keys=["tab","r","c","w","s","x","q","t","f","ctrl","shift"])
        cfg["actions"]["verified_mouse"].append("right_drag")
        cfg["reward"].setdefault("weights", {}).update(novelty=.04, escape=.12)
        cfg["reward"]["max_step_dist"] = 120.0
    schema = "adaptive-v1" if args.adaptive_navigation else ("structured-v2" if args.structured_survival else "depth-v3")
    if args.structured_survival:
        cfg["structured_stamina_max"] = args.stamina_max
        cfg["structured_water_signal"] = args.water_signal
        if args.adaptive_navigation:
            cfg["adaptive_navigation"] = True
        cfg["reward"]["weights"]["mining"] = .05
    cfg["episode_steps"] = max(600, args.steps + 512)
    profile = hashlib.sha256(json.dumps({k:v for k,v in cfg.items() if k!="episode_steps"},sort_keys=True).encode()).hexdigest()
    if args.depth_survival and args.model:
        meta = json.loads(Path(args.model).with_suffix(".profile.json").read_text())
        if meta.get("profile") != profile or meta.get("schema") != schema:
            parser.error("Checkpoint profile mismatch. Use a new model or matching configuration.")
    if args.imitate_demo:
        from sb3_contrib import MaskablePPO
        ac=ActionConfig.from_dict(cfg["actions"])
        size,stack=cfg.get("frame_size",84),cfg.get("stack",4)
        spec=spaces.Dict({"image":spaces.Box(0,255,(stack+3,size,size),dtype=np.uint8),
            "state":spaces.Box(-1.,1.,(STATE_SIZE+WATER_FEATURES+NAV_FEATURES,),dtype=np.float32),
            "terrain":spaces.Box(0.,1.,(TERRAIN_SIZE,),dtype=np.float32)})
        paths=[]
        for directory in args.imitate_demo:
            paths.extend(load_chunks(directory,profile,ac,spec))
        valid_samples=sum(len(read_chunk(path,spec,ac)["action"]) for path in paths)
        if valid_samples<65 or len(paths)<2:
            parser.error("Record at least 65 valid samples in two or more chunks first")
        device="cuda" if torch.cuda.is_available() else "cpu"
        model=offline_model(ac,spec,device,args.rollout_steps,AdaptiveExtractor)
        if args.model:
            model=MaskablePPO.load(args.model,env=model.get_env(),device=device)
        dest=Path.home()/"CUNeural"/"imitation-models"/time.strftime("%Y%m%d_%H%M%S")
        dest.mkdir(parents=True,exist_ok=False)
        emit(event="imitation_start",chunks=len(paths),samples=valid_samples,epochs=args.bc_epochs,device=device)
        behavior_clone(model,paths,spec,ac,args.bc_epochs,emit)
        out=dest/"maskable_adaptive_bc"
        pending=dest/"pending.zip"
        model.save(pending)
        os.replace(pending,out.with_suffix(".zip"))
        out.with_suffix(".profile.json").write_text(json.dumps({"schema":schema,"profile":profile,
            "steps":model.num_timesteps,"updates":model._n_updates,
            "terrain_effort":meta.get("terrain_effort",{}) if args.model else {},
            "imitation_chunks":len(paths),"imitation_samples":valid_samples,"imitation_epochs":args.bc_epochs}),encoding="utf-8")
        emit(event="imitation_complete",path=str(out.with_suffix(".zip")),
             message="Offline behavior cloning complete; resume using --adaptive-navigation --train --model")
        return
    port = cfg.get("bridge_port", 47800)
    with socket.socket() as sock:
        sock.settimeout(.3)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Close existing C:U instances first.")
    if args.record_demo:
        print("MANUAL RECORDING: enter a normal expedition and play yourself. Only allowlisted C:U controls and game observations are recorded, locally.")
        print("Recording pauses on focus loss, pause/menu or scene changes; resumes after stable observations.")
    else:
        print("This experimental mode does not use your desktop keyboard/mouse.")
        print("Enter a normal expedition, walk out of the pod to open ground, then switch to another window.")
        print("Alt+Tab once to hand over control; subsequent focus changes are allowed. Do not minimize the game.")
    print("Stop: Pause/Break, Ctrl+Shift+X, or Ctrl+C in this console.")
    consent="RECORD" if args.record_demo else "YES"
    if input(f"Type {consent} to launch: ").strip() != consent:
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

    def state(allow_unavailable=False):
        if proc is not None and proc.poll() is not None:
            raise GameExited("Game process closed.")
        try:
            response = bridge.call("get_state")
        except Exception:
            if proc is not None and proc.poll() is not None:
                raise GameExited("Game process closed during state query.")
            raise
        s = response["state"]
        reason = readiness(response)
        if reason and not allow_unavailable:
            raise ExpeditionUnavailable(reason)
        s["source"] = "game"
        s["bridge_realtime"] = response.get("realtime")
        body_id = s.get("body_id")
        scene = response.get("scene")
        if type(body_id) is int and body_id != 0 and isinstance(scene,str):
            s["depth_identity"] = (scene, body_id)
        s["terrain_removed_delta"] = None
        return s, response

    try:
        proc = subprocess.Popen([str(game), "-screen-fullscreen", "0", "-screen-width", "1024",
                                 "-screen-height", "768"], cwd=game.parent,
                                env=dict(os.environ, CUNEURAL_BG_DIR=str(temp), CUNEURAL_BRIDGE_PORT=str(port),
                                         CUNEURAL_BG_VIRTUAL_FOCUS="1" if args.virtual_focus and not args.record_demo else "0",
                                         CUNEURAL_DEMO="1" if args.record_demo else "0"))
        ch.game_alive = lambda: proc.poll() is None
        bridge = BridgeClient(port=port, timeout=10)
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
        if args.all_actions and hooks.get("protocol") not in (2, 3):
            raise RuntimeError("Recompile the updated background plugin first.")
        if args.depth_survival and hooks.get("protocol") != 3:
            raise RuntimeError("Depth-survival requires protocol 3.")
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
                raise GameExited("Game process closed.")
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
                    if response.get("focused") is bool(args.record_demo):
                        emit(event="phase", phase="manual_ready" if args.record_demo else "background_ready", **status)
                        break
                    reason = ("expedition ready: focus the game to record" if args.record_demo else
                              "expedition ready: walk to open ground, then Alt+Tab; do not minimize")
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
        # Initial Alt+Tab authorizes the handoff. Later focus changes are
        # diagnostic only: this channel never injects desktop input.
        previous_frame=first["frame"]
        if not args.record_demo:
            emit(event="focus_policy",initial_capture_focused=first.get("focused"),policy="game_local_input_any_focus")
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
                focused_before = head.get("focused")
                emit(event="phase", phase="virtual_input_probe", move=move, attempt=attempt)
                start_frame = head.get("frame")
                _, result = ch.action(move, 0, .5, .5, 1.0 if args.structured_survival else 2.5)
                after, head = state()
                dx = after["pos_x"] - before["pos_x"]
                advanced = result["frame"] > previous_frame
                previous_frame = result["frame"]
                expected = dx < -.05 if move == "left" else dx > .05
                reads = (result.get("key_reads") or 0) + (result.get("axis_reads") or 0)
                continuous = math.hypot(dx, after["pos_y"]-before["pos_y"]) <= 120
                same_body = before.get("depth_identity") == after.get("depth_identity")
                verified = advanced and continuous and same_body and reads > 0 and expected
                background_observed = (focused_before is False and result.get("focused") is False and head.get("focused") is False)
                if verified:
                    verified_moves.add(move)
                emit(event="background_probe", move=move, attempt=attempt, dx=round(dx, 4),
                     dy=round(after["pos_y"]-before["pos_y"], 4),
                     key_reads=result.get("key_reads"), axis_reads=result.get("axis_reads"),
                     focus_reads=result.get("focus_reads"), grounded=after.get("grounded"),
                     consciousness=after.get("consciousness"),
                     frames_elapsed=result["frame"]-start_frame if isinstance(start_frame, int) else None,
                     active_frames=result.get("active_frames"), action_started=result.get("action_started"),
                     frame_advanced=advanced, focused=result.get("focused"),
                     focused_before=focused_before, focused_after=head.get("focused"),
                     background_observed=background_observed, verified=verified,
                     verified_directions=sorted(verified_moves))
                if verified_moves != {"left", "right"}:
                    # A neutral interval avoids counting momentum from the previous
                    # direction as successful movement in the next one.
                    _, neutral = ch.action("none", 0, .5, .5, .75)
                    previous_frame = neutral["frame"]
            if verified_moves != {"left", "right"}:
                raise RuntimeError("Bounded probe finished; verified directions: " + str(sorted(verified_moves)) + ". No training started.")
            emit(event="probe_pass", scope="game-local bidirectional movement and in-game screenshot; focus independent")
            if not args.train:
                return
        frontier, terrain_memory = DepthFrontier(), TerrainMemory()
        if args.depth_survival and args.model:
            terrain_memory.load_effort(meta.get("terrain_effort"))
        latest = {}
        origin = None
        stamina = StaminaControl(args.stamina_max)
        water = WaterSafety(args.water_signal)
        navigator = Navigator()
        shaping = {"depth": 0., "escape": 0., "stamina": {}, "water": {}}
        def local_snapshot():
            if not args.state_json:
                return
            data = {key: latest.get(key) for key in BODY_FIELDS}
            data.update(pos_x=latest.get("pos_x"),pos_y=latest.get("pos_y"),
                grounded=latest.get("grounded"),limbs=latest.get("limbs"),
                terrain=latest.get("terrain"),moodles=None,items=None,
                stamina_fraction=stamina.fraction(latest),rest_latched=stamina.resting,
                exertion_proxy=stamina.exertion_proxy(latest),
                water_candidates=latest.get("water_candidates"),water_candidate=water.wet,
                water_seconds=water.seconds,oxygen_risk=water.oxygen_risk,
                observed_effort=terrain_memory.export_effort(),
                navigation=navigator.diagnostic() if args.adaptive_navigation else None)
            try:
                tmp=run/"state_latest.tmp"
                tmp.write_text(json.dumps(data,ensure_ascii=False,default=str),encoding="utf-8")
                os.replace(tmp,run/"state_latest.json")
            except OSError as exc:
                emit(event="state_json_warning",error=type(exc).__name__)
        class DepthEnv(SurvivalEnv):
            def action_masks(self):
                mask = super().action_masks()
                navigation = bool(args.navigation_first and model is not None and model.num_timesteps < args.navigation_first)
                candidates = None
                if navigation:
                    # Keep the exact action shape, but spend the initial phase
                    # on movement/jump and local aiming/mining rather than UI.
                    sizes = self.action_space.nvec
                    offsets = np.concatenate(([0],np.cumsum(sizes)))
                    cells = self.action_cfg.aim_grid ** 2
                    mask[offsets[3]+1+cells:offsets[4]] = False
                    candidates = local_mining_candidates(latest, self.action_cfg,
                        terrain_memory.effort, {k:len(v) for k,v in terrain_memory.effort_samples.items()},
                        trapped=terrain_memory.trap is not None)
                    if candidates:
                        mask[offsets[3]+1:offsets[3]+1+cells] = False
                        for index in candidates:
                            mask[offsets[3]+index] = True
                    for index, action in enumerate(self.action_cfg.mouse_actions):
                        if action not in ("none","left_hold","left_click"):
                            mask[offsets[4]+index] = False
                    for index, key in enumerate(self.action_cfg.keys,1):
                        if key not in ("w","s"):
                            mask[offsets[5]+index] = False
                if args.adaptive_navigation:
                    mask = navigator.mask(mask,self.action_cfg,latest,terrain_memory,navigation)
                if args.structured_survival:
                    local_targets = bool(candidates) if navigation and material_map(latest) else None
                    if water.wet is True or water.oxygen_risk:
                        mask = water.mask(mask,mask,self.action_cfg,latest)
                    else:
                        mask = stamina.mask(mask,self.action_cfg,latest,local_targets)
                return mask
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                n, h, w = self.observation_space.shape
                self.image_space = spaces.Box(0, 255, (n+3,h,w), dtype=np.uint8)
                self.observation_space = (spaces.Dict({"image":self.image_space,
                    "state":spaces.Box(-1.,1.,(STATE_SIZE+WATER_FEATURES+(NAV_FEATURES if args.adaptive_navigation else 0),),dtype=np.float32),
                    "terrain":spaces.Box(0.,1.,(TERRAIN_SIZE,),dtype=np.float32)})
                    if args.structured_survival else self.image_space)
            def _observe(self, frame):
                import cv2
                if args.structured_survival:
                    self.frame = frame
                    size = self.image_space.shape[-1]
                    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                    self.frames.append(cv2.resize(gray,(size,size),interpolation=cv2.INTER_AREA))
                    pixels=np.stack(self.frames)
                else:
                    pixels = super()._observe(frame)
                    size = pixels.shape[-1]
                # Local spatial occupancy and observed mining effort, NOT known hardness.
                occ = np.full((9,9), 127, dtype=np.uint8)
                effort = np.full((9,9), 127, dtype=np.uint8)
                material = np.full((9,9), 127, dtype=np.uint8)
                grid = material_map(latest)
                center = (latest.get("terrain") or {}).get("player_block")
                if center:
                    for row in range(9):
                        for col in range(9):
                            mat = grid.get((center[0]+col-4,center[1]+4-row))
                            if mat is None: continue
                            occ[row,col] = 0 if mat==0 else 255
                            material[row,col] = 0 if mat==0 else 1+(mat*53)%254
                            if mat==0: effort[row,col]=0
                            elif mat in terrain_memory.effort:
                                effort[row,col]=min(255, 16+int(32*np.log1p(terrain_memory.effort[mat])))
                extra=np.stack([cv2.resize(a,(size,size),interpolation=cv2.INTER_NEAREST) for a in (occ,material,effort)])
                image=np.concatenate((pixels,extra),axis=0)
                if args.structured_survival:
                    state_vec,terrain_vec=observations(latest,terrain_memory,stamina,origin)
                    parts=[state_vec,water.features()]
                    if args.adaptive_navigation:
                        parts.append(navigator.features(latest))
                    return {"image":image,"state":np.concatenate(parts),"terrain":terrain_vec}
                return image
            def step(self, action):
                obs, reward, term, trunc, info = super().step(action)
                if info.get("reward_valid"):
                    info["reward_components"].update(depth=shaping["depth"],trap_escape=shaping["escape"])
                    if args.structured_survival:
                        feedback=shaping["stamina"]
                        comp=info["reward_components"]
                        hazard=shaping["water"]
                        comp.update(stamina=feedback["stamina_reward"],exertion=feedback["exertion_cost"],
                            water=hazard["water_cost"],oxygen=hazard["oxygen_cost"],
                            injury=hazard["injury_cost"],fall_risk=hazard["fall_cost"])
                        if args.adaptive_navigation:
                            comp["navigation_repeat"]=shaping.get("navigation",0.)
                        if hazard["water_before"] is True or hazard["water_after"] is True:
                            # Survival takes precedence over depth or mining while wet.
                            comp["depth"]=comp["mining"]=comp["novelty"]=0.
                        if hazard["fall_cost"]<0 or hazard["injury_cost"]<-.05:
                            comp["depth"]=0.
                        if feedback["resting"] and hazard["water_before"] is not True and hazard["water_after"] is not True and not hazard["oxygen_risk"]:
                            comp["stall"]=0.
                        reward=float(np.clip(sum(comp.values()),-1,1))
                    else:
                        reward = float(np.clip(reward+shaping["depth"]+shaping["escape"],-1,1))
                return obs,reward,term,trunc,info
        env = (DepthEnv if args.depth_survival else SurvivalEnv)(cfg, config.parent)
        backend = env.backend
        last = None
        last_frame = previous_frame
        def reset_backend(rng):
            nonlocal last, last_frame, origin
            image, info = ch.call("capture")
            last, _ = state()
            if info["frame"] <= last_frame:
                raise RuntimeError("Stale Unity frame")
            last_frame = info["frame"]
            if args.depth_survival:
                if not last.get("depth_identity") or not material_map(last):
                    raise RuntimeError("Updated terrain bridge missing; install depth bridge first.")
                latest.clear(); latest.update(last)
                frontier.update(last)
                if args.structured_survival:
                    origin=(last["pos_x"],last["pos_y"])
                    stamina.observe(last)
                    water.observe(last)
                    if args.adaptive_navigation:
                        navigator.observe(last)
                        navigator.plan(last,env.action_cfg,terrain_memory,water,stamina)
                        emit(event="navigation_ready",**navigator.diagnostic())
                    emit(event="water_signal_ready",candidate=water.wet,signal=args.water_signal,
                        available=[k for k,v in (last.get("water_candidates") or {}).items() if type(v) is bool],verified=False)
                    emit(event="structured_ready",stamina_raw=last.get("stamina"),
                        stamina_fraction=stamina.fraction(last),stamina_max=args.stamina_max,
                        observed_body_fields=[k for k in BODY_FIELDS if last.get(k) is not None],
                        moodles_available=False,items_available=False)
                    local_snapshot()
            return image, last
        def step_backend(d):
            nonlocal last, last_frame
            if stopped():
                raise KeyboardInterrupt
            # Query the live state before input; abort if game has left expedition.
            prior, _ = state()
            seconds = cfg["tick_seconds"] * d.hold_ticks
            if args.all_actions:
                image, result = ch.extended_action(d, seconds)
            else:
                image, result = ch.action(d.move, 0, .5, .5, seconds)
            after, _ = state()
            if args.all_actions:
                removed = mining_evidence(prior, after, d, result)
                after["terrain_removed_delta"] = removed
                emit(event="action_result", action=d.name(), key_reads=result.get("key_reads"),
                     jump_reads=result.get("jump_reads"), mouse_reads=result.get("mouse_reads"),
                     ui_reads=result.get("ui_reads"), cursor_reads=result.get("cursor_reads"),
                     active_frames=result.get("active_frames"), mined=removed,
                     dx=round(after["pos_x"]-prior["pos_x"], 4),
                     dy=round(after["pos_y"]-prior["pos_y"], 4))
            if result["frame"] <= last_frame:
                raise RuntimeError("Game frame stalled")
            if args.structured_survival and math.hypot(after["pos_x"]-prior["pos_x"], after["pos_y"]-prior["pos_y"])>120:
                emit(event="discontinuity",message="Transition excluded; restart from latest completed checkpoint.")
                raise ExpeditionUnavailable("Position discontinuity exceeds 120 world units.")
            if result.get("active_frames") == 0:
                raise RuntimeError("No active game frames during action; no transition recorded. Restart in a stable expedition.")
            if not args.all_actions and d.move != "none" and (result.get("key_reads", 0) + result.get("axis_reads", 0)) <= 0:
                raise RuntimeError("Virtual movement not read by game; refusing invalid training transition")
            if args.depth_survival:
                if not after.get("depth_identity") or after["depth_identity"] != prior.get("depth_identity"):
                    raise RuntimeError("Body or scene changed; start a fresh session rather than crossing episodes.")
                latest.clear(); latest.update(after)
                shaping["depth"] = frontier.update(after)
                was_trapped=terrain_memory.trap is not None
                shaping["escape"], details = terrain_memory.update(prior, after, d, result)
                if args.structured_survival:
                    feedback=stamina.feedback(prior,after,d,removed,was_trapped)
                    shaping["stamina"]=feedback
                    ta,tb=prior.get("bridge_realtime"),after.get("bridge_realtime")
                    elapsed=tb-ta if type(ta) in (float,int) and type(tb) in (float,int) else seconds
                    hazard=water.feedback(prior,after,d,elapsed)
                    shaping["water"]=hazard
                    if args.adaptive_navigation:
                        shaping["navigation"]=navigator.feedback(prior,after,d,removed)
                        navigator.observe(after)
                        navigator.plan(after,env.action_cfg,terrain_memory,water,stamina)
                        emit(event="navigation_progress",**navigator.diagnostic())
                    after["terrain_removed_delta"]=feedback["mining_credit"]
                    emit(event="water_progress",**hazard)
                    emit(event="survival_progress",exertion_proxy=stamina.exertion_proxy(after),**feedback)
                    local_snapshot()
                emit(event="terrain_progress", depth_reward=shaping["depth"], escape_reward=shaping["escape"],
                    frontier_invalid=frontier.invalid,frontier_cell=frontier.frontier,**details)
            last_frame = result["frame"]
            last = after
            return image, after
        backend.reset = reset_backend
        backend.step = step_backend
        if args.record_demo:
            dest=Path.home()/"CUNeural"/"demonstrations"/time.strftime("%Y%m%d_%H%M%S")
            writer=DemoWriter(dest,profile,env.action_cfg,env.observation_space)
            total=skipped=0
            segments=0
            failures=0
            continuity=DemoContinuity()
            recording=False
            before=None
            obs=None
            before_good=False
            def clear_demo_context():
                nonlocal origin, before, before_good, obs, terrain_memory, stamina, water, navigator
                origin=None
                before=None
                before_good=False
                obs=None
                latest.clear()
                env.frames.clear()
                terrain_memory=TerrainMemory()
                stamina=StaminaControl(args.stamina_max)
                water=WaterSafety(args.water_signal)
                navigator=Navigator()
            start=time.monotonic()
            emit(event="demo_recording",path=str(dest),seconds=args.seconds,interval=args.demo_interval)
            try:
                while not stopped() and time.monotonic()-start<args.seconds and total<args.steps:
                    if proc.poll() is not None:raise GameExited("Game process closed during manual recording")
                    try:
                        head=bridge.call("ping")
                        if head.get("focused") is not True or not isinstance(head.get("timeScale"),(int,float)) or head["timeScale"]<=0:
                            if recording:
                                bridge.call("demo_stop")
                                recording=False
                                continuity.reset()
                                clear_demo_context()
                                writer.flush()
                                emit(event="demo_paused",reason="game unfocused or paused",samples=total)
                            failures=0
                            time.sleep(.25)
                            continue
                        if not recording:
                            bridge.call("demo_start")
                            recording=True
                            emit(event="demo_active",message="Play normally; no virtual controls are sent")
                        time.sleep(args.demo_interval)
                        image,cap=ch.call("capture")
                        after,head=state(allow_unavailable=True)
                        failures=0
                        if "demo_input" not in after:
                            raise RuntimeError("Manual telemetry missing; install the updated bridge")
                        good=(readiness(head) is None and after["demo_input"].get("invalid_frames")==0 and
                              cap.get("focused") is True and head.get("focused") is True and
                              cap.get("body_id")==after.get("body_id") and
                              isinstance(head.get("frame"),int) and
                              0<=head["frame"]-cap["frame"]<=120 and cap["frame"]>last_frame)
                        last_frame=cap["frame"]
                        ready,boundary=continuity.advance(after,good)
                        if boundary:
                            if before is not None:
                                segments+=1
                                skipped+=1
                                writer.flush()
                                emit(event="demo_segment_reset",reason=boundary,samples=total,segments=segments)
                            clear_demo_context()
                        if not good or continuity.previous is None:
                            time.sleep(.15)
                            continue
                        label=None
                        if ready and before is not None and before_good and obs is not None:
                            elapsed=after["bridge_realtime"]-before["bridge_realtime"]
                            label=label_interval(before,after,env.action_cfg,cfg["tick_seconds"],elapsed)
                            if label is not None:
                                action,supervise=label
                                writer.add(obs,action,supervise)
                                total+=1
                                d=decode(action,env.action_cfg)
                                telemetry=after["demo_input"]
                                evidence={"mouse_reads":sum(telemetry["held"][k]+telemetry["down"][k] for k in ("mouse0","mouse1")),
                                          "cursor_reads":int(telemetry.get("pointer_world") is not None)}
                                removed=mining_evidence(before,after,d,evidence)
                                after["terrain_removed_delta"]=removed
                                terrain_memory.update(before,after,d,evidence)
                                stamina.feedback(before,after,d,removed,terrain_memory.trap is not None)
                                water.feedback(before,after,d,elapsed)
                                navigator.feedback(before,after,d,removed)
                                if total%20==0:emit(event="demo_progress",samples=total,discarded=skipped,
                                    capture_ms=cap.get("capture_ms"),capture_size=cap.get("capture_size"),capture_mode=cap.get("capture_mode"))
                            else:
                                skipped+=1
                                stamina.observe(after)
                                water.feedback(before,after,None,elapsed)
                        if label is None:
                            stamina.observe(after)
                            water.observe(after)
                        if origin is None:origin=(after["pos_x"],after["pos_y"])
                        latest.clear();latest.update(after)
                        navigator.observe(after)
                        navigator.plan(after,env.action_cfg,terrain_memory,water,stamina)
                        if not good:
                            env.frames.clear()
                            obs=None
                        else:
                            if not env.frames:
                                for _ in range(env.frames.maxlen):obs=env._observe(image)
                            else:
                                obs=env._observe(image)
                        before=after;before_good=good
                    except BridgeError as exc:
                        # A destructive get_state interval may have been consumed.
                        # Never reuse its previous image/action or retry that label.
                        bridge.close()
                        recording=False
                        continuity.reset()
                        clear_demo_context()
                        writer.flush()
                        if proc.poll() is not None:
                            raise GameExited("Game closed during manual recording.") from exc
                        failures+=1
                        if failures>5:
                            emit(event="demo_connection_ended",reason=str(exc),samples=total)
                            break
                        emit(event="demo_reconnecting",attempt=failures,samples=total,error=str(exc))
                        time.sleep(min(2.,.4*failures))

            finally:
                try:bridge.call("demo_stop")
                except Exception:pass
                writer.flush()
                emit(event="demo_saved",path=str(dest),samples=writer.total,discarded=skipped,chunks=writer.chunks,segment_resets=segments)
            return
        # Keep the bridge and screenshot data source independent of foreground desktop.
        emit(event="phase", phase="model_initializing")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.depth_survival:
            from sb3_contrib import MaskablePPO
            class CheckpointPPO(MaskablePPO):
                def train(self):
                    super().train()
                    prefix = ("maskable_adaptive_" if args.adaptive_navigation else
                              "maskable_structured_" if args.structured_survival else "maskable_depth_")
                    name = run / (prefix + str(self.num_timesteps))
                    tmp = run / (prefix + "pending.zip")
                    self.save(tmp)
                    os.replace(tmp, name.with_suffix(".zip"))
                    meta_tmp = name.with_suffix(".profile.tmp")
                    meta_tmp.write_text(json.dumps({"schema":schema,"profile":profile,
                        "steps":self.num_timesteps,"updates":self._n_updates,
                        "terrain_effort":terrain_memory.export_effort()}),encoding="utf-8")
                    os.replace(meta_tmp,name.with_suffix(".profile.json"))
                    emit(event="checkpoint",path=str(name.with_suffix(".zip")),
                        steps=self.num_timesteps,updates=self._n_updates)
                    # Prune only files produced by this session, after the new
                    # checkpoint and sidecar are committed. Keep at least two.
                    saved = sorted(run.glob(prefix+"*.profile.json"),
                        key=lambda p:int(p.name.split("_")[-1].split(".")[0]))
                    for old in saved[:-args.keep_checkpoints]:
                        old_model = old.with_name(old.name.replace(".profile.json",".zip"))
                        try:
                            old.unlink()
                            old_model.unlink(missing_ok=True)
                        except OSError as exc:
                            emit(event="warning",message="checkpoint pruning failed: "+str(exc))
            if args.model:
                model = CheckpointPPO.load(args.model, env=env, device=device)
            else:
                kwargs = adaptive_kwargs(AdaptiveExtractor) if args.adaptive_navigation else {}
                model = CheckpointPPO("MultiInputPolicy" if args.structured_survival else "CnnPolicy",env,n_steps=args.rollout_steps,
                    batch_size=min(32,args.rollout_steps),learning_rate=2.5e-4,
                    ent_coef=.01,seed=0,device=device,verbose=0,**kwargs)
        else:
            model = make_model("maskable", env, device, 0, args.model)
        initial_updates = model._n_updates
        emit(event="rollout_config",n_steps=model.n_steps,batch_size=model.batch_size,navigation_first=args.navigation_first)
        emit(event="phase", phase="learning", mode="background", all_actions=args.all_actions)
        start = time.monotonic()
        class Cb(BaseCallback):
            def _on_step(self):
                if self.n_calls <= 20 or self.n_calls % 20 == 0:
                    emit(event="step", steps=self.num_timesteps, action=self.locals["infos"][0].get("action"),
                         reward=float(self.locals["rewards"][0]))
                return not stopped() and time.monotonic() - start < args.seconds
        model.learn(total_timesteps=args.steps, reset_num_timesteps=not bool(args.model), callback=Cb())
    except ExpeditionUnavailable as exc:
        emit(event="expedition_unavailable",reason=str(exc),death_verified=False,
             message="Control stopped. Re-enter a normal expedition and resume a saved model; death is not verified.")
    except GameExited as exc:
        emit(event="game_closed",message=str(exc),death_verified=False)
    except KeyboardInterrupt:
        emit(event="stop", message="Stop requested.")
    finally:
        poll_done.set()
        try:
            ch.stop()
        except Exception:
            pass
        if not args.depth_survival and model is not None and model._n_updates > initial_updates:
            name = "maskable_depth_survival" if args.depth_survival else ("maskable_background_all_actions" if args.all_actions else "maskable_background")
            model.save(run / name)
            emit(event="checkpoint", path=str(run / (name + ".zip")))
        if env is not None:
            env.close()
        if bridge is not None:
            bridge.close()
        emit(event="exit", message="Virtual input lease expires within 3s. Close research game normally. Local temporary capture directory: " + str(temp))


if __name__ == "__main__":
    main()
