#!/usr/bin/env python3
"""Bridge v0.1 probe on a Windows runner (no Wine): is the bridge alive, does the
frame counter advance, which watched objects exist, and does state change when
the agent moves? Public output is redacted (counts, frame numbers, hashes);
raw state goes to <out>/private/ which CI uploads only encrypted.

Menu route (warning -> intro -> title -> course -> play) uses Codex's calibrated
relative click points from configs/cu-1.0.1-windows-training.json on main.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.runtime.bridge import (BridgeClient, BridgeError, changed_field_counts,  # noqa: E402
                                     summarize_objects)

# (label, action, wait seconds); clicks are fractions of the primary screen
ROUTE = [
    ("warning", ("click", 0.5005, 0.5007), 10),
    ("intro", ("key", "esc"), 8),
    ("title", ("click", 0.4614, 0.7849), 10),
    ("course", ("click", 0.5005, 0.8018), 15),
]


def h(s) -> str:
    return hashlib.sha1(str(s).encode()).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--out", default="runs/winbridge")
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--startup-wait", type=float, default=120)
    args = ap.parse_args()
    import numpy as np
    import pyautogui
    from mss import MSS
    pyautogui.FAILSAFE = False

    out = Path(args.out)
    private = out / "private"
    private.mkdir(parents=True, exist_ok=True)
    rep, raw = {"data_source": "actual", "platform": "windows", "steps": {}, "ok": False}, {}
    t0 = time.time()

    def mark(name, **kw):
        rep["steps"][name] = {"t": round(time.time() - t0, 1), **kw}
        print(f"[{rep['steps'][name]['t']:7.1f}s] {name}: {kw}", flush=True)

    def pub_ping(p):
        return {"frame": p.get("frame"), "time": p.get("time"), "timeScale": p.get("timeScale"),
                "focused": p.get("focused"), "scene_hash": h(p.get("scene"))}

    game = Path(args.game)
    env = dict(os.environ, CUNEURAL_BRIDGE_PORT=str(args.port))
    proc = subprocess.Popen([str(game), "-screen-fullscreen", "1", "-screen-width", "1024", "-screen-height", "768"],
                            cwd=game.parent, env=env)
    bridge = BridgeClient(port=args.port, timeout=10)
    try:
        with MSS() as desk:
            def grab():
                return np.asarray(desk.grab(desk.monitors[1]))[:, :, :3].copy()

            def changed(a, b):
                return round(float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > 24)), 4)

            shots = private / "shots"
            shots.mkdir(exist_ok=True)

            def shot(label):
                """Downscaled screenshot, PRIVATE only (encrypted channel), never published."""
                from PIL import Image
                img = Image.fromarray(grab()[:, :, ::-1])  # mss gives BGR(A)
                img.thumbnail((640, 480))
                img.save(shots / f"{len(list(shots.iterdir())):02d}_{label}.png", optimize=True)

            def snap(label):
                st = bridge.call("state").get("objects")
                raw[label] = st
                return st

            alive = bridge.wait(timeout=args.startup_wait, poll=2, cmd="alive")
            mark("bridge_alive", update_ticks=alive.get("update_ticks"), pending=alive.get("pending"))
            p1 = bridge.call("ping")  # needs the Unity main thread (Update)
            time.sleep(2)
            p2 = bridge.call("ping")
            types = bridge.call("types").get("types", [])
            raw["types_at_start"] = types
            mark("bridge", first=pub_ping(p1), second=pub_ping(p2), frames_advanced_2s=p2["frame"] - p1["frame"],
                 n_scene_types=len(types))
            s_prev = snap("state_start")
            mark("state_start", objects=summarize_objects(s_prev))

            sw, sh = pyautogui.size()
            for label, act, wait in ROUTE:
                a = grab()
                if act[0] == "click":
                    pyautogui.moveTo(int(act[1] * sw), int(act[2] * sh))
                    pyautogui.mouseDown()
                    time.sleep(0.4)
                    pyautogui.mouseUp()
                else:
                    pyautogui.keyDown(act[1])
                    time.sleep(0.4)
                    pyautogui.keyUp(act[1])
                time.sleep(wait)
                b = grab()
                p = bridge.call("ping")
                s = snap(f"state_after_{label}")
                shot(f"route_{label}")
                mark(f"route_{label}", ping=pub_ping(p), changed_px_frac=changed(a, b),
                     objects=summarize_objects(s), changed_vs_prev=changed_field_counts(s_prev, s))
                s_prev = s

            # v1 allowlisted state, sampled every 0.5 s while keys are held. Public: only the
            # numbers needed to verify a signal (position deltas, jump rise, null signals).
            def gs():
                return bridge.call("get_state")["state"]

            st0 = gs()
            raw["get_state_first"] = st0
            nulls = sorted(k for k, v in st0.items() if v is None)
            mark("get_state", player_found=st0.get("player_found"), n_limbs=len(st0.get("limbs") or []),
                 null_signals=nulls, n_signals=len([k for k in st0 if k not in ("limbs",)]))

            def hold(name, keys, seconds, release_after=None):
                gs()  # reset the plugin's per-frame accumulators
                samples, t = [], time.time()
                for k in keys:
                    pyautogui.keyDown(k)
                released = False
                while time.time() - t < seconds:
                    if release_after is not None and not released and time.time() - t >= release_after:
                        for k in keys:
                            pyautogui.keyUp(k)
                        released = True
                    st = gs()
                    samples.append({"t": round(time.time() - t, 2), **{k: v for k, v in st.items() if k != "limbs"}})
                    time.sleep(0.5)
                if not released:
                    for k in keys:
                        pyautogui.keyUp(k)
                raw[f"samples_{name}"] = samples
                xs = [x["pos_x"] for x in samples if x.get("pos_x") is not None]
                ys = [x["pos_y"] for x in samples if x.get("pos_y") is not None]
                gr = [x.get("grounded") for x in samples]
                acc = [x.get("since_last") or {} for x in samples]
                mark(f"verify_{name}", samples=len(samples),
                     dx=round(xs[-1] - xs[0], 3) if xs else None,
                     dy_max_rise=round(max(ys) - ys[0], 3) if ys else None,
                     grounded_false_samples=sum(1 for g in gr if g is False),
                     frames=sum(x.get("frames", 0) for x in acc),
                     airborne_frames=sum(x.get("airborne_frames", 0) for x in acc),
                     max_rise_per_step=round(max([x.get("max_rise") or 0 for x in acc] or [0]), 3),
                     legacy_input_frames={k: sum((x.get("legacy_input") or {}).get(k, 0) for x in acc)
                                          for k in ("space", "w", "up", "a", "d")})
                return samples

            hold("idle", [], 3.0)
            hold("right", ["d"], 3.0)
            hold("left", ["a"], 3.0)
            hold("jump", ["space"], 3.0, release_after=0.4)
            hold("jump_right", ["d", "space"], 3.0, release_after=0.6)
            raw["full_state_before_jump_tests"] = bridge.call("state").get("objects", {}).get("Body")
            hold("jump_hold", ["space"], 3.0, release_after=1.5)  # in case jump needs a held key
            raw["full_state_after_jump_hold"] = bridge.call("state").get("objects", {}).get("Body")
            hold("jump_w", ["w"], 3.0, release_after=0.6)
            hold("jump_up", ["up"], 3.0, release_after=0.6)
            shot("after_jump_tests")
            # walk to the wall on the right, then try wall jump / climb there
            hold("to_wall", ["d"], 4.0)
            shot("at_wall")
            hold("wall_jump", ["d", "space"], 3.0)
            hold("wall_w", ["d", "w"], 3.0)
            shot("after_wall_tests")
            raw["course_objects_end"] = bridge.call("state").get("objects")
            mark("course_objects", objects=summarize_objects(raw["course_objects_end"]))
            rep["ok"] = True
    except (BridgeError, Exception) as e:  # noqa: BLE001 - report and fail the job
        rep["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(rep["error"], file=sys.stderr)
    finally:
        bridge.close()
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
        (out / "report.json").write_text(json.dumps(rep, indent=2))
        (private / "raw.json").write_text(json.dumps(raw, default=str))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
