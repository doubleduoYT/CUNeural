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
                mark(f"route_{label}", ping=pub_ping(p), changed_px_frac=changed(a, b),
                     objects=summarize_objects(s), changed_vs_prev=changed_field_counts(s_prev, s))
                s_prev = s

            for name, keys, hold in (("idle", [], 2.0), ("right", ["d"], 2.0), ("left", ["a"], 2.0),
                                     ("jump", ["space"], 0.5)):
                a = grab()
                for k in keys:
                    pyautogui.keyDown(k)
                time.sleep(hold)
                for k in keys:
                    pyautogui.keyUp(k)
                time.sleep(0.5)
                b = grab()
                s = snap(f"state_action_{name}")
                mark(f"action_{name}", changed_px_frac=changed(a, b), changed_vs_prev=changed_field_counts(s_prev, s))
                s_prev = s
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
