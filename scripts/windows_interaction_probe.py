#!/usr/bin/env python3
"""Interaction verification on a real expedition (Windows runner, research-copy bridge).

Scripted inputs only: this measures what each candidate input DOES to the bridge's
item signals; nothing here is learned behaviour and nothing here counts as PPO success.

For each target kind (a loose item, a usable object such as a pod button, a container)
the probe aims the cursor at the nearest one (closed loop on the bridge's cursor_world),
tries candidate inputs one at a time and records the change of: carried items
(items.inv_count), loose items / container contents / usables in range, hunger, thirst,
and a screenshot. Then, with something carried, it tries candidate "use" inputs and
watches hunger and thirst against their idle drift.

Public report: derived numbers only (counts, deltas, distances). Item ids, object names,
raw states and screenshots go to <out>/private (encrypted by CI).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.bridge import BridgeClient  # noqa: E402

VITALS = ("hunger", "thirst", "energy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--config", default="configs/cu-1.0.1-windows-exploration.json")
    ap.add_argument("--out", default="runs/interaction")
    ap.add_argument("--port", type=int, default=47800)
    args = ap.parse_args()
    import pyautogui
    from PIL import Image

    from cuneural.backends import Vision
    pyautogui.FAILSAFE = False

    out = Path(args.out)
    private = out / "private"
    shots = private / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    rep = {"data_source": "actual", "kind": "scripted interaction verification (not learned)",
           "trials": {}, "ok": False}
    raw: dict = {}
    t0 = time.time()

    def mark(name, **kw):
        rep["trials"][name] = {"t": round(time.time() - t0, 1), **kw}
        print(f"[{rep['trials'][name]['t']:7.1f}s] {name}: {kw}", flush=True)

    game = Path(args.game)
    env = dict(os.environ, CUNEURAL_BRIDGE_PORT=str(args.port))
    proc = subprocess.Popen([str(game), "-screen-fullscreen", "1", "-screen-width", "1024", "-screen-height", "768"],
                            cwd=game.parent, env=env)
    os.environ["CUNEURAL_GAME_PID"] = str(proc.pid)
    bridge = BridgeClient(port=args.port, timeout=10)
    cfg = json.loads(Path(args.config).read_text())
    vision = None
    try:
        bridge.wait(timeout=120, poll=2, cmd="alive")
        vision = Vision(cfg["vision"], cfg["tick_seconds"], Path(args.config).parent)
        vision.settings["reset_timeout"] = 240
        vision.reset(np.random.default_rng(0))
        time.sleep(3)

        def gs():
            return bridge.call("get_state")["state"]

        def shot(label):
            img = Image.fromarray(vision.frame()[:, :, ::-1])
            img.thumbnail((640, 480))
            img.save(shots / f"{len(list(shots.iterdir())):02d}_{label}.png", optimize=True)

        def items(s):
            return s.get("items") or {}

        sw, sh = pyautogui.size()
        st = gs()
        raw["first_state"] = st
        it = items(st)
        mark("start", player_found=st.get("player_found"), inv_api=it.get("inv_api"), inv_count=it.get("inv_count"),
             range=it.get("range"), near_item=it.get("near_item"), nearest_item=it.get("nearest_item"),
             near_container=it.get("near_container"), nearest_container=it.get("nearest_container"),
             near_container_items=it.get("near_container_items"), near_usable=it.get("near_usable"),
             nearest_usable=it.get("nearest_usable"), **{k: st.get(k) for k in VITALS})
        shot("start")

        # pixel scale (screen px per world unit) from two cursor positions
        ps = st.get("player_screen") or [0.5, 0.5]
        pyautogui.moveTo(int(ps[0] * sw + 120), int(ps[1] * sh)); time.sleep(0.4); a = gs()
        pyautogui.moveTo(int(ps[0] * sw - 120), int(ps[1] * sh)); time.sleep(0.4); b = gs()
        ppu = 240 / max(1e-6, (a.get("cursor_world") or [1, 0])[0] - (b.get("cursor_world") or [0, 0])[0])
        mark("scale", px_per_unit=round(ppu, 2))

        def aim_world(target, tries=12, tol=0.25):
            """Closed loop: move the cursor until the bridge's cursor_world is on the target."""
            for _ in range(tries):
                cw = gs().get("cursor_world")
                if not cw:
                    return False
                ex, ey = target[0] - cw[0], target[1] - cw[1]
                if abs(ex) < tol and abs(ey) < tol:
                    return True
                x, y = pyautogui.position()
                pyautogui.moveTo(int(min(max(x + ex * ppu, 5), sw - 5)), int(min(max(y - ey * ppu, 5), sh - 5)))
                time.sleep(0.3)
            return False

        def walk_towards(kind, budget=8.0):
            """Scripted approach (verification only): walk left/right until the target kind is in range."""
            end = time.time() + budget
            while time.time() < end:
                s = gs(); it = items(s)
                d, pos = it.get(f"nearest_{kind}"), it.get(f"nearest_{kind}_pos")
                if d is None or pos is None:
                    return None
                if d <= (it.get("range") or 2.0):
                    return d
                key = "d" if pos[0] > (s.get("pos_x") or 0) else "a"
                pyautogui.keyDown(key); time.sleep(0.4); pyautogui.keyUp(key)
            return items(gs()).get(f"nearest_{kind}")

        def act(spec):
            kind, what, secs = spec
            if kind == "mouse":
                pyautogui.mouseDown(button=what); time.sleep(secs); pyautogui.mouseUp(button=what)
            else:
                pyautogui.keyDown(what); time.sleep(secs); pyautogui.keyUp(what)

        def diff(s0, s1):
            i0, i1 = items(s0), items(s1)
            return {"inv": (i1.get("inv_count") or 0) - (i0.get("inv_count") or 0),
                    "near_item": (i1.get("near_item") or 0) - (i0.get("near_item") or 0),
                    "container_items": (i1.get("near_container_items") or 0) - (i0.get("near_container_items") or 0),
                    "near_usable": (i1.get("near_usable") or 0) - (i0.get("near_usable") or 0),
                    **{k: round((s1.get(k) or 0) - (s0.get(k) or 0), 3) for k in VITALS}}

        candidates = [("mouse", "left", 0.15), ("mouse", "left", 1.0), ("mouse", "right", 0.15),
                      ("key", "e", 0.15), ("key", "f", 0.15), ("key", "q", 0.15), ("key", "space", 0.05)]
        for kind in ("item", "usable", "container"):
            d = walk_towards(kind)
            mark(f"{kind}_approach", distance=d)
            if d is None:
                continue
            for spec in candidates:
                if spec[1] == "space":
                    continue
                it = items(gs())
                pos = it.get(f"nearest_{kind}_pos")
                if pos is None:
                    break
                aimed = aim_world(pos)
                s0 = gs()
                act(spec)
                time.sleep(1.0)
                s1 = gs()
                name = f"{kind}_{spec[0]}_{spec[1]}_{spec[2]}"
                raw[name] = {"before": s0, "after": s1}
                shot(name)
                mark(name, aimed=aimed, distance=items(s0).get(f"nearest_{kind}"), **diff(s0, s1))
                # close anything a key may have opened (second press), measured as its own step
                if spec[0] == "key":
                    act(spec); time.sleep(0.6)

        # "use" candidates once something is carried: watch hunger / thirst against idle drift
        s_idle0 = gs(); time.sleep(5.0); s_idle1 = gs()
        mark("idle_drift_5s", **diff(s_idle0, s_idle1))
        if (items(s_idle1).get("inv_count") or 0) > 0:
            for spec in [("mouse", "right", 0.15), ("mouse", "right", 2.0), ("mouse", "left", 2.0),
                         ("key", "e", 0.15), ("key", "f", 0.15), ("key", "q", 0.15)]:
                ps = gs().get("player_screen") or [0.5, 0.5]
                pyautogui.moveTo(int(ps[0] * sw), int(ps[1] * sh))   # aim at the player
                s0 = gs(); act(spec); time.sleep(5.0); s1 = gs()
                name = f"use_{spec[0]}_{spec[1]}_{spec[2]}"
                raw[name] = {"before": s0, "after": s1}
                shot(name)
                mark(name, **diff(s0, s1))
        rep["ok"] = True
    except Exception as e:  # noqa: BLE001
        rep["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(rep["error"], file=sys.stderr)
    finally:
        bridge.close()
        for b in ("left", "right"):
            pyautogui.mouseUp(button=b)
        for k in ("a", "d", "space", "e", "f", "q", "esc"):
            pyautogui.keyUp(k)
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
        if vision is not None:
            vision.close()
        (out / "report.json").write_text(json.dumps(rep, indent=2))
        (private / "raw.json").write_text(json.dumps(raw, default=str))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
