#!/usr/bin/env python3
"""Mobility verification on a real expedition (outside the training room).

Scripted inputs only: measures what jump / wall-jump / walking / digging do from
the starting pod. Nothing here is learned behaviour. Public output: derived
numbers (position deltas, airborne frames, rises). Raw state, occupancy maps,
body fields and screenshots go to <out>/private (encrypted by CI).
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

JUMP_FIELDS = ("grounded", "standing", "jumpCooldown", "stamina", "firstWallJump", "slidingLeft", "slidingRight",
               "lastJumpedOnRightWall", "moveDir", "jumpSpeed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--config", default="configs/cu-1.0.1-windows-exploration.json")
    ap.add_argument("--out", default="runs/mobility")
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
    rep = {"data_source": "actual", "kind": "scripted mobility verification (not learned)", "steps": {}, "ok": False}
    raw: dict = {}
    t0 = time.time()

    def mark(name, **kw):
        rep["steps"][name] = {"t": round(time.time() - t0, 1), **kw}
        print(f"[{rep['steps'][name]['t']:7.1f}s] {name}: {kw}", flush=True)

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

        def body():
            objs = bridge.call("state").get("objects", {})
            b = (objs.get("Body") or [{}])[0]
            return {k: b.get(k) for k in JUMP_FIELDS}

        def shot(label):
            img = Image.fromarray(vision.frame()[:, :, ::-1])
            img.thumbnail((640, 480))
            img.save(shots / f"{len(list(shots.iterdir())):02d}_{label}.png", optimize=True)

        # keep the cursor at the player so the camera is centred (the camera follows the cursor)
        sw, sh = pyautogui.size()

        def centre_cursor():
            ps = gs().get("player_screen") or [0.5, 0.5]
            pyautogui.moveTo(int(ps[0] * sw), int(ps[1] * sh))
            time.sleep(0.3)

        def hold(keys, seconds):
            for k in keys:
                pyautogui.keyDown(k)
            try:
                time.sleep(seconds)
            finally:
                for k in reversed(keys):
                    pyautogui.keyUp(k)

        def trial(name, keys, seconds, settle=0.8):
            centre_cursor()
            s0, b0 = gs(), body()
            hold(keys, seconds)
            time.sleep(settle)
            s1, b1 = gs(), body()
            since = s1.get("since_last") or {}
            raw[name] = {"before": s0, "after": s1, "body_before": b0, "body_after": b1}
            t0_, t1_ = s0.get("terrain") or {}, s1.get("terrain") or {}
            pb0, pb1 = t0_.get("player_block") or [0, 0], t1_.get("player_block") or [0, 0]
            mark(name, keys=keys, seconds=seconds, grounded_before=s0.get("grounded"),
                 dx=round((s1.get("pos_x") or 0) - (s0.get("pos_x") or 0), 2),
                 dy=round((s1.get("pos_y") or 0) - (s0.get("pos_y") or 0), 2),
                 dblock=[pb1[0] - pb0[0], pb1[1] - pb0[1]],
                 airborne_frames=since.get("airborne_frames"), max_rise=since.get("max_rise"),
                 max_drop=since.get("max_drop"), frames=since.get("frames"),
                 space_frames=(since.get("legacy_input") or {}).get("space"))
            return s1

        st = gs()
        raw["start"] = {"state": st, "body": body()}
        mark("start", grounded=st.get("grounded"), window=(st.get("terrain") or {}).get("window"),
             solid_near=(st.get("terrain") or {}).get("solid_near"))
        shot("start")

        # 1) open-floor jump variants (wherever the player stands at the start)
        for name, keys, sec in (("jump_tap", ["space"], 0.1), ("jump_hold_0.4", ["space"], 0.4),
                                ("jump_hold_1.0", ["space"], 1.0), ("w_hold_0.4", ["w"], 0.4),
                                ("right_space_1.0", ["d", "space"], 1.0), ("left_space_1.0", ["a", "space"], 1.0)):
            trial(name, keys, sec)
            time.sleep(0.5)
        # 2) walking from the pod
        for name, keys, sec in (("walk_right_4", ["d"], 4.0), ("walk_left_8", ["a"], 8.0), ("walk_right_4b", ["d"], 4.0)):
            trial(name, keys, sec)
        shot("after_walk")
        # 3) wall jump: push into the nearest wall, then jump while pushing, then kick off the other way
        t = gs().get("terrain") or {}
        rows = t.get("near") or []
        mid = len(rows) // 2
        wall = None
        if rows:
            row = rows[mid]
            right = next((i for i in range(mid + 1, len(row)) if row[i] == "#"), None)
            left = next((mid - i for i in range(1, mid + 1) if row[mid - i] == "#"), None)
            if right is not None and (left is None or right - mid <= mid - left):
                wall = "d"
            elif left is not None:
                wall = "a"
        mark("wall_side", wall=wall)
        if wall:
            away = "a" if wall == "d" else "d"
            trial("wall_push", [wall], 2.0)
            trial("wall_jump_hold", [wall, "space"], 1.2)
            trial("wall_kick_away", [away, "space"], 0.6)
            trial("wall_jump_chain", [wall, "space"], 0.6)
            trial("wall_jump_chain_away", [away, "space"], 0.6)
        shot("after_wall")
        # 4) digging down twice from the current spot (verified mining control), then walking
        def dig_below(dy_blocks):
            tt = gs().get("terrain") or {}
            pb = tt.get("player_block")
            if not pb:
                return False
            target = (pb[0], pb[1] - dy_blocks)
            for _ in range(10):
                cb = (gs().get("terrain") or {}).get("cursor_block")
                if not cb:
                    return False
                ex, ey = target[0] - cb[0], target[1] - cb[1]
                if ex == 0 and ey == 0:
                    break
                x, y = pyautogui.position()
                pyautogui.moveTo(int(min(max(x + ex * 7.75, 5), sw - 5)), int(min(max(y - ey * 7.75, 5), sh - 5)))
                time.sleep(0.3)
            s0 = gs()
            pyautogui.mouseDown(button="left")
            try:
                time.sleep(6.0)
            finally:
                pyautogui.mouseUp(button="left")
            time.sleep(0.8)
            s1 = gs()
            removed = ((s1.get("terrain") or {}).get("removed_total") or 0) - ((s0.get("terrain") or {}).get("removed_total") or 0)
            mark(f"dig_{dy_blocks}", removed=removed, dy=round((s1.get("pos_y") or 0) - (s0.get("pos_y") or 0), 2))
            return removed > 0

        for _ in range(3):
            dig_below(3)
        trial("walk_right_after_dig", ["d"], 4.0)
        trial("walk_left_after_dig", ["a"], 6.0)
        shot("end")
        raw["end"] = {"state": gs(), "body": body()}
        rep["ok"] = True
    except Exception as e:  # noqa: BLE001
        rep["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(rep["error"], file=sys.stderr)
    finally:
        bridge.close()
        for b in ("left", "right"):
            pyautogui.mouseUp(button=b)
        for k in ("a", "d", "w", "space"):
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
