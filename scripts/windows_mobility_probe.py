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

        def tot(s, k):
            return (s.get("terrain") or {}).get(k) or 0

        def aim_block(target, tries=10):
            for _ in range(tries):
                cb = (gs().get("terrain") or {}).get("cursor_block")
                if not cb:
                    return False
                ex, ey = target[0] - cb[0], target[1] - cb[1]
                if ex == 0 and ey == 0:
                    return True
                x, y = pyautogui.position()
                pyautogui.moveTo(int(min(max(x + ex * 7.75, 5), sw - 5)), int(min(max(y - ey * 7.75, 5), sh - 5)))
                time.sleep(0.3)
            return False

        def find(kind, skip=()):
            """Nearest block of `kind` ('#' solid, '.' air) within 3 blocks, next to the other kind."""
            t = gs().get("terrain") or {}
            rows, pb = t.get("near") or [], t.get("player_block")
            if not rows or not pb:
                return None
            W = len(rows) // 2
            best = None
            for r, row in enumerate(rows):
                for c, ch in enumerate(row):
                    ox, oy = c - W, W - r
                    if ch != kind or max(abs(ox), abs(oy)) > 3 or (ox, oy) in skip or (ox == 0 and abs(oy) <= 1):
                        continue
                    other = "." if kind == "#" else "#"
                    if any(0 <= r + j < len(rows) and 0 <= c + i < len(row) and rows[r + j][c + i] == other
                           for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                        d = abs(ox) + abs(oy)
                        if best is None or d < best[0]:
                            best = (d, ox, oy)
            return None if best is None else (pb[0] + best[1], pb[1] + best[2], (best[1], best[2]))

        def hold_on(target, seconds, pause=0.0, repeats=1):
            s0 = gs()
            for i in range(repeats):
                aim_block(target, tries=3)
                pyautogui.mouseDown(button="left")
                try:
                    end = time.time() + seconds
                    while time.time() < end:
                        aim_block(target, tries=1)
                        time.sleep(0.3)
                finally:
                    pyautogui.mouseUp(button="left")
                if pause and i < repeats - 1:
                    time.sleep(pause)
            time.sleep(0.8)
            s1 = gs()
            ok = aim_block(target, tries=4)
            still = (gs().get("terrain") or {}).get("cursor_solid") if ok else None
            return s0, s1, still

        # 1) does the damage hook fire when clicking AIR? (needed before rewarding damage on the game)
        tgt = find(".")
        if tgt:
            s0, s1, _ = hold_on(tgt[:2], 3.0)
            mark("lmb_on_air", offset=tgt[2], damage_calls=tot(s1, "damage_calls_total") - tot(s0, "damage_calls_total"),
                 removed=tot(s1, "removed_total") - tot(s0, "removed_total"))
        # 2) does block damage persist across interrupted holds? 3 x 2 s with 3 s pauses (6 s total, the
        #    continuous hold that removed blocks before), then a continuous 6 s control on another block
        used = set()
        tgt = find("#")
        if tgt:
            used.add(tgt[2])
            s0, s1, still = hold_on(tgt[:2], 2.0, pause=3.0, repeats=3)
            raw["interrupted"] = {"before": s0, "after": s1}
            mark("interrupted_hold_3x2s", offset=tgt[2], still_solid=still,
                 damage_calls=tot(s1, "damage_calls_total") - tot(s0, "damage_calls_total"),
                 removed=tot(s1, "removed_total") - tot(s0, "removed_total"))
        tgt = find("#", skip=used)
        if tgt:
            s0, s1, still = hold_on(tgt[:2], 6.0)
            raw["continuous"] = {"before": s0, "after": s1}
            mark("continuous_hold_6s", offset=tgt[2], still_solid=still,
                 damage_calls=tot(s1, "damage_calls_total") - tot(s0, "damage_calls_total"),
                 removed=tot(s1, "removed_total") - tot(s0, "removed_total"))
        shot("after_mining")
        # 3) open-floor jump reproducibility
        for i in range(3):
            trial(f"jump_hold_0.4_{i}", ["space"], 0.4)
            time.sleep(0.6)
        trial("jump_tap_0.15", ["space"], 0.15)
        # 4) wall climb: walk (in 0.5 s chunks) until horizontal motion stalls = wall contact,
        #    then repeated jumps while pushing into it. Compared against the open-floor rise.
        def walk_to_wall(key, chunks=16):
            for i in range(chunks):
                xa = gs().get("pos_x") or 0
                hold([key], 0.5)
                time.sleep(0.2)
                xb = gs().get("pos_x") or 0
                if abs(xb - xa) < 0.15:
                    return i + 1
            return None
        wall = None
        for key in ("d", "a"):
            n = walk_to_wall(key)
            mark("walk_to_wall", key=key, chunks=n)
            if n:
                wall = key
                break
        if wall:
            other = "a" if wall == "d" else "d"
            y0 = gs().get("pos_y") or 0
            for i in range(4):
                trial(f"wall_climb_{i}", [wall, "space"], 0.8)
            mark("wall_climb_total", rise=round((gs().get("pos_y") or 0) - y0, 2))
            # wall jump attempt: jump while pressing into the wall, then switch to the opposite key
            for i in range(6):
                if walk_to_wall(wall, chunks=6) is None:   # re-establish wall contact before each kick
                    mark(f"wall_jump_kick_{i}", skipped="no wall contact")
                    continue
                gs()   # resets the since_last counters
                hold([wall, "space"], 0.3)
                hold([other, "space"], 0.4)
                time.sleep(0.6)
                since = gs().get("since_last") or {}
                mark(f"wall_jump_kick_{i}", max_rise=since.get("max_rise"), max_drop=since.get("max_drop"))
                hold([wall], 0.8)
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
