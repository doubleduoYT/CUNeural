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
        # 3) open-floor jump reproducibility (headroom = air blocks straight above the player block)
        def headroom():
            rows = (gs().get("terrain") or {}).get("near") or []
            W = len(rows) // 2
            n = 0
            for dy in range(1, W + 1):
                if rows[W - dy][W] == "#":
                    break
                n += 1
            return n if rows else None
        mark("headroom_before_jumps", blocks=headroom())
        open_rise = 0.0
        for i in range(3):
            s_j = trial(f"jump_hold_0.4_{i}", ["space"], 0.4)
            open_rise = max(open_rise, (s_j.get("since_last") or {}).get("max_rise") or 0)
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
        def wall_site():
            """Nearest column with a wall >= 7 blocks tall next to a standing column with >= 8 blocks
            of headroom, from the terrain grid (row r is dy = W - r, column c is dx = c - W)."""
            rows = (gs().get("terrain") or {}).get("near") or []
            if not rows:
                return None
            W = len(rows) // 2
            def solid(dx, dy):
                r, c = W - dy, W + dx
                return 0 <= r < len(rows) and 0 <= c < len(rows[r]) and rows[r][c] == "#"
            best = None
            for side in (1, -1):
                for d in range(1, W):
                    stand, wallx = side * (d - 1), side * d
                    if all(solid(wallx, dy) for dy in range(-1, 6)) and \
                            not any(solid(stand, dy) for dy in range(1, 9)):
                        if best is None or d < abs(best[1]):
                            best = ("d" if side > 0 else "a", wallx)
                        break
                    if solid(wallx, 0) or solid(wallx, 1):   # something lower blocks the way first
                        break
            return best
        def shaft_test(target_depth=9, max_blocks=24, budget=240.0):
            """No natural tall wall nearby: make one. Dig straight down (block below the feet, and the
            neighbouring block if the player does not drop), then try to get out of the shaft with
            plain jumps, wall climbing and alternating wall kicks. Rising clearly above the
            open-floor jump height inside a shaft is evidence of wall movement; not reaching it is
            reported as such (inconclusive), never as verified."""
            t0 = time.time()
            y_top = gs().get("pos_y") or 0
            dug, side = 0, 1
            while dug < max_blocks and time.time() - t0 < budget:
                s = gs()
                pb = (s.get("terrain") or {}).get("player_block")
                if not pb or (y_top - (s.get("pos_y") or 0)) >= target_depth:
                    break
                y_before = s.get("pos_y") or 0
                _, s1, still = hold_on((pb[0], pb[1] - 1), 7.0)
                if still:                       # unmineable (rock) or not reached
                    mark("shaft_block_not_removed", offset=[0, -1])
                    _, s1, still = hold_on((pb[0] + side, pb[1] - 1), 7.0)
                    if still:
                        break
                dug += 1
                time.sleep(1.0)
                if (gs().get("pos_y") or 0) > y_before - 0.5:   # wider than one block: clear the side too
                    hold_on((pb[0] + side, pb[1] - 1), 7.0)
                    dug += 1
                    side = -side
                    time.sleep(1.0)
            centre_cursor()
            bottom = gs().get("pos_y") or 0
            depth = round(y_top - bottom, 2)
            rows = (gs().get("terrain") or {}).get("near") or []
            W = len(rows) // 2
            def free_width(dy):    # air run through the player's column at height dy
                if not rows or rows[W - dy][W] == "#":
                    return 0
                lo = hi = W
                while lo - 1 >= 0 and rows[W - dy][lo - 1] != "#":
                    lo -= 1
                while hi + 1 < len(rows[0]) and rows[W - dy][hi + 1] != "#":
                    hi += 1
                return hi - lo + 1
            walls = {"free_width_by_dy": [free_width(dy) for dy in range(0, min(W, 8))]}
            time.sleep(15)       # rest after digging before measuring jumps
            mark("shaft", depth=depth, blocks_dug=dug, seconds=round(time.time() - t0, 1), wall_blocks_beside=walls,
                 headroom=headroom())
            if depth < 6:
                mark("shaft_result", verdict="inconclusive: shaft too shallow")
                return

            def best_rise(fn, n):
                top = bottom
                for _ in range(n):
                    gs()
                    fn()
                    time.sleep(0.5)
                    since = gs().get("since_last") or {}
                    top = max(top, (gs().get("pos_y") or 0), bottom + (since.get("max_rise") or 0))
                return round(top - bottom, 2)
            plain = best_rise(lambda: hold(["space"], 0.4), 3)
            climb = best_rise(lambda: hold(["d", "space"], 0.8), 3)
            kicks = best_rise(lambda: (hold(["a", "space"], 0.25), hold(["d", "space"], 0.25),
                                       hold(["a", "space"], 0.25), hold(["d", "space"], 0.25)), 4)
            out_of_shaft = (gs().get("pos_y") or 0) >= y_top - 0.5
            narrow = all(0 < w_ <= 4 for w_ in walls["free_width_by_dy"][:5])
            if plain < 0.7 * open_rise:
                verdict = "inconclusive: plain jump in the shaft weaker than on open floor (fatigue or overhang)"
            elif not narrow:
                verdict = "inconclusive: shaft not narrow enough to touch both walls"
            elif max(climb, kicks) > plain + 1.5:
                verdict = "wall movement observed (rise above plain jump by >1.5 blocks)"
            else:
                verdict = "not observed"
            mark("shaft_result", plain_jump_rise=plain, open_floor_rise=round(open_rise, 2), wall_climb_rise=climb,
                 wall_kick_rise=kicks, escaped_shaft=out_of_shaft, depth=depth, verdict=verdict)

        wall = None
        for scan in range(5):
            site = wall_site()
            mark("wall_site", scan=scan, site=site)
            if site:
                n = walk_to_wall(site[0], chunks=8)
                mark("walk_to_wall", key=site[0], chunks=n)
                if n:
                    wall = site[0]
                    break
            hold(["d" if scan % 2 == 0 else "a"], 1.5)   # look elsewhere
        if wall:
            mark("headroom_at_wall", blocks=headroom())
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
        else:
            shaft_test()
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
