#!/usr/bin/env python3
"""Controls verification on a real expedition (Windows runner, unmodified game +
research-copy bridge). Scripted inputs only: this measures what each input
DOES; nothing here is learned behaviour and nothing here counts as PPO success.

For every trial: screenshot before/after (private), pixel change in a patch
around the aim point and globally, and the bridge state diff. The public
report holds only derived numbers; raw state and screenshots go to
<out>/private (encrypted by CI).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True)
    ap.add_argument("--config", default="configs/cu-1.0.1-windows-exploration.json")
    ap.add_argument("--out", default="runs/controls")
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
    rep = {"data_source": "actual", "kind": "scripted input verification (not learned)", "steps": {}, "ok": False}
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
        t = time.time()
        frame, info = vision.reset(np.random.default_rng(0))
        mark("route_to_playing", seconds=round(time.time() - t, 1),
             detected=sorted(k for k, v in info["detected"].items() if v))

        def grab():
            return vision.frame()  # BGR, game region, foreground-checked

        def shot(label, f=None):
            f = grab() if f is None else f
            img = Image.fromarray(f[:, :, ::-1])
            img.thumbnail((640, 480))
            img.save(shots / f"{len(list(shots.iterdir())):02d}_{label}.png", optimize=True)

        def gs():
            return bridge.call("get_state")["state"]

        def full():
            return bridge.call("state").get("objects", {})

        time.sleep(3)
        st = gs()
        raw["first_state"] = st
        mark("playing_state", player_found=st.get("player_found"), context=st.get("context"),
             player_screen=st.get("player_screen"), screen_px=st.get("screen_px"))
        shot("playing")
        sw, sh = pyautogui.size()

        def patch_change(a, b, cx, cy, r=48):
            h, w = a.shape[:2]
            x0, x1 = max(0, int(cx * w) - r), min(w, int(cx * w) + r)
            y0, y1 = max(0, int(cy * h) - r), min(h, int(cy * h) + r)
            pa, pb = a[y0:y1, x0:x1].astype(np.int16), b[y0:y1, x0:x1].astype(np.int16)
            return round(float(np.mean(np.abs(pa - pb).max(axis=2) > 24)), 4)

        def aim(dx_px, dy_px):
            """Aim relative to the player's on-screen position (verified by the bridge)."""
            s = gs()
            ps = s.get("player_screen") or [0.5, 0.5]
            x = min(max(ps[0] * sw + dx_px, 5), sw - 5)
            y = min(max(ps[1] * sh + dy_px, 5), sh - 5)
            pyautogui.moveTo(int(x), int(y))
            time.sleep(0.4)
            after = gs()
            return x / sw, y / sh, s, after

        def trial(name, fn, aim_px=None):
            a = grab()
            s0, b0 = gs(), full()
            ax = ay = None
            if aim_px is not None:
                ax, ay, _, s_aim = aim(*aim_px)
                raw[f"{name}_aim_state"] = s_aim
            fn()
            time.sleep(0.8)
            b = grab()
            s1, b1 = gs(), full()
            raw[name] = {"before": s0, "after": s1, "full_before": b0, "full_after": b1}
            shot(name, b)
            body_changed = 0
            if b0.get("Body") and b1.get("Body"):
                x, y = b0["Body"][0], b1["Body"][0]
                body_changed = sum(1 for k in x if not k.startswith("__") and x.get(k) != y.get(k))
            mark(f"trial_{name}", global_change=round(float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))
                                                                   .max(axis=2) > 24)), 4),
                 aim_patch_change=patch_change(a, b, ax, ay) if ax is not None else None,
                 dx=round((s1.get("pos_x") or 0) - (s0.get("pos_x") or 0), 3),
                 dy=round((s1.get("pos_y") or 0) - (s0.get("pos_y") or 0), 3),
                 body_fields_changed=body_changed,
                 n_items_before=len(b0.get("Item") or []), n_items_after=len(b1.get("Item") or []),
                 since_last=s1.get("since_last"))

        def hold_mouse(button, seconds):
            def f():
                pyautogui.mouseDown(button=button)
                time.sleep(seconds)
                pyautogui.mouseUp(button=button)
            return f

        def tap(key, seconds=0.2):
            def f():
                pyautogui.keyDown(key)
                time.sleep(seconds)
                pyautogui.keyUp(key)
            return f

        # 1) does the cursor drive the aim? (cursor_world should follow the mouse)
        for name, d in (("aim_right", (120, 0)), ("aim_left", (-120, 0)), ("aim_down", (0, 90)), ("aim_up", (0, -90))):
            x, y, _, s_aim = aim(*d)
            raw[f"{name}"] = s_aim
            mark(f"cursor_{name}", cursor_screen=s_aim.get("cursor_screen"), cursor_world=s_aim.get("cursor_world"),
                 player=[s_aim.get("pos_x"), s_aim.get("pos_y")])
        # 2) mining: aim at a block the bridge reports as solid, next to the player, then hold.
        # The bridge is used to pick the test target only (verification, not policy).
        s_r, s_l = raw["aim_right"], raw["aim_left"]
        px_per_unit = (s_r["cursor_screen"][0] - s_l["cursor_screen"][0]) * sw / max(
            1e-6, s_r["cursor_world"][0] - s_l["cursor_world"][0])
        mark("scale", px_per_unit=round(px_per_unit, 3))
        W = 4

        def terrain(s=None):
            return (s or gs()).get("terrain") or {}

        def pick_target(t, skip):
            """Nearest solid block next to air around the player, from the bridge occupancy rows."""
            rows = t.get("near") or []
            cands = []
            for r, row in enumerate(rows):
                for c, ch in enumerate(row):
                    ox, oy = c - W, W - r
                    if ch != "#" or (ox, oy) in skip:
                        continue
                    exposed = any(0 <= r + j < len(rows) and 0 <= c + i < len(row) and rows[r + j][c + i] == "."
                                  for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                    if exposed:
                        cands.append((abs(ox) + abs(oy), ox, oy))
            return min(cands)[1:] if cands else None

        def aim_block(target, tries=10):
            """Closed-loop aim: the camera follows the cursor, so correct until the bridge
            reports the cursor on the target block."""
            for _ in range(tries):
                t = terrain()
                cb = t.get("cursor_block")
                if not cb:
                    return False
                ex, ey = target[0] - cb[0], target[1] - cb[1]
                if ex == 0 and ey == 0:
                    return True
                x, y = pyautogui.position()
                pyautogui.moveTo(int(min(max(x + ex * px_per_unit, 5), sw - 5)),
                                 int(min(max(y - ey * px_per_unit, 5), sh - 5)))
                time.sleep(0.3)
            return False

        tried = set()
        for i in range(3):
            s_pre = gs()
            t = terrain(s_pre)
            raw[f"mine_{i}_before"] = s_pre
            off = pick_target(t, tried)
            if off is None or not t.get("player_block"):
                mark(f"mine_target_{i}", offset_blocks=None, solid_near=t.get("solid_near"))
                break
            tried.add(off)
            tgt = (t["player_block"][0] + off[0], t["player_block"][1] + off[1])
            ok = aim_block(tgt)
            mark(f"mine_target_{i}", offset_blocks=off, aimed=ok)
            if not ok:
                continue
            s0 = gs()
            pyautogui.mouseDown(button="left")
            try:
                end = time.time() + 6.0
                while time.time() < end:
                    aim_block(tgt, tries=2)   # keep the cursor on the block while holding
                    time.sleep(0.4)
            finally:
                pyautogui.mouseUp(button="left")
            time.sleep(0.8)
            shot(f"mine_{i}")
            s1 = gs()
            still = aim_block(tgt) and terrain().get("cursor_solid")
            ta, tb = s0.get("terrain") or {}, s1.get("terrain") or {}
            raw[f"mine_{i}"] = {"before": s0, "after": s1}
            mark(f"mine_result_{i}", offset_blocks=off, target_still_solid=still,
                 solid_near=[ta.get("solid_near"), tb.get("solid_near")],
                 damage_calls=(tb.get("damage_calls_total") or 0) - (ta.get("damage_calls_total") or 0),
                 set_calls=(tb.get("set_calls_total") or 0) - (ta.get("set_calls_total") or 0),
                 removed=(tb.get("removed_total") or 0) - (ta.get("removed_total") or 0),
                 dx=round((s1.get("pos_x") or 0) - (s0.get("pos_x") or 0), 3),
                 dy=round((s1.get("pos_y") or 0) - (s0.get("pos_y") or 0), 3))
        trial("rmb_hold_right", hold_mouse("right", 3.0), aim_px=(px_per_unit, 0))
        # 3) UI / interaction candidates (effects unverified). The last run showed that
        # esc does not close the R/C panels, so each key is pressed again to close.
        for key in ("tab", "e", "f", "q", "r", "c"):
            trial(f"key_{key}", tap(key))
            trial(f"key_{key}_close", tap(key))
        rep["ok"] = True
    except Exception as e:  # noqa: BLE001
        rep["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(rep["error"], file=sys.stderr)
        try:
            if vision is not None:
                Image.fromarray(vision.frame()[:, :, ::-1]).save(shots / "zz_error.png")
        except Exception:
            pass
    finally:
        bridge.close()
        for b in ("left", "right"):
            pyautogui.mouseUp(button=b)
        for k in ("a", "d", "space", "tab", "e", "f", "q", "r", "c", "esc"):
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
