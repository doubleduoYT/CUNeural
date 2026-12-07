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
    ap.add_argument("--focus", default="all", choices=["all", "eat"],
                    help="eat: only the controlled eating replication (right-click on an in-range item vs on empty space)")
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

        def walk_towards(kind, budget=120.0, target=None):
            """Scripted approach (verification only, not learned): walk, jump and dig (left-hold on
            the cell next to / below the player, the verified mining input) until the target kind
            is within the bridge's interaction range. Gives up after 25 s without progress."""
            end = time.time() + budget
            best, best_t = None, time.time()
            while time.time() < end:
                s = gs(); it = items(s)
                d, pos = target(it) if target else (it.get(f"nearest_{kind}"), it.get(f"nearest_{kind}_pos"))
                if d is None or pos is None:
                    return None
                rng = it.get("range") or 2.0
                if d <= rng:
                    return d
                close = d < 4.0
                if best is None or d < best - (0.2 if close else 0.5):
                    best, best_t = d, time.time()
                elif time.time() - best_t > (50 if close else 25):
                    break
                px, py = s.get("pos_x") or 0.0, s.get("pos_y") or 0.0
                dx, dy = pos[0] - px, pos[1] - py
                if d < 5.0:
                    # close: rotate short moves. Never hold the mouse on the target itself (a left hold
                    # on an item can move or take it): dig only cells at least 0.8 from the target.
                    step = getattr(walk_towards, "_k", 0); walk_towards._k = step + 1
                    sx = 1.0 if dx > 0 else -1.0
                    def dig_at(cx, cy):
                        if abs(cx - pos[0]) + abs(cy - pos[1]) < 0.8:
                            return
                        aim_world((cx, cy), tries=4, tol=0.4)
                        pyautogui.mouseDown(button="left"); time.sleep(2.0); pyautogui.mouseUp(button="left")
                    kind_ = step % 4
                    if kind_ == 0 and abs(dx) > 0.3:                       # short step
                        k = "d" if dx > 0 else "a"
                        pyautogui.keyDown(k); time.sleep(0.25); pyautogui.keyUp(k)
                    elif kind_ == 1:                                       # dig the cell beside, at body height
                        dig_at(px + sx, py + (0.5 if dy > 0 else -0.5))
                    elif kind_ == 2 and dy < -0.5:                         # target below: dig under the feet
                        dig_at(px + 0.3 * sx, py - 1.5)
                    elif kind_ == 3:                                       # step + jump (verified 0.45 s hold)
                        k = "d" if dx > 0 else "a"
                        pyautogui.keyDown(k)
                        if dy > 0.3:
                            pyautogui.keyDown("space"); time.sleep(0.45); pyautogui.keyUp("space")
                        time.sleep(0.3); pyautogui.keyUp(k)
                    time.sleep(0.3)
                    continue
                if dy < -1.0 and abs(dx) < max(1.5, abs(dy)):
                    dig = (px + (0.6 if dx > 0 else -0.6 if dx < 0 else 0.0), py - 1.2)   # dig down
                else:
                    dig = (px + (1.0 if dx > 0 else -1.0), py + (0.3 if dy > 0 else 0.0))  # dig sideways
                aim_world(dig, tries=4, tol=0.4)
                pyautogui.mouseDown(button="left"); time.sleep(1.5); pyautogui.mouseUp(button="left")
                if abs(dx) > 0.5:
                    key = "d" if dx > 0 else "a"
                    pyautogui.keyDown(key)
                    if dy > 1.0:
                        pyautogui.keyDown("space"); time.sleep(0.15); pyautogui.keyUp("space")
                    time.sleep(0.5); pyautogui.keyUp(key)
            it = items(gs())
            return (target(it)[0] if target else it.get(f"nearest_{kind}"))

        def drag_to_player(_secs):
            """Candidate pick-up gesture: press on the target, drag to the player, release."""
            ps = gs().get("player_screen") or [0.5, 0.5]
            pyautogui.mouseDown(button="left"); time.sleep(0.2)
            pyautogui.moveTo(int(ps[0] * sw), int(ps[1] * sh), duration=0.4); time.sleep(0.2)
            pyautogui.mouseUp(button="left")

        def act(spec):
            kind, what, secs = spec
            if kind == "drag":
                drag_to_player(secs)
            elif kind == "mouse":
                pyautogui.mouseDown(button=what); time.sleep(secs); pyautogui.mouseUp(button=what)
            else:
                pyautogui.keyDown(what); time.sleep(secs); pyautogui.keyUp(what)

        def held(it):
            return sum(1 for sl in (it.get("slots") or []) if sl.get("item"))

        def diff(s0, s1):
            i0, i1 = items(s0), items(s1)
            return {"inv": (i1.get("inv_count") or 0) - (i0.get("inv_count") or 0),
                    "near_item": (i1.get("near_item") or 0) - (i0.get("near_item") or 0),
                    "container_items": (i1.get("near_container_items") or 0) - (i0.get("near_container_items") or 0),
                    "near_usable": (i1.get("near_usable") or 0) - (i0.get("near_usable") or 0),
                    **{k: round((s1.get(k) or 0) - (s0.get(k) or 0), 3) for k in VITALS},
                    "calories": round(((i1.get("ui") or {}).get("calories_consumed") or 0)
                                      - ((i0.get("ui") or {}).get("calories_consumed") or 0), 3),
                    "held": held(i1) - held(i0),
                    "radial_open": (i1.get("ui") or {}).get("radial_open"),
                    "eat_time": i1.get("eat_time")}

        def eat_replication():
            """Controlled eating test on the nearest in-range loose item (verification, not learned).
            Run 47795491019: 6 plain right-clicks on an in-range food item gave nothing; in probe v2 a
            right-click took a bite while the inventory wheel was open (opened by a press-drag-release
            onto the player). Arms, in order, each with its own control (empty space, same input):
              A  right-click, wheel closed (repeat of the null result)
              B  right hold 1.5 s, wheel closed
              W  open the wheel (drag from empty space onto the player), then right-click the item
              WC wheel open, right-click empty space (control)
            Public: vitals deltas per trial and jump counts per arm."""
            # pick the cheapest of the 8 nearest items to reach: walking sideways and digging down
            # are easy, climbing is hard. Tracked by position afterwards (items barely move).
            s = gs(); it = items(s)
            px, py = s.get("pos_x") or 0.0, s.get("pos_y") or 0.0
            cands = [c for c in (it.get("near_items") or []) if c.get("pos") and c.get("d") is not None and c["d"] <= 60]
            if not cands:
                mark("eat_approach", distance=it.get("nearest_item"), in_range=False, skipped="no item within 60 units")
                return
            def cost(c):
                dx, dy = c["pos"][0] - px, c["pos"][1] - py
                base = abs(dx) + 3 * max(0.0, dy) + 1.0 * max(0.0, -dy)
                # prefer what the game itself labels edible/drinkable (ItemInfo.category), not names
                return base * (0.4 if c.get("i_category") in ("food", "water") else 1.0)
            goal = min(cands, key=cost)["pos"]
            raw["eat_candidates"] = cands

            def tracked(it):
                best = None
                for c in it.get("near_items") or []:
                    if not c.get("pos"):
                        continue
                    e = abs(c["pos"][0] - goal[0]) + abs(c["pos"][1] - goal[1])
                    if e < 3.0 and (best is None or e < best[0]):
                        best = (e, c)
                if best is None:
                    return None, None
                goal[:] = best[1]["pos"]
                return best[1]["d"], best[1]["pos"]

            d = walk_towards("item", budget=240.0, target=tracked)
            rng = items(gs()).get("range") or 2.0
            mark("eat_approach", distance=d, in_range=d is not None and d <= rng, start_cost=round(cost({"pos": goal}), 1))
            if d is None or d > rng:
                return

            def on_item():
                d, pos = tracked(items(gs()))
                if d is None or d > rng:
                    return False
                return aim_world(pos, tol=0.2)

            def on_space():
                s = gs()
                return aim_world(((s.get("pos_x") or 0.0), (s.get("pos_y") or 0.0) + 3.5), tol=0.4)

            def open_wheel():
                on_space(); drag_to_player(0.6); time.sleep(0.8)

            res = {}
            it0 = items(gs())
            tgt = next((c for c in it0.get("near_items") or [] if c.get("pos") == goal), {})
            raw["eat_target_stats"] = tgt
            mark("eat_target", category=tgt.get("i_category"), usable=tgt.get("i_usable"), lmb=tgt.get("i_lmb"),
                 hands_only=tgt.get("i_hands_only"), held_before=held(it0),
                 ui_found=(it0.get("ui") or {}).get("found"), radial_open=(it0.get("ui") or {}).get("radial_open"))

            def trial(arm, aim, spec, i):
                if not aim():
                    return
                s0 = gs(); act(spec); time.sleep(1.5); s1 = gs()
                name = f"eat_{arm}_{i}"
                raw[name] = {"before": s0, "after": s1}
                shot(name)
                dd = diff(s0, s1)
                res.setdefault(arm, []).append(dd)
                mark(name, **dd)

            def on_player():
                s = gs()
                return aim_world(((s.get("pos_x") or 0.0), (s.get("pos_y") or 0.0) + 0.5), tol=0.4)

            for i in range(2):
                trial("A_right_click", on_item, ("mouse", "right", 0.15), i)
                trial("A_control", on_space, ("mouse", "right", 0.15), i)
            # pick up: left hold on the item; then "use" what is held
            trial("L_left_hold_item", on_item, ("mouse", "left", 1.0), 0)
            if held(items(gs())) > held(it0):
                for i in range(2):
                    trial("U_right_click_held", on_player, ("mouse", "right", 0.15), i)
                trial("U_right_hold_held", on_player, ("mouse", "right", 2.0), 0)
                trial("U_left_click_held", on_space, ("mouse", "left", 0.15), 0)
            else:
                trial("D_drag_item_to_player", on_item, ("drag", "player", 0.6), 0)
            open_wheel(); shot("wheel_opened")
            for i in range(2):
                trial("W_right_click", on_item, ("mouse", "right", 0.15), i)
                trial("WC_control", on_space, ("mouse", "right", 0.15), i)
            for arm, rows in res.items():
                mark(f"eat_summary_{arm}", n=len(rows),
                     hunger_jumps=sum(r["hunger"] >= 1.0 for r in rows),
                     calorie_jumps=sum(r["calories"] > 0 for r in rows),
                     thirst_jumps=sum(r["thirst"] >= 1.0 for r in rows),
                     hunger_mean=round(sum(r["hunger"] for r in rows) / len(rows), 3),
                     thirst_mean=round(sum(r["thirst"] for r in rows) / len(rows), 3))
            mark("eat_summary_item", done=True)

        if args.focus == "eat":
            eat_replication()
            rep["ok"] = True
            raise StopIteration

        candidates = [("mouse", "left", 0.15), ("mouse", "left", 1.0), ("mouse", "right", 0.15),
                      ("key", "e", 0.15), ("key", "f", 0.15), ("key", "q", 0.15), ("drag", "player", 0.6)]
        # nearest first: the usable (e.g. a button) is often a few units from the start
        for kind in ("usable", "item", "container"):
            d = walk_towards(kind)
            mark(f"{kind}_approach", distance=d, in_range=d is not None and d <= (items(gs()).get("range") or 2.0))
            if d is None or d > (items(gs()).get("range") or 2.0):
                continue                      # not reached: no input trials (they would prove nothing)
            for spec in candidates:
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
    except StopIteration:
        pass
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
