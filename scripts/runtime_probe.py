#!/usr/bin/env python3
"""RUNTIME-001 (#2) acceptance probe for a windowed game under Xvfb (+ Wine).

Checks, with timestamps:
  1. diagnostics (Wine version, OpenGL renderer, /run/user workaround)
  2. launch -> window identity (title, size), launch time
  3. two captured frames: non-blank and distinct / identical (idle animation)
  4. input response per action: changed pixels while holding vs. an idle
     baseline over the same interval (the game may animate on its own)
  5. reset by full restart (window found again)
  6. cleanup: no held input, process stopped

Writes report.json. Frames/clips are saved ONLY with --save-media (the
workflow decides whether they may be uploaded). Nothing here claims an
action is "correct", only whether the screen responded.

  python scripts/runtime_probe.py --config configs/cu_template.json --out runs/probe
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.envs.real_game import GameConfig, RealGameEnv  # noqa: E402
from cuneural.runtime.wine import diagnostics  # noqa: E402


def frame_stats(f: np.ndarray) -> dict:
    return {"shape": list(f.shape), "mean": round(float(f.mean()), 2), "std": round(float(f.std()), 2),
            "blank": bool(f.std() < 3.0)}


def changed(a: np.ndarray, b: np.ndarray, thresh: int = 16) -> int:
    if a.shape != b.shape:
        return -1
    return int((np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > thresh).sum())


def save_png(f: np.ndarray, path: Path) -> None:
    from PIL import Image
    Image.fromarray(f).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--game-exe", default=None, help="override launch[0], relative to CU_GAME_DIR or absolute")
    ap.add_argument("--hold", type=float, default=0.6, help="seconds to hold each action")
    ap.add_argument("--save-media", default=None, help="directory for PNG frames (private use only)")
    ap.add_argument("--out", default="runs/probe")
    ap.add_argument("--hang-dump-seconds", type=float, default=600.0,
                    help="dump all thread stacks to stderr if still running after this long")
    args = ap.parse_args()
    import faulthandler
    faulthandler.dump_traceback_later(args.hang_dump_seconds, repeat=True)

    cfg = GameConfig.load(args.config)
    if args.game_exe:
        exe = args.game_exe if args.game_exe.startswith("/") else "{game_dir}/" + args.game_exe
        cfg.launch = [exe] + cfg.launch[1:]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg.log_dir = str(out)
    media = Path(args.save_media) if args.save_media else None
    if media:
        media.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    rep: dict = {"data_source": cfg.data_source, "config": cfg.name, "started_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bindings_verified": cfg.bindings_verified,
        "steps": {}, "ok": False}

    def mark(name, **kw):
        rep["steps"][name] = {"t": round(time.time() - t_start, 2), **kw}
        print(f"[{rep['steps'][name]['t']:7.2f}s] {name}: {kw}", flush=True)

    env = None
    try:
        env = RealGameEnv(cfg)
        mark("display", display=env.display, screen=list(cfg.screen))
        if cfg.use_wine:
            print("running diagnostics ...", flush=True)
            mark("diagnostics", **diagnostics(env._prefix))
        obs, info = env.reset()
        mark("launch", seconds=round(info["launch_seconds"], 2), window=info["window"],
             process_alive=env.proc.alive())

        f0 = env.x.capture(env.win)
        time.sleep(1.0)
        f1 = env.x.capture(env.win)
        idle_changed = changed(f0, f1)
        mark("frames", first=frame_stats(f0), second=frame_stats(f1), changed_px_idle_1s=idle_changed)
        if media:
            save_png(f0, media / "frame_0.png")
            save_png(f1, media / "frame_1.png")

        responses = {}
        for name, keys in cfg.actions.items():
            if not keys:
                continue
            env.input.release_all()
            time.sleep(0.3)
            # idle baseline over the same interval
            a = env.x.capture(env.win)
            time.sleep(args.hold)
            b = env.x.capture(env.win)
            idle = changed(a, b)
            env.input.set_held(keys)
            time.sleep(args.hold)
            c = env.x.capture(env.win)
            env.input.release_all()
            act = changed(b, c)
            responses[name] = {"keys": keys, "changed_px": act, "idle_baseline_px": idle,
                               "responded": bool(act > max(200, 3 * idle))}
            if media:
                save_png(c, media / f"action_{name}.png")
        mark("input", actions=responses, held_after=len(env.input.held_keys))

        pid0 = env.proc.pid
        t = time.time()
        env.reset()
        mark("reset_restart", seconds=round(time.time() - t, 2), new_process=env.proc.pid != pid0,
             window=asdict(env.win))
        rep["ok"] = True
    except Exception as e:  # report everything, then fail the job
        rep["error"] = f"{type(e).__name__}: {e}"
        rep["traceback"] = traceback.format_exc()[-2000:]
        print(rep["traceback"], file=sys.stderr)
    finally:
        if env is not None:
            held = len(env.input.held_keys)
            env.close()
            mark("cleanup", held_before_close=held, process_stopped=env.proc is None)
        rep["total_seconds"] = round(time.time() - t_start, 2)
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
        print(f"REPORT={out / 'report.json'}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
