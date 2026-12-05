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
from cuneural.runtime.bridge import (BridgeClient, BridgeError, changed_field_counts,  # noqa: E402
                                     summarize_objects)
from cuneural.runtime.ocr import ocr_words  # noqa: E402
from cuneural.runtime.wine import diagnostics  # noqa: E402


def frame_stats(f: np.ndarray) -> dict:
    return {"shape": list(f.shape), "mean": round(float(f.mean()), 2), "std": round(float(f.std()), 2),
            "blank": bool(f.std() < 3.0)}


def changed(a: np.ndarray, b: np.ndarray, thresh: int = 16) -> int:
    if a.shape != b.shape:
        return -1
    return int((np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > thresh).sum())


def ocr(img: np.ndarray) -> str:
    """OCR a small dialog with tesseract if installed (error dialogs, not gameplay)."""
    import shutil
    import subprocess
    import tempfile
    if img is None or not shutil.which("tesseract"):
        return ""
    from PIL import Image
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        big = Image.fromarray(img).convert("L")
        big = big.resize((big.width * 2, big.height * 2))
        big.save(f.name)
        try:
            r = subprocess.run(["tesseract", f.name, "-", "--psm", "6"], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return ""
    return " ".join(r.stdout.split())[:1500]


def tail(path: Path, n: int, skip: tuple = ()) -> list[str]:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    lines = [ln for ln in lines if not any(k in ln for k in skip)]
    return [ln[:300] for ln in lines[-n:]]


_ERR = ("error", "fail", "exception", "crash", "abort", "fatal", "cannot", "unable")


def failure_diagnostics(env, out: Path, redact: bool = False) -> dict:
    """With redact, keep only error-looking log lines (no game text or OCR)."""
    d: dict = {}
    keep = (lambda ls: [ln for ln in ls if any(k in ln.lower() for k in _ERR)]) if redact else (lambda ls: ls)
    lf = getattr(env, "launch_failure", None) if env else None
    if lf:
        d["exit_code"] = lf["exit_code"]
        d["windows"] = [{"name": w.name, "size": [w.width, w.height], "text": "(redacted)" if redact else ocr(img)
                         if w.width * w.height < 800 * 600 else "(large window, not OCRed)"}
                        for w, img in lf["windows"]]
    d["game_process_log_tail"] = keep(tail(out / "game_process.log", 60, skip=("fixme:",)))
    prefix = getattr(getattr(env, "_prefix", None), "path", None) if env else None
    if prefix:
        logs = sorted(Path(prefix, "drive_c", "users").glob("*/AppData/LocalLow/*/*/Player*.log"))
        d["unity_player_logs"] = {str(p.relative_to(prefix)): keep(tail(p, 80)) for p in logs}
    return d


_WINE_SYSTEM_PROCS = {"start.exe", "services.exe", "explorer.exe", "winedevice.exe", "plugplay.exe",
                      "svchost.exe", "rpcss.exe", "conhost.exe", "tabtip.exe", "winedbg.exe"}


def process_diagnostics(env, private: Path, redact: bool) -> dict:
    """Is the game blocked or spinning? Per Wine process: state, threads, CPU over 3 s,
    plus winedbg native backtraces (full text private; public: top modules per thread)."""
    import os
    import re
    import subprocess

    def procs():
        out = {}
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                if not re.search(r"\.exe|wineserver|wine-preloader", cmd, re.I):
                    continue
                st = (d / "stat").read_text().rsplit(")", 1)[1].split()
                out[int(d.name)] = {"cmd": Path(cmd.split(" ")[0].replace("\\", "/")).name[:40], "state": st[0],
                                    "threads": int(st[17]), "cpu_ticks": int(st[11]) + int(st[12]),
                                    "wchan": (d / "wchan").read_text()[:40]}
            except OSError:
                continue
        return out
    a = procs()
    time.sleep(3.0)
    b = procs()
    hz = os.sysconf("SC_CLK_TCK")
    plist = [{**v, "pid": k, "cpu_pct_3s": round(100 * (v["cpu_ticks"] - a.get(k, v)["cpu_ticks"]) / hz / 3.0, 1)}
             for k, v in b.items()]
    d: dict = {"processes": plist}

    def task_ticks(pid):
        out = {}
        for t in Path(f"/proc/{pid}/task").iterdir():
            try:
                st = (t / "stat").read_text().rsplit(")", 1)[1].split()
                out[t.name] = ((t / "comm").read_text().strip()[:30], int(st[11]) + int(st[12]), st[0])
            except OSError:
                continue
        return out
    for pr in [x for x in plist if x["threads"] >= 10 and x["cpu_pct_3s"] > 20]:
        try:
            t0 = task_ticks(pr["pid"])
            time.sleep(3.0)
            t1 = task_ticks(pr["pid"])
        except OSError:
            continue
        busy = sorted(((round(100 * (v[1] - t0.get(k, v)[1]) / hz / 3.0, 1), v[0], v[2], k) for k, v in t1.items()),
                      reverse=True)
        pr["busiest_threads"] = [{"cpu_pct": c, "comm": n, "state": st, "linux_tid": int(k)} for c, n, st, k in busy[:8]]
    if env is not None and env._prefix is not None:
        from cuneural.runtime.wine import find_wine
        try:
            r = subprocess.run([find_wine(), "winedbg", "--command", "bt all"], env=env._prefix.env(),
                               capture_output=True, text=True, timeout=120)
            text = r.stdout + r.stderr
            (private / "winedbg_bt_all.txt").write_text(text)
            threads, cur = [], None
            for ln in text.splitlines():
                m = re.match(r"\s*Backtracing for thread (\w+) in process (\w+) \((.*?)\)", ln)
                if m:
                    cur = {"tid": m.group(1), "proc": Path(m.group(3).replace("\\", "/")).name, "top": [], "modules": []}
                    if cur["proc"].lower() in _WINE_SYSTEM_PROCS:
                        cur = None  # Wine's own helper processes: not interesting
                    else:
                        threads.append(cur)
                    continue
                m = re.search(r"(?:\s(\w[\w@.]*)\+0x[0-9a-f]+.*)?\bin (\w[\w.]*)", ln)
                if cur is not None and m and re.match(r"\s*=?>?\s*\d+ 0x", ln) and m.group(2) not in cur["modules"]:
                    cur["modules"].append(m.group(2))
                if cur is not None and m and len(cur["top"]) < 8 and re.match(r"\s*=?>?\s*\d+ 0x", ln):
                    fn = m.group(1) or "?"
                    mod = m.group(2)
                    cur["top"].append(mod if redact and not mod.startswith(("ntdll", "kernel", "win", "ws2", "user32",
                                      "ucrt", "msvcrt", "dsound", "mmdevapi", "x11", "opengl", "d3d", "dxgi"))
                                      else f"{fn}@{mod}")
            d["winedbg"] = {"exit": r.returncode, "threads": threads[:80], "lines": len(text.splitlines())}
        except Exception as e:
            d["winedbg"] = {"error": repr(e)[:300]}
    return d


def save_png(f: np.ndarray, path: Path) -> None:
    from PIL import Image
    Image.fromarray(f).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--game-exe", default=None, help="override launch[0], relative to CU_GAME_DIR or absolute")
    ap.add_argument("--launch-args", default=None,
                    help="replace launch[1:] (e.g. to try another renderer flag)")
    ap.add_argument("--observe-seconds", type=float, default=0.0,
                    help="after launch, record frame stats + OCR text every --observe-every s")
    ap.add_argument("--observe-every", type=float, default=5.0)
    ap.add_argument("--explore-menus", type=int, default=0, help="max menu clicks to try")
    ap.add_argument("--explore-wait", type=float, default=6.0)
    ap.add_argument("--menu-words", default=r"^(continue|play|start|new|begin|yes|ok|skip|confirm|enter)\b")
    ap.add_argument("--hold", type=float, default=0.6, help="seconds to hold each action")
    ap.add_argument("--save-media", default=None, help="directory for PNG frames (private use only)")
    ap.add_argument("--out", default="runs/probe")
    ap.add_argument("--bridge-port", type=int, default=0,
                    help="query the CUNeural BepInEx bridge on this port (0 = no bridge)")
    ap.add_argument("--redact", action="store_true",
                    help="public-safe output: no OCR text, game log lines or bridge field names/values in "
                         "stdout/report.json; raw details go to <out>/private/ (never upload that)")
    ap.add_argument("--process-diagnostics", action="store_true",
                    help="if the bridge does not answer: Wine process states, CPU and winedbg backtraces")
    ap.add_argument("--wine-dll-overrides", default=None, help="extra WINEDLLOVERRIDES, e.g. winhttp=n,b")
    ap.add_argument("--hang-dump-seconds", type=float, default=600.0,
                    help="dump all thread stacks to stderr if still running after this long")
    args = ap.parse_args()
    import faulthandler
    faulthandler.dump_traceback_later(args.hang_dump_seconds, repeat=True)

    cfg = GameConfig.load(args.config)
    if args.wine_dll_overrides:
        cfg.wine_dll_overrides = args.wine_dll_overrides
    if args.game_exe:
        exe = args.game_exe if args.game_exe.startswith("/") else "{game_dir}/" + args.game_exe
        cfg.launch = [exe] + cfg.launch[1:]
    if args.launch_args is not None:
        import shlex
        cfg.launch = cfg.launch[:1] + shlex.split(args.launch_args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    private = out / "private"
    private.mkdir(exist_ok=True)
    cfg.log_dir = str(out)
    raw: dict = {}

    def words(f):
        w = ocr_words(f)
        raw.setdefault("ocr", []).append(w)
        return {"n_words": len(w)} if args.redact else w
    media = Path(args.save_media) if args.save_media else None
    if media:
        media.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    rep: dict = {"data_source": cfg.data_source, "config": cfg.name, "launch_args": cfg.launch[1:], "started_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bindings_verified": cfg.bindings_verified,
        "steps": {}, "ok": False}

    def mark(name, **kw):
        rep["steps"][name] = {"t": round(time.time() - t_start, 2), **kw}
        print(f"[{rep['steps'][name]['t']:7.2f}s] {name}: {kw}", flush=True)

    env = None
    bridge_state0 = None
    bridge = BridgeClient(port=args.bridge_port) if args.bridge_port else None

    def bridge_frame():
        """Unity Time.frameCount via the bridge, or the error text (never fatal)."""
        if bridge is None:
            return None
        try:
            r = bridge.call("ping")
            return {k: r.get(k) for k in ("frame", "time", "focused", "runInBackground", "scene")}
        except BridgeError as e:
            bridge.close()
            return {"error": str(e)[:200]}

    try:
        env = RealGameEnv(cfg)
        mark("display", display=env.display, screen=list(cfg.screen))
        if cfg.use_wine:
            print("running diagnostics ...", flush=True)
            mark("diagnostics", **diagnostics(env._prefix))
        obs, info = env.reset()
        active = env.x.active_window()
        mark("launch", seconds=round(info["launch_seconds"], 2), window=info["window"],
             process_alive=env.proc.alive(), window_manager=env.x.wm_name(),
             active_window_is_game=(active == env.win.id) if active is not None else None)

        if bridge is not None:
            try:
                first = bridge.wait(timeout=90)
                time.sleep(2.0)
                second = bridge.call("ping")
                types = bridge.call("types").get("types", [])
                state = bridge.call("state")
                raw["bridge_initial"] = {"types": types, "state": state.get("objects")}
                bridge_state0 = state.get("objects")
                pick = ("frame", "time", "timeScale", "focused", "runInBackground", "scene", "watched_types_found")
                mark("bridge", first_ping={k: first.get(k) for k in pick}, second_ping={k: second.get(k) for k in pick},
                     frames_advanced_in_2s=second["frame"] - first["frame"], n_scene_types=len(types),
                     **({"objects": summarize_objects(bridge_state0)} if args.redact
                        else {"scene_types": sorted(types)[:300], "state": bridge_state0}))
            except BridgeError as e:
                import subprocess
                try:  # which TCP ports are listening on this host (no game data)
                    ss = subprocess.run(["ss", "-ltnH"], capture_output=True, text=True, timeout=10).stdout
                    ports = sorted({ln.split()[3] for ln in ss.splitlines() if len(ln.split()) > 3})
                except Exception as e2:
                    ports = [f"ss failed: {e2!r}"]
                mark("bridge", error=str(e), listening_tcp=ports)
                if args.process_diagnostics:
                    mark("process_diagnostics", **process_diagnostics(env, private, args.redact))

        if args.observe_seconds > 0:
            timeline, prev, t_obs = [], None, time.time()
            while time.time() - t_obs < args.observe_seconds:
                env._check_alive()
                f = env.x.capture(env.win)
                timeline.append({"t": round(time.time() - t_obs, 1), **frame_stats(f),
                                 "changed_px_vs_prev": changed(prev, f) if prev is not None else None,
                                 "words": words(f), "bridge": bridge_frame()})
                prev = f
                time.sleep(args.observe_every)
            mark("observe", timeline=timeline)

        if args.explore_menus > 0:
            # Discover the path from the first screen into gameplay: click the first
            # word matching --menu-words, else the window centre. Text-only log.
            from cuneural.runtime.ocr import find_text
            explore, prev = [], None
            for i in range(args.explore_menus):
                env._check_alive()
                f = env.x.capture(env.win)
                words_raw = ocr_words(f)
                raw.setdefault("ocr", []).append(words_raw)
                hit = find_text(f, args.menu_words, words_raw)
                if hit:
                    x, y, w, h = hit["box"]
                    target, why = (x + w // 2, y + h // 2), "text" if args.redact else f"text:{hit['text']}"
                else:
                    target, why = (env.win.width // 2, env.win.height // 2), "centre"
                env.input.click(env.win, *target)
                time.sleep(args.explore_wait)
                g = env.x.capture(env.win)
                explore.append({"i": i, "words_before": len(words_raw) if args.redact
                                else " ".join(w["text"] for w in words_raw)[:400],
                                "clicked": list(target), "why": why, **frame_stats(g),
                                "changed_px_after_click": changed(f, g), "bridge": bridge_frame()})
                prev = g
            fw = ocr_words(prev)
            raw.setdefault("ocr", []).append(fw)
            mark("explore_menus", steps=explore,
                 final_words=len(fw) if args.redact else " ".join(w["text"] for w in fw)[:600])

        f0 = env.x.capture(env.win)
        time.sleep(1.0)
        f1 = env.x.capture(env.win)
        idle_changed = changed(f0, f1)
        mark("frames", first=frame_stats(f0), second=frame_stats(f1), changed_px_idle_1s=idle_changed,
             first_frame_words=words(f0))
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

        if bridge is not None:
            try:
                st = bridge.call("state").get("objects")
                raw["bridge_after_input"] = st
                mark("bridge_after_input", changed_since_first_state=changed_field_counts(bridge_state0, st),
                     **({} if args.redact else {"state": st}))
            except BridgeError as e:
                mark("bridge_after_input", error=str(e))
            bridge.close()
        gd0 = cfg.game_dir or __import__("os").environ.get("CU_GAME_DIR")
        lg = Path(gd0, "BepInEx", "LogOutput.log") if gd0 else None
        if lg and lg.exists():
            import re as _re
            beats = [ln for ln in lg.read_text(errors="replace").splitlines() if "heartbeat frame=" in ln]
            mark("bepinex_heartbeats", count=len(beats),
                 last=_re.search(r"frame=\d+ realtime=[\d.]+ focused=\w+", beats[-1]).group(0) if beats else None)
        # keep the first process's BepInEx log (the restart overwrites it); printed filtered by CI
        import os
        import shutil
        gd = cfg.game_dir or os.environ.get("CU_GAME_DIR")
        if gd and Path(gd, "BepInEx", "LogOutput.log").exists():
            shutil.copy(Path(gd, "BepInEx", "LogOutput.log"), private / "bepinex_first_process.log")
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
        try:
            rep["failure_diagnostics"] = failure_diagnostics(env, out, redact=args.redact)
            print("FAILURE DIAGNOSTICS:\n" + json.dumps(rep["failure_diagnostics"], indent=1), flush=True)
        except Exception as e2:
            rep["failure_diagnostics_error"] = repr(e2)
    finally:
        if env is not None:
            held = len(env.input.held_keys)
            env.close()
            mark("cleanup", held_before_close=held, process_stopped=env.proc is None)
        rep["total_seconds"] = round(time.time() - t_start, 2)
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
        (private / "raw.json").write_text(json.dumps(raw, default=str))
        print(f"REPORT={out / 'report.json'}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
