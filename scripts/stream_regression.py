#!/usr/bin/env python3
"""Stream-fault regression: injecting stream faults must not disturb training or the game.

Starts (1) a training process given by --train-cmd (mock tile world locally; the real game on the
Windows runner), (2) a local RTMP sink (ffmpeg -listen; never YouTube), (3) the stream supervisor
pushing to that sink. Then injects, one after another:
  kill_ffmpeg     SIGKILL / taskkill of the ffmpeg process (exit fault)
  sink_down       the RTMP server disappears for --outage seconds (connection failures + backoff)
  freeze_ffmpeg   ffmpeg suspended (POSIX SIGSTOP; on Windows psutil suspend) -> frame stall
  control         stream-control.json changes reconnect / audio / bitrate -> restart with new settings
and checks after each: the supervisor reconnected (frames flowing again), ffmpeg's PID changed,
the training process is the same PID and still alive, its step count kept increasing during the
fault, and checkpoints kept being written. Report: JSON with derived numbers only.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIN = sys.platform == "win32"


def last_step(events: Path) -> int:
    n = 0
    try:
        with events.open() as f:
            for line in f:
                if '"steps"' in line:
                    try:
                        n = max(n, int(json.loads(line).get("steps") or 0))
                    except (ValueError, json.JSONDecodeError):
                        pass
    except FileNotFoundError:
        pass
    return n


def status(p: Path) -> dict:
    for _ in range(5):
        try:
            return json.loads(p.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            time.sleep(0.1)
    return {}


def lines(p: Path) -> list[str]:
    """The supervisor appends to this file while we read it (Windows can refuse or show a torn line)."""
    for _ in range(5):
        try:
            return p.read_text(errors="replace").splitlines()
        except FileNotFoundError:
            return []
        except OSError:
            time.sleep(0.2)
    return []


def records(p: Path, kind: str) -> list[dict]:
    out = []
    for line in lines(p):
        if f'"{kind}"' in line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def ffmpeg_pid(events: Path) -> int | None:
    rs = records(events, "launch")
    return rs[-1].get("pid") if rs else None


def kill_tree(pid):
    """Stop a process and all its children (the training command runs under a shell)."""
    import psutil
    try:
        root = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = root.children(recursive=True) + [root]
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=15)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def wait_for(cond, timeout, poll=0.5):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(poll)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cmd", required=True, help="training command; must print JSON events with 'steps'")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out", default="runs/stream_regression")
    ap.add_argument("--port", type=int, default=19350)
    ap.add_argument("--video", default="test", choices=["test", "desktop"])
    ap.add_argument("--audio-device", default="")
    ap.add_argument("--outage", type=float, default=20)
    ap.add_argument("--warmup", type=float, default=30)
    ap.add_argument("--window", type=float, default=30,
                    help="seconds over which each case measures training progress (PPO updates pause env steps)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.ckpt_dir)
    tr_events, st, ev = out / "train_events.jsonl", out / "stream_status.json", out / "stream_events.jsonl"
    control, stop = out / "stream-control.json", out / "stream.stop"
    for f in (tr_events, st, ev, stop):
        f.unlink(missing_ok=True)
    control.write_text(json.dumps({"reconnect": 0, "audio": "game", "video_kbps": 2500}))
    url = f"rtmp://127.0.0.1:{args.port}/live/regression"
    rep = {"data_source": "regression (local RTMP sink, not YouTube)", "cases": {}, "ok": False}

    def sink():
        return subprocess.Popen([os.environ.get("FFMPEG_BIN", "ffmpeg"), "-hide_banner", "-loglevel", "error", "-listen", "1", "-i", url,
                                 "-c", "copy", "-f", "null", "-"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def keep_sink(state):
        # restarts the sink whenever a client disconnected, unless an outage is being simulated
        while not stop.exists():
            if not state["down"] and (state["p"] is None or state["p"].poll() is not None):
                state["p"] = sink()
            time.sleep(0.3)

    import threading
    sstate = {"p": None, "down": False}
    threading.Thread(target=keep_sink, args=(sstate,), daemon=True).start()
    time.sleep(1)
    train = subprocess.Popen(args.train_cmd, shell=True, stdout=tr_events.open("w"), stderr=subprocess.DEVNULL,
                             cwd=ROOT)
    sup = subprocess.Popen([sys.executable, str(ROOT / "scripts/stream_supervisor.py"), "--video", args.video,
                            "--audio-device", args.audio_device, "--url", url, "--control", str(control),
                            "--status", str(st), "--events", str(ev), "--stop-file", str(stop),
                            "--stall-seconds", "8", "--startup-timeout", "15", "--backoff-base", "1",
                            "--backoff-cap", "8", "--stable-seconds", "20"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT)

    def frames():
        return status(st).get("frame", 0)

    def flowing(after_pid=None, t=40):
        def ok():
            s = status(st)
            pid = ffmpeg_pid(ev)
            return s.get("state") == "connected" and s.get("pid") == pid and (after_pid is None or pid != after_pid)
        if not wait_for(ok, t):
            return False
        f0 = frames(); time.sleep(4)
        return frames() > f0

    def ckpts():
        return len(list(ckpt.glob("*.zip"))) if ckpt.exists() else 0

    def newest_ckpt():
        zs = list(ckpt.glob("*.zip")) if ckpt.exists() else []
        return max((z.stat().st_mtime for z in zs), default=0.0)

    try:
        time.sleep(args.warmup)
        rep["baseline"] = {"stream_flowing": flowing(), "train_steps": last_step(tr_events), "ckpts": ckpts()}
        import psutil

        def train_procs():
            try:
                return sorted(p.pid for p in psutil.Process(train.pid).children(recursive=True)) or [train.pid]
            except psutil.NoSuchProcess:
                return []
        train_pids = train_procs()
        rep["baseline"]["train_pids"] = len(train_pids)

        def case(name, inject, recover_timeout=60, settle=None):
            s0, c0, pid0, n0 = last_step(tr_events), ckpts(), ffmpeg_pid(ev), newest_ckpt()
            t0 = time.time()
            extra = inject(pid0) or {}
            rec = flowing(after_pid=pid0, t=recover_timeout)
            if settle:
                settle()
            # training is measured over >= 30 s: a PPO update can pause env steps for a few seconds
            time.sleep(max(0.0, args.window - (time.time() - t0)))
            s1, c1 = last_step(tr_events), ckpts()
            faults = status(st).get("faults", {})
            rep["cases"][name] = {
                "recovered": rec, "recover_s": round(time.time() - t0, 1),
                "ffmpeg_pid_changed": ffmpeg_pid(ev) != pid0,
                "train_alive_same_pid": train.poll() is None and train_procs() == train_pids,
                "train_steps_gained": s1 - s0, "ckpts_gained": c1 - c0,
                "newest_ckpt_updated": newest_ckpt() > n0, "faults_so_far": faults, **extra}
            print(name, json.dumps(rep["cases"][name]), flush=True)

        def kill_ffmpeg(pid):
            if WIN:
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
            else:
                os.kill(pid, signal.SIGKILL)

        def sink_down(pid):
            sstate["down"] = True
            if sstate["p"]:
                kill_tree(sstate["p"].pid)
            time.sleep(args.outage)
            n = len(records(ev, "fault"))
            sstate["down"] = False
            backs = [r.get("backoff_s") for r in records(ev, "fault")]
            return {"faults_during_outage": n, "backoff_s_seq": backs[-6:]}

        def freeze(pid):
            import psutil
            p = psutil.Process(pid)
            p.suspend()
            time.sleep(12)
            try:
                p.resume()
            except psutil.NoSuchProcess:
                pass

        def ctl(pid):
            control.write_text(json.dumps({"reconnect": 1, "audio": "silent", "video_kbps": 1500}))
            return {}

        case("kill_ffmpeg", kill_ffmpeg)
        case("sink_down", sink_down, recover_timeout=60)
        case("freeze_ffmpeg", freeze)
        case("control", ctl)
        time.sleep(1)
        rep["control_applied"] = status(st).get("settings", {})
        rep["final"] = {"train_steps": last_step(tr_events), "ckpts": ckpts(), "train_alive": train.poll() is None,
                        "stream_state": status(st).get("state"), "faults": status(st).get("faults")}
        cs = rep["cases"]
        rep["ok"] = bool(rep["baseline"]["stream_flowing"]) and all(
            c["recovered"] and c["ffmpeg_pid_changed"] and c["train_alive_same_pid"] and c["train_steps_gained"] > 0
            for c in cs.values()) and rep["control_applied"].get("audio") == "silent" \
            and rep["control_applied"].get("video_kbps") == 1500
    finally:
        stop.touch()
        try:
            sup.wait(20)
        except subprocess.TimeoutExpired:
            sup.kill()
        kill_tree(train.pid)
        if sstate["p"]:
            kill_tree(sstate["p"].pid)
        (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("ok", "final")}, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
