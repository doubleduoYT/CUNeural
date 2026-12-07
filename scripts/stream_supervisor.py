#!/usr/bin/env python3
"""Live-stream supervisor: runs ffmpeg as its own process and keeps it healthy.

Separation: this process only starts, watches and stops ffmpeg (by its own PID). It never touches
the game or the training process, and they never depend on it, so a stream fault cannot stop
learning or the game, and ffmpeg can be restarted without restarting either.

Watchdog faults (each ends the connection; the supervisor reconnects with exponential backoff):
  exit           ffmpeg exited (connect failures are classified from its stderr: refused, TLS/
                 handshake, DNS, I/O error, broken pipe)
  startup        no progress report within --startup-timeout seconds of a launch
  frame_stall    the encoded frame count did not increase for --stall-seconds
  data_stall     the bytes sent did not increase for --stall-seconds
  slow           encoding speed below 0.8x for --stall-seconds (the stream would fall behind)
  dup_flood      over half of the new frames are duplicates (the screen capture is starved); after
                 two dup floods with game sound the supervisor falls back to a silent audio track
Backoff: min(cap, base * 2**n) seconds plus up to 20 % jitter; n resets once a connection has been
healthy for --stable-seconds. A control change restarts immediately (no backoff).

Control (owner-editable JSON, re-read every 2 s from --control; optionally refreshed from the repo
by --control-gh every 60 s): reconnect (a new number restarts ffmpeg), audio (game | silent),
width/height, fps, video_kbps, audio_kbps, enabled (false stops streaming until true again).

Secrets: the stream key is read from an environment variable only and is removed from everything
this process prints or writes (status file, event log, ffmpeg's stderr).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cuneural.stream import YOUTUBE_RTMPS, Redactor, StreamSettings, ffmpeg_args, split_args  # noqa: E402

CONNECT_PATTERNS = [
    ("refused", r"Connection refused|actively refused"),
    ("tls", r"TLS|SSL|handshake|certificate|schannel"),
    ("dns", r"Failed to resolve|getaddrinfo|Name or service not known|No such host"),
    ("io", r"Input/output error|I/O error|Error opening output|Server error|RTMP_Connect|Cannot open connection"),
    ("broken_pipe", r"Broken pipe|Connection reset|End of file|Error writing trailer|av_interleaved_write_frame"),
]


def classify(stderr_tail: str) -> str | None:
    for name, pat in CONNECT_PATTERNS:
        if re.search(pat, stderr_tail, re.I):
            return name
    return None


EXIT_UPDATED = 75  # the keeper loop restarts the supervisor at once with the new code


class Supervisor:
    def __init__(self, args):
        self.a = args
        key = os.environ.get(args.key_env, "")
        self.dest = args.url or (args.url_template.format(key=key) if key else "")
        self.redact = Redactor(key, os.environ.get("GH_TOKEN", ""), os.environ.get("YT_OAUTH_REFRESH_TOKEN", ""))
        self.control_path = Path(args.control) if args.control else None
        self.status_path = Path(args.status)
        self.events_path = Path(args.events)
        self.stop_path = Path(args.stop_file)
        self.control, self.control_raw = {}, None
        self.settings = StreamSettings(audio=args.audio)
        self.proc = None
        self.cap = None              # split mode: the screen-capture process (video -> local UDP)
        self.cap_progress = self.status_path.with_name("capture.progress")
        self.split_active = False
        self.update_requested = False
        self.prog = {}
        self.prog_t = 0.0
        self.stderr = deque(maxlen=40)
        self.fail_n = 0
        self.connected_at = None
        self.faults: dict[str, int] = {}
        self.launches = 0
        self.last_fault = None
        self.restart_now = False
        self._gh_t = 0.0
        self.forced_silent = False
        self.silent_until = 0.0
        self.silent_s = float(getattr(args, "audio_retry", 600) or 600)

    # ---- output ---------------------------------------------------------------------------
    def event(self, kind, **kw):
        rec = {"t": round(time.time(), 1), "event": kind, **kw}
        line = self.redact(json.dumps(rec))
        print(line, flush=True)
        try:
            with self.events_path.open("a") as f:
                f.write(line + "\n")
        except OSError:
            pass  # the event is already on stdout; never let a file lock stop the stream

    def write_status(self, state):
        p = self.prog
        fr_dup = self._frames_for_status(p)
        st = {"t": round(time.time(), 1), "state": state, "pid": self.proc.pid if self.proc else None,
              "launches": self.launches, "faults": self.faults,
              "last_fault": self.last_fault, "backoff_n": self.fail_n,
              "connected_s": round(time.time() - self.connected_at, 1) if self.connected_at else None,
              "frame": fr_dup[0], "dup_frames": fr_dup[1],
              "split": self.split_active,
              "drop_frames": int(p.get("drop_frames", 0) or 0), "audio": self.settings.audio, "fps": p.get("fps"), "speed": p.get("speed"),
              "bitrate": p.get("bitrate"), "total_size": int(p.get("total_size", 0) or 0),
              "settings": self.settings.__dict__, "control_reconnect": self.control.get("reconnect")}
        tmp = self.status_path.with_suffix(".tmp")
        # on Windows the replace fails while a reader has the file open: retry, never crash the stream
        for _ in range(5):
            try:
                tmp.write_text(self.redact(json.dumps(st)))
                tmp.replace(self.status_path)
                return
            except OSError:
                time.sleep(0.05)

    def _frames_for_status(self, p) -> tuple[int, int]:
        if self.split_active:
            return self.capture_dup() or (0, 0)
        return int(p.get("frame", 0) or 0), int(p.get("dup_frames", 0) or 0)

    # ---- control ----------------------------------------------------------------------------
    def refresh_control_from_repo(self):
        if not self.a.control_gh or time.time() - self._gh_t < self.a.control_gh_seconds:
            return
        self._gh_t = time.time()
        repo_path, ref = self.a.control_gh.split("@") if "@" in self.a.control_gh else (self.a.control_gh, "")
        repo, path = repo_path.split(":", 1)
        url = f"repos/{repo}/contents/{path}" + (f"?ref={ref}" if ref else "")
        try:
            out = subprocess.run(["gh", "api", url, "--jq", ".content"], capture_output=True, text=True, timeout=30)
            if out.returncode == 0 and out.stdout.strip():
                txt = base64.b64decode(out.stdout.strip()).decode()
                json.loads(txt)
                if self.control_path and (not self.control_path.exists() or self.control_path.read_text() != txt):
                    self.control_path.write_text(txt)
        except Exception as e:  # noqa: BLE001
            self.event("control_fetch_error", error=self.redact(str(e))[:200])

    def read_control(self) -> bool:
        """True when the control asks for a (re)connection with new settings."""
        if not self.control_path or not self.control_path.exists():
            return False
        raw = self.control_path.read_text()
        if raw == self.control_raw:
            return False
        try:
            c = json.loads(raw)
            new = StreamSettings.from_control(c, StreamSettings(audio=self.a.audio))
        except Exception as e:  # noqa: BLE001
            self.event("control_rejected", error=str(e)[:200])
            self.control_raw = raw
            return False
        first = self.control_raw is None
        changed = (c.get("reconnect") != self.control.get("reconnect")) or new.__dict__ != self.settings.__dict__ \
            or c.get("enabled", True) != self.control.get("enabled", True) \
            or c.get("supervisor_rev") != self.control.get("supervisor_rev")
        if not first and c.get("supervisor_rev") != self.control.get("supervisor_rev"):
            self.update_requested = True
        if self.forced_silent and c.get("audio") == self.control.get("audio"):
            new.audio = "silent"
        self.control, self.control_raw, self.settings = c, raw, new
        if not first and changed:
            self.event("control_change", reconnect=c.get("reconnect"), enabled=c.get("enabled", True),
                       settings=new.__dict__)
            return True
        return False

    # ---- self update: new stream code without touching the game or training ------------------
    UPDATE_FILES = ("scripts/stream_supervisor.py", "cuneural/stream.py")

    def self_update(self) -> bool:
        """Fetch only the stream files from the control's branch, check they compile, restart this
        process with them (same arguments). Anything fails -> keep running the current code."""
        if not self.a.control_gh:
            return False
        repo_path, ref = self.a.control_gh.split("@") if "@" in self.a.control_gh else (self.a.control_gh, "")
        repo = repo_path.split(":", 1)[0]
        root = Path(__file__).resolve().parents[1]
        new = {}
        try:
            for f in self.UPDATE_FILES:
                url = f"repos/{repo}/contents/{f}" + (f"?ref={ref}" if ref else "")
                out = subprocess.run(["gh", "api", url, "--jq", ".content"], capture_output=True, text=True, timeout=60)
                if out.returncode != 0 or not out.stdout.strip():
                    raise RuntimeError(f"fetch failed for {f}")
                txt = base64.b64decode(out.stdout.strip()).decode()
                compile(txt, f, "exec")
                new[f] = txt
        except Exception as e:  # noqa: BLE001
            self.event("self_update_failed", error=self.redact(str(e))[:200])
            return False
        for f, txt in new.items():
            (root / f).write_text(txt, encoding="utf-8", newline="\n")
        self.event("self_update", files=list(new), launches=self.launches, faults=self.faults)
        self.write_status("updating")
        sys.stdout.flush()
        # exit and let the keeper loop (play workflow) start the new code. Not os.execv: on Windows it
        # does not quote arguments with spaces (the audio device name), and the restarted supervisor
        # never came back (play 47881117216, status stuck at "updating").
        raise SystemExit(EXIT_UPDATED)

    # ---- ffmpeg -----------------------------------------------------------------------------
    def use_split(self) -> bool:
        return self.a.split != "off" and self.settings.audio == "game" and bool(self.a.audio_device)

    @staticmethod
    def free_port() -> int:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as so:
            so.bind(("127.0.0.1", 0))
            return so.getsockname()[1]

    def launch(self):
        self.prog, self.prog_t = {}, time.time()
        self.stderr.clear()
        self.split_active = self.use_split()
        if self.split_active:
            try:
                self.cap_progress.unlink(missing_ok=True)
            except OSError:
                pass
            cap, args = split_args(self.a.video, self.a.audio_device, self.settings, self.dest,
                                   self.free_port(), str(self.cap_progress))
            self.cap = subprocess.Popen(cap, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE, text=True, bufsize=1)
            threading.Thread(target=self._read_stderr, args=(self.cap,), daemon=True).start()
            time.sleep(1.5)
        else:
            args = ffmpeg_args(self.a.video, self.a.audio_device or None, self.settings, self.dest)
        self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, bufsize=1)
        self.launches += 1
        self.connected_at = None
        self.event("launch", n=self.launches, pid=self.proc.pid, settings=self.settings.__dict__,
                   dest=self.redact(self.dest), split=self.split_active,
                   capture_pid=self.cap.pid if self.cap else None)
        self.write_status("connecting")
        threading.Thread(target=self._read_progress, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self.proc,), daemon=True).start()

    def _read_progress(self, proc):
        cur = {}
        for line in proc.stdout:
            if "=" not in line:
                continue
            k, v = line.strip().split("=", 1)
            cur[k] = v.strip()
            if k == "progress":
                self.prog = dict(cur, _t=time.time())
                self.prog_t = time.time()

    def _read_stderr(self, proc):
        for line in proc.stderr:
            self.stderr.append(self.redact(line.rstrip())[:300])

    def capture_dup(self):
        """Split mode: frames and duplicates of the capture process (the mux only copies video)."""
        try:
            txt = self.cap_progress.read_text(errors="replace")
        except OSError:
            return None
        cur = {}
        for line in txt.splitlines()[-40:]:
            if "=" in line:
                k, v = line.split("=", 1)
                cur[k.strip()] = v.strip()
        try:
            return int(cur.get("frame", 0) or 0), int(cur.get("dup_frames", 0) or 0)
        except ValueError:
            return None

    def stop_ffmpeg(self):
        self._stop(self.proc)
        self.proc = None
        self._stop(self.cap)
        self.cap = None

    def _stop(self, p):
        # stop ffmpeg's children first (a Chocolatey shim runs the real ffmpeg as a child; an orphan
        # would keep pushing to the same key)
        if p:
            try:
                import psutil
                for c in psutil.Process(p.pid).children(recursive=True):
                    try:
                        c.kill()
                    except psutil.NoSuchProcess:
                        pass
            except Exception:  # noqa: BLE001
                pass
        if p and p.poll() is None:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(5)

    # ---- watchdog ---------------------------------------------------------------------------
    def check(self, hist) -> str | None:
        p = self.proc
        now = time.time()
        if p.poll() is not None:
            return "exit"
        if self.cap is not None and self.cap.poll() is not None:
            return "capture_exit"
        if not self.prog:
            return "startup" if now - self.prog_t > self.a.startup_timeout else None
        frame = int(self.prog.get("frame", 0) or 0)
        size = int(self.prog.get("total_size", 0) or 0)
        sp = self.prog.get("speed", "") or ""
        try:
            speed = float(sp.rstrip("x")) if sp not in ("", "N/A") else None
        except ValueError:
            speed = None
        dup = int(self.prog.get("dup_frames", 0) or 0)
        if self.split_active:
            # the mux copies video and reports no frame count: frames and duplicates come from the
            # capture process; the mux's total_size still shows data leaving (data_stall)
            cd = self.capture_dup()
            frame, dup = cd if cd else (0, 0)
        hist.append((now, frame, size, speed, dup))
        while hist and now - hist[0][0] > self.a.stall_seconds:
            hist.popleft()
        if now - self.prog_t > self.a.stall_seconds:
            return "frame_stall"          # no progress report at all (ffmpeg hung)
        if len(hist) >= 2 and now - hist[0][0] >= self.a.stall_seconds - 1.5:
            if hist[-1][1] <= hist[0][1]:
                return "frame_stall"
            if hist[-1][2] <= hist[0][2]:
                return "data_stall"
            sps = [h[3] for h in hist if h[3] is not None]
            if sps and max(sps) < 0.8:
                return "slow"
            df, dd = hist[-1][1] - hist[0][1], hist[-1][4] - hist[0][4]
            if df > 0 and dd / df > self.a.dup_ratio:
                return "dup_flood"
        if self.connected_at is None and frame > 0 and size > 0:
            self.connected_at = now
            self.event("connected", frame=frame, bytes=size)
        if self.connected_at and now - self.connected_at > self.a.stable_seconds and self.fail_n:
            self.fail_n = 0
            self.event("stable", seconds=self.a.stable_seconds)
        return None

    def backoff(self) -> float:
        b = min(self.a.backoff_cap, self.a.backoff_base * (2 ** self.fail_n))
        return b * (1 + random.uniform(0, 0.2))

    def sleep_interruptible(self, seconds):
        end = time.time() + seconds
        while time.time() < end and not self.stop_path.exists():
            self.refresh_control_from_repo()
            if self.read_control():
                return True
            time.sleep(0.5)
        return False

    def run(self):
        if not self.dest:
            self.event("no_destination", hint=f"set {self.a.key_env} or --url")
            return 2
        self.refresh_control_from_repo()   # the branch's control first, so a restart does not see a stale change
        self.read_control()
        hist = deque()
        status_t = 0.0
        while not self.stop_path.exists():
            if self.control.get("enabled", True) is False:
                self.write_status("disabled")
                self.sleep_interruptible(5)
                continue
            if self.proc is None:
                self.launch()
                hist.clear()
            time.sleep(1.0)
            self.refresh_control_from_repo()
            if self.read_control():
                self.stop_ffmpeg()
                self.fail_n = 0
                if self.update_requested:
                    self.update_requested = False
                    self.self_update()
                continue
            if self.forced_silent and time.time() > self.silent_until and self.connected_at \
                    and self.control.get("audio", "game") != "silent":
                self.forced_silent = False
                self.settings.audio = "game"
                self.faults.pop("dup_flood", None)
                self.event("audio_restore", audio="game")
                self.stop_ffmpeg()
                continue
            fault = self.check(hist)
            if time.time() - status_t > 1:
                self.write_status("connected" if self.connected_at else "connecting")
                status_t = time.time()
            if fault is None:
                continue
            code = self.proc.poll()
            self.stop_ffmpeg()
            tail = "\n".join(list(self.stderr)[-6:])
            why = classify(tail) if fault == "exit" else None
            name = f"connect_{why}" if why and not self.connected_at else (f"{fault}_{why}" if why else fault)
            self.faults[name] = self.faults.get(name, 0) + 1
            self.last_fault = {"t": round(time.time(), 1), "fault": name, "exit_code": code,
                               "stderr_tail": tail[-400:]}
            wait = self.backoff()
            self.event("fault", fault=name, exit_code=code, backoff_s=round(wait, 1), n=self.fail_n,
                       stderr_tail=tail[-400:])
            self.fail_n += 1
            if name == "dup_flood" and self.faults[name] >= 2 and self.settings.audio == "game" and self.a.audio_device:
                # temporary: game sound comes back after silent_s, doubling (cap 1 h) if it fails again
                self.settings.audio = "silent"
                self.forced_silent = True
                self.silent_until = time.time() + self.silent_s
                self.event("audio_fallback", reason="screen capture starved with game sound", audio="silent",
                           retry_in_s=round(self.silent_s))
                self.silent_s = min(3600.0, self.silent_s * 2)
            self.write_status("backoff")
            self.sleep_interruptible(wait)
        self.stop_ffmpeg()
        self.write_status("stopped")
        self.event("stopped", launches=self.launches, faults=self.faults)
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="desktop", choices=["desktop", "test"])
    ap.add_argument("--audio-device", default="", help="dshow capture device for game sound ('' = silent)")
    ap.add_argument("--audio", default="game", choices=["game", "silent"])
    ap.add_argument("--key-env", default="YT_STREAM_KEY")
    ap.add_argument("--url-template", default=YOUTUBE_RTMPS)
    ap.add_argument("--url", default="", help="explicit destination (tests: a local rtmp:// sink)")
    ap.add_argument("--control", default="", help="local stream-control JSON")
    ap.add_argument("--control-gh", default="", help="owner/repo:path@ref, refreshed into --control with gh")
    ap.add_argument("--control-gh-seconds", type=float, default=60)
    ap.add_argument("--status", default="stream_status.json")
    ap.add_argument("--events", default="stream_events.jsonl")
    ap.add_argument("--stop-file", default="stream.stop")
    ap.add_argument("--startup-timeout", type=float, default=25)
    ap.add_argument("--stall-seconds", type=float, default=15)
    ap.add_argument("--stable-seconds", type=float, default=60)
    ap.add_argument("--backoff-base", type=float, default=2)
    ap.add_argument("--backoff-cap", type=float, default=120)
    ap.add_argument("--split", default="auto", choices=["auto", "off"],
                    help="auto: with game sound, capture the screen in its own ffmpeg and add sound in the mux")
    ap.add_argument("--audio-retry", type=float, default=600,
                    help="after a forced silent fallback, try game sound again after this many seconds (doubles)")
    ap.add_argument("--dup-ratio", type=float, default=0.5, help="dup_flood above this duplicated-frame share")
    return Supervisor(ap.parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
