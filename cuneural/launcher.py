"""CUNeural Windows launcher (tkinter, standard library only).

Starts ``scripts/run_survival.py`` as a child process and shows its JSON status
lines: current action, reward components, an episode-return graph, checkpoints
and errors. Pause/Resume/Stop go to the child's stdin; Emergency stop kills the
child and releases every key and mouse button. The child also listens for Pause/Break and Ctrl+Shift+X.

Run:  python -m cuneural.launcher
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .launch_cmd import build_command

from .launch_cmd import ROOT
SETTINGS = Path.home() / ".cuneural_launcher.json"
DEFAULT_EXE = r"C:\Users\goode\Downloads\CasualtiesUnknown_v1.0.1\Casualties Unknown\CasualtiesUnknown.exe"


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CUNeural launcher")
        self.geometry("980x680")
        self.proc = None
        self.lines: queue.Queue = queue.Queue()
        self.returns: list = []
        self.ep_return = 0.0
        s = self._load()
        self.v = {k: tk.StringVar(value=str(s.get(k, d))) for k, d in {
            "game": DEFAULT_EXE, "config": str(ROOT / "configs" / "mock-survival.json"), "model": "",
            "mode": "train", "algo": "maskable", "device": "auto", "steps": "20000", "seconds": "0",
            "run_dir": str(ROOT / "runs" / "survival_live"), "width": "1024", "height": "768"}.items()}
        self.resume = tk.BooleanVar(value=bool(s.get("resume", False)))
        self.auto_restart = tk.BooleanVar(value=bool(s.get("auto_restart", True)))
        self._layout()
        self.after(100, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._close)

    # -- settings -----------------------------------------------------------------
    def _load(self):
        try:
            return json.loads(SETTINGS.read_text())
        except Exception:  # noqa: BLE001
            return {}

    def _settings(self):
        d = {k: v.get() for k, v in self.v.items()}
        d["resume"] = self.resume.get()
        d["auto_restart"] = self.auto_restart.get()
        return d

    # -- layout -------------------------------------------------------------------
    def _layout(self):
        f = ttk.Frame(self, padding=6)
        f.pack(fill="x")
        row = 0

        def file_row(label, key, kind):
            nonlocal row
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(f, textvariable=self.v[key], width=95).grid(row=row, column=1, columnspan=6, sticky="we")
            ttk.Button(f, text="...", width=3, command=lambda: self._browse(key, kind)).grid(row=row, column=7)
            row += 1

        file_row("Game exe (research copy)", "game", [("exe", "*.exe")])
        file_row("Config", "config", [("json", "*.json")])
        file_row("Model checkpoint", "model", [("zip", "*.zip")])
        for col, (label, key, values) in enumerate((("Mode", "mode", ("train", "play")),
                                                    ("Algorithm", "algo", ("maskable", "recurrent_dynmask", "recurrent_masked", "recurrent", "ppo")),
                                                    ("Device", "device", ("auto", "cuda", "cpu")))):
            ttk.Label(f, text=label).grid(row=row, column=col * 2, sticky="e")
            ttk.Combobox(f, textvariable=self.v[key], values=values, width=10, state="readonly").grid(
                row=row, column=col * 2 + 1, sticky="w")
        ttk.Checkbutton(f, text="Resume from checkpoint", variable=self.resume).grid(row=row, column=6)
        row += 1
        for col, (label, key) in enumerate((("Steps", "steps"), ("Time limit s (0=none)", "seconds"),
                                            ("Width", "width"), ("Height", "height"))):
            ttk.Label(f, text=label).grid(row=row, column=col * 2, sticky="e")
            ttk.Entry(f, textvariable=self.v[key], width=10).grid(row=row, column=col * 2 + 1, sticky="w")
        row += 1
        ttk.Checkbutton(f, text="Auto-restart the game after death / lost player / trapped (play and train)",
                        variable=self.auto_restart).grid(row=row, column=0, columnspan=6, sticky="w")
        row += 1
        b = ttk.Frame(self, padding=6)
        b.pack(fill="x")
        self.btn_start = ttk.Button(b, text="Start", command=self.start)
        self.btn_start.pack(side="left")
        ttk.Button(b, text="Pause", command=lambda: self._send("pause")).pack(side="left")
        ttk.Button(b, text="Resume", command=lambda: self._send("resume")).pack(side="left")
        ttk.Button(b, text="Stop", command=lambda: self._send("stop")).pack(side="left")
        tk.Button(b, text="EMERGENCY STOP (Pause / Ctrl+Shift+X)", bg="#c62828", fg="white", command=self.emergency).pack(side="left", padx=12)
        ttk.Button(b, text="Open run folder", command=self._open_run).pack(side="right")
        self.status = tk.StringVar(value="idle")
        ttk.Label(self, textvariable=self.status, padding=(6, 0)).pack(fill="x")
        mid = ttk.Frame(self, padding=6)
        mid.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(mid, width=460, height=220, bg="white")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.comp = tk.Text(mid, width=50, height=14)
        self.comp.grid(row=0, column=1, sticky="nsew")
        self.ckpts = tk.Listbox(mid, height=6)
        self.ckpts.grid(row=1, column=0, sticky="nsew")
        self.ckpts.bind("<Double-Button-1>", self._use_ckpt)
        self.log = tk.Text(mid, height=10)
        self.log.grid(row=1, column=1, sticky="nsew")
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)
        mid.rowconfigure(1, weight=1)
        self.bind_all("<Pause>", lambda e: self.emergency())
        self.bind_all("<Control-Shift-X>", lambda e: self.emergency())

    def _browse(self, key, kind):
        p = filedialog.askopenfilename(filetypes=kind)
        if p:
            self.v[key].set(p)

    def _open_run(self):
        p = Path(self.v["run_dir"].get())
        p.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            import os
            os.startfile(p)  # noqa: S606

    def _use_ckpt(self, _):
        sel = self.ckpts.curselection()
        if sel:
            self.v["model"].set(self.ckpts.get(sel[0]))
            self.resume.set(True)

    # -- process ------------------------------------------------------------------
    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        s = self._settings()
        try:
            cmd = build_command(s)
        except ValueError as e:
            messagebox.showerror("CUNeural", str(e))
            return
        SETTINGS.write_text(json.dumps(s, indent=2))
        Path(s["run_dir"]).mkdir(parents=True, exist_ok=True)
        (Path(s["run_dir"]) / "STOP").unlink(missing_ok=True)
        self.returns.clear()
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.status.set("running: " + " ".join(cmd[2:]))

    def _reader(self, proc):
        for line in proc.stdout:
            self.lines.put(line)
        self.lines.put(json.dumps({"event": "exit", "code": proc.wait()}))

    def _send(self, cmd):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(cmd + "\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def emergency(self):
        (Path(self.v["run_dir"].get()) / "STOP").parent.mkdir(parents=True, exist_ok=True)
        (Path(self.v["run_dir"].get()) / "STOP").write_text("stop")
        if self.proc and self.proc.poll() is None:
            if sys.platform == "win32":   # kill the whole tree: the runner and the game it launched
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.proc.kill()
        if sys.platform == "win32":
            try:
                import pyautogui
                for b in ("left", "right", "middle"):
                    pyautogui.mouseUp(button=b, _pause=False)
                for k in ("a", "d", "w", "s", "space", "tab", "e", "f", "q", "r", "c", "esc"):
                    pyautogui.keyUp(k, _pause=False)
            except Exception:  # noqa: BLE001
                pass
        self.status.set("EMERGENCY STOP: process killed, inputs released")

    def _auto_restart(self):
        # an emergency stop during the delay writes STOP: never restart over it
        if not (Path(self.v["run_dir"].get()) / "STOP").exists():
            self.start()

    def _poll(self):
        while not self.lines.empty():
            line = self.lines.get()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                self.log.insert("end", line)
                self.log.see("end")
                continue
            self._handle(ev)
        self.after(100, self._poll)

    def _handle(self, ev):
        kind = ev.get("event")
        if kind == "step":
            self.ep_return += ev.get("reward", 0.0)
            self.comp.delete("1.0", "end")
            self.comp.insert("end", f"step {ev['steps']}  wall {ev.get('wall')}s\naction: {ev.get('action')}\n"
                                    f"reward: {ev.get('reward'):+.3f}\n")
            for k, v in (ev.get("components") or {}).items():
                self.comp.insert("end", f"  {k:10s} {v:+.3f}\n")
            if ev.get("episode"):
                self.returns.append(self.ep_return)
                self.ep_return = 0.0
                self.comp.insert("end", f"episode: {ev['episode']}\n")
                self._plot()
        elif kind == "checkpoint":
            self.ckpts.insert("end", ev["path"])
            self.last_ckpt = ev["path"]
        elif kind == "life_end":
            self.log.insert("end", json.dumps(ev) + "\n")
            self.log.see("end")
        elif kind == "restart":
            # the expedition got trapped: run_survival saved a checkpoint and exits; relaunch the
            # game (fresh expedition) and resume from that checkpoint unless the user stopped
            self.log.insert("end", json.dumps(ev) + "\n")
            self.pending_restart = True
        elif kind == "exit" and getattr(self, "pending_restart", False):
            self.pending_restart = False
            stopped = (Path(self.v["run_dir"].get()) / "STOP").exists()
            train = self.v["mode"].get() == "train"
            if ev.get("code") == 3 and not stopped and self.auto_restart.get() and \
                    (not train or getattr(self, "last_ckpt", None)):
                if train:
                    self.v["model"].set(self.last_ckpt)
                    self.resume.set(True)
                self.lives = getattr(self, "lives", 0) + 1
                self.status.set(f"life {self.lives} ended: restarting the game")
                self.after(3000, self._auto_restart)
            else:
                self.status.set(f"exit: {ev.get('code')}")
        elif kind in ("error", "warning", "emergency_stop", "start", "done", "exit"):
            self.log.insert("end", json.dumps(ev) + "\n")
            self.log.see("end")
            if kind in ("done", "exit", "error"):
                self.status.set(f"{kind}: {ev.get('message', ev.get('code', ''))}")

    def _plot(self):
        c = self.canvas
        c.delete("all")
        w, h = int(c["width"]), int(c["height"])
        ys = self.returns[-100:]
        if len(ys) < 2:
            return
        lo, hi = min(ys), max(ys)
        span = (hi - lo) or 1.0
        pts = []
        for i, y in enumerate(ys):
            pts += [10 + i * (w - 20) / (len(ys) - 1), h - 15 - (y - lo) / span * (h - 30)]
        c.create_line(*pts, fill="#1565c0", width=2)
        c.create_text(10, 8, anchor="w", text=f"episode return (last {len(ys)}): {ys[-1]:+.2f}  [{lo:+.2f}, {hi:+.2f}]")

    def _close(self):
        if self.proc and self.proc.poll() is None:
            self._send("stop")
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.emergency()
        self.destroy()


def main():
    Launcher().mainloop()


if __name__ == "__main__":
    main()
