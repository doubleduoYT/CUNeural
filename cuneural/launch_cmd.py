"""Launcher command line (no GUI imports, so it is testable anywhere)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_command(s: dict) -> list:
    """Pure function (tested): settings -> runner command line."""
    cmd = [sys.executable, str(ROOT / "scripts" / "run_survival.py"),
           "--config", s["config"], "--mode", s["mode"], "--algo", s["algo"], "--device", s["device"],
           "--steps", str(int(s["steps"])), "--seconds", str(int(s["seconds"])), "--run-dir", s["run_dir"],
           "--width", str(int(s["width"])), "--height", str(int(s["height"]))]
    if s.get("resume") and s.get("model"):
        cmd += ["--model", s["model"]]
    elif s["mode"] == "play":
        if not s.get("model"):
            raise ValueError("play mode needs a model checkpoint")
        cmd += ["--model", s["model"]]
    if s["mode"] == "play" and s.get("auto_restart"):
        cmd += ["--long-play"]       # a death / lost player / trapped expedition ends the life; the GUI relaunches
    if s.get("game"):
        cmd += ["--game", s["game"]]
    return cmd
