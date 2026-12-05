"""Xvfb virtual display lifecycle."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional


class DisplayError(RuntimeError):
    pass


def _display_free(n: int) -> bool:
    return not Path(f"/tmp/.X{n}-lock").exists() and not Path(f"/tmp/.X11-unix/X{n}").exists()


class VirtualDisplay:
    """Start Xvfb on a free display number; stop it on exit.

    ``with VirtualDisplay(1280, 720) as d: env["DISPLAY"] = d.name``
    """

    def __init__(self, width: int = 1280, height: int = 720, depth: int = 24,
                 display: Optional[int] = None, start_timeout: float = 15.0,
                 window_manager: Optional[str] = None):
        if not shutil.which("Xvfb"):
            raise DisplayError("Xvfb not found (apt-get install xvfb)")
        self.width, self.height, self.depth = width, height, depth
        self.requested = display
        self.start_timeout = start_timeout
        self.number: Optional[int] = None
        self._proc: Optional[subprocess.Popen] = None
        # A WM gives Wine/Unity real activation (WM_TAKE_FOCUS / _NET_ACTIVE_WINDOW).
        # Without one, Unity can stay unfocused and pause its player loop.
        self.window_manager = window_manager
        self._wm: Optional[subprocess.Popen] = None

    @property
    def name(self) -> str:
        if self.number is None:
            raise DisplayError("display not started")
        return f":{self.number}"

    def start(self) -> "VirtualDisplay":
        candidates = [self.requested] if self.requested is not None else range(90, 200)
        for n in candidates:
            if not _display_free(n):
                continue
            proc = subprocess.Popen(
                ["Xvfb", f":{n}", "-screen", "0", f"{self.width}x{self.height}x{self.depth}",
                 "-nolisten", "tcp", "-noreset"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            deadline = time.monotonic() + self.start_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break  # lost a race for this number; try the next one
                if Path(f"/tmp/.X11-unix/X{n}").exists() and self._can_connect(n):
                    self._proc, self.number = proc, n
                    if self.window_manager:
                        self._start_wm()
                    return self
                time.sleep(0.1)
            err = b""
            if proc.poll() is None:
                proc.kill()
            try:
                _, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            if self.requested is not None:
                raise DisplayError(f"Xvfb :{n} failed to start: {err.decode(errors='replace')[:300]}")
        raise DisplayError("no free X display number found")

    def _start_wm(self) -> None:
        wm = self.window_manager
        if not shutil.which(wm):
            self.stop()
            raise DisplayError(f"window manager {wm!r} not installed")
        env = self.env()
        self._wm = subprocess.Popen([wm], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    start_new_session=True)
        # Ready when the WM advertises itself via _NET_SUPPORTING_WM_CHECK.
        from Xlib import display as xdisplay
        d = xdisplay.Display(self.name)
        atom = d.intern_atom("_NET_SUPPORTING_WM_CHECK")
        deadline = time.monotonic() + self.start_timeout
        try:
            while time.monotonic() < deadline:
                if self._wm.poll() is not None:
                    raise DisplayError(f"window manager {wm!r} exited ({self._wm.returncode})")
                if d.screen().root.get_full_property(atom, 0):
                    return
                time.sleep(0.1)
        finally:
            d.close()
        raise DisplayError(f"window manager {wm!r} did not become ready")

    @staticmethod
    def _can_connect(n: int) -> bool:
        try:
            from Xlib import display as xdisplay
            d = xdisplay.Display(f":{n}")
            d.close()
            return True
        except Exception:
            return False

    def stop(self) -> None:
        wm, self._wm = self._wm, None
        if wm is not None and wm.poll() is None:
            wm.terminate()
            try:
                wm.wait(timeout=5)
            except subprocess.TimeoutExpired:
                wm.kill()
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def env(self, base: Optional[dict] = None) -> dict:
        e = dict(os.environ if base is None else base)
        e["DISPLAY"] = self.name
        return e

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
