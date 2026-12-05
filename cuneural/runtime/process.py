"""Bounded launch and cleanup of a game process (own process group)."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Optional, Sequence


class ProcessLost(RuntimeError):
    """The game process exited unexpectedly. Never treat this as an in-game death."""


class GameProcess:
    def __init__(self, cmd: Sequence[str], env: Optional[dict] = None, cwd: Optional[str | Path] = None,
                 log_path: Optional[str | Path] = None, extra_cleanup: Sequence[Sequence[str]] = ()):
        self.cmd = list(cmd)
        self.env = env
        self.cwd = str(cwd) if cwd else None
        self.log_path = Path(log_path) if log_path else None
        self.extra_cleanup = [list(c) for c in extra_cleanup]
        self._proc: Optional[subprocess.Popen] = None
        self._log = None
        self.started_at: Optional[float] = None

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc else None

    def start(self) -> "GameProcess":
        if self._proc is not None:
            raise RuntimeError("already started")
        out = subprocess.DEVNULL
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "ab")
            out = self._log
        self._proc = subprocess.Popen(self.cmd, env=self.env, cwd=self.cwd, stdin=subprocess.DEVNULL,
                                      stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        self.started_at = time.monotonic()
        return self

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def returncode(self) -> Optional[int]:
        return None if self._proc is None else self._proc.poll()

    def check(self) -> None:
        if not self.alive():
            raise ProcessLost(f"game process exited (code {self.returncode()})")

    def stop(self, timeout: float = 10.0) -> Optional[int]:
        proc, self._proc = self._proc, None
        rc = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=timeout)
            # Children that escaped the main process but stayed in the group.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            rc = proc.returncode
        for c in self.extra_cleanup:
            try:
                subprocess.run(c, env=self.env, timeout=timeout, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass
        if self._log:
            self._log.close()
            self._log = None
        return rc

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
