"""Wine prefix setup and diagnostics.

Measured on Ubuntu 24.04 with Ubuntu's wine 9.0 (GitHub's ubuntu-latest is now
26.04 with wine 10.0, where /usr/lib/wine/ no longer exists): ``wine64`` aborts with
``free(): invalid pointer`` when ``/run/user/<uid>`` does not exist (strace
shows the probe right before the abort). :func:`ensure_runtime_dir` creates it
when possible.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


class WineError(RuntimeError):
    pass


def find_wine() -> Optional[str]:
    for cand in ("wine", "wine64", "/usr/lib/wine/wine64"):
        p = shutil.which(cand) or (cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None)
        if p:
            return p
    return None


WINESERVER_CANDIDATES = (
    "/usr/lib/wine/wineserver64",               # Ubuntu wine 9.x
    "/usr/lib/wine/wineserver",
    "/usr/lib/x86_64-linux-gnu/wine/wineserver",  # Ubuntu wine 10.x (measured on ubuntu-26.04)
    "/usr/libexec/wine/wineserver",
    "/opt/wine-stable/bin/wineserver",          # WineHQ packages
    "/opt/wine-staging/bin/wineserver",
)


def find_wineserver() -> Optional[str]:
    """Locate wineserver from a fixed list of known locations.

    Deliberately no recursive filesystem search: a recursive glob over /usr/lib
    hung a GitHub runner for 27 minutes (it follows directory symlinks).
    """
    p = shutil.which("wineserver")
    if p:
        return p
    for cand in WINESERVER_CANDIDATES:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def ensure_runtime_dir() -> dict:
    """Make sure /run/user/<uid> exists (Wine 9.0 workaround). Returns a report."""
    uid = os.getuid()
    path = Path(f"/run/user/{uid}")
    report = {"path": str(path), "existed": path.is_dir(), "created": False, "error": None}
    if not path.is_dir():
        try:
            path.mkdir(parents=True, mode=0o700, exist_ok=True)
            report["created"] = True
        except OSError as e:
            # Non-root without sudo: try sudo non-interactively (Actions runners allow it).
            res = subprocess.run(["sudo", "-n", "install", "-d", "-m", "700", "-o", str(uid), str(path)],
                                 capture_output=True, text=True) if shutil.which("sudo") else None
            if res is not None and res.returncode == 0:
                report["created"] = True
            else:
                report["error"] = str(e)
    return report


@dataclass
class WinePrefix:
    path: Path
    display: Optional[str] = None
    debug: str = "-all"
    dll_overrides: str = "mscoree,mshtml="  # skip Mono/Gecko installer prompts
    extra_env: dict = field(default_factory=dict)

    def env(self, base: Optional[dict] = None) -> dict:
        e = dict(os.environ if base is None else base)
        e.update({"WINEPREFIX": str(self.path), "WINEDEBUG": self.debug,
                  "WINEDLLOVERRIDES": self.dll_overrides, "WINEARCH": "win64"})
        if self.display:
            e["DISPLAY"] = self.display
        e.update(self.extra_env)
        return e

    def init(self, timeout: float = 300.0) -> float:
        """Create/update the prefix with ``wineboot -i``; returns seconds taken."""
        wine = find_wine()
        if not wine:
            raise WineError("wine not found")
        ensure_runtime_dir()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        try:
            res = subprocess.run([wine, "wineboot", "-i"], env=self.env(), capture_output=True,
                                 text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise WineError(f"wineboot timed out after {timeout}s") from e
        if res.returncode != 0:
            raise WineError(f"wineboot failed ({res.returncode}): {(res.stderr or res.stdout)[-400:]}")
        self.wait_idle(timeout)
        return time.monotonic() - t0

    def wait_idle(self, timeout: float = 120.0) -> None:
        ws = find_wineserver()
        if ws:
            try:
                subprocess.run([ws, "-w"], env=self.env(), timeout=timeout,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                pass

    def kill_command(self) -> list[str]:
        ws = find_wineserver()
        return [ws, "-k"] if ws else ["true"]

    def command(self, exe: str | Path, *args: str) -> list[str]:
        wine = find_wine()
        if not wine:
            raise WineError("wine not found")
        return [wine, str(exe), *args]


def diagnostics(prefix: Optional[WinePrefix] = None) -> dict:
    """Versions and renderer info; never includes paths outside the runner or secrets."""
    out: dict = {"wine": None, "wine_binary": find_wine(), "wineserver": find_wineserver(),
                 "runtime_dir": ensure_runtime_dir()}
    wine = find_wine()
    if wine:
        try:
            out["wine"] = subprocess.run([wine, "--version"], capture_output=True, text=True,
                                         timeout=30).stdout.strip()
        except subprocess.TimeoutExpired:
            out["wine"] = "timeout"
    if shutil.which("glxinfo"):
        env = prefix.env() if prefix else None
        try:
            txt = subprocess.run(["glxinfo", "-B"], capture_output=True, text=True, timeout=30, env=env).stdout
            out["opengl"] = [ln.strip() for ln in txt.splitlines()
                             if "renderer string" in ln or "core profile version" in ln]
        except subprocess.TimeoutExpired:
            out["opengl"] = "timeout"
    return out
