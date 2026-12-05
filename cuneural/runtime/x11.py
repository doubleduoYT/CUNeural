"""X11 window discovery, frame capture and XTEST input (python-xlib).

Capture reads the window's rectangle from the root window (XGetImage), which
also works for Wine/Unity windows that do not expose their own pixmaps.
Input goes through XTEST. :class:`InputController` tracks every key and button
it presses and :meth:`InputController.release_all` releases them; use it in a
``finally`` block or as a context manager so a crash never leaves keys held.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from Xlib import X, XK, display as xdisplay, error as xerror  # noqa: F401
from Xlib.ext import xtest


class WindowLost(RuntimeError):
    """The game window disappeared or became unreadable."""


@dataclass(frozen=True)
class WindowInfo:
    id: int
    name: str
    pid: Optional[int]
    x: int
    y: int
    width: int
    height: int


class X11Session:
    def __init__(self, display_name: str):
        self.display_name = display_name
        self.d = xdisplay.Display(display_name)
        self.root = self.d.screen().root
        self._pid_atom = self.d.intern_atom("_NET_WM_PID")
        self._name_atom = self.d.intern_atom("_NET_WM_NAME")
        self._utf8 = self.d.intern_atom("UTF8_STRING")
        if not self.d.has_extension("XTEST"):
            raise RuntimeError("X server has no XTEST extension")

    def close(self) -> None:
        try:
            self.d.close()
        except Exception:
            pass

    # -- windows ------------------------------------------------------------
    def _name(self, w) -> str:
        try:
            p = w.get_full_property(self._name_atom, self._utf8)
            if p and p.value:
                v = p.value
                return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
            n = w.get_wm_name()
            return n.decode("latin-1") if isinstance(n, bytes) else (n or "")
        except xerror.XError:
            return ""

    def _pid(self, w) -> Optional[int]:
        try:
            p = w.get_full_property(self._pid_atom, X.AnyPropertyType)
            return int(p.value[0]) if p and len(p.value) else None
        except xerror.XError:
            return None

    def _walk(self, w):
        try:
            children = w.query_tree().children
        except xerror.XError:
            return
        for c in children:
            yield c
            yield from self._walk(c)

    def list_windows(self) -> list[WindowInfo]:
        out = []
        for w in self._walk(self.root):
            try:
                attrs = w.get_attributes()
                if attrs.map_state != X.IsViewable:
                    continue
                g = w.get_geometry()
                if g.width < 32 or g.height < 32:
                    continue
                t = w.translate_coords(self.root, 0, 0)
                out.append(WindowInfo(w.id, self._name(w), self._pid(w), -t.x, -t.y, g.width, g.height))
            except xerror.XError:
                continue
        return out

    def find_window(self, name_regex: Optional[str] = None, pid: Optional[int] = None,
                    timeout: float = 60.0, poll: float = 0.25,
                    exclude_regex: Optional[str] = None) -> WindowInfo:
        """Wait for a viewable window whose name matches and/or whose _NET_WM_PID equals pid.

        If several match, the largest wins (Unity/Wine may create helper windows).
        """
        if name_regex is None and pid is None:
            raise ValueError("give name_regex and/or pid")
        rx = re.compile(name_regex) if name_regex else None
        ex = re.compile(exclude_regex) if exclude_regex else None
        deadline = time.monotonic() + timeout
        while True:
            matches = [w for w in self.list_windows()
                       if (rx is None or rx.search(w.name)) and (pid is None or w.pid == pid)
                       and not (ex and ex.search(w.name))]
            if matches:
                return max(matches, key=lambda w: w.width * w.height)
            if time.monotonic() > deadline:
                names = sorted({w.name for w in self.list_windows() if w.name})[:10]
                raise TimeoutError(f"no window matching name={name_regex!r} pid={pid} "
                                   f"within {timeout}s; visible: {names}")
            time.sleep(poll)

    def refresh(self, win: WindowInfo) -> WindowInfo:
        """Re-read geometry; raises WindowLost if the window is gone/unmapped."""
        try:
            w = self.d.create_resource_object("window", win.id)
            attrs = w.get_attributes()
            if attrs.map_state != X.IsViewable:
                raise WindowLost(f"window {win.id:#x} is no longer viewable")
            g = w.get_geometry()
            t = w.translate_coords(self.root, 0, 0)
            return WindowInfo(win.id, win.name, win.pid, -t.x, -t.y, g.width, g.height)
        except (xerror.BadWindow, xerror.BadDrawable) as e:
            raise WindowLost(f"window {win.id:#x} disappeared") from e

    def wm_name(self) -> Optional[str]:
        """Name of the running EWMH window manager, or None."""
        try:
            chk = self.root.get_full_property(self.d.intern_atom("_NET_SUPPORTING_WM_CHECK"), X.AnyPropertyType)
            if not chk or not len(chk.value):
                return None
            return self._name(self.d.create_resource_object("window", int(chk.value[0]))) or "unknown"
        except xerror.XError:
            return None

    def focus(self, win: WindowInfo) -> None:
        """Activate the window: via the WM (_NET_ACTIVE_WINDOW) if one runs, plus X input focus.

        Without a WM, _NET_ACTIVE_WINDOW is unavailable (measured) and Wine apps
        may never receive WM_ACTIVATE.
        """
        from Xlib.protocol import event as xevent
        try:
            w = self.d.create_resource_object("window", win.id)
            if self.wm_name():
                atom = self.d.intern_atom("_NET_ACTIVE_WINDOW")
                ev = xevent.ClientMessage(window=w, client_type=atom, data=(32, [2, X.CurrentTime, 0, 0, 0]))
                self.root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
                self.d.sync()
                time.sleep(0.2)
            w.raise_window()
            w.set_input_focus(X.RevertToParent, X.CurrentTime)
            self.d.sync()
        except (xerror.BadWindow, xerror.BadMatch) as e:
            raise WindowLost(f"cannot focus window {win.id:#x}") from e

    # -- capture ------------------------------------------------------------
    def capture(self, win: WindowInfo, region: Optional[tuple[int, int, int, int]] = None) -> np.ndarray:
        """Return an RGB uint8 array (H, W, 3) of the window (or a sub-region x,y,w,h)."""
        x, y, w, h = (0, 0, win.width, win.height) if region is None else region
        sw, sh = self.d.screen().width_in_pixels, self.d.screen().height_in_pixels
        ax, ay = max(0, win.x + x), max(0, win.y + y)
        w, h = min(w, sw - ax), min(h, sh - ay)
        if w <= 0 or h <= 0:
            raise WindowLost("window is outside the screen")
        try:
            img = self.root.get_image(ax, ay, w, h, X.ZPixmap, 0xFFFFFFFF)
        except xerror.XError as e:
            raise WindowLost(f"capture failed: {e}") from e
        depth = self.d.screen().root_depth
        if depth not in (24, 32):
            raise RuntimeError(f"unsupported X depth {depth}")
        buf = np.frombuffer(img.data, dtype=np.uint8)
        stride = len(img.data) // h
        arr = buf.reshape(h, stride)[:, : w * 4].reshape(h, w, 4)
        return arr[:, :, [2, 1, 0]].copy()  # BGRX -> RGB

    def active_window(self) -> Optional[int]:
        try:
            p = self.root.get_full_property(self.d.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
            return int(p.value[0]) if p and len(p.value) else None
        except xerror.XError:
            return None

    def screen_size(self) -> tuple[int, int]:
        s = self.d.screen()
        return s.width_in_pixels, s.height_in_pixels


_KEY_ALIASES = {
    "space": "space", "enter": "Return", "return": "Return", "esc": "Escape", "escape": "Escape",
    "tab": "Tab", "shift": "Shift_L", "ctrl": "Control_L", "control": "Control_L", "alt": "Alt_L",
    "up": "Up", "down": "Down", "left": "Left", "right": "Right", "backspace": "BackSpace",
}
MOUSE_BUTTONS = {"mouse_left": 1, "mouse_middle": 2, "mouse_right": 3,
                 "wheel_up": 4, "wheel_down": 5}


class InputController:
    """XTEST keyboard/mouse with tracked held state and guaranteed release."""

    def __init__(self, session: X11Session):
        self.s = session
        self.held_keys: set[int] = set()
        self.held_buttons: set[int] = set()
        self.events_sent = 0

    def keycode(self, key: str) -> int:
        name = _KEY_ALIASES.get(key.lower(), key)
        sym = XK.string_to_keysym(name)
        if sym == 0 and len(name) == 1:
            sym = XK.string_to_keysym(name.lower())
        if sym == 0:
            raise ValueError(f"unknown key {key!r}")
        code = self.s.d.keysym_to_keycode(sym)
        if code == 0:
            raise ValueError(f"key {key!r} has no keycode on this X server")
        return code

    def _fake(self, ev, detail, x=0, y=0):
        xtest.fake_input(self.s.d, ev, detail, root=self.s.root, x=x, y=y)
        self.events_sent += 1

    def press(self, keys: Iterable[str]) -> None:
        for k in keys:
            if k in MOUSE_BUTTONS:
                b = MOUSE_BUTTONS[k]
                if b not in self.held_buttons:
                    self._fake(X.ButtonPress, b)
                    self.held_buttons.add(b)
                continue
            code = self.keycode(k)
            if code not in self.held_keys:
                self._fake(X.KeyPress, code)
                self.held_keys.add(code)
        self.s.d.sync()

    def release(self, keys: Iterable[str]) -> None:
        for k in keys:
            if k in MOUSE_BUTTONS:
                b = MOUSE_BUTTONS[k]
                if b in self.held_buttons:
                    self._fake(X.ButtonRelease, b)
                    self.held_buttons.discard(b)
                continue
            code = self.keycode(k)
            if code in self.held_keys:
                self._fake(X.KeyRelease, code)
                self.held_keys.discard(code)
        self.s.d.sync()

    def set_held(self, keys: Iterable[str]) -> None:
        """Make exactly ``keys`` held: release others, press missing."""
        want = list(keys)
        want_codes = {self.keycode(k) for k in want if k not in MOUSE_BUTTONS}
        want_btns = {MOUSE_BUTTONS[k] for k in want if k in MOUSE_BUTTONS}
        for code in list(self.held_keys - want_codes):
            self._fake(X.KeyRelease, code)
            self.held_keys.discard(code)
        for b in list(self.held_buttons - want_btns):
            self._fake(X.ButtonRelease, b)
            self.held_buttons.discard(b)
        self.press(want)

    def tap(self, keys: Iterable[str], hold_s: float = 0.05) -> None:
        keys = list(keys)
        try:
            self.press(keys)
            time.sleep(hold_s)
        finally:
            self.release(keys)

    def move_mouse(self, win: WindowInfo, x: int, y: int) -> None:
        """Move pointer to window-relative coordinates (clamped to the window)."""
        x = int(min(max(0, x), win.width - 1))
        y = int(min(max(0, y), win.height - 1))
        self._fake(X.MotionNotify, False, x=win.x + x, y=win.y + y)
        self.s.d.sync()

    def click(self, win: WindowInfo, x: int, y: int, button: str = "mouse_left", hold_s: float = 0.08) -> None:
        """Move to window-relative (x, y) and click; the button is always released."""
        self.move_mouse(win, x, y)
        time.sleep(0.05)
        try:
            self.press([button])
            time.sleep(hold_s)
        finally:
            self.release([button])

    def release_all(self) -> None:
        try:
            for code in list(self.held_keys):
                self._fake(X.KeyRelease, code)
            for b in list(self.held_buttons):
                self._fake(X.ButtonRelease, b)
            self.s.d.sync()
        finally:
            self.held_keys.clear()
            self.held_buttons.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release_all()
