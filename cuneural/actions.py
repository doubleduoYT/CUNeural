"""Factorized action space for the survival agent (profile ``cu-actions-v2``).

One MultiDiscrete action with independent heads instead of a giant flat
Discrete:

    move  : none | left | right
    jump  : no | yes
    hold  : how many ticks the keys/buttons stay held (e.g. 1 | 2 | 4)
    aim   : none | cell of a grid centred on the player (relative aiming)
    mouse : none | left_click | left_hold | right_click | right_hold
    key   : none | one UI/interaction key per step

Heads whose effect has not been verified on the real game are disabled by an
action mask, so the policy cannot use them and nobody can claim it learned
them. The executor turns an action into input-sink calls and *always*
releases what it pressed. Coordinates are normalized to the game capture
region (0..1, top-left origin); the sink maps them to the screen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np

PROFILE = "cu-actions-v2"
MOVES = ("none", "left", "right")
MOUSE = ("none", "left_click", "left_hold", "right_click", "right_hold")


class InputSink(Protocol):
    def key_down(self, key: str) -> None: ...
    def key_up(self, key: str) -> None: ...
    def move_to(self, x: float, y: float) -> None: ...   # normalized region coordinates
    def mouse_down(self, button: str) -> None: ...
    def mouse_up(self, button: str) -> None: ...


@dataclass
class ActionConfig:
    hold_ticks: Sequence[int] = (1, 2, 4)
    aim_grid: int = 5                       # odd; cells per side, centred on the player
    aim_span: float = 0.30                  # half-width of the grid, as a fraction of the region width
    aim_span_y: Optional[float] = None      # half-height as a fraction of the region height (default: aim_span)
    keys: Sequence[str] = ("tab", "e", "q", "c", "r", "esc")
    move_keys: dict = field(default_factory=lambda: {"left": "a", "right": "d"})
    jump_key: str = "space"
    # Verification gates: only these sub-actions are enabled (see docs/bridge/signals.md).
    verified_moves: Sequence[str] = ("none", "left", "right")
    verified_jump: bool = False
    verified_mouse: Sequence[str] = ("none",)
    verified_keys: Sequence[str] = ()
    aim_enabled: bool = False
    screen_aim: bool = False
    drag_enabled: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "ActionConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.aim_grid < 1 or self.aim_grid % 2 == 0:
            raise ValueError("aim_grid must be a positive odd number")
        for span in (self.aim_span, self.aim_span if self.aim_span_y is None else self.aim_span_y):
            if not 0 < span <= 0.5:
                raise ValueError("aim spans must be in (0, 0.5]")
        if not self.hold_ticks or min(self.hold_ticks) < 1:
            raise ValueError("hold_ticks must be positive")
        for m in self.verified_mouse:
            if m not in self.mouse_actions:
                raise ValueError(f"unknown mouse action {m}")
        for k in self.verified_keys:
            if k not in self.keys:
                raise ValueError(f"verified key {k} not in keys")
        if self.drag_enabled and not self.screen_aim:
            raise ValueError("drag requires screen aim")
        if any(m != "none" for m in self.verified_mouse) and not self.aim_enabled:
            raise ValueError("mouse buttons need aim_enabled (a verified cursor mapping)")

    @property
    def mouse_actions(self):
        return MOUSE + (("right_drag",) if self.drag_enabled else ())

    @property
    def nvec(self) -> list[int]:
        cells = self.aim_grid ** 2
        return [len(MOVES), 2, len(self.hold_ticks), 1 + cells * (2 if self.screen_aim else 1), len(self.mouse_actions), 1 + len(self.keys)] + ([cells] if self.drag_enabled else [])

    def mask(self) -> np.ndarray:
        """Flat boolean mask over all heads (sb3-contrib MultiDiscrete convention)."""
        parts = [
            [m in self.verified_moves for m in MOVES],
            [True, bool(self.verified_jump)],
            [True] * len(self.hold_ticks),
            [True] + [bool(self.aim_enabled)] * (self.nvec[3]-1),
            [m in self.verified_mouse for m in self.mouse_actions],
            [True] + [k in self.verified_keys for k in self.keys],
        ]
        if self.drag_enabled:
            parts.append([True] * self.aim_grid ** 2)
        return np.array([b for p in parts for b in p], dtype=bool)


@dataclass
class Decoded:
    move: str
    jump: bool
    hold_ticks: int
    aim: Optional[tuple[float, float]]      # offset from the player, normalized region units
    mouse: str
    key: Optional[str]
    screen_target: Optional[tuple[float, float]] = None
    drag_target: Optional[tuple[float, float]] = None

    def name(self) -> str:
        bits = [self.move] + (["jump"] if self.jump else [])
        if self.mouse != "none":
            bits.append(f"{self.mouse}@{self.aim[0]:+.2f},{self.aim[1]:+.2f}" if self.aim else self.mouse)
        if self.screen_target is not None:
            bits.append(f"screen:{self.screen_target[0]:.2f},{self.screen_target[1]:.2f}")
        if self.drag_target is not None:
            bits.append(f"drag_to:{self.drag_target[0]:.2f},{self.drag_target[1]:.2f}")
        if self.key:
            bits.append(f"key:{self.key}")
        return "+".join(bits) + f"x{self.hold_ticks}"


def decode(action: Sequence[int], cfg: ActionConfig) -> Decoded:
    a = [int(v) for v in action]
    if len(a) != len(cfg.nvec) or any(v < 0 or v >= n for v, n in zip(a, cfg.nvec)):
        raise ValueError(f"action {a} outside {cfg.nvec}")
    aim = None
    screen_target = None
    cells = cfg.aim_grid ** 2
    def screen_cell(i):
        r, c = divmod(i, cfg.aim_grid)
        return ((c+.5)/cfg.aim_grid, (r+.5)/cfg.aim_grid)
    if a[3] > cells:
        screen_target = screen_cell(a[3]-cells-1)
    elif a[3] > 0:
        i = a[3] - 1
        g = cfg.aim_grid
        r, c = divmod(i, g)
        half = g // 2
        sx = cfg.aim_span / half if half else 0.0
        sy = (cfg.aim_span if cfg.aim_span_y is None else cfg.aim_span_y) / half if half else 0.0
        aim = ((c - half) * sx, (r - half) * sy)
    mouse = cfg.mouse_actions[a[4]]
    drag_target = screen_cell(a[6]) if cfg.drag_enabled and mouse == "right_drag" else None
    if drag_target is not None and screen_target is None:
        screen_target = (.5, .5)
    return Decoded(MOVES[a[0]], bool(a[1]), cfg.hold_ticks[a[2]], aim, mouse,
                   cfg.keys[a[5] - 1] if a[5] > 0 else None, screen_target, drag_target)


def is_allowed(action: Sequence[int], cfg: ActionConfig) -> bool:
    mask, off = cfg.mask(), 0
    for v, n in zip(action, cfg.nvec):
        if not mask[off + int(v)]:
            return False
        off += n
    return True


class Executor:
    """Runs one decoded action for ``hold_ticks`` ticks and always releases inputs."""

    def __init__(self, sink: InputSink, cfg: ActionConfig, tick_seconds: float, sleep=time.sleep):
        self.sink, self.cfg, self.tick, self.sleep = sink, cfg, tick_seconds, sleep
        self.held_keys: set[str] = set()
        self.held_buttons: set[str] = set()

    def run(self, d: Decoded, player_screen: Optional[Sequence[float]]) -> dict:
        """Returns what was actually executed (masked parts are refused, not silently changed)."""
        if d.screen_target is not None or d.drag_target is not None:
            raise ValueError("Extended screen/drag actions require the game-local background runner")
        executed = {"keys": [], "mouse": "none", "target": None}
        try:
            keys = []
            if d.move != "none":
                keys.append(self.cfg.move_keys[d.move])
            if d.jump:
                keys.append(self.cfg.jump_key)
            for k in keys:
                self.sink.key_down(k)
                self.held_keys.add(k)
            executed["keys"] = list(keys)
            if d.mouse != "none" and d.aim is not None:
                base = player_screen if player_screen is not None else (0.5, 0.5)
                x = min(max(base[0] + d.aim[0], 0.01), 0.99)
                y = min(max(base[1] + d.aim[1], 0.01), 0.99)
                self.sink.move_to(x, y)
                executed["target"] = (round(x, 4), round(y, 4))
                button = "left" if d.mouse.startswith("left") else "right"
                self.sink.mouse_down(button)
                self.held_buttons.add(button)
                if d.mouse.endswith("click"):
                    self.sleep(0.05)
                    self.sink.mouse_up(button)
                    self.held_buttons.discard(button)
                executed["mouse"] = d.mouse
            if d.key:
                self.sink.key_down(d.key)
                self.sleep(0.05)
                self.sink.key_up(d.key)
                executed["keys"].append(d.key)
            self.sleep(self.tick * d.hold_ticks)
        finally:
            self.release_all()
        return executed

    def release_all(self) -> None:
        for k in list(self.held_keys):
            try:
                self.sink.key_up(k)
            finally:
                self.held_keys.discard(k)
        for b in list(self.held_buttons):
            try:
                self.sink.mouse_up(b)
            finally:
                self.held_buttons.discard(b)


class RecordingSink:
    """Test/mock sink: records calls, tracks what is held."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.down: set[str] = set()

    def key_down(self, key):
        self.calls.append(("key_down", key))
        self.down.add(key)

    def key_up(self, key):
        self.calls.append(("key_up", key))
        self.down.discard(key)

    def move_to(self, x, y):
        self.calls.append(("move_to", round(x, 4), round(y, 4)))

    def mouse_down(self, button):
        self.calls.append(("mouse_down", button))
        self.down.add("mouse_" + button)

    def mouse_up(self, button):
        self.calls.append(("mouse_up", button))
        self.down.discard("mouse_" + button)


class WindowsSink:
    """pyautogui sink restricted to the game capture region; refuses to act if the game
    is not the foreground window (checked by the caller via windows_display)."""

    def __init__(self, region: Sequence[int]):
        import pyautogui
        pyautogui.FAILSAFE = False
        self.pg = pyautogui
        self.left, self.top, self.width, self.height = region

    def key_down(self, key):
        self.pg.keyDown(key, _pause=False)

    def key_up(self, key):
        self.pg.keyUp(key, _pause=False)

    def move_to(self, x, y):
        self.pg.moveTo(self.left + int(x * (self.width - 1)), self.top + int(y * (self.height - 1)), _pause=False)

    def mouse_down(self, button):
        self.pg.mouseDown(button=button, _pause=False)

    def mouse_up(self, button):
        self.pg.mouseUp(button=button, _pause=False)
