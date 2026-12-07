"""Backends expose public observations and perform one policy-selected action."""
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .exploration import ScreenExploration, red_overlay
from .vision_signatures import matches


RESET_TIMEOUT_EXIT = 3


class ResetTimeout(RuntimeError):
    """Gameplay could not be recognized within the calibrated startup window."""


class Mock:
    """Synthetic seeded platform course for testing the RL pipeline."""

    def reset(self, rng):
        self.position = 0
        self.frontier = 0
        self.pits = sorted(rng.choice(np.arange(5, 23), size=2, replace=False))
        return self.frame(), {"distance": 0}

    def step(self, action):
        self.position = max(0, self.position + {"left": -1, "right": 1, "jump_right": 2}.get(action["name"], 0))
        dead = self.position in self.pits and action["name"] != "jump_right"
        goal = self.position >= 26 and not dead
        progress = max(0, self.position - self.frontier) if not dead else 0
        self.frontier += progress
        return self.frame(), {
            "death": dead, "goal": goal, "progress": progress,
            "distance": self.frontier, "death_cause": "pit" if dead else None,
        }

    def frame(self):
        frame = np.full((84, 156, 3), (42, 29, 23), dtype=np.uint8)
        frame[60:70] = (98, 153, 65)
        for pit in self.pits:
            frame[60:70, pit * 5:pit * 5 + 5] = (42, 29, 23)
        x = min(self.position * 5, 150)
        frame[50:60, x:x + 5] = (55, 208, 251)
        frame[35:60, 130:133] = (210, 190, 120)
        return frame

    def close(self):
        pass


class Vision:
    """Read a dedicated display and send external keyboard/mouse input."""

    def __init__(self, settings, tick, base):
        from mss import MSS

        self.tick = tick
        self.exploration = ScreenExploration() if settings.get("screen_exploration") else None
        self.settings = settings
        self.lost_frames = 0
        self.paid_signals = set()
        self.last_state = {}
        self.screen = MSS()
        left, top, width, height = settings["region"]
        self.region = dict(left=left, top=top, width=width, height=height)
        self.templates = {}
        self.signatures = {}
        for name, spec in settings["templates"].items():
            x, y, w, h = spec.get("region", [0, 0, width, height])
            if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
                raise ValueError(f"Invalid template search region: {name}")
            if "signature" in spec:
                if not 0 <= spec.get("max_bits", 8) <= 32 or len(spec["signature"]) != 32:
                    raise ValueError(f"Invalid signature: {name}")
                self.signatures[name] = (int(spec["signature"], 16), (x, y, w, h), spec.get("max_bits", 8))
                continue
            path = Path(spec["file"])
            if not path.is_absolute():
                path = base / path
            template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if template is None or template.std() < 1:
                raise ValueError(f"Unreadable or uniform template: {path}")
            if template.shape[0] > h or template.shape[1] > w:
                raise ValueError(f"Template larger than search region: {name}")
            self.templates[name] = (template, (x, y, w, h), spec.get("threshold", 0.9))
        detectors = self.templates.keys() | self.signatures.keys()
        self.progress_detectors = set(settings.get("progress_templates", []))
        if not self.progress_detectors <= detectors:
            raise ValueError("Some progress templates are missing.")
        if "playing" not in detectors or ("death" not in detectors and not settings.get("allow_unverified_death")):
            raise ValueError("Vision requires calibrated playing and death templates.")

    def frame(self):
        if sys.platform == "win32" and (pid := os.environ.get("CUNEURAL_GAME_PID")):
            from .windows_display import require_foreground

            require_foreground(int(pid))
        return np.asarray(self.screen.grab(self.region))[:, :, :3].copy()

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        state = {
            name: bool(cv2.matchTemplate(gray[y:y+h, x:x+w], pattern, cv2.TM_CCOEFF_NORMED).max() >= threshold)
            for name, (pattern, (x, y, w, h), threshold) in self.templates.items()
        }
        state.update({
            name: matches(gray[y:y+h, x:x+w], expected, max_bits)
            for name, (expected, (x, y, w, h), max_bits) in self.signatures.items()
        })
        return state

    def input(self, action):
        if sys.platform == "win32":
            self.windows_input(action)
            return
        keys = action.get("keys", [])
        commands = []
        if "mouse" in action:
            x, y = action["mouse"]
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Mouse coordinates must lie in [0, 1].")
            commands += [
                "mousemove",
                str(self.region["left"] + round(x * (self.region["width"] - 1))),
                str(self.region["top"] + round(y * (self.region["height"] - 1))),
            ]
        for key in keys:
            commands += ["keydown", key]
        button = {"left": "1", "middle": "2", "right": "3"}.get(action.get("click"))
        if button:
            commands += ["mousedown", button]
        try:
            if commands:
                subprocess.run(["xdotool", *commands], check=True, timeout=5)
            time.sleep(action.get("seconds", self.tick))
        finally:
            release = ["keyup", *keys] if keys else []
            if button:
                release += ["mouseup", button]
            if release:
                subprocess.run(["xdotool", *release], check=True, timeout=5)

    def windows_input(self, action):
        import pyautogui
        from .windows_display import require_foreground

        if pid := os.environ.get("CUNEURAL_GAME_PID"):
            require_foreground(int(pid))
        aliases = {"Return": "enter", "Shift_L": "shiftleft", "Control_L": "ctrlleft",
                   "Alt_L": "altleft", "Escape": "esc"}
        buttons = []
        keys = []
        try:
            if "mouse" in action:
                x, y = action["mouse"]
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError("Mouse coordinates must lie in [0, 1].")
                pyautogui.moveTo(
                    self.region["left"] + round(x * (self.region["width"] - 1)),
                    self.region["top"] + round(y * (self.region["height"] - 1)), _pause=False,
                )
            for key in action.get("keys", []):
                key = aliases.get(key, key.lower())
                if key not in pyautogui.KEYBOARD_KEYS:
                    raise ValueError(f"Unknown Windows key: {key}")
                pyautogui.keyDown(key, _pause=False)
                keys.append(key)
            if "click" in action:
                pyautogui.mouseDown(button=action["click"], _pause=False)
                buttons.append(action["click"])
            time.sleep(action.get("seconds", self.tick))
        finally:
            for button in reversed(buttons):
                pyautogui.mouseUp(button=button, _pause=False)
            for key in reversed(keys):
                pyautogui.keyUp(key, _pause=False)

    def reset(self, rng):
        deadline = time.monotonic() + self.settings.get("reset_timeout", 45)
        attempts = Counter()
        retry_after = {}
        seen = set()
        routes = self.settings["reset_routes"]
        frame = None
        while time.monotonic() < deadline:
            frame = self.frame()
            state = self.detect(frame)
            seen.update(name for name, matched in state.items() if matched)
            blocked = any(state.get(key) for key in ("death", "goal", "menu"))
            blocked |= any(state[route["when"]] for route in routes)
            if state["playing"] and not blocked:
                self.lost_frames = 0
                if any(self.last_state.get(key) for key in ("death", "goal")):
                    self.paid_signals.clear()
                self.paid_signals.update(name for name in self.progress_detectors if state[name])
                self.last_state = state
                if self.exploration:
                    self.exploration.reset()
                    if not (self.settings.get("guard_red_progress") and red_overlay(frame)):
                        self.exploration.observe(frame)
                return frame, {"detected": state}
            for route in routes:
                trigger = route["when"]
                if (state[trigger] and attempts[trigger] < route.get("attempts", 1)
                        and time.monotonic() >= retry_after.get(trigger, 0)):
                    attempts[trigger] += 1
                    for action in route["actions"]:
                        self.input(action)
                    retry_after[trigger] = time.monotonic() + 5
                    break
            time.sleep(0.2)
        stats = "no frame captured"
        if frame is not None:
            stats = f"frame {frame.shape[1]}x{frame.shape[0]}, pixel mean {frame.mean():.1f}, max {frame.max()}"
        raise ResetTimeout(
            f"Gameplay template never matched. Detected states: {sorted(seen)}, "
            f"reset attempts: {dict(attempts)}, {stats}."
        )

    def step(self, action):
        self.input(action)
        frame = self.frame()
        state = self.detect(frame)
        known = any(state.get(key, False) for key in ("playing", "death", "goal", "menu"))
        self.lost_frames = 0 if known else self.lost_frames + 1
        capture_lost = self.lost_frames >= self.settings.get("max_lost_frames", 30)
        if capture_lost and not self.settings.get("stop_on_lost_capture"):
            raise RuntimeError("Gameplay capture no longer matches any calibrated state.")
        active = {name for name in self.progress_detectors if state[name]}
        progress = len(active - self.paid_signals) if state["playing"] else 0
        if state["playing"]:
            self.paid_signals.update(active)
        injury = state.get("injury", False) and not self.last_state.get("injury", False)
        self.last_state = state
        stall = calibrated = False
        guard = self.settings.get("guard_red_progress", False)
        if guard:
            state["red_overlay"] = state["playing"] and red_overlay(frame)
        if self.exploration:
            if state["playing"] and not state.get("red_overlay"):
                novel, stall, calibrated = self.exploration.observe(
                    frame, horizontal_input=bool({"a", "d"}.intersection(action.get("keys", [])))
                )
                progress += novel
            elif state.get("red_overlay"):
                self.exploration.pause()
            else:
                self.exploration.previous = None
        return frame, {
            "camera_cells": len(self.exploration.visited) - 1 if self.exploration else None,
            "camera_calibrated": calibrated, "stall": stall,
            "progress": progress, "injury": injury, "capture_lost": capture_lost,
            "death": state.get("death", False), "goal": state.get("goal", False),
            "detected": state, "death_cause": "unknown" if state.get("death") else None,
        }

    def close(self):
        self.screen.close()
