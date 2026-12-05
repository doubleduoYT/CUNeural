"""Gymnasium env that drives a real window (the game, or the synthetic fixture).

Design rules (PPO-001 #3, review in #1):

* Fail closed: if the process exits or the window disappears, ``step``/``reset``
  raise :class:`ProcessLost` / :class:`WindowLost`. That is never reported as
  an in-game death.
* ``terminated`` is only set by a *verified* detector. None exists yet, so the
  env only ever truncates (stagnation or step limit).
* No status signals (health, hunger, ...) are read; status shaping is disabled
  unless explicitly configured and marked verified.
* Reset is a full process restart: the only reset that is repeatable without
  knowing the game's menus. Optional ``reset_keys`` taps (e.g. to start a new
  run) must be verified by the owner on real captures.
* Every step releases or re-asserts held input, and ``close`` always releases
  everything before stopping the process.
* ``data_source`` comes from the config: ``actual`` only for the real game.
"""

from __future__ import annotations

import json
import os
import shlex
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image

from cuneural.rewards import RewardComposer, RewardConfig, frame_signature
from cuneural.runtime.display import VirtualDisplay
from cuneural.runtime.process import GameProcess, ProcessLost
from cuneural.runtime.wine import WinePrefix, ensure_runtime_dir
from cuneural.runtime.x11 import InputController, WindowInfo, WindowLost, X11Session


@dataclass
class GameConfig:
    name: str
    data_source: str                       # "actual" (real game) or "mock" (fixture/other)
    launch: list[str]                      # argv; "{game_dir}" is substituted
    actions: dict[str, list[str]]          # ordered action name -> keys held during the step
    bindings_verified: bool = False        # owner/agent verified each binding on real captures
    use_wine: bool = False
    wine_prefix: Optional[str] = None      # default: $RUNNER_TEMP or ~/.cache/cuneural/wineprefix
    # Extra WINEDLLOVERRIDES entries, e.g. "winhttp=n,b" to load a BepInEx doorstop
    # placed in the runner-local game copy (see mod/CUNeuralBridge).
    wine_dll_overrides: str = ""
    game_dir: Optional[str] = None         # default: $CU_GAME_DIR
    window_name_regex: Optional[str] = None
    window_exclude_regex: Optional[str] = None
    match_pid: bool = False                # Wine windows carry Wine's pid, so default off
    screen: tuple[int, int] = (1280, 720)
    window_manager: Optional[str] = None   # e.g. "openbox"; Unity may pause while unfocused
    startup_timeout: float = 120.0
    ready_delay: float = 2.0
    reset_keys: list[list[str]] = field(default_factory=list)   # taps after (re)start
    reset_key_gap: float = 0.5
    # Menu steps after (re)start, run before reset_keys. Each step is one of
    # {"click": [x, y]}, {"keys": [...]}, {"wait": seconds},
    # {"click_text": regex, "timeout": s} (needs tesseract; clicks the first OCR match).
    reset_steps: list[dict] = field(default_factory=list)
    step_seconds: float = 0.1
    obs_size: tuple[int, int] = (84, 84)   # (H, W), grayscale
    play_area: Optional[tuple[int, int, int, int]] = None  # x,y,w,h crop for novelty (exclude HUD)
    signature_grid: tuple[int, int] = (12, 16)
    signature_levels: int = 16
    reward: dict = field(default_factory=dict)
    max_steps: int = 1000
    log_dir: Optional[str] = None

    @classmethod
    def load(cls, path: str | Path) -> "GameConfig":
        raw = json.loads(Path(path).read_text())
        raw = {k: v for k, v in raw.items() if not k.startswith("_")}  # "_comment" keys
        for k in ("screen", "obs_size", "play_area", "signature_grid"):
            if raw.get(k) is not None:
                raw[k] = tuple(raw[k])
        cfg = cls(**raw)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.data_source not in ("actual", "mock"):
            raise ValueError("data_source must be 'actual' or 'mock'")
        if not self.actions:
            raise ValueError("at least one action is required")
        if not self.window_name_regex and not self.match_pid:
            raise ValueError("need window_name_regex or match_pid")
        if self.step_seconds <= 0 or self.max_steps <= 0:
            raise ValueError("step_seconds and max_steps must be positive")
        if self.reward.get("status_weights") and not self.reward.get("_status_verified"):
            raise ValueError("status shaping requires verified status signals (set reward._status_verified "
                             "only after verification); no status signals are read by this env yet")

    def resolved_launch(self) -> list[str]:
        gd = self.game_dir or os.environ.get("CU_GAME_DIR", "")
        return [a.replace("{game_dir}", gd) for a in self.launch]


class RealGameEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, config: GameConfig | str | Path, display: Optional[str] = None,
                 render_mode: Optional[str] = "rgb_array"):
        self.cfg = config if isinstance(config, GameConfig) else GameConfig.load(config)
        self.cfg.validate()
        self.data_source = self.cfg.data_source
        self.render_mode = render_mode
        self.action_names = list(self.cfg.actions)
        self.action_space = spaces.Discrete(len(self.action_names))
        h, w = self.cfg.obs_size
        self.observation_space = spaces.Box(0, 255, (h, w, 1), np.uint8)
        rcfg = {k: v for k, v in self.cfg.reward.items() if not k.startswith("_")}
        rcfg.setdefault("status_weights", {})
        self.rewards = RewardComposer(RewardConfig(**rcfg))

        self._own_display: Optional[VirtualDisplay] = None
        if display is None:
            self._own_display = VirtualDisplay(*self.cfg.screen, window_manager=self.cfg.window_manager).start()
            display = self._own_display.name
        self.display = display
        self._prefix: Optional[WinePrefix] = None
        self._prefix_ready = False
        if self.cfg.use_wine:
            default = Path(os.environ.get("RUNNER_TEMP", Path.home() / ".cache" / "cuneural")) / "wineprefix"
            self._prefix = WinePrefix(Path(self.cfg.wine_prefix or default), display=display)
            if self.cfg.wine_dll_overrides:
                self._prefix.dll_overrides = f"{self._prefix.dll_overrides};{self.cfg.wine_dll_overrides}"
        self.x = X11Session(display)
        self.input = InputController(self.x)
        self.proc: Optional[GameProcess] = None
        self.win: Optional[WindowInfo] = None
        self._frame: Optional[np.ndarray] = None
        self._t = 0
        self._last_step_end = 0.0
        self.launch_count = 0
        self.last_launch_seconds: Optional[float] = None
        self.launch_failure: Optional[dict] = None

    # -- process / window ----------------------------------------------------
    def _env_vars(self) -> dict:
        if self._prefix:
            return self._prefix.env()
        e = dict(os.environ)
        e["DISPLAY"] = self.display
        return e

    def _launch(self) -> None:
        if self.proc is not None:
            self.input.release_all()
            self.proc.stop()
            self.proc = None
        cmd = self.cfg.resolved_launch()
        cleanup = []
        if self._prefix:
            ensure_runtime_dir()
            if not self._prefix_ready:
                self._prefix.init()
                self._prefix_ready = True
            cmd = self._prefix.command(cmd[0], *cmd[1:])
            cleanup.append(self._prefix.kill_command())
        log = Path(self.cfg.log_dir) / "game_process.log" if self.cfg.log_dir else None
        t0 = time.monotonic()
        cwd = self.cfg.game_dir or os.environ.get("CU_GAME_DIR") or None
        self.proc = GameProcess(cmd, env=self._env_vars(), cwd=cwd, log_path=log,
                                extra_cleanup=cleanup).start()
        try:
            self.win = self.x.find_window(
                name_regex=self.cfg.window_name_regex,
                pid=self.proc.pid if self.cfg.match_pid else None,
                exclude_regex=self.cfg.window_exclude_regex,
                timeout=self.cfg.startup_timeout,
            )
        except TimeoutError:
            rc = self.proc.returncode()
            # Keep evidence of what *did* appear (e.g. an error dialog) before cleanup.
            self.launch_failure = {"exit_code": rc, "windows": []}
            for w in self.x.list_windows():
                try:
                    img = self.x.capture(w)
                except Exception:
                    img = None
                self.launch_failure["windows"].append((w, img))
            self.proc.stop()
            self.proc = None
            raise ProcessLost(f"no game window within {self.cfg.startup_timeout}s "
                              f"(process exit code {rc}); launch: {shlex.join(cmd[:1])} ...")
        self.proc.check()
        self.x.focus(self.win)
        time.sleep(self.cfg.ready_delay)
        self.win = self.x.refresh(self.win)
        self.launch_count += 1
        self.last_launch_seconds = time.monotonic() - t0

    def run_steps(self, steps: list[dict]) -> list[dict]:
        """Execute menu steps; returns a log. Raises TimeoutError if a click_text never appears."""
        from cuneural.runtime.ocr import find_text
        log = []
        for st in steps:
            self._check_alive()
            if "click" in st:
                x, y = st["click"]
                self.input.click(self.win, int(x), int(y))
            elif "keys" in st:
                self.input.tap(st["keys"])
            elif "wait" in st:
                time.sleep(float(st["wait"]))
            elif "click_text" in st:
                deadline = time.monotonic() + float(st.get("timeout", 30))
                while True:
                    hit = find_text(self.x.capture(self.win), st["click_text"])
                    if hit:
                        x, y, w, h = hit["box"]
                        self.input.click(self.win, x + w // 2, y + h // 2)
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"text {st['click_text']!r} not found on screen")
                    time.sleep(1.0)
            else:
                raise ValueError(f"unknown reset step {st}")
            log.append({"step": st, "t": time.monotonic()})
            time.sleep(float(st.get("after", 1.0)))
        return log

    def _check_alive(self) -> None:
        if self.proc is None:
            raise ProcessLost("game process not started")
        self.proc.check()
        self.win = self.x.refresh(self.win)

    # -- observation -----------------------------------------------------------
    def _capture(self) -> np.ndarray:
        frame = self.x.capture(self.win)
        self._frame = frame
        return frame

    def _obs(self, frame: np.ndarray) -> np.ndarray:
        h, w = self.cfg.obs_size
        g = Image.fromarray(frame).convert("L").resize((w, h), Image.BILINEAR)
        return np.asarray(g, dtype=np.uint8)[..., None]

    def _signature(self, frame: np.ndarray) -> bytes:
        f = frame
        if self.cfg.play_area:
            x, y, w, h = self.cfg.play_area
            f = frame[y:y + h, x:x + w]
        return frame_signature(f, grid=self.cfg.signature_grid, levels=self.cfg.signature_levels)

    # -- gym API ---------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.input.release_all()
        self._launch()
        reason = "process_restart"
        self.run_steps(self.cfg.reset_steps)
        for keys in self.cfg.reset_keys:
            self.input.tap(keys)
            time.sleep(self.cfg.reset_key_gap)
        self._check_alive()
        frame = self._capture()
        self._t = 0
        self.rewards.reset(signature=self._signature(frame))
        self._last_step_end = time.monotonic()
        info = {"data_source": self.data_source, "reset_reason": reason,
                "launch_seconds": self.last_launch_seconds, "window": asdict(self.win),
                "bindings_verified": self.cfg.bindings_verified}
        return self._obs(frame), info

    def step(self, action):
        a = int(action)
        keys = self.cfg.actions[self.action_names[a]]
        self._check_alive()
        t_start = time.monotonic()
        self.input.set_held(keys)
        remaining = self.cfg.step_seconds - (time.monotonic() - t_start)
        if remaining > 0:
            time.sleep(remaining)
        self._check_alive()
        t_cap = time.monotonic()
        frame = self._capture()
        obs_ts = time.time()
        capture_s = time.monotonic() - t_cap
        self._t += 1

        br = self.rewards.step(self._signature(frame), status=None, events=(), terminated=False)
        truncated, end_reason = False, ""
        if br.stagnated:
            truncated, end_reason = True, "stagnation"
        elif self._t >= self.cfg.max_steps:
            truncated, end_reason = True, "max_steps"
        if truncated:
            self.input.release_all()
        info = {
            "data_source": self.data_source,
            "requested_action": a,
            "executed_action": a,
            "action_name": self.action_names[a],
            "keys": keys,
            "obs_timestamp": obs_ts,
            "capture_seconds": capture_s,
            "step_seconds": time.monotonic() - self._last_step_end,
            "reward_components": br.components,
            "end_reason": end_reason,
        }
        self._last_step_end = time.monotonic()
        return self._obs(frame), br.total, False, truncated, info

    def render(self):
        if self._frame is None:
            return None
        f = self._frame
        # even dimensions for yuv420p encoding
        return f[: f.shape[0] - f.shape[0] % 2, : f.shape[1] - f.shape[1] % 2]

    def close(self):
        try:
            self.input.release_all()
        except Exception:
            pass
        if self.proc is not None:
            self.proc.stop()
            self.proc = None
        try:
            self.x.close()
        finally:
            if self._own_display:
                self._own_display.stop()
                self._own_display = None
