"""Survival env: pixel observations, factorized actions, bridge-verified reward.

The policy only ever sees pixels (a stack of grayscale frames). The bridge
state is used for the reward, for episode bookkeeping and for verification;
it is never part of the observation.

Backends:
  * ``tileworld`` - labelled mock (cuneural.tileworld), for tests and cheap comparisons
  * ``game``      - the real game: Vision capture + input executor + bridge state
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

from .actions import PROFILE, ActionConfig, Executor, decode, is_allowed
from .survival_reward import RewardConfig, SurvivalReward
from .tileworld import TileWorld, TileWorldConfig


class GameBackend:
    """Real game. Frames from Vision (foreground-checked), state from the bridge."""

    verified = frozenset()  # comes from the config, never assumed

    def __init__(self, config: dict, action_cfg: ActionConfig, base: Path):
        from .backends import Vision
        from .bridge import BridgeClient

        self.vision = Vision(config["vision"], config["tick_seconds"], base)
        self.bridge = BridgeClient(port=config.get("bridge_port", 47800), timeout=10)
        self.action_cfg = action_cfg
        self.player_screen = None
        self.executor = None

    def _state(self) -> dict:
        try:
            s = self.bridge.call("get_state")["state"]
        except Exception as e:  # noqa: BLE001 - missing data must not crash training; reward fails closed
            return {"player_found": False, "error": type(e).__name__}
        self.player_screen = s.get("player_screen")
        s["source"] = "game"
        since = s.get("since_last") or {}
        # Mining signal: blocks turned into air since the last state (bridge counter). It only
        # pays once "terrain_removed" is in the config's verified list (see signals.md).
        s.setdefault("terrain_removed_delta", since.get("blocks_removed"))
        return s

    def reset(self, rng):
        if self.executor is not None:
            # Episode boundary inside a running expedition (time limit, not death): keep playing the
            # same expedition. The template-based vision reset only recognises the start screens, so
            # it is used for the first reset and after a death; the bridge confirms the player first.
            self.executor.release_all()
            state = self._state()
            if state.get("player_found") and state.get("dead") is not True:
                return self.vision.frame(), state
        frame, _ = self.vision.reset(rng)
        if self.executor is None:
            from .actions import WindowsSink
            r = self.vision.region
            self.executor = Executor(WindowsSink((r["left"], r["top"], r["width"], r["height"])),
                                     self.action_cfg, self.vision.tick)
        return frame, self._state()

    def step(self, d):
        from .windows_display import require_foreground
        import os
        if pid := os.environ.get("CUNEURAL_GAME_PID"):
            require_foreground(int(pid))   # refuse to send input to anything but the game
        self.executor.run(d, self.player_screen)
        return self.vision.frame(), self._state()

    def close(self):
        if self.executor:
            self.executor.release_all()
        self.bridge.close()
        self.vision.close()


class SurvivalEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config: dict, base: Path = Path(".")):
        self.config = config
        self.action_cfg = ActionConfig.from_dict(config.get("actions", {}))
        self.action_space = gym.spaces.MultiDiscrete(self.action_cfg.nvec)
        size, stack = config.get("frame_size", 84), config.get("stack", 4)
        self.observation_space = gym.spaces.Box(0, 255, (stack, size, size), dtype=np.uint8)
        self.frames = deque(maxlen=stack)
        self.render_mode = "rgb_array"
        kind = config["backend"]
        if kind == "tileworld":
            self.backend = TileWorld(TileWorldConfig.from_dict(config.get("tileworld", {})))
        elif kind == "game":
            self.backend = GameBackend(config, self.action_cfg, base)
        else:
            raise ValueError(f"Unsupported backend: {kind}")
        rcfg = dict(config.get("reward", {}))
        # Verified signals: the mock declares its own (by construction); the game uses only the
        # config's list, which must match docs/bridge/signals.md.
        verified = set(rcfg.pop("verified", ["pos_x"]))
        if kind == "tileworld":
            verified |= set(self.backend.verified)
        self.reward = SurvivalReward(RewardConfig.from_dict({**rcfg, "verified": sorted(verified)}))
        self.episode_steps = config.get("episode_steps", 512)

    def action_masks(self) -> np.ndarray:
        return self.action_cfg.mask()

    def _observe(self, frame):
        self.frame = frame
        size = self.observation_space.shape[-1]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frames.append(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA))
        return np.stack(self.frames)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.masked_refusals = 0
        self.truth_left, self.truth_passed = False, 0
        self.frames.clear()
        frame, state = self.backend.reset(self.np_random)
        self.reward.reset(state)
        for _ in range(self.frames.maxlen):
            obs = self._observe(frame)
        return obs, {"profile": PROFILE, "source": state.get("source")}

    def step(self, action):
        if not is_allowed(action, self.action_cfg):
            # A masked (unverified) sub-action is refused, not executed: the step becomes a no-op.
            self.masked_refusals += 1
            action = np.zeros(len(self.action_cfg.nvec), dtype=int)
        d = decode(action, self.action_cfg)
        frame, state = self.backend.step(d)
        self.steps += 1
        r, comp, rinfo = self.reward.step(state, d.move)
        terminated = bool(rinfo.get("terminal"))
        truncated = self.steps >= self.episode_steps and not terminated
        info = {"action": d.name(), "reward_components": comp, "reward_valid": rinfo["valid"],
                "stats": dict(self.reward.stats),
                "disabled_terms": rinfo["disabled"], "source": state.get("source"),
                "masked_refusals": self.masked_refusals,
                # liveness only (for restart decisions in long play), never used for reward
                "alive_signals": {"player_found": state.get("player_found"), "dead": state.get("dead"),
                                  "pos_x": state.get("pos_x"), "pos_y": state.get("pos_y")}}
        truth = state.get("mock_truth")
        if truth:
            self.truth_left = self.truth_left or truth["left_start"]
            self.truth_passed = truth["passed_mined"]
        if terminated or truncated:
            info["episode_stats"] = dict(self.reward.stats)
            if truth is not None:
                info["episode_stats"].update(mock_left_start=self.truth_left, mock_passed_mined=self.truth_passed)
        return self._observe(frame), float(r), terminated, truncated, info

    def render(self):
        return cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)

    def close(self):
        self.backend.close()
