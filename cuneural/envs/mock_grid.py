"""MOCK environment. NOT Casualties: Unknown. NOT real game data.

A tiny grid world used only to unit-test the reward, metrics, recording and
PPO plumbing before the real-game adapter (RUNTIME-001, #2) exists. It is
deliberately built with the exploit baits the owner listed so the anti-hacking
rules can be regression-tested:

* ``H`` hazard tile: costs health every time it is entered.
* ``M`` medkit tile: reusable, heals to full -> "hurt then heal" bait.
* ``S`` stairs tile: one-shot milestone ``layer_2_reached``, ends episode.
* empty start room: "stand still somewhere safe" bait (stagnation truncation).

The rendered frame contains a HUD health bar above the play area. Novelty is
computed only on the play area: including the HUD would make every health
change look like a "new place", which is itself a reward-hacking channel we
must avoid in the real game too.
"""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cuneural.rewards import RewardComposer, RewardConfig, frame_signature

LAYOUT = (
    "########",
    "#..#..S#",
    "#..#.#.#",
    "#....#.#",
    "#.H#...#",
    "#.M#.#.#",
    "#....#.#",
    "########",
)
CELL = 8
HUD = 8
ACTIONS = ("noop", "up", "down", "left", "right")
_DELTA = {0: (0, 0), 1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
START = (1, 1)
HAZARD_DAMAGE = 0.25


def default_reward_config() -> RewardConfig:
    return RewardConfig(
        novelty_reward=0.1,
        novelty_cap_per_episode=5.0,
        novelty_tolerance=1,
        status_weights={"health": 1.0},
        gamma=0.99,
        milestones={"layer_2_reached": 1.0},
        step_cost=0.0,
        stagnation_steps=50,
    )


class MockGridEnv(gym.Env):
    """MOCK grid env. ``info['data_source']`` is always ``'mock'``."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}
    data_source = "mock"

    def __init__(self, max_steps: int = 200, reward_config: Optional[RewardConfig] = None,
                 render_mode: Optional[str] = "rgb_array"):
        self.grid = np.array([list(r) for r in LAYOUT])
        self.rows, self.cols = self.grid.shape
        self.height, self.width = HUD + self.rows * CELL, self.cols * CELL
        self.observation_space = spaces.Box(0, 255, (self.height, self.width, 1), np.uint8)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.rewards = RewardComposer(reward_config or default_reward_config())
        self.pos = START
        self.health = 1.0
        self.t = 0

    # -- rendering ---------------------------------------------------------
    def _play_area(self) -> np.ndarray:
        img = np.full((self.rows * CELL, self.cols * CELL), 40, np.uint8)
        colors = {"#": 110, "H": 170, "M": 200, "S": 230}
        for (r, c), ch in np.ndenumerate(self.grid):
            if ch in colors:
                img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = colors[ch]
        r, c = self.pos
        img[r * CELL + 2:(r + 1) * CELL - 2, c * CELL + 2:(c + 1) * CELL - 2] = 255
        return img

    def _frame(self) -> np.ndarray:
        frame = np.zeros((self.height, self.width), np.uint8)
        frame[HUD:] = self._play_area()
        frame[2:HUD - 2, 1:1 + int(round(self.health * (self.width - 2)))] = 255
        return frame

    def _signature(self) -> bytes:
        return frame_signature(self._play_area(), grid=(self.rows, self.cols), levels=16)

    def _status(self) -> dict:
        return {"health": self.health}

    # -- gym API -----------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.pos, self.health, self.t = START, 1.0, 0
        self.rewards.reset(signature=self._signature(), status=self._status())
        return self._frame()[..., None], {"data_source": self.data_source, "reset_reason": "reset"}

    def step(self, action):
        a = int(action)
        dr, dc = _DELTA[a]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        moved = self.grid[nr, nc] != "#" and (dr or dc)
        if moved:
            self.pos = (nr, nc)
        tile = self.grid[self.pos]
        events = []
        if moved and tile == "H":
            self.health = max(0.0, self.health - HAZARD_DAMAGE)
        if moved and tile == "M":
            self.health = 1.0
        if tile == "S":
            events.append("layer_2_reached")
        self.t += 1

        terminated = self.health <= 0.0 or tile == "S"
        end_reason = "death" if self.health <= 0.0 else ("goal" if tile == "S" else "")
        br = self.rewards.step(self._signature(), self._status(), events, terminated=terminated)
        truncated = False
        if not terminated:
            if br.stagnated:
                truncated, end_reason = True, "stagnation"
            elif self.t >= self.max_steps:
                truncated, end_reason = True, "max_steps"
        info = {
            "data_source": self.data_source,
            "requested_action": a,
            "executed_action": a if moved or a == 0 else 0,
            "reward_components": br.components,
            "end_reason": end_reason,
            "health": self.health,
            "pos": self.pos,
        }
        return self._frame()[..., None], br.total, terminated, truncated, info

    def render(self):
        g = self._frame()
        return np.repeat(g[..., None], 3, axis=2)
