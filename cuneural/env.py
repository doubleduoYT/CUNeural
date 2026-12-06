from collections import deque
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

from .backends import Mock, Vision


class Survivor(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config, base=Path("."), stop_on_capture_loss=False):
        self.config = config
        self.stop_on_capture_loss = stop_on_capture_loss
        self.capture_lost = False
        self.actions = config["actions"]
        self.action_space = gym.spaces.Discrete(len(self.actions))
        size = config["frame_size"]
        self.observation_space = gym.spaces.Box(0, 255, (config["stack"], size, size), dtype=np.uint8)
        self.frames = deque(maxlen=config["stack"])
        self.render_mode = "rgb_array"
        kind = config["backend"]
        if kind == "mock":
            self.backend = Mock()
        elif kind == "vision":
            self.backend = Vision(config["vision"], config["tick_seconds"], base)
        else:
            raise ValueError(f"Unsupported backend: {kind}")

    def observe(self, frame):
        self.frame = frame
        size = self.config["frame_size"]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.frames.append(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA))
        return np.stack(self.frames)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.stop_on_capture_loss and self.capture_lost:
            # SB3 resets a truncated environment before invoking its stop callback.
            return np.stack(self.frames), {"capture_lost": True}
        self.steps = 0
        self.frames.clear()
        frame, info = self.backend.reset(self.np_random)
        for _ in range(self.frames.maxlen):
            observation = self.observe(frame)
        return observation, info

    def step(self, action):
        selected = self.actions[int(action)]
        frame, info = self.backend.step(selected)
        self.capture_lost = bool(info.get("capture_lost"))
        self.steps += 1
        weights = self.config["reward"]
        components = {"step": weights["step"]}
        for event in ("progress", "injury", "death", "goal", "stall"):
            components[event] = weights.get(event, 0) * info.get(event, 0)
        terminated = bool(info.get("death") or info.get("goal"))
        info.update(action=selected["name"], reward_components=components)
        return (
            self.observe(frame), float(sum(components.values())), terminated,
            bool(self.steps >= self.config["episode_steps"] or info.get("capture_lost")) and not terminated, info,
        )

    def render(self):
        return cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)

    def close(self):
        self.backend.close()
