"""Random Network Distillation (RND) intrinsic reward as a gym wrapper.

A fixed random CNN embeds the newest frame; a predictor CNN learns to match
it. The prediction error (normalized by its running std) is added to the
extrinsic reward with weight ``beta``. It is an optional comparison arm; the
bridge-based novelty term stays the primary exploration signal because it
cannot be fooled by camera motion or UI changes, while RND can (it rewards any
unfamiliar pixels) -- which is exactly what the comparison measures.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from torch import nn


def _net(out: int = 64) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 16, 8, 4), nn.LeakyReLU(), nn.Conv2d(16, 32, 4, 2), nn.LeakyReLU(),
        nn.Flatten(), nn.LazyLinear(out))


class RND(gym.Wrapper):
    def __init__(self, env: gym.Env, beta: float = 0.05, update_every: int = 64, lr: float = 1e-4,
                 device: str = "cpu", seed: int = 0):
        super().__init__(env)
        torch.manual_seed(seed)
        self.beta, self.update_every, self.device = beta, update_every, device
        self.target, self.pred = _net().to(device), _net().to(device)
        dummy = torch.zeros(1, 1, *env.observation_space.shape[-2:], device=device)
        self.target(dummy), self.pred(dummy)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.pred.parameters(), lr=lr)
        self.buf: list = []
        self.err_mean, self.err_var, self.count = 0.0, 1.0, 1e-4

    def action_masks(self):
        return self.env.action_masks()

    def _frame(self, obs) -> torch.Tensor:
        return torch.as_tensor(obs[-1:], dtype=torch.float32, device=self.device).unsqueeze(0) / 255.0

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        x = self._frame(obs)
        with torch.no_grad():
            err = float(((self.pred(x) - self.target(x)) ** 2).mean())
        # running mean/var of the error (Welford-style batch update with one sample)
        self.count += 1
        delta = err - self.err_mean
        self.err_mean += delta / self.count
        self.err_var += (delta * (err - self.err_mean) - self.err_var) / self.count
        intr = self.beta * err / (np.sqrt(self.err_var) + 1e-8)
        intr = float(min(intr, 5 * self.beta))
        self.buf.append(x)
        if len(self.buf) >= self.update_every:
            xb = torch.cat(self.buf)
            self.buf.clear()
            loss = ((self.pred(xb) - self.target(xb)) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        comps = info.get("reward_components")
        if comps is not None:
            comps = dict(comps, rnd=intr)
            info["reward_components"] = comps
        return obs, r + intr, term, trunc, info
