"""Exact action masking for algorithms without mask support (e.g. RecurrentPPO).

sb3-contrib has MaskablePPO (masks, no memory) and RecurrentPPO (memory, no
masks) but no algorithm with both. Our masks are *static*: they come from the
verification gates in the config, not from the game state. A static mask over a
MultiDiscrete space is equivalent to removing the disallowed sub-actions from
each head, so this wrapper exposes a smaller MultiDiscrete space and maps its
indices back to the full ``cu-actions-v2`` space. The policy can then never pick
a masked sub-action, exactly as with MaskablePPO.

State-dependent masks (e.g. "inventory open") need the recurrent + masked policy in
``cuneural/masked_recurrent.py``; ``ReducedActions`` refuses to run if the env's mask changes.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class ReducedActions(gym.ActionWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.full_nvec = np.asarray(env.action_space.nvec)
        self.mask = np.asarray(env.unwrapped.action_masks(), dtype=bool).copy()
        self.allowed, off = [], 0
        for n in self.full_nvec:
            idx = np.flatnonzero(self.mask[off:off + n])
            if len(idx) == 0:
                raise ValueError("a head has no allowed sub-action")
            self.allowed.append(idx)
            off += n
        self.action_space = gym.spaces.MultiDiscrete([len(a) for a in self.allowed])

    def action(self, act):
        if not np.array_equal(np.asarray(self.env.unwrapped.action_masks(), dtype=bool), self.mask):
            raise RuntimeError("ReducedActions needs a static mask; the env mask changed")
        return np.array([self.allowed[h][int(a)] for h, a in enumerate(act)], dtype=np.int64)

    def action_masks(self):  # everything in the reduced space is allowed
        return np.ones(int(self.action_space.nvec.sum()), dtype=bool)
