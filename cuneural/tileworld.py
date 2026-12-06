"""Seeded 2-D tile world: a labelled MOCK for the survival agent.

It exists to test the pipeline and to compare architectures cheaply. Results
from it are mock results and must never be reported as real-game results.

The layout is generated from the seed every episode (no fixed routes): a cave
floor of varying height with obstacles of three kinds:

  * dirt walls/plugs  - can be mined (aim at the block and hold the left button)
  * rock steps        - cannot be mined; climb with a jump (if jumping is enabled)
  * rock walls with a gap above - must go up and then down again

The backend reports a bridge-like state (``pos_x``/``pos_y`` in world units,
``player_screen``, ``since_last``, ``terrain``) with the same schema the real
bridge uses, so the reward and env code paths are shared.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

AIR, DIRT, ROCK = 0, 1, 2
COLORS = {AIR: (30, 22, 18), DIRT: (40, 90, 140), ROCK: (110, 110, 110)}  # BGR
PLAYER = (60, 220, 250)
_PALETTE = np.array([COLORS[AIR], COLORS[DIRT], COLORS[ROCK]], dtype=np.uint8)


@dataclass
class TileWorldConfig:
    width: int = 64
    height: int = 24
    view: int = 21                 # cells visible on each axis (player centred)
    px_per_cell: int = 4           # frame is view * px_per_cell square
    dirt_hp: int = 2               # ticks of left_hold needed to mine one dirt block
    reach: int = 2                 # max Chebyshev distance (cells) of a minable block
    jump_height: int = 2
    obstacles: int = 6
    fall_hurt: int = 5             # falling this many cells or more counts as a hard fall
    scenario: str = "random"       # "random" | "chambers" (mining curriculum)
    damage_persists: bool = False  # False: damage resets unless the block is hit again in the next step
    level: int = 1                 # chambers difficulty 1..7

    @classmethod
    def from_dict(cls, d: dict) -> "TileWorldConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class TileWorld:
    """Backend: ``reset(rng) -> (frame, state)``; ``step(decoded) -> (frame, state)``."""

    verified = frozenset({"pos_x", "pos_y", "terrain_removed", "block_damage", "max_drop"})  # true by construction in the mock

    def __init__(self, cfg: Optional[TileWorldConfig] = None):
        self.cfg = cfg or TileWorldConfig()
        self.cursor = None

    # -- generation ------------------------------------------------------------------
    def reset(self, rng: np.random.Generator):
        if self.cfg.scenario == "chambers":
            return self._reset_chambers(rng)
        self.start_box = None
        return self._reset_random(rng)

    def _reset_chambers(self, rng: np.random.Generator):
        """Enclosed start chamber (like the drop pod) that can only be left by mining.

        level 1: chamber 3 wide, 1-thick dirt plugs at walking height on both sides
        level 2: chamber 3 wide, 2-thick plugs (two blocks in a row)
        level 3: chamber 3-9 wide, plugs 2-3 thick, player anywhere inside
        level 4: rock side walls; the chamber floor is dirt over a lower cave (dig down)
        level 5: level 3 or 4 at random, then two more sealed walls on each side
        level 6: climb, then mine: solid rock walls except a plug high up on one side, reachable
                 only by jumping onto a rock step inside the chamber (vertical exploration)
        level 7: level 3, 4 or 6 at random, then the extra sealed walls of level 5
        """
        c, lvl = self.cfg, self.cfg.level
        if lvl == 5:
            lvl = int(rng.choice([3, 4]))
        elif lvl >= 7:
            lvl = int(rng.choice([3, 4, 6]))
        g = np.full((c.height, c.width), ROCK, dtype=np.int8)
        f = c.height - 8                     # first floor row of the upper corridor
        g[2:f, 1:-1] = AIR                   # upper corridor
        g[f + 3:f + 6, 1:-1] = AIR           # lower cave
        g[f:f + 3, 1:-1] = DIRT              # 3-thick dirt floor between them, rock at the edges
        g[f + 1, 1:-1] = ROCK                # ... with a rock layer in the middle (no digging down)
        width = 3 if lvl <= 2 else int(rng.integers(4, 7)) if lvl == 6 else int(rng.integers(3, 10))
        left = int(rng.integers(c.width // 3, 2 * c.width // 3 - width))
        right = left + width - 1
        thick = {1: 1, 2: 2, 6: 1}.get(lvl) or int(rng.integers(2, 4))
        g[2:f, left - thick:left] = ROCK              # side walls, `thick` columns each
        g[2:f, right + 1:right + thick + 1] = ROCK
        if lvl in (1, 2, 3):
            g[f - 2:f, left - thick:left] = DIRT       # plugs at walking height
            g[f - 2:f, right + 1:right + thick + 1] = DIRT
        elif lvl == 6:                                 # step (2 high) by one wall, plug above it
            h = c.jump_height
            if rng.random() < 0.5:
                g[f - h:f, left] = ROCK
                g[f - h - 2:f - h, left - thick:left] = DIRT
            else:
                g[f - h:f, right] = ROCK
                g[f - h - 2:f - h, right + 1:right + thick + 1] = DIRT
        else:
            g[f:f + 3, left:right + 1] = DIRT          # dig-down floor (rock layer removed here)
        if self.cfg.level in (5, 7) or self.cfg.level > 7:   # more sealed walls further along, both sides
            for side in (-1, 1):
                x2 = (right + thick + 1 if side > 0 else left - thick - 1)
                for _ in range(2):
                    x2 += side * int(rng.integers(4, 8))
                    if 2 < x2 < c.width - 3:
                        g[2:f, x2:x2 + 2] = ROCK
                        g[f - 2:f, x2:x2 + 2] = DIRT
        self.grid = g
        free_cols = [x for x in range(left, right + 1) if g[f - 1, x] == AIR]
        self.px = int(rng.choice(free_cols))
        self.py = f - 1
        self.start_box = (left, right, f - 1)
        self.removed_cells: set = set()
        self.passed: set = set()
        self.damage = {}
        self.removed_total = 0
        self.cursor = None
        self._acc_reset()
        self.frames = 0
        return self.frame(), self.state(removed_delta=0)

    def _reset_random(self, rng: np.random.Generator):
        c = self.cfg
        g = np.zeros((c.height, c.width), dtype=np.int8)  # row 0 is the top
        g[0, :] = ROCK
        g[:, 0] = g[:, -1] = ROCK
        floor = np.empty(c.width, dtype=int)
        h = c.height - 6
        for x in range(c.width):
            if x % 4 == 0:
                h = int(np.clip(h + rng.integers(-1, 2), c.height - 9, c.height - 4))
            floor[x] = h
            g[h:, x] = DIRT
            g[min(c.height - 1, h + 2):, x] = ROCK
        g[c.height - 1, :] = ROCK
        start = int(rng.integers(3, 7))
        candidates = np.arange(start + 5, c.width - 4)
        n = min(c.obstacles, len(candidates))
        slots = rng.choice(candidates, size=n, replace=False) if n > 0 else np.array([], dtype=int)
        kinds = rng.integers(0, 3, size=len(slots))
        for x, kind in zip(sorted(slots), kinds):
            top = floor[x]
            if kind == 0:      # dirt wall, 5 high: mine through (too high to jump)
                g[top - 5:top, x] = DIRT
            elif kind == 1:    # rock step, 2 high: jump over (cannot be mined)
                g[top - 2:top, x] = ROCK
            else:              # rock wall up to the ceiling region with a dirt plug: mine, or nothing
                g[2:top, x] = ROCK
                plug = top - 1 - int(rng.integers(0, 2))
                g[plug, x] = DIRT
                g[plug - 1, x] = DIRT
        self.grid = g
        self.px, self.py = start, floor[start] - 1
        self.grid[self.py, self.px] = AIR
        self.removed_cells = set()
        self.passed = set()
        self.damage: dict = {}
        self.removed_total = 0
        self.cursor = None
        self._acc_reset()
        self.frames = 0
        return self.frame(), self.state(removed_delta=0)

    # -- physics ------------------------------------------------------------------------
    def free(self, x: int, y: int) -> bool:
        return 0 <= x < self.cfg.width and 0 <= y < self.cfg.height and self.grid[y, x] == AIR

    def grounded(self) -> bool:
        return not self.free(self.px, self.py + 1)

    def _acc_reset(self):
        self.acc = {"frames": 0, "airborne_frames": 0, "start_y": self.py, "min_row": self.py, "max_row": self.py,
                    "damage_calls": 0, "set_calls": 0}

    def _tick(self, move: str, jump: bool):
        c = self.cfg
        if jump and self.grounded():
            for _ in range(c.jump_height):
                if self.free(self.px, self.py - 1):
                    self.py -= 1
        dx = {"left": -1, "right": 1}.get(move, 0)
        if dx:
            if self.free(self.px + dx, self.py):
                self.px += dx
        if not self.grounded():
            self.py += 1
        self.frames += 1
        if (self.px, self.py) in self.removed_cells:
            self.passed.add((self.px, self.py))
        a = self.acc
        a["frames"] += 1
        a["airborne_frames"] += int(not self.grounded())
        a["min_row"] = min(a["min_row"], self.py)
        a["max_row"] = max(a["max_row"], self.py)

    def _mine(self, aim_cells):
        ox, oy = aim_cells
        tx, ty = self.px + ox, self.py + oy
        if max(abs(ox), abs(oy)) > self.cfg.reach or not (0 <= tx < self.cfg.width and 0 <= ty < self.cfg.height):
            return 0
        if self.grid[ty, tx] == AIR:
            return 0
        self.acc["damage_calls"] += 1          # the game's damage hook fires on solid blocks
        if self.grid[ty, tx] != DIRT:
            return 0
        hp = self.damage.get((tx, ty), 0) + 1
        if hp < self.cfg.dirt_hp:
            self.damage[(tx, ty)] = hp
            return 0
        self.damage.pop((tx, ty), None)
        self.grid[ty, tx] = AIR
        self.removed_cells.add((tx, ty))
        self.acc["set_calls"] += 1
        self.removed_total += 1
        return 1

    def step(self, d) -> tuple[np.ndarray, dict]:
        """``d`` is an ``actions.Decoded``. Aim offsets are normalized frame units."""
        self._acc_reset()
        removed = 0
        aim_cells = None
        if d.aim is not None:
            aim_cells = (int(round(d.aim[0] * self.cfg.view)), int(round(d.aim[1] * self.cfg.view)))
            self.cursor = aim_cells
        if not self.cfg.damage_persists and self.damage:
            keep = {}
            if aim_cells is not None and d.mouse in ("left_hold", "left_click"):
                cell = (self.px + aim_cells[0], self.py + aim_cells[1])
                if cell in self.damage:
                    keep[cell] = self.damage[cell]
            self.damage = keep
        for t in range(d.hold_ticks):
            self._tick(d.move, d.jump and t == 0)
            if d.mouse == "left_hold" or (d.mouse == "left_click" and t == 0):
                if aim_cells is not None:
                    removed += self._mine(aim_cells)
        return self.frame(), self.state(removed_delta=removed)

    def left_start(self) -> bool:
        if self.start_box is None:
            return False
        left, right, row = self.start_box
        # out past a side wall, or down in the lower cave (a pit in the chamber floor does not count)
        return self.px < left or self.px > right or self.py >= row + 4

    # -- observation ------------------------------------------------------------------
    def state(self, removed_delta: int) -> dict:
        a = self.acc
        near = self.grid[max(0, self.py - 3):self.py + 4, max(0, self.px - 3):self.px + 4]
        return {
            "player_found": True, "context": {"forced_alive": False}, "source": "mock",
            "pos_x": float(self.px), "pos_y": float(-self.py),  # world y points up, like the game
            "grounded": self.grounded(), "player_screen": [0.5, 0.5],
            "terrain_removed_delta": removed_delta,
            "terrain": {"solid_near": int(np.count_nonzero(near)), "removed_total": self.removed_total},
            # mock-only ground truth for evaluation (never observed by the policy, never rewarded)
            "mock_truth": {"passed_mined": len(self.passed), "left_start": self.left_start()},
            "since_last": {"frames": a["frames"], "airborne_frames": a["airborne_frames"],
                           "max_rise": float(a["start_y"] - a["min_row"]), "max_drop": float(a["max_row"] - a["start_y"]),
                           "block_damage_calls": a["damage_calls"], "block_set_calls": a["set_calls"]},
        }

    def frame(self) -> np.ndarray:
        c = self.cfg
        half = c.view // 2
        padded = np.full((c.height + 2 * half, c.width + 2 * half), ROCK, dtype=np.int8)
        padded[half:half + c.height, half:half + c.width] = self.grid
        win = padded[self.py:self.py + c.view, self.px:self.px + c.view]
        out = _PALETTE[win]
        for (x, y) in self.damage:
            i, j = x - self.px + half, y - self.py + half
            if 0 <= i < c.view and 0 <= j < c.view and win[j, i] == DIRT:
                out[j, i] = (20, 60, 100)
        out[half, half] = PLAYER
        if self.cursor is not None:
            cx, cy = half + self.cursor[0], half + self.cursor[1]
            if 0 <= cx < c.view and 0 <= cy < c.view and (cx, cy) != (half, half):
                out[cy, cx] = np.minimum(out[cy, cx].astype(int) + 90, 255)
        return np.repeat(np.repeat(out, c.px_per_cell, axis=0), c.px_per_cell, axis=1)

    def close(self):
        pass
