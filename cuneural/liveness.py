"""When a long-play life should end so the caller relaunches the game (a fresh expedition).

Liveness only: these signals decide restarts and are never used for reward (death is not a
verified reward signal; docs/bridge/signals.md).

- game_exited: the game process ended.
- dead: the bridge reports the player dead (Body.alive false or the death screen shown) for
  ``dead_steps`` steps in a row. Before the bridge sent this field, a death left the body in
  place, so player_found stayed true and nothing restarted (owner report, play run 47835037575).
- player_lost: no player for ``lost_steps`` steps in a row.
- frozen: the player's position moved less than ``frozen_dist`` units over ``frozen_steps``
  steps. A fallback for a death the bridge cannot see; a live but stuck expedition is also
  worth a fresh start.
"""

from __future__ import annotations

from collections import deque


class Liveness:
    def __init__(self, lost_steps: int = 15, dead_steps: int = 3, frozen_steps: int = 300,
                 frozen_dist: float = 0.5):
        self.lost_steps, self.dead_steps = lost_steps, dead_steps
        self.frozen_steps, self.frozen_dist = frozen_steps, frozen_dist
        self.lost = self.dead = 0
        self.pos: deque = deque(maxlen=max(1, frozen_steps))

    def update(self, sig: dict, game_exited: bool = False) -> str | None:
        sig = sig or {}
        self.lost = self.lost + 1 if sig.get("player_found") is False else 0
        self.dead = self.dead + 1 if sig.get("dead") is True else 0
        x, y = sig.get("pos_x"), sig.get("pos_y")
        if x is not None and y is not None:
            self.pos.append((float(x), float(y)))
        if game_exited:
            return "game_exited"
        if self.dead >= self.dead_steps:
            return "dead"
        if self.lost >= self.lost_steps:
            return "player_lost"
        if self.frozen_steps and len(self.pos) >= self.frozen_steps:
            xs, ys = [p[0] for p in self.pos], [p[1] for p in self.pos]
            if max(max(xs) - min(xs), max(ys) - min(ys)) < self.frozen_dist:
                return "frozen"
        return None
