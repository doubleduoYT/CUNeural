"""Experimental depth frontier: rewards only newly reached, settled lower cells.

Coordinates are world Y (down is negative), not screen coordinates. One tracker
per research run; scene/body changes and discontinuities latch it off, rather
than guessing a layer transition. Grounded/health proxies are not proof of
injury-free descent. Layer and quest rewards need independently verified IDs.
"""
from dataclasses import dataclass
import math


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


@dataclass
class DepthFrontier:
    cell: float = 4.0
    per_cell: float = .18
    max_cells: int = 400
    max_step: float = 120.0
    max_landing_drop: float = 12.0

    def __post_init__(self):
        self.previous = None
        self.identity = None
        self.frontier = None
        self.last_ground = None
        self.paid = 0
        self.invalid = False
        self.pending = None

    def _point(self, s):
        if not s or s.get("player_found") is not True:
            return None
        x, y = s.get("pos_x"), s.get("pos_y")
        if not finite(x) or not finite(y):
            return None
        return x, y

    def update(self, s):
        p = self._point(s)
        ident = (s or {}).get("depth_identity")
        if p is None or not ident:
            self.invalid = True
            return 0.0
        x, y = p
        grounded = s.get("grounded") is True
        if self.previous is None:
            self.identity = ident
            self.previous = p
            self.frontier = math.floor(y/self.cell)
            self.last_ground = y if grounded else None
            return 0.0
        if ident != self.identity or math.dist(self.previous, p) > self.max_step:
            self.invalid = True
        self.previous = p
        if self.invalid:
            return 0.0
        if not grounded:
            # Airborne progress is never immediately rewarded.
            self.pending = None
            return 0.0
        current = math.floor(y / self.cell)
        old_ground = self.last_ground
        self.last_ground = y
        drop = (s.get("since_last") or {}).get("max_drop")
        conscious = s.get("consciousness")
        if old_ground is None or old_ground-y > self.max_landing_drop or not finite(drop) or drop > self.max_landing_drop or not finite(conscious) or conscious < 99:
            # Consume unsafe/unknown landing frontier without paying for it.
            self.frontier = min(self.frontier, current)
            self.pending = None
            return 0.0
        if current >= self.frontier:
            self.pending = None
            return 0.0
        # Require another grounded observation in the same or deeper cell.
        if self.pending is None or current > self.pending:
            self.pending = current
            return 0.0
        cells = min(self.frontier-current, self.max_cells-self.paid, 3)
        self.frontier = current
        self.pending = None
        self.paid += cells
        return self.per_cell * cells
