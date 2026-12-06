"""Curriculum stages 0-12 with objective promotion gates.

A stage is *available* only when every control and signal it needs is verified
(docs/bridge/signals.md); otherwise it reports which ones are missing instead of
pretending. Promotion needs evaluation over at least ``min_seeds`` seeds from
the same data source, and every metric threshold met by the mean. Mock
promotions are kept separate from game promotions.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Stage:
    index: int
    name: str
    needs: tuple = ()                       # verified signals / controls
    gates: dict = field(default_factory=dict)  # metric -> (op, threshold), applied to eval means


STAGES = (
    Stage(0, "bridge and capture sanity", ("pos_x",), {"invalid_rate": ("<=", 0.02)}),
    Stage(1, "horizontal movement", ("pos_x", "move"), {"cells": (">=", 6)}),
    Stage(2, "stop pushing walls", ("pos_x", "move"), {"cells": (">=", 8), "wall_push_rate": ("<=", 0.10)}),
    Stage(3, "jump over steps", ("pos_x", "pos_y", "jump"), {"cells": (">=", 10), "max_rise": (">=", 1)}),
    Stage(4, "up-then-down detours", ("pos_x", "pos_y", "jump"), {"escapes": (">=", 1), "cells": (">=", 12)}),
    Stage(5, "mining discovery", ("pos_x", "aim", "mine", "terrain_removed"), {"mined": (">=", 1)}),
    Stage(6, "mine to get past obstacles", ("pos_x", "aim", "mine", "terrain_removed"),
          {"mined": (">=", 2), "escapes": (">=", 1), "cells": (">=", 14)}),
    Stage(7, "long exploration with backtracking", ("pos_x", "pos_y"),
          {"cells": (">=", 25), "stall_rate": ("<=", 0.30)}),
    Stage(8, "vertical exploration", ("pos_x", "pos_y"), {"vertical_cells": (">=", 4)}),
    Stage(9, "pick up items / inventory", ("ui_inventory", "item_count"), {"items_picked": (">=", 1)}),
    Stage(10, "treat injuries", ("ui_health", "bleed_rate", "pain_avg"), {"treatments": (">=", 1)}),
    Stage(11, "eat and drink", ("hunger", "thirst", "ui_inventory"), {"vitals_restored": (">=", 1)}),
    Stage(12, "crafting", ("ui_crafting", "item_count"), {"crafted": (">=", 1)}),
)

OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}


def missing(stage: Stage, verified: set) -> list:
    return [n for n in stage.needs if n not in verified]


def evaluate_gate(stage: Stage, means: dict, n_seeds: int, min_seeds: int = 5) -> dict:
    """Returns {'passed': bool, 'failed': {metric: (value, op, threshold)}, ...}."""
    failed = {}
    for metric, (op, thr) in stage.gates.items():
        v = means.get(metric)
        if v is None or not OPS[op](v, thr):
            failed[metric] = (v, op, thr)
    enough = n_seeds >= min_seeds
    return {"passed": enough and not failed, "failed": failed, "enough_seeds": enough}


class Curriculum:
    def __init__(self, verified: set, source: str, min_seeds: int = 5):
        self.verified, self.source, self.min_seeds = set(verified), source, min_seeds
        self.stage = 0
        self.history: list = []

    def available(self) -> list:
        return [s.index for s in STAGES if not missing(s, self.verified)]

    def current(self) -> Stage:
        return STAGES[self.stage]

    def report(self, means: dict, n_seeds: int, source: str) -> dict:
        """Feed one evaluation; promotes to the next *available* stage when the gate passes."""
        st = self.current()
        if source != self.source:
            raise ValueError(f"evaluation source {source} does not match curriculum source {self.source}")
        miss = missing(st, self.verified)
        if miss:
            res = {"stage": st.index, "passed": False, "blocked_by_unverified": miss}
        else:
            res = {"stage": st.index, **evaluate_gate(st, means, n_seeds, self.min_seeds)}
        if res["passed"]:
            nxt = [i for i in self.available() if i > st.index]
            if nxt:
                self.stage = nxt[0]
            res["promoted_to"] = self.stage if nxt else None
        self.history.append({**res, "source": source})
        return res


def episode_metrics(stats: dict, steps: int, extra: dict | None = None) -> dict:
    """Converts SurvivalReward.stats of one episode into gate metrics."""
    steps = max(steps, 1)
    m = {"cells": stats.get("cells", 0), "mined": stats.get("mined", 0), "escapes": stats.get("escapes", 0),
         "wall_push_rate": stats.get("wall_push_steps", 0) / steps, "stall_rate": stats.get("stall_steps", 0) / steps,
         "invalid_rate": (stats.get("invalid", 0) + stats.get("missing", 0)) / steps}
    m.update(extra or {})
    return m
