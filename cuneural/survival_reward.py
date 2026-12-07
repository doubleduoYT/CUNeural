"""Bridge-verified exploration and survival reward (fail closed).

Uses world positions and body signals reported by the bridge, never camera
motion, so camera shake, UI transitions and screen flicker cannot pay. Every
term is enabled only when its source signals are listed as verified
(docs/bridge/signals.md); unverified terms report 0 and say so in ``info``.

Terms (all per step, then the total is clipped):
  novelty      first visit of a 2-D world cell (capped per episode). Back-and-forth
               movement pays nothing, so short-term backtracking costs only the
               step cost and is free to pay off later.
  escape       one-off bonus for the first new cell after a stall (obstacle overcome).
  stall        small penalty per step once no new cell was reached for a while.
  wall_push    penalty when a move key is held but the player does not move.
  mining       verified terrain removal events (capped), off until verified.
  dig          small capped shaping for steps that damage a block (verified damage counter).
  vitals       capped improvements/deteriorations of verified vitals, off until verified.
  fall         verified large drop, off until verified.
  death        only if death is verified AND the context does not force the player alive.
  pickup       carried-item count rising above its episode maximum (verified "items"), capped:
               dropping and re-picking the same item pays nothing.
  nourish      a jump in hunger or thirst above nourish_min in one step (verified "eat" /
               "drink"): eating or drinking, not the slow natural drift. Capped per episode.
  step         constant cost.

Invalid samples (missing/non-finite position, teleports) pay nothing and latch
novelty off until ``reset`` (a respawn/scene change must start a new episode).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

VITAL_SIGNS = {  # signal -> +1 if higher is better, -1 if lower is better
    "hunger": +1, "thirst": +1, "blood_volume": +1, "consciousness": +1, "bleed_rate": -1,
    "pain_avg": -1, "shock": -1, "internal_bleeding": -1,
}


@dataclass
class RewardWeights:
    novelty: float = 0.2
    escape: float = 0.5
    stall: float = -0.01
    wall_push: float = -0.02
    mining: float = 0.3
    dig: float = 0.01             # per step with verified block damage (shaping), capped
    vitals: float = 0.05
    fall: float = -0.5
    death: float = -2.0
    pickup: float = 0.3
    nourish: float = 0.5
    step: float = -0.001
    clip: float = 1.0


@dataclass
class RewardConfig:
    cell_w: float = 6.0                    # world units per exploration cell
    cell_h: float = 4.0
    max_cells: int = 400                   # novelty cap per episode
    stall_after: int = 40                  # steps without a new cell before stall penalty
    wall_push_after: int = 3               # consecutive blocked move steps before penalty
    min_move: float = 0.05                 # |dx| below this while moving = blocked
    max_step_dist: float = 40.0            # larger jumps are treated as teleports (invalid)
    teleport: str = "latch"                # "latch": invalid until reset; "reanchor": skip that step only
    mining_cap: int = 50
    mining_per_cell: int = 0               # >0: at most this many paid blocks per exploration cell
                                           # (digging in place stops paying; digging *through* pays)
    dig_cap: int = 40                      # steps of dig shaping per episode
    fall_drop: float = 12.0
    vitals_step_cap: float = 0.2
    vitals_reward_recovery: bool = False   # False: only deterioration counts (natural recovery cannot be farmed)
    pickup_cap: int = 10                   # paid new-maximum pickups per episode
    nourish_min: float = 1.0               # one-step hunger/thirst rise that counts as eating/drinking
    nourish_cap: int = 5
    weights: RewardWeights = field(default_factory=RewardWeights)
    verified: frozenset = frozenset({"pos_x"})

    @classmethod
    def from_dict(cls, d: dict) -> "RewardConfig":
        d = dict(d)
        w = RewardWeights(**d.pop("weights", {}))
        verified = frozenset(d.pop("verified", ["pos_x"]))
        cfg = cls(weights=w, verified=verified, **d)
        for name, v in vars(w).items():
            if not math.isfinite(v):
                raise ValueError(f"weight {name} is not finite")
        return cfg


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class SurvivalReward:
    def __init__(self, config: RewardConfig):
        self.c = config
        self.reset(None)

    def enabled(self, *signals: str) -> bool:
        return all(s in self.c.verified for s in signals)

    def reset(self, state: Optional[dict]) -> None:
        self.visited: set = set()
        self.prev: Optional[dict] = None
        self.invalid_latched = False
        self.since_new = 0
        self.blocked = 0
        self.blocked_dirs: set = set()
        self.stuck_episode = False
        self.mined = 0
        self.mined_in: dict = {}
        self.dig_steps = 0
        self.inv_max = None
        self.pickups = self.nourished = 0
        self.stats = {"invalid": 0, "missing": 0, "stall_steps": 0, "wall_push_steps": 0,
                      "escapes": 0, "dead_ends": 0, "cells": 0, "mined": 0,
                      "max_dist": 0.0, "max_up": 0.0, "max_down": 0.0}
        self.origin = None
        if state is not None:
            if _finite(state.get("pos_x")):
                py = state.get("pos_y")
                self.origin = (state["pos_x"], py if _finite(py) and self.enabled("pos_y") else None)
            self._visit(state)
            self.prev = state

    # -- helpers -------------------------------------------------------------
    def _cell(self, s: dict):
        x = s.get("pos_x")
        y = s.get("pos_y") if self.enabled("pos_y") else 0.0
        if not _finite(x) or not _finite(y):
            return None
        return (math.floor(x / self.c.cell_w), math.floor(y / self.c.cell_h))

    def _visit(self, s: dict) -> bool:
        cell = self._cell(s)
        if cell is None or cell in self.visited:
            return False
        if len(self.visited) >= self.c.max_cells:
            return False
        self.visited.add(cell)
        self.stats["cells"] = len(self.visited)
        return True

    # -- main ----------------------------------------------------------------
    def step(self, state: Optional[dict], move: str = "none") -> tuple[float, dict, dict]:
        w = self.c.weights
        comp = {k: 0.0 for k in ("novelty", "escape", "stall", "wall_push", "mining", "dig", "vitals", "fall", "death",
                                 "pickup", "nourish")}
        comp["step"] = w.step
        info: dict = {"valid": True, "disabled": sorted(self._disabled_terms())}

        if not state or not state.get("player_found") or not self.enabled("pos_x"):
            self.stats["missing"] += 1
            info["valid"] = False
            return self._total(comp), comp, info
        x = state.get("pos_x")
        if not _finite(x):
            self.stats["invalid"] += 1
            info["valid"] = False
            return self._total(comp), comp, info
        if self.prev is not None and _finite(self.prev.get("pos_x")):
            dx = x - self.prev["pos_x"]
            dy = (state.get("pos_y") or 0) - (self.prev.get("pos_y") or 0) if self.enabled("pos_y") else 0.0
            if math.hypot(dx, dy) > self.c.max_step_dist:
                self.stats["teleports"] = self.stats.get("teleports", 0) + 1
                if self.c.teleport == "reanchor":
                    if self.origin is not None:   # distance stats follow real motion, not the jump
                        oy = self.origin[1] + dy if self.origin[1] is not None else None
                        self.origin = (self.origin[0] + dx, oy)
                    self.stats["invalid"] += 1
                    info.update(valid=False, reason="teleport: re-anchored")
                    self.prev = state
                    return self._total(comp), comp, info
                self.invalid_latched = True
        else:
            dx = 0.0
        if self.invalid_latched:
            self.stats["invalid"] += 1
            info.update(valid=False, reason="teleport latched until reset")
            self.prev = state
            return self._total(comp), comp, info

        # Reporting only (not rewarded): how far the player got from where the episode began.
        y = state.get("pos_y") if self.enabled("pos_y") else None
        if self.origin is None:
            self.origin = (x, y if _finite(y) else None)
        else:
            self.stats["max_dist"] = round(max(self.stats["max_dist"], abs(x - self.origin[0])), 2)
            if _finite(y) and self.origin[1] is not None:
                self.stats["max_up"] = round(max(self.stats["max_up"], y - self.origin[1]), 2)
                self.stats["max_down"] = round(max(self.stats["max_down"], self.origin[1] - y), 2)

        new = self._visit(state)
        if new:
            comp["novelty"] = w.novelty
            if self.stuck_episode:
                comp["escape"] = w.escape
                self.stats["escapes"] += 1
                info["escaped"] = True
            self.since_new, self.stuck_episode = 0, False
            self.blocked_dirs.clear()
        else:
            self.since_new += 1
        if self.since_new >= self.c.stall_after:
            comp["stall"] = w.stall
            self.stats["stall_steps"] += 1
            self.stuck_episode = True

        if move in ("left", "right") and abs(dx) < self.c.min_move:
            self.blocked += 1
            if self.blocked >= self.c.wall_push_after:
                comp["wall_push"] = w.wall_push
                self.stats["wall_push_steps"] += 1
                if move not in self.blocked_dirs:
                    self.blocked_dirs.add(move)
                    if self.blocked_dirs == {"left", "right"} and self.stuck_episode:
                        self.stats["dead_ends"] += 1
                        info["dead_end"] = True
        else:
            self.blocked = 0

        if self.enabled("terrain_removed"):
            removed = state.get("terrain_removed_delta")
            if _finite(removed) and removed > 0 and self.mined < self.c.mining_cap:
                n = min(int(removed), self.c.mining_cap - self.mined)
                if self.c.mining_per_cell > 0:
                    cell = self._cell(state)
                    used = self.mined_in.get(cell, 0)
                    n = max(0, min(n, self.c.mining_per_cell - used))
                    self.mined_in[cell] = used + n
                    if n == 0:
                        self.stats["mined_unpaid"] = self.stats.get("mined_unpaid", 0) + int(removed)
                self.mined += n
                self.stats["mined"] = self.mined
                comp["mining"] = w.mining * n

        since_d = state.get("since_last") or {}
        if self.enabled("block_damage") and _finite(since_d.get("block_damage_calls")) \
                and since_d["block_damage_calls"] > 0 and self.dig_steps < self.c.dig_cap:
            self.dig_steps += 1
            comp["dig"] = w.dig

        comp["vitals"] = self._vitals(state)

        since = state.get("since_last") or {}
        if self.enabled("max_drop", "fall_damage") and _finite(since.get("max_drop")) \
                and since["max_drop"] >= self.c.fall_drop:
            comp["fall"] = w.fall

        if self.enabled("items"):
            inv = (state.get("items") or {}).get("inv_count")
            if _finite(inv):
                if self.inv_max is None:
                    self.inv_max = inv
                elif inv > self.inv_max:
                    n = min(int(inv - self.inv_max), self.c.pickup_cap - self.pickups)
                    self.inv_max = inv
                    if n > 0:
                        self.pickups += n
                        self.stats["pickups"] = self.pickups
                        comp["pickup"] = w.pickup * n
        if self.prev is not None and self.nourished < self.c.nourish_cap:
            for sig, need in (("hunger", "eat"), ("thirst", "drink")):
                a, b = self.prev.get(sig), state.get(sig)
                if self.enabled(need) and _finite(a) and _finite(b) and b - a >= self.c.nourish_min:
                    self.nourished += 1
                    self.stats[f"{need}_events"] = self.stats.get(f"{need}_events", 0) + 1
                    comp["nourish"] = w.nourish
                    break

        forced = (state.get("context") or {}).get("forced_alive")
        if self.enabled("death") and forced is False and state.get("dead") is True:
            comp["death"] = w.death
            info["terminal"] = True

        self.prev = state
        return self._total(comp), comp, info

    def _vitals(self, s: dict) -> float:
        if self.prev is None:
            return 0.0
        total = 0.0
        for sig, sign in VITAL_SIGNS.items():
            if not self.enabled(sig):
                continue
            a, b = self.prev.get(sig), s.get(sig)
            if _finite(a) and _finite(b):
                delta = sign * (b - a)
                if delta > 0 and not self.c.vitals_reward_recovery:
                    continue
                total += delta
        cap = self.c.vitals_step_cap
        return self.c.weights.vitals * max(-cap, min(cap, total))

    def _disabled_terms(self) -> Iterable[str]:
        need = {"novelty": ("pos_x",), "mining": ("terrain_removed",), "dig": ("block_damage",), "fall": ("max_drop", "fall_damage"),
                "death": ("death",), "pickup": ("items",)}
        for term, sigs in need.items():
            if not self.enabled(*sigs):
                yield term
        if not any(self.enabled(s) for s in VITAL_SIGNS):
            yield "vitals"

    def _total(self, comp: dict) -> float:
        t = sum(comp.values())
        return max(-self.c.weights.clip, min(self.c.weights.clip, t))
