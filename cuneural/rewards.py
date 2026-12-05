"""Game-agnostic reward composition with explicit anti-reward-hacking rules.

This module never reads the game directly. Callers (the real-game adapter or
the mock env) pass in *already observed* quantities:

* ``signature``  - a hashable, coarse summary of "where the agent is / what it
  sees" (e.g. :func:`frame_signature` of the captured frame).
* ``status``     - mapping of verified status signals normalised to ``[0, 1]``
  where 1 is best (e.g. ``{"health": 0.8}``). A signal that is not available
  on this step must be ``None`` or absent; it is then ignored on both sides of
  the transition instead of being guessed.
* ``events``     - iterable of verified, discrete event IDs (e.g.
  ``"layer_2_reached"``).

Anti-hacking guarantees (each covered by tests/test_rewards.py):

1. Novelty pays only on the *first* visit of a signature within an episode and
   is capped per episode, so oscillating between known places earns nothing.
2. Status rewards are potential-based shaping ``F = gamma * Phi(s') - Phi(s)``
   with non-negative potentials. Any closed loop (e.g. get hurt, then heal back
   to the same state) sums to ``(gamma - 1) * sum(Phi) <= 0``. A signal that is
   briefly unobservable does NOT reset the comparison: shaping is always taken
   against the *last observed* value (the anchor), so hiding an injury behind
   a gap (``1 -> None -> 0.2 -> 1``) still pays the injury. With gaps this is a
   conservative approximation of PBRS; exact policy invariance holds only for
   gap-free signals and when ``gamma`` equals the trainer's discount.
3. Milestones pay once per episode per registered event ID; unknown IDs pay 0.
4. Stagnation (no new signature, no milestone, and no status potential above
   the episode's best so far, for N steps) is reported as a *truncation* request, not as reward, so idling in
   a safe spot cannot be farmed and is not confused with a game-over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Iterable, Mapping, Optional

import numpy as np

StatusMap = Mapping[str, Optional[float]]


def frame_signature(frame: np.ndarray, grid: tuple[int, int] = (8, 8), levels: int = 8) -> bytes:
    """Coarse, noise-tolerant signature of an image.

    The frame (H x W or H x W x C, any numeric dtype) is converted to grayscale,
    block-averaged onto ``grid`` cells and quantised to ``levels`` brightness
    levels. Small flicker or compression noise therefore maps to the same
    signature, which prevents "novelty" farming via visual noise.
    """
    src = np.asarray(frame)
    # Integer frames are assumed 0..255; float frames are assumed 0..1.
    scale = 1.0 if np.issubdtype(src.dtype, np.integer) else 255.0
    arr = src.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D or 3D frame, got shape {arr.shape}")
    gh, gw = grid
    h, w = arr.shape
    if h < gh or w < gw:
        raise ValueError(f"frame {arr.shape} smaller than grid {grid}")
    # Crop so the frame divides evenly into grid blocks.
    arr = arr[: h - h % gh, : w - w % gw]
    blocks = arr.reshape(gh, arr.shape[0] // gh, gw, arr.shape[1] // gw).mean(axis=(1, 3))
    q = np.clip((blocks * scale) / 256.0 * levels, 0, levels - 1).astype(np.uint8)
    return q.tobytes()


@dataclass
class RewardConfig:
    novelty_reward: float = 0.05
    novelty_cap_per_episode: float = 5.0
    # For bytes signatures (e.g. frame_signature): a signature whose every
    # cell is within this many quantisation levels of an already visited one
    # counts as a revisit. Absorbs flips at quantisation boundaries caused by
    # noise/camera shake. 0 = exact match only. Tune on real frames.
    novelty_tolerance: int = 0
    status_weights: dict[str, float] = field(default_factory=dict)
    status_scale: float = 1.0
    gamma: float = 0.99
    milestones: dict[str, float] = field(default_factory=dict)
    step_cost: float = 0.0
    stagnation_steps: Optional[int] = 500

    def __post_init__(self) -> None:
        scalars = {"novelty_reward": self.novelty_reward, "novelty_cap_per_episode": self.novelty_cap_per_episode,
                   "status_scale": self.status_scale, "gamma": self.gamma, "step_cost": self.step_cost}
        scalars.update({f"status_weights[{k}]": v for k, v in self.status_weights.items()})
        scalars.update({f"milestones[{k}]": v for k, v in self.milestones.items()})
        for name, v in scalars.items():
            if not np.isfinite(float(v)):
                raise ValueError(f"{name} must be finite, got {v!r}")
        if self.novelty_tolerance < 0:
            raise ValueError("novelty_tolerance must be >= 0")
        if self.status_scale < 0:
            raise ValueError("status_scale must be >= 0")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        for name, w in self.status_weights.items():
            if w < 0:
                raise ValueError(f"status weight {name!r} must be >= 0 (non-negative potential)")
        if self.novelty_reward < 0 or self.novelty_cap_per_episode < 0:
            raise ValueError("novelty reward and cap must be >= 0")
        if self.step_cost < 0:
            raise ValueError("step_cost is a cost; give a non-negative magnitude")
        if self.stagnation_steps is not None and self.stagnation_steps <= 0:
            raise ValueError("stagnation_steps must be positive or None")


def check_trainer_gamma(config: RewardConfig, trainer_gamma: float, tol: float = 1e-9) -> None:
    """Raise if shaping gamma differs from the RL trainer's discount factor."""
    if abs(config.gamma - float(trainer_gamma)) > tol:
        raise ValueError(f"RewardConfig.gamma={config.gamma} != trainer gamma={trainer_gamma}; "
                         "potential-based shaping is only policy-invariant when they match")


@dataclass
class RewardBreakdown:
    total: float
    components: dict[str, float]
    stagnated: bool
    new_signature: bool
    paid_milestones: tuple[str, ...]
    ignored_events: tuple[str, ...]


COMPONENT_NAMES = ("novelty", "status_shaping", "milestone", "step_cost")


class RewardComposer:
    """Stateful per-episode reward calculator. Call :meth:`reset` per episode."""

    def __init__(self, config: RewardConfig):
        self.config = config
        self.reset()

    # -- episode lifecycle -------------------------------------------------
    def reset(self, signature: Optional[Hashable] = None, status: Optional[StatusMap] = None) -> None:
        self._visits: dict[Hashable, int] = {}
        self._visited_arr: Optional[np.ndarray] = None  # rows of bytes signatures
        self._visited_keys: list[bytes] = []
        self._novelty_paid = 0.0
        self._milestones_paid: set[str] = set()
        # Last *observed* value per signal; None until first observed.
        self._anchor: dict[str, Optional[float]] = self._clean_status(status)
        self._steps_since_progress = 0
        self._best_potential = self._potential(self._anchor)
        if signature is not None:
            self._visit(signature)  # the start position is not "new"

    @property
    def visited_count(self) -> int:
        return len(self._visits)

    @property
    def milestones_paid(self) -> frozenset[str]:
        return frozenset(self._milestones_paid)

    # -- internals ---------------------------------------------------------
    def _visit(self, signature: Hashable) -> int:
        """Record a visit and return the visit count of the matched signature."""
        tol = self.config.novelty_tolerance
        if tol > 0 and isinstance(signature, (bytes, bytearray)):
            row = np.frombuffer(bytes(signature), np.uint8).astype(np.int16)
            if self._visited_arr is not None and self._visited_arr.shape[1] == row.size:
                dist = np.abs(self._visited_arr - row).max(axis=1)
                i = int(dist.argmin())
                if dist[i] <= tol:
                    key = self._visited_keys[i]
                    self._visits[key] += 1
                    return self._visits[key]
            arr = row[None, :]
            self._visited_arr = arr if self._visited_arr is None else np.vstack([self._visited_arr, arr])
            self._visited_keys.append(bytes(signature))
            self._visits[bytes(signature)] = 1
            return 1
        n = self._visits.get(signature, 0) + 1
        self._visits[signature] = n
        return n

    def _clean_status(self, status: Optional[StatusMap]) -> dict[str, Optional[float]]:
        out: dict[str, Optional[float]] = {}
        for name in self.config.status_weights:
            v = None if status is None else status.get(name)
            if v is not None:
                v = float(v)
                if not np.isfinite(v):
                    v = None
                else:
                    v = min(1.0, max(0.0, v))
            out[name] = v
        return out

    def _potential(self, status: dict) -> float:
        return sum(w * status[n] for n, w in self.config.status_weights.items() if status.get(n) is not None)

    def _update_status(self, cur: dict, terminated: bool) -> float:
        """Shaping against the last observed anchor; updates anchors in place."""
        shaping = 0.0
        g = self.config.gamma
        for name, w in self.config.status_weights.items():
            a, c = self._anchor.get(name), cur.get(name)
            if a is None:
                if c is not None:
                    # First observation: anchor it without reward, and raise the
                    # best-so-far so this is not counted as progress either.
                    self._anchor[name] = c
                    self._best_potential += w * c
                continue
            if terminated:
                shaping += -w * a  # Phi(terminal) = 0
                continue
            if c is None:
                continue  # not observed this step: keep the anchor, pay nothing
            shaping += g * w * c - w * a
            self._anchor[name] = c
        return shaping * self.config.status_scale

    # -- main entry --------------------------------------------------------
    def step(
        self,
        signature: Optional[Hashable] = None,
        status: Optional[StatusMap] = None,
        events: Iterable[str] = (),
        terminated: bool = False,
    ) -> RewardBreakdown:
        cfg = self.config
        comp = dict.fromkeys(COMPONENT_NAMES, 0.0)

        new_sig = False
        if signature is not None:
            if self._visit(signature) == 1:
                new_sig = True
                room = max(0.0, cfg.novelty_cap_per_episode - self._novelty_paid)
                pay = min(cfg.novelty_reward, room)
                self._novelty_paid += pay
                comp["novelty"] = pay
        # Only *paid* novelty counts as progress: once the cap is exhausted,
        # new screen signatures (menus, flicker, camera) cannot keep the
        # episode alive.
        novelty_progress = comp["novelty"] > 0.0

        comp["status_shaping"] = self._update_status(self._clean_status(status), terminated)
        # Healing back to a previous level is NOT progress (otherwise an
        # injure/heal loop would dodge stagnation truncation). Only a new
        # episode-best potential counts.
        pot = self._potential(self._anchor)
        status_improved = pot > self._best_potential + 1e-9
        self._best_potential = max(self._best_potential, pot)

        paid, ignored = [], []
        for ev in events:
            if ev in cfg.milestones:
                if ev not in self._milestones_paid:
                    self._milestones_paid.add(ev)
                    comp["milestone"] += cfg.milestones[ev]
                    paid.append(ev)
            else:
                ignored.append(ev)

        comp["step_cost"] = -cfg.step_cost

        progressed = novelty_progress or bool(paid) or status_improved
        self._steps_since_progress = 0 if progressed else self._steps_since_progress + 1
        stagnated = cfg.stagnation_steps is not None and self._steps_since_progress >= cfg.stagnation_steps

        return RewardBreakdown(
            total=float(sum(comp.values())),
            components=comp,
            stagnated=stagnated,
            new_signature=new_sig,
            paid_milestones=tuple(paid),
            ignored_events=tuple(ignored),
        )
