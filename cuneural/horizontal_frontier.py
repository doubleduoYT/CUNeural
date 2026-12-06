"""Opt-in, 1-D exploration accounting for a verified movement experiment.

Not a game adapter or a survival reward. Use only after a genuinely fresh
episode and calibrated world-coordinate samples. Never infer coordinates from
screen changes or turn on this helper for unverified signals.
"""
from dataclasses import dataclass
import math


def _finite(value):
    return (type(value) in (int, float) and math.isfinite(value))


@dataclass(frozen=True)
class FrontierSample:
    valid: bool
    new_cells: int
    paid_cells: int
    total_paid: int
    stagnant_samples: int
    reason: str | None = None


class HorizontalFrontier:
    """Count new quantized extremes on either side of an episode's start.

    The sequence number is the caller's consecutive sample ordinal (not
    Unity's frame count). Missing, stale, unverified, or implausible samples
    latch a fault until the next independently verified reset. The caller
    must abort/mark that measurement invalid, not fabricate a death.
    """

    def __init__(self, *, quantum, max_delta, max_paid_cells):
        if not _finite(quantum) or quantum <= 0:
            raise ValueError("quantum must be finite and positive")
        if not _finite(max_delta) or max_delta <= 0:
            raise ValueError("max_delta must be finite and positive")
        if type(max_paid_cells) is not int or max_paid_cells < 1:
            raise ValueError("max_paid_cells must be a positive integer")
        self.quantum = quantum
        self.max_delta = max_delta
        self.max_paid_cells = max_paid_cells
        self._episode = None
        self._seen = set()

    def begin(self, episode_id, pos_x, *, verified, fresh_reset):
        if fresh_reset is not True or verified is not True or not _finite(pos_x):
            raise ValueError("verified position and fresh reset required")
        if not isinstance(episode_id, str) or not episode_id or episode_id in self._seen:
            raise ValueError("unique episode ID required")
        self._seen.add(episode_id)
        self._episode = episode_id
        self._origin = self._last = float(pos_x)
        self._ordinal = 0
        self._left = self._right = self._paid = self._stagnant = 0
        self._fault = None

    def _invalid(self, reason):
        self._fault = self._fault or reason
        return FrontierSample(False, 0, 0, self._paid, self._stagnant, self._fault)

    def observe(self, episode_id, ordinal, pos_x, *, verified):
        if self._episode is None:
            raise RuntimeError("begin must follow an independently verified reset")
        if self._fault:
            return self._invalid(self._fault)
        if (episode_id != self._episode or type(ordinal) is not int
                or ordinal != self._ordinal + 1):
            return self._invalid("episode_or_sequence_mismatch")
        if verified is not True or not _finite(pos_x):
            return self._invalid("unverified_position")
        x = float(pos_x)
        if abs(x - self._last) > self.max_delta:
            return self._invalid("implausible_displacement")
        offset = (x - self._origin) / self.quantum
        if not math.isfinite(offset):
            return self._invalid("nonfinite_offset")
        left = max(self._left, math.floor(max(0.0, -offset)))
        right = max(self._right, math.floor(max(0.0, offset)))
        new = (left - self._left) + (right - self._right)
        paid = min(new, self.max_paid_cells - self._paid)
        self._left, self._right = left, right
        self._last, self._ordinal = x, ordinal
        self._paid += paid
        self._stagnant = 0 if new else self._stagnant + 1
        return FrontierSample(True, new, paid, self._paid, self._stagnant)
