"""Per-step and per-episode CSV metrics, with mandatory actual/mock labelling.

Fields follow PPO-001 (#3): requested and executed action, observation
timestamp, reward components, episode ID, terminated/truncated and reset
reason. Every row carries ``data_source`` (``"actual"`` or ``"mock"``) so mock
results can never be silently mixed with real-game results.
"""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence

DATA_SOURCES = ("actual", "mock")

STEP_FIELDS = (
    "data_source", "run_id", "episode_id", "step", "obs_timestamp",
    "requested_action", "executed_action", "reward_total",
)
STEP_TAIL_FIELDS = ("terminated", "truncated", "end_reason")
EPISODE_FIELDS = (
    "data_source", "run_id", "episode_id", "steps", "return", "wall_seconds",
    "terminated", "truncated", "end_reason", "reset_reason",
)


def _action_str(a) -> str:
    if a is None:
        return ""
    try:
        return json.dumps(a.tolist() if hasattr(a, "tolist") else a)
    except TypeError:
        return str(a)


class MetricsLogger:
    """Append-only CSV logger. Use as a context manager or call :meth:`close`."""

    def __init__(
        self,
        out_dir: str | Path,
        run_id: str,
        data_source: str,
        reward_components: Sequence[str],
    ):
        if data_source not in DATA_SOURCES:
            raise ValueError(f"data_source must be one of {DATA_SOURCES}, got {data_source!r}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.data_source = data_source
        self.components = tuple(reward_components)
        self._step_fields = STEP_FIELDS + tuple(f"r_{c}" for c in self.components) + STEP_TAIL_FIELDS
        self._steps_f = open(self.out_dir / "steps.csv", "a", newline="")
        self._eps_f = open(self.out_dir / "episodes.csv", "a", newline="")
        self._steps = csv.DictWriter(self._steps_f, fieldnames=self._step_fields)
        self._eps = csv.DictWriter(self._eps_f, fieldnames=EPISODE_FIELDS)
        if self._steps_f.tell() == 0:
            self._steps.writeheader()
        if self._eps_f.tell() == 0:
            self._eps.writeheader()
        self._episode: Optional[dict] = None

    # ------------------------------------------------------------------
    def begin_episode(self, episode_id: str, reset_reason: str) -> None:
        if self._episode is not None:
            raise RuntimeError("previous episode was not ended")
        self._episode = {
            "episode_id": episode_id, "reset_reason": reset_reason,
            "steps": 0, "return": 0.0, "t0": time.monotonic(),
        }

    def log_step(
        self,
        obs_timestamp: float,
        requested_action,
        executed_action,
        reward_total: float,
        components: Mapping[str, float],
        terminated: bool = False,
        truncated: bool = False,
        end_reason: str = "",
    ) -> None:
        ep = self._episode
        if ep is None:
            raise RuntimeError("log_step called outside an episode")
        unknown = set(components) - set(self.components)
        if unknown:
            raise KeyError(f"unregistered reward components: {sorted(unknown)}")
        row = {
            "data_source": self.data_source, "run_id": self.run_id,
            "episode_id": ep["episode_id"], "step": ep["steps"],
            "obs_timestamp": f"{obs_timestamp:.6f}",
            "requested_action": _action_str(requested_action),
            "executed_action": _action_str(executed_action),
            "reward_total": f"{reward_total:.6f}",
            "terminated": int(terminated), "truncated": int(truncated), "end_reason": end_reason,
        }
        for c in self.components:
            row[f"r_{c}"] = f"{float(components.get(c, 0.0)):.6f}"
        self._steps.writerow(row)
        ep["steps"] += 1
        ep["return"] += float(reward_total)

    def end_episode(self, terminated: bool, truncated: bool, end_reason: str) -> dict:
        ep = self._episode
        if ep is None:
            raise RuntimeError("end_episode called outside an episode")
        row = {
            "data_source": self.data_source, "run_id": self.run_id,
            "episode_id": ep["episode_id"], "steps": ep["steps"],
            "return": f"{ep['return']:.6f}",
            "wall_seconds": f"{time.monotonic() - ep['t0']:.3f}",
            "terminated": int(terminated), "truncated": int(truncated),
            "end_reason": end_reason, "reset_reason": ep["reset_reason"],
        }
        self._eps.writerow(row)
        self._steps_f.flush()
        self._eps_f.flush()
        self._episode = None
        return row

    def close(self) -> None:
        for f in (self._steps_f, self._eps_f):
            if not f.closed:
                f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(io.StringIO(f.read())))
