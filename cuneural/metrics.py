"""Per-step and per-episode CSV metrics, with mandatory actual/mock labelling.

Fields follow PPO-001 (#3): requested and executed action, observation
timestamp, reward components, episode ID, terminated/truncated and reset
reason. Episodes record both the undiscounted ``return`` and the
``discounted_return`` (using the trainer's gamma) because potential-based
shaping is only invariant in the discounted objective.

Robustness: appending to existing CSVs requires an identical header
(otherwise columns would silently shift); episode IDs must be unique per
run_id; rewards must be finite; step rows are flushed every ``flush_every``
steps; closing with an open episode writes it with end_reason
``interrupted``. Every row carries ``data_source`` (``"actual"`` or ``"mock"``) so mock
results can never be silently mixed with real-game results.
"""

from __future__ import annotations

import csv
import io
import json
import math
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
    "data_source", "run_id", "episode_id", "steps", "return", "discounted_return", "wall_seconds",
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
        gamma: float = 0.99,
        flush_every: int = 100,
    ):
        if data_source not in DATA_SOURCES:
            raise ValueError(f"data_source must be one of {DATA_SOURCES}, got {data_source!r}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.data_source = data_source
        self.components = tuple(reward_components)
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = gamma
        self.flush_every = max(1, int(flush_every))
        self._step_fields = STEP_FIELDS + tuple(f"r_{c}" for c in self.components) + STEP_TAIL_FIELDS
        steps_path, eps_path = self.out_dir / "steps.csv", self.out_dir / "episodes.csv"
        _check_header(steps_path, self._step_fields)
        _check_header(eps_path, EPISODE_FIELDS)
        self._used_ids = {r["episode_id"] for r in read_csv(eps_path) if r["run_id"] == run_id} \
            if eps_path.exists() and eps_path.stat().st_size else set()
        self._steps_f = open(steps_path, "a", newline="")
        self._eps_f = open(eps_path, "a", newline="")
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
        if episode_id in self._used_ids:
            raise ValueError(f"episode_id {episode_id!r} already used in run {self.run_id!r}")
        self._used_ids.add(episode_id)
        self._episode = {
            "episode_id": episode_id, "reset_reason": reset_reason,
            "steps": 0, "return": 0.0, "disc_return": 0.0, "t0": time.monotonic(),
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
        values = [reward_total, obs_timestamp, *components.values()]
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError(f"non-finite reward/timestamp at step {ep['steps']}: {values}")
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
        ep["disc_return"] += (self.gamma ** ep["steps"]) * float(reward_total)
        ep["steps"] += 1
        ep["return"] += float(reward_total)
        if ep["steps"] % self.flush_every == 0:
            self._steps_f.flush()

    def end_episode(self, terminated: bool, truncated: bool, end_reason: str) -> dict:
        ep = self._episode
        if ep is None:
            raise RuntimeError("end_episode called outside an episode")
        row = {
            "data_source": self.data_source, "run_id": self.run_id,
            "episode_id": ep["episode_id"], "steps": ep["steps"],
            "return": f"{ep['return']:.6f}",
            "discounted_return": f"{ep['disc_return']:.6f}",
            "wall_seconds": f"{time.monotonic() - ep['t0']:.3f}",
            "terminated": int(terminated), "truncated": int(truncated),
            "end_reason": end_reason, "reset_reason": ep["reset_reason"],
        }
        self._eps.writerow(row)
        self._steps_f.flush()
        self._eps_f.flush()
        self._episode = None
        return row

    @property
    def in_episode(self) -> bool:
        return self._episode is not None

    def close(self) -> None:
        if self._episode is not None and not self._eps_f.closed:
            # Crash/timeout path: keep the partial episode, clearly marked.
            self.end_episode(False, True, "interrupted")
        for f in (self._steps_f, self._eps_f):
            if not f.closed:
                f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _check_header(path: Path, expected: Sequence[str]) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    if tuple(header) != tuple(expected):
        raise ValueError(f"{path} has a different schema; refusing to append "
                         f"(found {header}, expected {list(expected)}). Use a new out_dir.")


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(io.StringIO(f.read())))
