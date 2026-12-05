"""Gymnasium wrapper that logs every step to CSV and records every frame.

Used for both training and evaluation so the *whole* training process can be
recorded (CLOUD-001 #4), with separate output prefixes per phase.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np

from cuneural.metrics import MetricsLogger
from cuneural.recording import SegmentedRecorder, ffmpeg_available


class RecordAndLog(gym.Wrapper):
    def __init__(self, env: gym.Env, logger: Optional[MetricsLogger], video_dir: Optional[str | Path],
                 tag: str, fps: float = 10.0, segment_seconds: float = 60.0, record_every: int = 1):
        super().__init__(env)
        self.logger = logger
        self.tag = tag
        self.video_dir = Path(video_dir) if video_dir else None
        self.fps = fps
        self.segment_seconds = segment_seconds
        self.record_every = max(1, int(record_every))
        self.recorder: Optional[SegmentedRecorder] = None
        self.segments: list = []
        self.episode = -1
        self._in_ep = False
        self._steps = 0
        self.data_source = getattr(env.unwrapped, "data_source", None)
        if self.data_source not in ("actual", "mock"):
            raise ValueError("wrapped env must declare data_source 'actual' or 'mock'")

    def _record(self) -> None:
        if self.video_dir is None or not ffmpeg_available():
            return
        if self._steps % self.record_every:
            return
        frame = self.env.render()
        if frame is None:
            return
        frame = np.asarray(frame)
        if self.recorder is None:
            h, w = frame.shape[:2]
            self.recorder = SegmentedRecorder(self.video_dir, w - w % 2, h - h % 2, fps=self.fps,
                                              data_source=self.data_source, prefix=self.tag,
                                              segment_seconds=self.segment_seconds)
        rh, rw = self.recorder.height, self.recorder.width
        if frame.shape[0] < rh or frame.shape[1] < rw:
            return  # window shrank; skip rather than crash the run
        self.recorder.write(np.ascontiguousarray(frame[:rh, :rw, :3]))

    def _end_episode(self, terminated: bool, truncated: bool, reason: str) -> None:
        if self.logger and self._in_ep:
            self.logger.end_episode(terminated, truncated, reason)
        self._in_ep = False

    def reset(self, **kwargs):
        if self._in_ep:
            self._end_episode(False, True, "reset_before_end")
        obs, info = self.env.reset(**kwargs)
        self.episode += 1
        if self.logger:
            self.logger.begin_episode(f"{self.tag}-{self.episode}", info.get("reset_reason", "reset"))
        self._in_ep = True
        self._record()
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._steps += 1
        if self.logger:
            self.logger.log_step(info.get("obs_timestamp", time.time()), info.get("requested_action", action),
                                 info.get("executed_action", action), r, info.get("reward_components", {}),
                                 term, trunc, info.get("end_reason", ""))
        self._record()
        if term or trunc:
            self._end_episode(term, trunc, info.get("end_reason", ""))
        return obs, r, term, trunc, info

    def finish(self) -> list:
        """Close the recorder (verifies segments). Safe to call twice."""
        if self._in_ep:
            self._end_episode(False, True, "interrupted")
        if self.recorder is not None:
            rec, self.recorder = self.recorder, None
            self.cadence = rec.cadence()
            self.segments = rec.close()
        return self.segments

    def close(self):
        try:
            self.finish()
        finally:
            super().close()
