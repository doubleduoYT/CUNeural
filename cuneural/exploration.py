"""Reward new camera coverage estimated from persistent landmarks."""
import math

import cv2
import numpy as np


def with_red_progress_guard(config):
    return {**config, "vision": {**config["vision"], "guard_red_progress": True}}


def red_overlay(frame):
    """Detect broad red tint in the world view, excluding the HUD."""
    sample = frame[:frame.shape[0] * 15 // 16:12, ::12].astype(np.int16)
    blue, green, red = np.moveaxis(sample, -1, 0)
    return bool(((red >= 50) & (red - green >= 40) & (red - blue >= 40)).mean() > 0.35)


class ScreenExploration:
    def __init__(self, cell=24, capacity=75):
        self.cell = cell
        self.capacity = capacity
        self.reset()

    def reset(self):
        self.previous = None
        self.position = np.zeros(2)
        self.visited = {(0, 0)}
        self.stalled = 0

    def pause(self):
        self.previous = None
        self.stalled = 0

    def observe(self, frame, horizontal_input=False):
        # Downsample the world view, masking the HUD and subtitles.
        height, width = frame.shape[:2]
        crop = frame[height // 8:height * 4 // 5, width // 10:width * 9 // 10]
        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (320, 192), interpolation=cv2.INTER_AREA)
        previous, self.previous = self.previous, gray
        if previous is None:
            return 0, 0, False
        corners = cv2.goodFeaturesToTrack(previous, 80, 0.02, 7)
        if corners is None or len(corners) < 10:
            return 0, 0, False
        current, found, _ = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None)
        if current is None:
            return 0, 0, False
        back, returned, _ = cv2.calcOpticalFlowPyrLK(gray, previous, current, None)
        if back is None:
            return 0, 0, False
        stable = (found[:, 0] == 1) & (returned[:, 0] == 1)
        stable &= np.linalg.norm((back - corners)[:, 0], axis=1) < 0.8
        shifts = (current - corners)[stable, 0]
        if len(shifts) < 10:
            return 0, 0, False
        center = np.median(shifts, axis=0)
        inliers = np.linalg.norm(shifts - center, axis=1) < 1.5
        if inliers.mean() < 0.65 or np.linalg.norm(center) > 22:
            return 0, 0, False
        delta = -np.median(shifts[inliers], axis=0)
        delta[np.abs(delta) < 0.35] = 0
        self.position += delta
        cell = tuple(math.floor(value / self.cell + 0.5) for value in self.position)
        novel = cell not in self.visited and len(self.visited) < self.capacity
        if novel:
            self.visited.add(cell)
        self.stalled = self.stalled + 1 if horizontal_input and abs(delta[0]) < 0.45 else 0
        return int(novel), int(self.stalled >= 5), True
