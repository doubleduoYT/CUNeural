import cv2
import numpy as np

from cuneural.exploration import ScreenExploration


def test_camera_coverage_pays_on_first_visit_only():
    rng = np.random.default_rng(17)
    scene = rng.integers(0, 256, size=(400, 600, 3), dtype=np.uint8)
    tracker = ScreenExploration(cell=10)

    def translated(x):
        transform = np.float32([[1, 0, x], [0, 1, 0]])
        return cv2.warpAffine(scene, transform, (600, 400))

    tracker.observe(translated(0))
    assert sum(tracker.observe(translated(x), True)[0] for x in (-7, -14, -21, -28)) >= 1
    assert sum(tracker.observe(translated(x), True)[0] for x in (-21, -14, -7, 0)) == 0
    assert sum(tracker.observe(translated(x), True)[0] for x in (-7, -14, -21, -28)) == 0


def test_stationary_input_stalls_and_blank_view_cannot_pay():
    scene = np.random.default_rng(5).integers(0, 256, size=(400, 600, 3), dtype=np.uint8)
    tracker = ScreenExploration()
    tracker.observe(scene)
    for _ in range(4):
        assert tracker.observe(scene, True) == (0, 0, True)
    assert tracker.observe(scene, True) == (0, 1, True)
    assert tracker.observe(scene, False) == (0, 0, True)
    assert tracker.observe(np.zeros_like(scene), True) == (0, 0, False)


def test_red_overlay_gates_tracking_without_forgetting_coverage(monkeypatch):
    from cuneural.backends import Vision
    from cuneural.exploration import red_overlay

    vision = Vision.__new__(Vision)
    vision.settings = {"guard_red_progress": True}
    vision.lost_frames = 0
    vision.progress_detectors = set()
    vision.paid_signals = set()
    vision.last_state = {}
    vision.exploration = ScreenExploration()
    vision.exploration.visited.add((1, 0))
    vision.exploration.stalled = 4

    clean = np.full((400, 600, 3), 80, dtype=np.uint8)
    hud = clean.copy()
    hud[-20:, :] = (0, 0, 200)
    assert not red_overlay(hud)
    red = np.full_like(clean, (40, 40, 160))
    assert red_overlay(red)
    images = iter([red, clean])
    monkeypatch.setattr(vision, "frame", lambda: next(images))
    monkeypatch.setattr(vision, "input", lambda action: None)
    monkeypatch.setattr(vision, "detect", lambda frame: {"playing": True})

    _, blocked = vision.step({"keys": ["d"]})
    assert blocked["detected"]["red_overlay"]
    assert blocked["progress"] == 0
    assert not blocked["injury"]
    assert vision.exploration.previous is None
    assert vision.exploration.stalled == 0

    _, resumed = vision.step({"keys": ["d"]})
    assert not resumed["detected"]["red_overlay"]
    assert resumed["progress"] == 0
    assert resumed["camera_cells"] == 1
    assert vision.exploration.previous is not None
