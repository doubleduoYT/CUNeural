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
