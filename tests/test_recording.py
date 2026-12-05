import numpy as np
import pytest

from cuneural.recording import RecordingError, SegmentedRecorder, ffmpeg_available, probe

import os

# CI sets CUNEURAL_REQUIRE_FFMPEG=1 so these tests fail instead of silently skipping.
if os.environ.get("CUNEURAL_REQUIRE_FFMPEG") == "1" and not ffmpeg_available():
    raise RuntimeError("CUNEURAL_REQUIRE_FFMPEG=1 but ffmpeg/ffprobe are missing")
pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not installed")


def _frames(n, h=72, w=64):
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:, (i * 2) % w] = 255
        yield f


@pytest.mark.parametrize("container", ["mkv", "mp4"])
def test_segments_are_verified(tmp_path, container):
    rec = SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock",
                            segment_seconds=1.0, container=container)
    for f in _frames(35):
        rec.write(f)
    segs = rec.close()
    assert len(segs) >= 3
    assert sum(s.frames for s in segs) == 35
    assert all(s.codec == "h264" and (s.width, s.height) == (64, 72) for s in segs)
    assert all("_mock_" in s.path.name for s in segs)


def test_wrong_frame_shape_rejected(tmp_path):
    rec = SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock")
    with pytest.raises(ValueError):
        rec.write(np.zeros((10, 10, 3), np.uint8))
    rec.write(next(_frames(1)))
    rec.close()


def test_label_mismatch_is_detected(tmp_path):
    rec = SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock", prefix="x")
    for f in _frames(5):
        rec.write(f)
    rec.close()
    # Pretend the same files were claimed as actual footage -> must fail.
    rec2 = SegmentedRecorder.__new__(SegmentedRecorder)
    rec2.out_dir, rec2._glob, rec2.data_source, rec2.frames_written = tmp_path, "x_mock_*.mkv", "actual", 5
    with pytest.raises(RecordingError):
        rec2.verify()


def test_invalid_args(tmp_path):
    with pytest.raises(ValueError):
        SegmentedRecorder(tmp_path, 63, 72, fps=10, data_source="mock")
    with pytest.raises(ValueError):
        SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="fake")


def test_existing_segments_are_not_overwritten_or_mixed(tmp_path):
    rec = SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock", prefix="same")
    rec.write(next(_frames(1)))
    rec.close()
    with pytest.raises(RecordingError, match="refusing"):
        SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock", prefix="same")
    # a different prefix in the same dir only sees its own segments
    rec2 = SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock", prefix="other")
    for f in _frames(3):
        rec2.write(f)
    assert sum(s.frames for s in rec2.close()) == 3


def test_encoder_failure_is_reported(tmp_path):
    rec = SegmentedRecorder(tmp_path, 64, 72, fps=10, data_source="mock", codec="no_such_encoder")
    with pytest.raises(RecordingError):
        for f in _frames(500):  # ffmpeg exits early -> broken pipe on write, or non-zero on close
            rec.write(f)
        rec.close()


def test_large_volume_does_not_block(tmp_path):
    rec = SegmentedRecorder(tmp_path, 320, 240, fps=30, data_source="mock", segment_seconds=2)
    rng = np.random.default_rng(0)
    for _ in range(150):
        rec.write(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8))
    assert sum(s.frames for s in rec.close(timeout=120)) == 150


def test_cadence_is_measured_from_write_times(tmp_path):
    rec = SegmentedRecorder(tmp_path, 64, 72, fps=30, data_source="mock")
    for i, f in enumerate(_frames(11)):
        rec.write(f, timestamp=i * 0.2)  # actually captured at 5 fps
    c = rec.cadence()
    rec.close()
    assert c.frames == 11 and c.nominal_fps == 30
    assert c.measured_fps == pytest.approx(5.0) and c.max_gap_s == pytest.approx(0.2)
