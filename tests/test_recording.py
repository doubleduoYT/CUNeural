import numpy as np
import pytest

from cuneural.recording import RecordingError, SegmentedRecorder, ffmpeg_available, probe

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
