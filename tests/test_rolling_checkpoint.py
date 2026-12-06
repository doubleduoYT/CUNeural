import pytest

from cuneural.cli import save_latest


def test_failed_rolling_save_preserves_previous_checkpoint(tmp_path):
    metadata = {"backend": "vision", "model": "cnn"}

    class Agent:
        def save(self, path):
            path.write_bytes(b"complete")

    save_latest(Agent(), tmp_path, metadata)

    class InterruptedAgent:
        def save(self, path):
            path.write_bytes(b"partial")
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        save_latest(InterruptedAgent(), tmp_path, metadata)

    assert (tmp_path / "latest.zip").read_bytes() == b"complete"
