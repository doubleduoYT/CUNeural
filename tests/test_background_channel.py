import pytest
from scripts.run_background import Channel


def test_sequence_and_atomic_command(tmp_path):
    ch = Channel(tmp_path)
    assert ch.send("capture") == 1
    assert (tmp_path / "command.txt").read_text() == "1 capture"
    ch.stop()
    assert (tmp_path / "command.txt").read_text() == "2 stop"
    assert not (tmp_path / "command.tmp").exists()


def test_valid_action(tmp_path, monkeypatch):
    ch = Channel(tmp_path)
    monkeypatch.setattr(ch, "call", lambda command: command)
    assert ch.action("left", 0, .5, .5, .17) == "step 1 0 0.500000 0.500000 170"


@pytest.mark.parametrize("move,mouse,x,y,seconds", [
    ("jump", 0, .5, .5, .17), ("left", 2, .5, .5, .17),
    ("left", 0, float("nan"), .5, .17), ("left", 0, .5, 1.1, .17),
    ("left", 0, .5, .5, 3.1), ("left", 0, .5, .5, .01),
])
def test_reject_invalid_actions(tmp_path, move, mouse, x, y, seconds):
    with pytest.raises(ValueError):
        Channel(tmp_path).action(move, mouse, x, y, seconds)
    assert not (tmp_path / "command.txt").exists()
