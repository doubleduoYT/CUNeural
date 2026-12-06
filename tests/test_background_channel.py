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


from types import SimpleNamespace
from scripts.run_background import mining_evidence


def test_extended_action(tmp_path, monkeypatch):
    ch = Channel(tmp_path)
    monkeypatch.setattr(ch, "call", lambda command: command)
    d = SimpleNamespace(move="left", jump=True, mouse="right_hold", key="r", aim=(0.0, 0.0))
    assert ch.extended_action(d, .17) == "step2 1 1 3 5 1 0.000000 -0.000000 170"


def test_mining_evidence_requires_matching_counters():
    d = SimpleNamespace(mouse="left_hold")
    before = {"terrain": {"removed_total": 10, "damage_calls_total": 20}}
    after = {"terrain": {"removed_total": 11, "damage_calls_total": 23},
             "since_last": {"blocks_removed": 1}}
    result = {"mouse_reads": 5, "cursor_reads": 9}
    assert mining_evidence(before, after, d, result) == 1
    assert mining_evidence(before, after, d, {"mouse_reads": 0}) == 0
    assert mining_evidence(before, {**after, "since_last": {"blocks_removed": 2}}, d, result) == 0
    assert mining_evidence(before, after, SimpleNamespace(mouse="none"), result) == 0


def test_capture_retries_same_sequence_on_windows_sharing_violation(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from pathlib import Path
    ch = Channel(tmp_path)
    reply = tmp_path / "reply_1.json"
    image = tmp_path / "frame_1.png"
    reply.write_text('{"ok":true,"seq":1,"frame":7}')
    assert cv2.imwrite(str(image), np.zeros((84,84,3),dtype=np.uint8))
    read_text, read_bytes, unlink = Path.read_text, Path.read_bytes, Path.unlink
    seen = {"reply":0,"image":0}
    def locked_reply(self,*a,**kw):
        if self == reply:
            seen["reply"] += 1
            if seen["reply"] == 1:
                raise PermissionError("simulated sharing violation")
            if seen["reply"] == 2:
                return '{"ok":'
        return read_text(self,*a,**kw)
    def locked_image(self,*a,**kw):
        if self == image:
            seen["image"] += 1
            if seen["image"] == 1:
                raise PermissionError("simulated sharing violation")
        return read_bytes(self,*a,**kw)
    def locked_cleanup(self,*a,**kw):
        if self == reply:
            raise PermissionError("simulated cleanup lock")
        return unlink(self,*a,**kw)
    monkeypatch.setattr(Path,"read_text",locked_reply)
    monkeypatch.setattr(Path,"read_bytes",locked_image)
    monkeypatch.setattr(Path,"unlink",locked_cleanup)
    frame, result = ch.call("capture", timeout=2)
    assert frame.shape == (768,1024,3)
    assert result["frame"] == 7
    assert ch.seq == 1
    assert (tmp_path/"command.txt").read_text() == "1 capture"
    assert seen["reply"] >= 4 and seen["image"] == 2


def test_capture_permanent_lock_times_out_without_replay(tmp_path, monkeypatch):
    from pathlib import Path
    ch = Channel(tmp_path)
    read_text = Path.read_text
    def locked(self,*a,**kw):
        if self.name == "reply_1.json":
            raise PermissionError("simulated permanent lock")
        return read_text(self,*a,**kw)
    monkeypatch.setattr(Path,"read_text",locked)
    with pytest.raises(RuntimeError,match="PermissionError: reply"):
        ch.call("capture",timeout=.12)
    assert ch.seq == 1
    assert (tmp_path/"command.txt").read_text() == "1 capture"
