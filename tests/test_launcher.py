import pytest

from cuneural.launch_cmd import build_command

BASE = {"config": "c.json", "mode": "train", "algo": "maskable", "device": "auto", "steps": "100",
        "seconds": "0", "run_dir": "runs/x", "width": "1024", "height": "768", "model": "", "game": ""}


def test_train_new_has_no_model():
    cmd = build_command(BASE)
    assert "--model" not in cmd and cmd[cmd.index("--mode") + 1] == "train"


def test_resume_and_play_pass_model_and_game():
    cmd = build_command(dict(BASE, resume=True, model="m.zip", game="g.exe"))
    assert cmd[cmd.index("--model") + 1] == "m.zip" and cmd[cmd.index("--game") + 1] == "g.exe"
    with pytest.raises(ValueError):
        build_command(dict(BASE, mode="play"))
    assert "--model" in build_command(dict(BASE, mode="play", model="m.zip"))


def test_play_with_auto_restart_adds_long_play():
    cmd = build_command(dict(BASE, mode="play", model="m.zip", auto_restart=True))
    assert "--long-play" in cmd
    assert "--long-play" not in build_command(dict(BASE, mode="play", model="m.zip"))
    assert "--long-play" not in build_command(dict(BASE, auto_restart=True))
