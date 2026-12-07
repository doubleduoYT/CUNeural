import json
import subprocess
import time
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from cuneural.backends import ResetTimeout
from scripts import train_local


def write_checkpoint(path, steps):
    with ZipFile(path, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": steps}))


def test_crash_retries_from_last_saved_step_and_deadline_is_logged(tmp_path, monkeypatch):
    checkpoint = tmp_path / "latest.zip"
    write_checkpoint(checkpoint, 512)
    attempts = []

    def train(exe, out, model, steps, deadline, save_every, device, ppo_overrides, guard_red_progress):
        assert guard_red_progress
        initial = train_local.checkpoint_steps(model)
        attempts.append(initial)
        if len(attempts) == 1:
            raise train_local.GameCrash("crash")
        write_checkpoint(model, 640)
        raise subprocess.TimeoutExpired(str(exe), 60)

    monkeypatch.setattr(train_local, "train_chunk", train)
    args = SimpleNamespace(chunk_steps=256, max_steps=None, save_every=128, device="cpu", ppo_overrides=None, guard_red_progress=True)
    train_local.train_sessions("game.exe", tmp_path, checkpoint, time.monotonic() + 90, args, 64)
    rows = [json.loads(line) for line in (tmp_path / "sessions.jsonl").read_text().splitlines()]
    assert attempts == [512, 512]
    assert [(row["reason"], row["saved_step"]) for row in rows] == [("game_crash", 512), ("deadline", 640)]


def test_two_crashes_without_progress_stop_training(tmp_path, monkeypatch):
    checkpoint = tmp_path / "latest.zip"
    write_checkpoint(checkpoint, 512)

    def crash(*args):
        raise train_local.GameCrash("crash")

    monkeypatch.setattr(train_local, "train_chunk", crash)
    args = SimpleNamespace(chunk_steps=256, max_steps=None, save_every=128, device="cpu", ppo_overrides=None, guard_red_progress=True)
    with pytest.raises(RuntimeError, match="Two consecutive"):
        train_local.train_sessions("game.exe", tmp_path, checkpoint, time.monotonic() + 90, args, 64)


def test_user_closing_game_does_not_count_as_a_crash():
    with pytest.raises(RuntimeError, match="was closed") as error:
        train_local.check_game_exit(SimpleNamespace(poll=lambda: 0))
    assert not isinstance(error.value, train_local.GameCrash)


def test_unrecognized_startup_retries_from_last_saved_step(tmp_path, monkeypatch):
    checkpoint = tmp_path / "latest.zip"
    write_checkpoint(checkpoint, 896)
    attempts = []

    def train(exe, out, model, *options):
        attempts.append(train_local.checkpoint_steps(model))
        if len(attempts) == 1:
            raise ResetTimeout("unrecognized startup")
        write_checkpoint(model, 960)
        (out / "training_summary.json").write_text('{"capture_lost": false, "completed_optimizer_epochs": 150}')

    monkeypatch.setattr(train_local, "train_chunk", train)
    args = SimpleNamespace(chunk_steps=64, max_steps=64, save_every=64, device="cpu",
                           ppo_overrides=None, guard_red_progress=True)
    train_local.train_sessions("game.exe", tmp_path, checkpoint, time.monotonic() + 90, args, 64)
    rows = [json.loads(line) for line in (tmp_path / "sessions.jsonl").read_text().splitlines()]
    assert attempts == [896, 896]
    assert [(row["reason"], row["saved_step"]) for row in rows] == [("reset_timeout", 896), ("chunk_complete", 960)]
