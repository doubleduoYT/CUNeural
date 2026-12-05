"""Runtime tests on a real Xvfb display with the SYNTHETIC fixture (no game).

Wine tests run only with CUNEURAL_TEST_WINE=1 (they use Wine's own notepad).
"""

import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

xlib = pytest.importorskip("Xlib")
REQUIRE = os.environ.get("CUNEURAL_REQUIRE_XVFB") == "1"
if REQUIRE and not shutil.which("Xvfb"):
    raise RuntimeError("CUNEURAL_REQUIRE_XVFB=1 but Xvfb is missing")
pytestmark = pytest.mark.skipif(not shutil.which("Xvfb"), reason="Xvfb not installed")

from cuneural.envs.real_game import GameConfig, RealGameEnv  # noqa: E402
from cuneural.runtime.display import VirtualDisplay  # noqa: E402
from cuneural.runtime.process import GameProcess, ProcessLost  # noqa: E402
from cuneural.runtime.x11 import InputController, WindowLost, X11Session  # noqa: E402

FIXTURE = [sys.executable, "-m", "cuneural.runtime.fixture_app", "--size", "320x240"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def vd():
    with VirtualDisplay(640, 480) as d:
        yield d


@pytest.fixture
def app(vd):
    env = vd.env()
    env["PYTHONPATH"] = ROOT
    with GameProcess(FIXTURE, env=env) as gp:
        s = X11Session(vd.name)
        win = s.find_window(pid=gp.pid, timeout=15)
        s.focus(win)
        yield vd, gp, s, win
        s.close()


def test_display_numbers_are_distinct():
    with VirtualDisplay(320, 240) as a, VirtualDisplay(320, 240) as b:
        assert a.name != b.name



def test_process_group_cleanup_kills_children(tmp_path):
    marker = tmp_path / "pids"
    gp = GameProcess(["sh", "-c", f"sleep 300 & echo $! > {marker}; sleep 300"]).start()
    for _ in range(50):
        if marker.exists() and marker.read_text().strip():
            break
        time.sleep(0.05)
    child = int(marker.read_text())
    gp.stop(timeout=5)
    time.sleep(0.2)
    # Gone, or a zombie waiting for a non-reaping PID 1 (containers): not running.
    try:
        state = open(f"/proc/{child}/stat").read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        state = "gone"
    assert state in ("gone", "Z", "X"), state


def test_process_check_raises_when_dead():
    gp = GameProcess(["true"]).start()
    time.sleep(0.3)
    with pytest.raises(ProcessLost):
        gp.check()
    gp.stop()


def test_capture_idle_vs_input(app):
    vd, gp, s, win = app
    time.sleep(0.2)
    f0 = s.capture(win)
    time.sleep(0.2)
    f1 = s.capture(win)
    assert f0.shape == (240, 320, 3) and f0.dtype == np.uint8
    assert f0.std() > 5, "frame is blank"
    assert (f0 != f1).any(axis=2).sum() == 0, "idle fixture should be static"
    with InputController(s) as inp:
        inp.press(["d"])
        time.sleep(0.5)
        f2 = s.capture(win)
        assert inp.held_keys
    assert not inp.held_keys
    assert (f1 != f2).any(axis=2).sum() > 1000, "holding d should scroll the world"
    time.sleep(0.3)
    f3, f4 = s.capture(win), (time.sleep(0.2), s.capture(win))[1]
    assert (f3 != f4).any(axis=2).sum() == 0, "key must be released (world stopped)"


def test_release_all_after_exception(app):
    _, _, s, _ = app
    inp = InputController(s)
    with pytest.raises(RuntimeError):
        with inp:
            inp.press(["a", "space", "mouse_left"])
            raise RuntimeError("boom")
    assert not inp.held_keys and not inp.held_buttons


def test_unknown_key_rejected(app):
    _, _, s, _ = app
    with pytest.raises(ValueError):
        InputController(s).keycode("not_a_key")


def test_window_lost_when_process_killed(app):
    vd, gp, s, win = app
    os.killpg(gp.pid, signal.SIGKILL)
    deadline = time.time() + 5
    with pytest.raises(WindowLost):
        while time.time() < deadline:
            s.refresh(win)
            time.sleep(0.1)


def _fixture_cfg(**kw):
    cfg = GameConfig.load(os.path.join(ROOT, "configs", "fixture.json"))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_env_episode_and_cleanup(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", ROOT)
    env = RealGameEnv(_fixture_cfg(max_steps=15))
    try:
        obs, info = env.reset()
        assert obs.shape == (84, 84, 1) and info["data_source"] == "mock"
        total, trunc = 0.0, False
        for _ in range(15):
            obs, r, term, trunc, info = env.step(2)  # right
            assert not term  # no verified death detector exists
            total += r
            if trunc:
                break
        assert trunc and info["end_reason"] == "max_steps"
        assert total > 0, "moving right should reveal new places"
        assert not env.input.held_keys, "truncation must release input"
        pid = env.proc.pid
        env.reset()  # full restart
        assert env.proc.pid != pid and env.launch_count == 2
    finally:
        env.close()
    assert env.proc is None


def test_env_fails_closed_when_game_dies(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", ROOT)
    env = RealGameEnv(_fixture_cfg())
    try:
        env.reset()
        env.step(1)
        os.killpg(env.proc.pid, signal.SIGKILL)
        time.sleep(0.3)
        with pytest.raises((ProcessLost, WindowLost)):
            env.step(0)
    finally:
        env.close()


def test_launch_timeout_is_reported(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", ROOT)
    env = RealGameEnv(_fixture_cfg(launch=["sleep", "30"], startup_timeout=1.0))
    try:
        with pytest.raises(ProcessLost, match="no game window"):
            env.reset()
    finally:
        env.close()


def test_config_guards():
    with pytest.raises(ValueError, match="verified status"):
        _fixture_cfg(reward={"status_weights": {"health": 1.0}}).validate()
    with pytest.raises(ValueError):
        _fixture_cfg(data_source="synthetic").validate()


@pytest.mark.skipif(os.environ.get("CUNEURAL_TEST_WINE") != "1", reason="set CUNEURAL_TEST_WINE=1")
def test_wine_notepad_capture_and_input(vd, tmp_path):
    from cuneural.runtime.wine import WinePrefix, diagnostics
    pre = WinePrefix(tmp_path / "prefix", display=vd.name)
    boot_s = pre.init(timeout=600)
    diag = diagnostics(pre)
    assert diag["wine"]
    with GameProcess(pre.command("notepad"), env=pre.env(), extra_cleanup=[pre.kill_command()]) as gp:
        s = X11Session(vd.name)
        win = s.find_window(name_regex="(?i)notepad", timeout=120)
        s.focus(win)
        time.sleep(1.0)
        before = s.capture(win)
        inp = InputController(s)
        for ch in "cuneural":
            inp.tap([ch])
        time.sleep(0.5)
        after = s.capture(win)
        changed = int((before != after).any(axis=2).sum())
        s.close()
    print(f"wine={diag['wine']} boot_s={boot_s:.1f} changed_px={changed}")
    assert changed > 50


@pytest.mark.skipif(not shutil.which("openbox"), reason="openbox not installed")
def test_window_manager_activation(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", ROOT)
    env = RealGameEnv(_fixture_cfg(window_manager="openbox"))
    try:
        env.reset()
        assert env.x.wm_name() == "Openbox"
        assert env.x.active_window() == env.win.id
        env.step(2)
    finally:
        env.close()
