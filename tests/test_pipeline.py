import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from cuneural.env import Survivor
from scripts.prepare_game import extract


def mock_config():
    return json.loads(Path("configs/mock.json").read_text())


def test_gym_contract_and_seed():
    env = Survivor(mock_config())
    check_env(env)
    first, _ = env.reset(seed=23)
    sequence = [env.step(action) for action in (1, 2, 3, 2)]
    second, _ = env.reset(seed=23)
    np.testing.assert_array_equal(first, second)
    for action, expected in zip((1, 2, 3, 2), sequence):
        actual = env.step(action)
        np.testing.assert_array_equal(expected[0], actual[0])
        assert expected[1:] == actual[1:]
    env.close()


def test_progress_only_awarded_at_new_frontier():
    env = Survivor(mock_config())
    env.reset(seed=7)
    assert env.step(2)[1] > 0
    for action in (1, 2, 0):
        reward, info = env.step(action)[1::3]
        assert reward < 0
        assert info["reward_components"]["progress"] == 0


def test_timeout_and_terminal_flags():
    config = mock_config()
    config["episode_steps"] = 1
    env = Survivor(config)
    env.reset(seed=7)
    _, _, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated
    env.reset(seed=7)
    env.backend.position = env.backend.pits[0] - 1
    _, reward, terminated, truncated, info = env.step(2)
    assert reward < 0 and terminated and not truncated
    assert info["death_cause"] == "pit"


def test_archive_crc_and_path_traversal(tmp_path):
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as output:
        output.writestr("nested/contents.txt", "verified")
    extract(archive, tmp_path / "game")
    assert (tmp_path / "game/nested/contents.txt").read_text() == "verified"
    with ZipFile(archive, "w") as output:
        output.writestr("../outside.txt", "no")
    with pytest.raises(ValueError, match="Unsafe"):
        extract(archive, tmp_path / "unsafe")
    assert not (tmp_path / "outside.txt").exists()


def test_vision_detections_and_reset_require_gameplay(tmp_path, monkeypatch):
    import cv2
    import mss

    from cuneural.backends import Vision

    rng = np.random.default_rng(2)
    pattern = rng.integers(0, 256, (8, 9), dtype=np.uint8)
    death = rng.integers(0, 256, (8, 9), dtype=np.uint8)
    progress = rng.integers(0, 256, (8, 9), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "playing.png"), pattern)
    cv2.imwrite(str(tmp_path / "death.png"), death)
    cv2.imwrite(str(tmp_path / "progress.png"), progress)
    frame = np.zeros((32, 32, 4), dtype=np.uint8)

    class Display:
        def grab(self, region):
            return frame

        def close(self):
            pass

    monkeypatch.setattr(mss, "MSS", Display)
    settings = {
        "region": [0, 0, 32, 32], "reset_timeout": 0.01, "reset_routes": [],
        "progress_templates": ["progress"],
        "templates": {
            "playing": {"file": "playing.png", "region": [0, 0, 12, 12]},
            "death": {"file": "death.png", "region": [20, 20, 12, 12]},
            "progress": {"file": "progress.png", "region": [20, 0, 12, 12]},
        },
    }
    env = Vision(settings, 0, tmp_path)
    frame[:8, :9, :3] = pattern[:, :, None]
    _, info = env.reset(rng)
    assert info["detected"] == {"playing": True, "death": False, "progress": False}
    frame[:8, 20:29, :3] = progress[:, :, None]
    assert env.step({"name": "idle"})[1]["progress"] == 1
    assert env.step({"name": "idle"})[1]["progress"] == 0
    env.reset(rng)
    assert env.step({"name": "idle"})[1]["progress"] == 0
    frame[20:28, 20:29, :3] = death[:, :, None]
    _, info = env.step({"name": "idle"})
    assert info["death"]
    with pytest.raises(RuntimeError, match="Gameplay template never matched"):
        env.reset(rng)
    env.close()


def test_fixed_ui_signature_matches_exposure_change():
    import cv2

    from cuneural.vision_signatures import matches, signature

    frame = np.zeros((60, 174), dtype=np.uint8)
    cv2.putText(frame, "Menu", (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 1, 160, 2)
    fingerprint = signature(frame)
    assert matches(frame + 50, fingerprint, 0)
    assert not matches(np.zeros_like(frame), fingerprint, 32)
