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
