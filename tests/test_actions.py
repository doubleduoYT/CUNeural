import numpy as np
import pytest

from cuneural.actions import MOUSE, ActionConfig, Executor, RecordingSink, decode, is_allowed


def cfg(**kw):
    c = ActionConfig(**kw)
    c.validate()
    return c


def test_nvec_and_mask_shapes():
    c = cfg()
    assert c.nvec == [3, 2, 3, 26, 5, 7]
    assert c.mask().shape == (sum(c.nvec),)


def test_unverified_heads_are_masked_by_default():
    c = cfg()
    m = c.mask()
    # jump=yes, all aim cells, all mouse buttons, all keys are off until verified
    assert not is_allowed([0, 1, 0, 0, 0, 0], c)
    assert not is_allowed([0, 0, 0, 5, 0, 0], c)
    assert not is_allowed([0, 0, 0, 0, MOUSE.index("left_hold"), 0], c)
    assert not is_allowed([0, 0, 0, 0, 0, 1], c)
    assert is_allowed([2, 0, 2, 0, 0, 0], c)
    assert m.sum() == 3 + 1 + 3 + 1 + 1 + 1


def test_mouse_requires_verified_aim():
    with pytest.raises(ValueError):
        cfg(verified_mouse=("none", "left_hold"))
    c = cfg(verified_mouse=("none", "left_hold"), aim_enabled=True)
    assert is_allowed([0, 0, 0, 13, MOUSE.index("left_hold"), 0], c)


def test_decode_aim_grid_is_centred_and_symmetric():
    c = cfg(aim_grid=5, aim_span=0.2)
    centre = decode([0, 0, 0, 1 + 12, 0, 0], c)
    assert centre.aim == (0.0, 0.0)
    left_top = decode([0, 0, 0, 1, 0, 0], c).aim
    right_bottom = decode([0, 0, 0, 25, 0, 0], c).aim
    assert left_top == pytest.approx((-0.2, -0.2)) and right_bottom == pytest.approx((0.2, 0.2))
    with pytest.raises(ValueError):
        decode([0, 0, 0, 26, 0, 0], c)


def test_executor_releases_everything_even_on_error():
    c = cfg(verified_mouse=MOUSE, aim_enabled=True, verified_jump=True)
    sink = RecordingSink()
    ex = Executor(sink, c, tick_seconds=0.0, sleep=lambda s: None)
    d = decode([2, 1, 1, 1 + 14, MOUSE.index("left_hold"), 0], c)
    out = ex.run(d, player_screen=(0.5, 0.5))
    assert sink.down == set()
    assert out["keys"] == ["d", "space"] and out["mouse"] == "left_hold"
    assert out["target"][0] > 0.5  # aimed right of the player

    class Boom(RecordingSink):
        def move_to(self, x, y):
            raise RuntimeError("lost window")
    sink2 = Boom()
    ex2 = Executor(sink2, c, tick_seconds=0.0, sleep=lambda s: None)
    with pytest.raises(RuntimeError):
        ex2.run(d, player_screen=(0.5, 0.5))
    assert sink2.down == set()


def test_aim_is_relative_to_player_and_clamped():
    c = cfg(verified_mouse=MOUSE, aim_enabled=True, aim_span=0.3)
    sink = RecordingSink()
    ex = Executor(sink, c, tick_seconds=0.0, sleep=lambda s: None)
    d = decode([0, 0, 0, 1 + 14, MOUSE.index("left_click"), 0], c)  # far right cell
    assert ex.run(d, player_screen=(0.9, 0.5))["target"] == (0.99, 0.5)
    assert ex.run(d, player_screen=(0.2, 0.5))["target"] == (0.5, 0.5)


def test_maskable_ppo_respects_mask():
    pytest.importorskip("sb3_contrib")
    import gymnasium as gym
    from sb3_contrib import MaskablePPO

    c = cfg()

    class Tiny(gym.Env):
        observation_space = gym.spaces.Box(0, 1, (4,), dtype=np.float32)
        action_space = gym.spaces.MultiDiscrete(c.nvec)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(4, np.float32), {}

        def step(self, a):
            assert is_allowed(a, c), a
            return np.zeros(4, np.float32), 0.0, False, False, {}

        def action_masks(self):
            return c.mask()

    model = MaskablePPO("MlpPolicy", Tiny(), n_steps=32, batch_size=32, n_epochs=1, seed=0, device="cpu")
    model.learn(64)


def test_separate_vertical_aim_span():
    cfg = ActionConfig.from_dict({"aim_grid": 7, "aim_span": 0.0227, "aim_span_y": 0.0303,
                                  "verified_mouse": ["none", "left_hold"], "aim_enabled": True})
    corner = decode([0, 0, 0, 1, 0, 0], cfg).aim   # first cell: top-left
    assert abs(corner[0] + 0.0227) < 1e-9 and abs(corner[1] + 0.0303) < 1e-9
