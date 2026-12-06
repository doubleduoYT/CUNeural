import json
from pathlib import Path

import numpy as np

from cuneural.actions import ActionConfig, Decoded
from cuneural.survival_env import SurvivalEnv
from cuneural.tileworld import AIR, DIRT, ROCK, TileWorld, TileWorldConfig

CFG = json.loads(Path("configs/mock-survival.json").read_text())


def act(move="none", jump=False, hold=1, aim=None, mouse="none"):
    return Decoded(move, jump, hold, aim, mouse, None)


def flat_world():
    w = TileWorld(TileWorldConfig(width=12, height=8, obstacles=0))
    w.reset(np.random.default_rng(0))
    w.grid[:] = AIR
    w.grid[0, :] = w.grid[-1, :] = ROCK
    w.grid[:, 0] = w.grid[:, -1] = ROCK
    w.grid[5:, :] = DIRT
    w.grid[-1, :] = ROCK
    w.px, w.py = 3, 4
    return w


def test_layout_depends_on_seed():
    a, b = TileWorld(), TileWorld()
    a.reset(np.random.default_rng(1)); b.reset(np.random.default_rng(2))
    assert not np.array_equal(a.grid, b.grid)


def test_mining_needs_aim_hold_and_reach():
    w = flat_world()
    cell = 1 / w.cfg.view
    _, s = w.step(act(aim=(0, cell), mouse="left_click"))       # one hit: damaged, not removed
    assert s["terrain_removed_delta"] == 0 and w.grid[5, 3] == DIRT
    _, s = w.step(act(aim=(0, cell), mouse="left_hold", hold=2))
    assert s["terrain_removed_delta"] == 1 and w.grid[5, 3] == AIR
    _, s = w.step(act(aim=(5 * cell, 0), mouse="left_hold", hold=4))   # out of reach
    assert s["terrain_removed_delta"] == 0
    _, s = w.step(act(aim=(0, cell), mouse="none", hold=2))     # aim without button
    assert s["terrain_removed_delta"] == 0


def test_rock_cannot_be_mined_and_walls_block():
    w = flat_world()
    w.grid[4, 4] = ROCK
    cell = 1 / w.cfg.view
    _, s = w.step(act(aim=(cell, 0), mouse="left_hold", hold=4))
    assert s["terrain_removed_delta"] == 0 and w.grid[4, 4] == ROCK
    _, s = w.step(act("right", hold=2))
    assert s["pos_x"] == 3.0


def test_jump_climbs_a_step_and_fall_is_reported():
    w = flat_world()
    w.grid[4, 4] = ROCK
    _, s = w.step(act("right", jump=True, hold=2))
    assert s["pos_x"] >= 4.0 and s["since_last"]["max_rise"] >= 1
    w.grid[5:7, 6:] = AIR
    w.px, w.py = 5, 4
    _, s = w.step(act("right", hold=4))
    assert s["since_last"]["max_drop"] >= 1 and s["since_last"]["airborne_frames"] >= 1


def test_env_masks_and_refuses_unverified_actions():
    cfg = dict(CFG, actions=dict(CFG["actions"], verified_mouse=["none"], aim_enabled=False))
    env = SurvivalEnv(cfg)
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 84, 84) and info["source"] == "mock"
    mask = env.action_masks()
    assert mask.sum() < mask.size
    a = np.array([2, 0, 0, 1, 2, 0])  # aimed left_hold: masked
    _, _, _, _, info = env.step(a)
    assert info["masked_refusals"] == 1 and info["action"] == "nonex1"


def test_env_rewards_exploration_not_jitter():
    env = SurvivalEnv(CFG)
    env.reset(seed=3)
    jitter_novelty = 0.0
    for i in range(40):  # jitter left/right in place: at most the first new cell pays
        _, r, term, trunc, info = env.step(np.array([1 + i % 2, 0, 0, 0, 0, 0]))
        jitter_novelty += info["reward_components"]["novelty"]
    assert jitter_novelty <= 0.4
    env.reset(seed=3)
    novelty = 0.0
    for _ in range(3):
        _, r, _, _, info = env.step(np.array([2, 1, 1, 0, 0, 0]))
        novelty += info["reward_components"]["novelty"]
    assert novelty >= 0.4


def test_policy_never_sees_bridge_state():
    env = SurvivalEnv(CFG)
    obs, _ = env.reset(seed=0)
    assert isinstance(obs, np.ndarray) and obs.dtype == np.uint8


def test_rnd_wrapper_adds_bounded_intrinsic_reward():
    from cuneural.intrinsic import RND
    env = RND(SurvivalEnv(CFG), beta=0.05, update_every=4)
    env.reset(seed=0)
    for _ in range(8):
        _, r, _, _, info = env.step(np.array([2, 0, 0, 0, 0, 0]))
        assert 0 <= info["reward_components"]["rnd"] <= 0.25
    assert env.action_masks().dtype == bool


def test_reduced_actions_is_exact_static_masking():
    from cuneural.reduced import ReducedActions
    cfg = dict(CFG, actions=dict(CFG["actions"], verified_mouse=["none"], aim_enabled=False, verified_jump=False))
    env = ReducedActions(SurvivalEnv(cfg))
    env.reset(seed=0)
    assert list(env.action_space.nvec) == [3, 1, 3, 1, 1, 1]
    for _ in range(20):
        _, _, _, _, info = env.step(env.action_space.sample())
        assert info["masked_refusals"] == 0 and "left_hold" not in info["action"] and "jump" not in info["action"]


def _solve_chamber(level, seed):
    """Scripted test helper (not a policy): mine out to the right / down and walk."""
    w = TileWorld(TileWorldConfig(scenario="chambers", level=level))
    w.reset(np.random.default_rng(seed))
    cell = 1 / w.cfg.view
    for _ in range(80):
        if w.left_start():
            break
        if level == 4 or w.grid[w.py + 1, w.px] == DIRT:
            w.step(act(aim=(0, cell), mouse="left_hold", hold=2))
        w.step(act(aim=(cell, 0), mouse="left_hold", hold=2))
        w.step(act("right", hold=1))
    return w


def test_chamber_levels_are_solvable_only_by_mining():
    for level in (1, 2, 3, 4):
        for seed in range(5):
            w = TileWorld(TileWorldConfig(scenario="chambers", level=level))
            w.reset(np.random.default_rng(seed))
            for _ in range(30):            # walking and jumping alone never leaves the chamber
                w.step(act("right", jump=True, hold=2)); w.step(act("left", jump=True, hold=2))
            assert not w.left_start()
            solved = _solve_chamber(level, seed)
            assert solved.left_start() and len(solved.passed) >= 1, (level, seed)


def test_game_backend_soft_reset_keeps_the_expedition():
    from cuneural.survival_env import GameBackend

    class Stub:
        def __init__(self):
            self.vision_resets = 0
        def frame(self):
            return "frame"
        def reset(self, rng):
            self.vision_resets += 1
            return "frame0", {}

    class Bridge:
        def __init__(self, st):
            self.st = st
        def call(self, cmd):
            return {"state": dict(self.st)}

    class Ex:
        released = 0
        def release_all(self):
            Ex.released += 1

    b = GameBackend.__new__(GameBackend)
    b.vision, b.executor, b.player_screen = Stub(), Ex(), None
    b.bridge = Bridge({"player_found": True})
    frame, st = b.reset(None)
    assert frame == "frame" and st["source"] == "game" and b.vision.vision_resets == 0 and Ex.released == 1
    b.bridge = Bridge({"player_found": False})
    frame, _ = b.reset(None)
    assert frame == "frame0" and b.vision.vision_resets == 1


def test_climb_level_needs_a_jump_and_mining():
    for seed in range(8):
        w = TileWorld(TileWorldConfig(scenario="chambers", level=6))
        w.reset(np.random.default_rng(seed))
        cell = 1 / w.cfg.view
        left, right, row = w.start_box
        side = -1 if w.grid[row, left] == ROCK else 1          # the step sits by this wall
        move = "left" if side < 0 else "right"
        for _ in range(30):                                  # mining at walking height never opens it
            w.step(act(move, hold=2))
            w.step(act(aim=(side * cell, 0), mouse="left_hold", hold=2))
            w.step(act(aim=(-side * cell, 0), mouse="left_hold", hold=2))
        assert not w.left_start() and w.removed_total == 0, seed
        for _ in range(40):                                  # scripted: climb onto the step, mine the plug
            if w.left_start():
                break
            w.step(act(move, jump=True, hold=2))
            w.step(act(aim=(side * cell, 0), mouse="left_hold", hold=2))
            w.step(act(move, hold=1))
        assert w.left_start() and len(w.passed) >= 1, seed
