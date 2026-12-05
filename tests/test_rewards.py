"""Reward-hacking regression tests (pure unit + MOCK env; no real game)."""

import numpy as np
import pytest

from cuneural.envs.mock_grid import MockGridEnv
from cuneural.rewards import RewardComposer, RewardConfig, check_trainer_gamma, frame_signature

D, U, L, R, N = 2, 1, 3, 4, 0
TO_GOAL = [D, D, R, R, R, U, U, R, R]
TO_HAZARD = [D, D, D, R]  # (1,1) -> (4,2)


def test_frame_signature_ignores_small_noise():
    rng = np.random.default_rng(0)
    base = np.full((64, 64), 100, np.uint8)
    noisy = np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)
    assert frame_signature(base) == frame_signature(noisy)
    moved = base.copy()
    moved[:8, :8] = 250
    assert frame_signature(base) != frame_signature(moved)


def test_frame_signature_float_and_int_agree():
    img = np.random.default_rng(1).integers(0, 256, (32, 32, 3)).astype(np.uint8)
    assert frame_signature(img) == frame_signature(img.astype(np.float32) / 255.0)


def test_revisit_loop_pays_nothing():
    rc = RewardComposer(RewardConfig(novelty_reward=1.0, stagnation_steps=None))
    rc.reset(signature="A")
    assert rc.step("B").components["novelty"] == 1.0
    loop = sum(rc.step(s).total for s in ["A", "B"] * 100)
    assert loop == 0.0


def test_novelty_is_capped():
    rc = RewardComposer(RewardConfig(novelty_reward=1.0, novelty_cap_per_episode=3.5, stagnation_steps=None))
    rc.reset()
    total = sum(rc.step(i).components["novelty"] for i in range(100))
    assert total == pytest.approx(3.5)


@pytest.mark.parametrize("gamma", [0.9, 0.99, 1.0])
def test_hurt_then_heal_loop_is_not_profitable(gamma):
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0, "hunger": 0.5}, gamma=gamma,
                                     novelty_reward=0.0, stagnation_steps=None))
    rc.reset(status={"health": 1.0, "hunger": 1.0})
    total = 0.0
    for _ in range(50):
        total += rc.step(status={"health": 0.2, "hunger": 1.0}).total  # injure
        total += rc.step(status={"health": 1.0, "hunger": 1.0}).total  # treat
    assert total <= 1e-9


def test_missing_status_signal_keeps_last_observed_anchor():
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0}, gamma=1.0, stagnation_steps=None))
    rc.reset(status={"health": 0.5})
    assert rc.step(status={}).components["status_shaping"] == 0.0             # not observed: no reward
    assert rc.step(status={"health": float("nan")}).components["status_shaping"] == 0.0
    # compared with the last *observed* value (0.5), not with "unknown"
    assert rc.step(status={"health": 0.9}).components["status_shaping"] == pytest.approx(0.4)


def test_first_observation_is_anchored_without_reward():
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0}, gamma=1.0, stagnation_steps=3))
    rc.reset(signature="x")  # health unknown at reset
    first = rc.step("x", {"health": 1.0})
    assert first.components["status_shaping"] == 0.0
    assert rc.step("x", {"health": 1.0}).total == 0.0


@pytest.mark.parametrize("gamma", [0.9, 0.99, 1.0])
def test_hiding_injury_behind_unobserved_gap_is_not_profitable(gamma):
    # ChatGPT review case: reset at 1.0, then None -> 0.2 -> 1.0
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0}, gamma=gamma, stagnation_steps=None))
    rc.reset(status={"health": 1.0})
    total = 0.0
    for _ in range(20):
        for h in (None, None, 0.2, None, 1.0):
            total += rc.step(status={"health": h}).total
    assert total <= 1e-9


def test_terminal_after_gap_uses_last_observed_value():
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0}, gamma=0.99, stagnation_steps=None))
    rc.reset(status={"health": 0.6})
    rc.step(status={})
    assert rc.step(status={}, terminated=True).components["status_shaping"] == pytest.approx(-0.6)


def test_trainer_gamma_must_match():
    cfg = RewardConfig(gamma=0.99)
    check_trainer_gamma(cfg, 0.99)
    with pytest.raises(ValueError):
        check_trainer_gamma(cfg, 0.95)


def test_exhausted_novelty_cap_does_not_prevent_stagnation():
    rc = RewardComposer(RewardConfig(novelty_reward=1.0, novelty_cap_per_episode=2.0, stagnation_steps=5))
    rc.reset(signature=-1)
    out = [rc.step(i) for i in range(20)]  # every frame "new", but cap is 2
    assert sum(o.components["novelty"] for o in out) == 2.0
    assert out[6].stagnated  # steps 2..6 are unpaid -> stagnation


def test_menu_toggle_between_two_screens_stagnates():
    rc = RewardComposer(RewardConfig(novelty_reward=0.1, stagnation_steps=10))
    rc.reset(signature="world")
    out = [rc.step(sig) for sig in ["menu", "world"] * 20]
    assert sum(o.total for o in out) == pytest.approx(0.1)
    assert any(o.stagnated for o in out[:12])


def _shake_paid(tolerance):
    rng = np.random.default_rng(3)
    base = rng.integers(60, 200, (8, 8)).repeat(8, 0).repeat(8, 1).astype(np.uint8)
    rc = RewardComposer(RewardConfig(novelty_reward=1.0, novelty_tolerance=tolerance, stagnation_steps=None))
    rc.reset(signature=frame_signature(base))
    paid = 0.0
    for _ in range(50):
        shaken = np.clip(base.astype(int) + rng.integers(-4, 5, base.shape), 0, 255).astype(np.uint8)
        paid += rc.step(frame_signature(shaken)).total
    return paid


def test_camera_shake_flips_quantisation_without_tolerance():
    # Documents the weakness of exact matching (found in review follow-up).
    assert _shake_paid(0) > 0.0


def test_camera_shake_does_not_create_novelty_with_tolerance():
    assert _shake_paid(1) == 0.0


def test_tolerance_still_detects_real_movement():
    a = np.full((64, 64), 40, np.uint8)
    b = a.copy()
    b[16:32, 16:32] = 255
    rc = RewardComposer(RewardConfig(novelty_reward=1.0, novelty_tolerance=1, stagnation_steps=None))
    rc.reset(signature=frame_signature(a, levels=16))
    assert rc.step(frame_signature(b, levels=16)).components["novelty"] == 1.0
    assert rc.step(frame_signature(a, levels=16)).components["novelty"] == 0.0


def test_milestone_paid_once_and_unknown_events_ignored():
    rc = RewardComposer(RewardConfig(milestones={"layer_2": 2.0}, stagnation_steps=None))
    rc.reset()
    first = rc.step(events=["layer_2", "made_up_event"])
    assert first.components["milestone"] == 2.0
    assert first.ignored_events == ("made_up_event",)
    assert sum(rc.step(events=["layer_2"]).total for _ in range(20)) == 0.0
    rc.reset()
    assert rc.step(events=["layer_2"]).total == 2.0  # per-episode, not per-run


def test_idling_triggers_stagnation_not_reward():
    rc = RewardComposer(RewardConfig(stagnation_steps=10))
    rc.reset(signature="safe")
    results = [rc.step("safe") for _ in range(10)]
    assert all(r.total == 0.0 for r in results)
    assert not results[8].stagnated and results[9].stagnated


def test_heal_back_to_previous_level_is_not_progress():
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0}, stagnation_steps=5, novelty_reward=0.0))
    rc.reset(signature="x", status={"health": 1.0})
    out = []
    for _ in range(3):
        out.append(rc.step("x", {"health": 0.5}))
        out.append(rc.step("x", {"health": 1.0}))
    assert out[4].stagnated  # 5th step without a new best


def test_new_best_status_is_progress():
    rc = RewardComposer(RewardConfig(status_weights={"health": 1.0}, stagnation_steps=3))
    rc.reset(signature="x", status={"health": 0.2})
    for h in (0.3, 0.4, 0.5, 0.6):
        assert not rc.step("x", {"health": h}).stagnated


def test_invalid_configs_rejected():
    for bad in ({"status_scale": -1.0}, {"novelty_reward": float("nan")},
                {"milestones": {"x": float("inf")}}, {"status_weights": {"h": float("nan")}}):
        with pytest.raises(ValueError):
            RewardConfig(**bad)
    with pytest.raises(ValueError):
        RewardConfig(status_weights={"health": -1.0})
    with pytest.raises(ValueError):
        RewardConfig(gamma=0.0)
    with pytest.raises(ValueError):
        RewardConfig(step_cost=-0.1)


# ---- MOCK env end-to-end exploit checks --------------------------------

def _run(env, actions):
    env.reset(seed=0)
    total, last = 0.0, None
    for a in actions:
        _, r, term, trunc, info = env.step(a)
        total += r
        last = (term, trunc, info)
        if term or trunc:
            break
    return total, last


def test_mock_goal_path_beats_heal_farming():
    env = MockGridEnv(max_steps=400)
    goal_return, (term, _, info) = _run(env, TO_GOAL)
    assert term and info["end_reason"] == "goal"

    # Walk onto hazard, then oscillate hazard <-> medkit forever.
    farm_return, (term, trunc, info) = _run(env, TO_HAZARD + [D, U] * 300)
    assert info["data_source"] == "mock"
    assert trunc and info["end_reason"] == "stagnation"
    assert farm_return < goal_return
    # The loop part itself must not earn anything positive.
    env.reset(seed=0)
    for a in TO_HAZARD + [D, U]:
        env.step(a)
    loop = 0.0
    for a in [D, U] * 20:
        _, r, term, trunc, _ = env.step(a)
        loop += r
    assert loop <= 1e-9


def test_mock_hud_change_does_not_create_novelty():
    env = MockGridEnv()
    env.reset(seed=0)
    for a in TO_HAZARD:
        env.step(a)
    _, _, _, _, info = env.step(D)  # to medkit (new tile)
    _, _, _, _, info = env.step(U)  # back to hazard: health changes, position known
    assert info["reward_components"]["novelty"] == 0.0


def test_mock_standing_still_truncates():
    env = MockGridEnv(max_steps=1000)
    total, (term, trunc, info) = _run(env, [N] * 1000)
    assert not term and trunc and info["end_reason"] == "stagnation"
    # With gamma < 1, potential shaping charges (gamma - 1) * Phi per idle step.
    assert -1.0 < total <= 0.0


def test_mock_death_is_terminated_with_negative_shaping():
    env = MockGridEnv(max_steps=1000)
    # hazard <-> the tile left of it, repeatedly re-entering the hazard
    total, (term, trunc, info) = _run(env, TO_HAZARD + [L, R] * 10)
    assert term and not trunc and info["end_reason"] == "death"
    assert total < 0.5
