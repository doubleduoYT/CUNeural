import pytest

from cuneural.curriculum import STAGES, Curriculum, episode_metrics, missing


def test_thirteen_stages_in_order():
    assert [s.index for s in STAGES] == list(range(13))


def test_unverified_stage_is_blocked_not_passed():
    c = Curriculum({"pos_x"}, "mock")
    c.stage = 5
    res = c.report({"mined": 10}, 8, "mock")
    assert not res["passed"] and "mine" in res["blocked_by_unverified"]


def test_promotion_needs_seeds_and_thresholds_and_skips_unavailable():
    c = Curriculum({"pos_x", "move"}, "mock", min_seeds=5)
    assert not c.report({"invalid_rate": 0.0}, 3, "mock")["passed"]       # too few seeds
    assert c.report({"invalid_rate": 0.0}, 5, "mock")["promoted_to"] == 1
    assert not c.report({"cells": 2}, 5, "mock")["passed"]
    assert c.report({"cells": 7}, 5, "mock")["promoted_to"] == 2
    res = c.report({"cells": 9, "wall_push_rate": 0.05}, 5, "mock")
    assert res["passed"] and res["promoted_to"] is None   # 3+ need jump/pos_y: unavailable


def test_mock_and_game_results_do_not_mix():
    c = Curriculum({"pos_x"}, "game")
    with pytest.raises(ValueError):
        c.report({"invalid_rate": 0}, 5, "mock")


def test_episode_metrics():
    m = episode_metrics({"cells": 4, "wall_push_steps": 10, "invalid": 1, "missing": 1}, 100)
    assert m["cells"] == 4 and m["wall_push_rate"] == 0.1 and m["invalid_rate"] == 0.02
    assert missing(STAGES[12], {"ui_crafting"}) == ["item_count"]
