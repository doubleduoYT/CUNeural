import math

from cuneural.survival_reward import RewardConfig, SurvivalReward


def st(x, y=0.0, **kw):
    return {"player_found": True, "pos_x": x, "pos_y": y, **kw}


def make(**kw):
    return SurvivalReward(RewardConfig.from_dict(kw))


def test_back_and_forth_pays_once():
    r = make(cell_w=1.0, stall_after=1000)
    r.reset(st(0.5))
    total = 0.0
    for i in range(20):
        _, comp, _ = r.step(st(1.5 if i % 2 == 0 else 0.5), "right" if i % 2 == 0 else "left")
        total += comp["novelty"]
    assert math.isclose(total, 0.2)  # only cell 1 was new


def test_backtracking_then_new_ground_pays_novelty():
    r = make(cell_w=1.0, stall_after=1000)
    r.reset(st(5.5))
    for x in (4.5, 3.5):  # going left first: new cells too
        r.step(st(x), "left")
    for x in (4.5, 5.5):  # back over known ground: nothing
        _, comp, _ = r.step(st(x), "right")
        assert comp["novelty"] == 0
    _, comp, _ = r.step(st(6.5), "right")
    assert comp["novelty"] > 0


def test_wall_push_penalty_and_dead_end():
    r = make(cell_w=1.0, stall_after=3, wall_push_after=2)
    r.reset(st(0.5))
    infos = []
    for move in ["right"] * 4 + ["left"] * 4:
        _, comp, info = r.step(st(0.5), move)
        infos.append(info)
    assert r.stats["wall_push_steps"] > 0
    assert any(i.get("dead_end") for i in infos) and r.stats["dead_ends"] == 1


def test_escape_bonus_once_after_stall():
    r = make(cell_w=1.0, stall_after=3)
    r.reset(st(0.5))
    for _ in range(5):
        r.step(st(0.5), "none")
    _, comp, info = r.step(st(1.5), "right")
    assert comp["escape"] > 0 and info.get("escaped")
    _, comp, _ = r.step(st(2.5), "right")
    assert comp["escape"] == 0


def test_vertical_cells_only_when_pos_y_verified():
    r = make(cell_w=10.0, cell_h=1.0, stall_after=1000)
    r.reset(st(0.5, 0.5))
    _, comp, _ = r.step(st(0.5, 5.5), "none")
    assert comp["novelty"] == 0
    r2 = make(cell_w=10.0, cell_h=1.0, stall_after=1000, verified=["pos_x", "pos_y"])
    r2.reset(st(0.5, 0.5))
    _, comp, _ = r2.step(st(0.5, 5.5), "none")
    assert comp["novelty"] > 0


def test_missing_nan_and_teleport_fail_closed():
    r = make(cell_w=1.0)
    r.reset(st(0.5))
    assert r.step(None)[2]["valid"] is False
    assert r.step({"player_found": False})[2]["valid"] is False
    assert r.step(st(float("nan")))[2]["valid"] is False
    _, comp, info = r.step(st(500.0), "right")
    assert info["valid"] is False and comp["novelty"] == 0
    _, comp, info = r.step(st(501.5), "right")  # latched until reset
    assert info["valid"] is False and comp["novelty"] == 0
    r.reset(st(0.5))
    assert r.step(st(1.5), "right")[1]["novelty"] > 0


def test_unverified_terms_are_off():
    r = make(cell_w=1.0)
    r.reset(st(0.5, hunger=50, blood_volume=100))
    _, comp, info = r.step(st(0.5, hunger=90, blood_volume=10, terrain_removed_delta=3, dead=True,
                              context={"forced_alive": False},
                              since_last={"max_drop": 99}), "none")
    assert comp["mining"] == comp["vitals"] == comp["fall"] == comp["death"] == 0
    assert {"mining", "vitals", "fall", "death"} <= set(info["disabled"])


def test_death_ignored_when_forced_alive_and_mining_capped():
    r = make(cell_w=1.0, verified=["pos_x", "death", "terrain_removed"], mining_cap=2)
    r.reset(st(0.5))
    _, comp, info = r.step(st(0.5, dead=True, context={"forced_alive": True}))
    assert comp["death"] == 0 and not info.get("terminal")
    _, comp, _ = r.step(st(0.5, terrain_removed_delta=5))
    assert math.isclose(comp["mining"], 0.6)
    _, comp, _ = r.step(st(0.5, terrain_removed_delta=5))
    assert comp["mining"] == 0


def test_total_is_clipped():
    r = make(cell_w=1.0, weights={"novelty": 50.0})
    r.reset(st(0.5))
    assert r.step(st(1.5), "right")[0] == 1.0


def test_dig_shaping_gated_and_capped():
    r = make(cell_w=1.0, dig_cap=2)
    r.reset(st(0.5))
    s = st(0.5, since_last={"block_damage_calls": 3})
    assert r.step(s)[1]["dig"] == 0 and "dig" in r.step(s)[2]["disabled"]
    r = make(cell_w=1.0, dig_cap=2, verified=["pos_x", "block_damage"])
    r.reset(st(0.5))
    assert [r.step(s)[1]["dig"] for _ in range(3)] == [0.01, 0.01, 0.0]


def test_fall_then_recovery_cannot_be_farmed():
    r = make(cell_w=1.0, verified=["pos_x", "consciousness"], vitals_step_cap=20.0)
    r.reset(st(0.5, consciousness=100))
    down = r.step(st(0.5, consciousness=2))[1]["vitals"]
    up = sum(r.step(st(0.5, consciousness=c))[1]["vitals"] for c in (30, 60, 100))
    assert down < 0 and up == 0


def test_teleport_reanchor_keeps_novelty_alive():
    r = make(cell_w=1.0, teleport="reanchor")
    r.reset(st(0.5))
    assert r.step(st(500.0))[2]["valid"] is False
    assert r.step(st(501.5), "right")[1]["novelty"] > 0
    assert r.stats["teleports"] == 1


def test_distance_and_height_stats_are_reported_not_rewarded():
    from cuneural.survival_reward import RewardConfig, SurvivalReward
    r = SurvivalReward(RewardConfig(verified=frozenset({"pos_x", "pos_y"})))
    r.reset({"player_found": True, "pos_x": 0.0, "pos_y": 0.0})
    for x, y in ((3, 2), (6, 5), (2, -4)):
        r.step({"player_found": True, "pos_x": float(x), "pos_y": float(y)}, "right")
    assert r.stats["max_dist"] == 6 and r.stats["max_up"] == 5 and r.stats["max_down"] == 4


def test_teleport_reanchor_does_not_inflate_distance_stats():
    from cuneural.survival_reward import RewardConfig, SurvivalReward
    r = SurvivalReward(RewardConfig(verified=frozenset({"pos_x", "pos_y"}), teleport="reanchor", max_step_dist=60))
    r.reset({"player_found": True, "pos_x": 0.0, "pos_y": 0.0})
    for x, y in ((2, 0), (102, -150), (105, -150)):
        r.step({"player_found": True, "pos_x": float(x), "pos_y": float(y)}, "right")
    assert r.stats["max_dist"] == 5 and r.stats["max_down"] == 0


def test_mining_per_cell_cap_stops_farming_in_place():
    r = make(cell_w=1.0, stall_after=1000, mining_per_cell=3, mining_cap=50,
             verified=["pos_x", "terrain_removed"])
    r.reset(st(0.5))
    paid = 0.0
    for _ in range(10):                       # dig in one spot: only 3 blocks pay
        _, comp, _ = r.step(st(0.5, terrain_removed_delta=1))
        paid += comp["mining"]
    assert math.isclose(paid, 3 * 0.3) and r.stats["mined"] == 3 and r.stats["mined_unpaid"] == 7
    _, comp, _ = r.step(st(1.5, terrain_removed_delta=1), "right")   # dig through to a new cell: pays again
    assert comp["mining"] > 0


def test_pickup_pays_only_new_maximum_and_nourish_needs_a_jump():
    from cuneural.survival_reward import RewardConfig, SurvivalReward
    r = SurvivalReward(RewardConfig.from_dict({"verified": ["pos_x", "items", "eat"]}))
    st = lambda inv, hunger, x=0.0: {"player_found": True, "pos_x": x, "items": {"inv_count": inv}, "hunger": hunger}  # noqa: E731
    r.reset(st(2, 50.0))
    _, c, _ = r.step(st(2, 50.0)); assert c["pickup"] == 0
    _, c, _ = r.step(st(3, 49.9)); assert c["pickup"] > 0          # picked up
    _, c, _ = r.step(st(2, 49.8)); assert c["pickup"] == 0          # dropped
    _, c, _ = r.step(st(3, 49.7)); assert c["pickup"] == 0          # re-picked: not a new maximum
    _, c, _ = r.step(st(3, 49.7)); assert c["nourish"] == 0        # no change
    _, c, _ = r.step(st(3, 60.0)); assert c["nourish"] > 0          # ate
    r2 = SurvivalReward(RewardConfig.from_dict({"verified": ["pos_x"]}))
    r2.reset(st(2, 50.0))
    _, c, _ = r2.step(st(3, 60.0)); assert c["pickup"] == 0 and c["nourish"] == 0   # unverified: off
