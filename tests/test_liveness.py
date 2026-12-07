from cuneural.liveness import Liveness


def run(live, sigs, exited=False):
    out = None
    for s in sigs:
        out = live.update(s, exited) or out
        if out:
            return out
    return out


def test_dead_needs_consecutive_steps():
    live = Liveness(dead_steps=3, frozen_steps=0)
    moving = [{"player_found": True, "dead": d, "pos_x": i, "pos_y": 0} for i, d in enumerate([True, True, False, True, True])]
    assert run(live, moving) is None
    assert run(live, [{"player_found": True, "dead": True}]) == "dead"


def test_dead_none_is_not_dead():
    live = Liveness(frozen_steps=0)
    assert run(live, [{"player_found": True, "dead": None}] * 50) is None


def test_lost_and_exit():
    assert run(Liveness(lost_steps=5, frozen_steps=0), [{"player_found": False}] * 5) == "player_lost"
    assert Liveness().update({"player_found": True}, game_exited=True) == "game_exited"


def test_frozen_fallback():
    live = Liveness(frozen_steps=10, frozen_dist=0.5)
    still = [{"player_found": True, "pos_x": 3.0 + 0.01 * (i % 2), "pos_y": 1.0} for i in range(10)]
    assert run(live, still) == "frozen"
    live = Liveness(frozen_steps=10, frozen_dist=0.5)
    walk = [{"player_found": True, "pos_x": 0.2 * i, "pos_y": 1.0} for i in range(30)]
    assert run(live, walk) is None
