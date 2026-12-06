import pytest

from scripts.run_survival_repair import Gate, Interrupted, Stopped, ready_reason


def valid_state():
    return {"player_found": True, "context": {"forced_alive": False},
            "pos_x": 1.0, "pos_y": 2.0, "screen_px": [1024, 768],
            "player_screen": [0.5, 0.5]}


def test_ready():
    assert ready_reason(valid_state(), [1024, 768]) is None


@pytest.mark.parametrize("patch", [
    {"player_found": False}, {"context": {"forced_alive": True}},
    {"context": {}}, {"pos_x": float("nan")}, {"pos_y": None},
    {"screen_px": [1920, 1080]}, {"player_screen": [1.1, .5]},
    {"player_screen": [True, .5]},
])
def test_ready_fails_closed(patch):
    assert ready_reason({**valid_state(), **patch}, [1024, 768])


def test_hold_interrupts_on_focus_loss():
    t = [0.0]
    def sleep(dt):
        t[0] += dt
    g = Gate(lambda: t[0] < .05, lambda: False, sleep=sleep, clock=lambda: t[0])
    with pytest.raises(Interrupted):
        g.hold(2.0)
    assert t[0] < .1


def test_stop_precedes_focus():
    with pytest.raises(Stopped):
        Gate(lambda: False, lambda: True).check()


def test_hold_completes_when_focused():
    t = [0.0]
    def sleep(dt):
        t[0] += dt
    Gate(lambda: True, lambda: False, sleep=sleep, clock=lambda: t[0]).hold(.15)
    assert t[0] == pytest.approx(.15)
