from types import SimpleNamespace
import numpy as np
from cuneural.actions import ActionConfig
from cuneural.structured_survival import StaminaControl
from cuneural.water_safety import WaterSafety, WATER_FEATURES


def state(wet=None, oxygen=100, x=0., y=0., **kw):
    return dict(water_candidates={"body.inWater":wet},blood_oxygen=oxygen,
                pos_x=x,pos_y=y,grounded=True,stamina=20,**kw)


def config():
    return ActionConfig(hold_ticks=(1,4,16),aim_enabled=True,verified_jump=True,
                        verified_mouse=("none","left_click","left_hold"),
                        keys=("w","s","tab"),verified_keys=("w","s","tab"))


def heads(mask,cfg):
    return np.split(mask,np.cumsum(cfg.nvec)[:-1])


def test_unknown_not_water_even_with_oxygen_drop():
    w=WaterSafety()
    out=w.feedback(state(None,100),state(None,90),None,1)
    assert out["water_after"] is None and out["water_cost"]==0
    assert out["oxygen_risk"] and out["oxygen_cost"]<0
    assert w.read({"wetness":100}) is None
    assert w.read({"water_candidates":{"head.inWater":False}}) is None
    assert WaterSafety("off").read(state(True)) is None


def test_wet_overrides_grounded_stamina_rest():
    w=WaterSafety()
    c=config()
    stamina=StaminaControl()
    s=state(True)
    stamina.observe(s)
    rest=stamina.mask(c.mask(),c,s,True)
    assert not heads(rest,c)[0][1]
    w.observe(s)
    m=heads(w.mask(c.mask(),rest,c,s),c)
    assert m[0].all() and m[1].tolist()==[False,True]
    assert m[2].tolist()==[True,True,False]
    assert m[4].tolist()==[True,False,False,False,False]
    assert m[5].tolist()==[True,True,False,False]


def test_wet_duration_and_escape_without_reward_farming():
    w=WaterSafety()
    first=w.feedback(state(True),state(True),None,2)
    second=w.feedback(state(True),state(True),None,2)
    assert second["water_seconds"]==4 and second["water_cost"]<first["water_cost"]<0
    leave=w.feedback(state(True),state(False,x=8),None,1)
    assert leave["water_seconds"]==0 and leave["water_cost"]<=0
    assert w.feedback(state(False),state(False),None,1)["water_cost"]==0


def test_stalled_swimmer_gets_lateral_and_mining_choices():
    w=WaterSafety()
    c=config()
    s=state(True)
    for _ in range(6):
        w.feedback(s,s,None,1)
    m=heads(w.mask(c.mask(),c.mask(),c,s),c)
    assert m[0].tolist()==[False,True,True]
    assert m[4][2]
    assert all(part.any() for part in m)


def test_deterioration_and_fall_features_are_bounded():
    w=WaterSafety()
    before=state(False,consciousness=100,brain_health=100,blood_volume=100)
    after=state(False,consciousness=40,brain_health=80,blood_volume=80,
                since_last={"max_drop":25})
    out=w.feedback(before,after,None,1)
    assert out["injury_cost"]<0 and out["fall_cost"]<0
    f=w.features()
    assert f.shape==(WATER_FEATURES,) and np.all(np.abs(f)<=1)
    assert np.isfinite(f).all()
