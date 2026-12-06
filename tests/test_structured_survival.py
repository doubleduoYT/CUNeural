from types import SimpleNamespace
import numpy as np
import pytest
from cuneural.actions import ActionConfig
from cuneural.terrain_memory import TerrainMemory
from cuneural.structured_survival import StaminaControl, observations, STATE_SIZE, TERRAIN_SIZE


def cfg():
    return ActionConfig(hold_ticks=(1,4,16),aim_enabled=True,verified_jump=True,
                        verified_mouse=("none","left_click","left_hold"),
                        verified_keys=("w","s"),keys=("w","s"))


def heads(mask,config):
    return np.split(mask,np.cumsum(config.nvec)[:-1])


def st(stamina,**kw):
    return dict(stamina=stamina,grounded=True,pos_x=0.,pos_y=0.,**kw)


def action(mouse="none",move="none",jump=False,key=None):
    return SimpleNamespace(move=move,jump=jump,mouse=mouse,key=key)


def test_low_stamina_rest_hysteresis():
    c=StaminaControl()
    a=cfg()
    c.observe(st(34))
    m=heads(c.mask(a.mask(),a,st(34),True),a)
    for head in (0,1,3,4,5):
        assert m[head][0] and sum(m[head])==1
    assert m[2].tolist()==[False,False,True]
    c.feedback(st(34),st(60),action(),0,False)
    assert c.resting
    c.feedback(st(60),st(72),action(),0,False)
    assert not c.resting
    assert heads(c.mask(a.mask(),a,st(72),True),a)[4][2]


def test_bounded_rest_releases_movement_and_keeps_mining_blocked():
    c=StaminaControl()
    a=cfg()
    c.observe(st(20))
    for _ in range(8):
        c.feedback(st(20),st(20),action(),0,False)
    m=heads(c.mask(a.mask(),a,st(20),True),a)
    assert m[0].all() and m[1].all()
    assert m[4].tolist()==[True,False,False,False,False]


def test_missing_stamina_is_not_exhaustion():
    c=StaminaControl()
    a=cfg()
    for value in (None,float("nan"),-2,101,True):
        assert c.observe(st(value)) is None
        assert not c.resting
        assert np.array_equal(c.mask(a.mask(),a,st(value),None),a.mask())


def test_empty_local_targets_disable_only_left_mouse():
    c=StaminaControl()
    a=cfg()
    m=heads(c.mask(a.mask(),a,st(90),False),a)
    assert m[0].all()
    assert m[4].tolist()==[True,False,False,False,False]


def test_contextual_mining_and_symmetric_stamina_reward():
    c=StaminaControl()
    a=st(60)
    b=st(40)
    f=c.feedback(a,b,action(mouse="left_hold"),3,False)
    assert f["mining_credit"]==0 and f["exertion_cost"]<0
    g=c.feedback(b,a,action(),0,False)
    assert g["resting"]
    assert f["stamina_reward"]+g["stamina_reward"]==pytest.approx(0.)
    assert c.feedback(a,dict(b,pos_y=-2.),action(mouse="left_hold"),3,False)["mining_credit"]==1
    assert c.feedback(a,b,action(mouse="left_hold"),2,True)["mining_credit"]==1


def test_structured_vector_shapes_and_unknown_mask():
    c=StaminaControl()
    t=TerrainMemory()
    s=st(90,limbs=[{"skin":100,"broken":False}],terrain={
        "player_block":[0,0],"material_ids":[[0,0,0],[1,0,15],[1,1,15]]})
    v,g=observations(s,t,c,(0.,0.))
    assert v.shape==(STATE_SIZE,) and g.shape==(TERRAIN_SIZE,)
    assert v.dtype==g.dtype==np.float32
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(g))
    assert v[1]==1 and v[3]==0
    assert g.reshape(9,9,4)[4,4,1]==1
    assert g.reshape(9,9,4)[0,0,1]==0


def test_hybrid_policy_supports_dict_observations():
    import gymnasium as gym
    from sb3_contrib import MaskablePPO
    class Mock(gym.Env):
        observation_space=gym.spaces.Dict({
            "image":gym.spaces.Box(0,255,(7,84,84),dtype=np.uint8),
            "state":gym.spaces.Box(-1,1,(STATE_SIZE,),dtype=np.float32),
            "terrain":gym.spaces.Box(0,1,(TERRAIN_SIZE,),dtype=np.float32)})
        action_space=gym.spaces.MultiDiscrete(cfg().nvec)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            return self.observation_space.sample(),{}
        def step(self,action):
            return self.observation_space.sample(),0.,False,False,{}
        def action_masks(self):
            return cfg().mask()
    env=Mock()
    model=MaskablePPO("MultiInputPolicy",env,n_steps=2,batch_size=2,n_epochs=1,
                      device="cpu",seed=0,verbose=0)
    obs,_=env.reset()
    a,_=model.predict(obs,action_masks=env.action_masks())
    assert env.action_space.contains(a)


def test_exertion_proxy_is_explicitly_missing_or_derived():
    c=StaminaControl()
    assert c.exertion_proxy(st(None)) is None
    assert c.exertion_proxy(st(15))=="totally_exhausted"
    assert c.exertion_proxy(st(32))=="highly_exerted"
    assert c.exertion_proxy(st(55))=="slightly_exerted"
    assert c.exertion_proxy(st(80))=="none"
