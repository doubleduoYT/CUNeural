from types import SimpleNamespace
import numpy as np
from cuneural.actions import ActionConfig
from cuneural.terrain_memory import TerrainMemory
from cuneural.structured_survival import StaminaControl, STATE_SIZE, TERRAIN_SIZE
from cuneural.water_safety import WaterSafety, WATER_FEATURES
from cuneural.adaptive_navigation import Navigator, FEATURES


def state(x=0,y=0,grid=None,ident=("game",1)):
    if grid is None:
        grid=[[0]*9 for _ in range(9)]
        grid[7]=[1]*9
        grid[8]=[1]*9
    return dict(pos_x=x,pos_y=y,depth_identity=ident,grounded=True,stamina=100,
                terrain=dict(player_block=[x,y],material_ids=grid))


def config():
    return ActionConfig(hold_ticks=(1,4,16),aim_grid=7,aim_enabled=True,
                        verified_jump=True,verified_mouse=("none","left_click","left_hold"))


def plan(nav,s,terrain=None,water=None,stamina=None):
    nav.plan(s,config(),terrain or TerrainMemory(),water or WaterSafety(),stamina or StaminaControl())


def test_open_floor_routes_reduce_unnecessary_mining():
    nav=Navigator();s=state();nav.observe(s);plan(nav,s)
    assert set(nav.routes)=={"left","right"}
    assert nav.preferred in nav.routes
    c=config();m=np.split(nav.mask(c.mask(),c,s,TerrainMemory(),True),np.cumsum(c.nvec)[:-1])
    assert m[4].tolist()==[True,False,False,False,False]
    assert m[0].all()
    assert nav.features(s).shape==(FEATURES,)
    assert np.isfinite(nav.features(s)).all()


def test_memory_replaces_stale_tiles_and_resets_on_identity():
    nav=Navigator();s=state();nav.observe(s)
    assert nav.read((0,-3))==1
    g=[[0]*9 for _ in range(9)]
    nav.observe(state(grid=g))
    assert nav.read((0,-3))==0
    nav.clock+=161
    assert nav.read((0,-3)) is None
    nav.observe(state(x=100,ident=("game",2)))
    assert nav.read((0,-3)) is None and len(nav.tiles)==81


def test_repeat_failures_make_other_direction_preferred():
    nav=Navigator();s=state();nav.observe(s)
    a=SimpleNamespace(move="left",jump=False)
    for _ in range(3):
        nav.feedback(s,s,a,0);nav.observe(s)
    plan(nav,s)
    assert nav.preferred=="right" and nav.blocked==3
    c=config();m=np.split(nav.mask(c.mask(),c,s,TerrainMemory(),True),np.cumsum(c.nvec)[:-1])
    assert m[0][2] and m[2].tolist()==[True,True,False]
    assert nav.feedback(s,state(x=2),SimpleNamespace(move="right",jump=False),0)==0


def test_unknown_terrain_not_safe_path_and_hazard_overrides_route():
    nav=Navigator();s=state(grid=[[None]*9 for _ in range(9)])
    nav.observe(s);plan(nav,s)
    assert nav.routes=={}
    water=WaterSafety();water.wet=True
    plan(nav,s,water=water)
    assert nav.goal=="hazard_escape"
    c=config()
    assert np.array_equal(nav.mask(c.mask(),c,s,TerrainMemory(),True),c.mask())


def test_adaptive_policy_trains_and_serializes(tmp_path):
    import gymnasium as gym
    import torch
    from sb3_contrib import MaskablePPO
    from cuneural.adaptive_features import AdaptiveExtractor
    class Mock(gym.Env):
        observation_space=gym.spaces.Dict({
            "image":gym.spaces.Box(0,255,(7,84,84),dtype=np.uint8),
            "state":gym.spaces.Box(-1,1,(STATE_SIZE+WATER_FEATURES+FEATURES,),dtype=np.float32),
            "terrain":gym.spaces.Box(0,1,(TERRAIN_SIZE,),dtype=np.float32)})
        action_space=gym.spaces.MultiDiscrete(config().nvec)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            return self.observation_space.sample(),{}
        def step(self,action):
            return self.observation_space.sample(),0.1,False,False,{}
        def action_masks(self):
            return config().mask()
    prev=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        env=Mock()
        model=MaskablePPO("MultiInputPolicy",env,n_steps=4,batch_size=4,n_epochs=1,
            device="cpu",seed=0,policy_kwargs={"features_extractor_class":AdaptiveExtractor})
        model.learn(4)
        assert model.num_timesteps==4 and model._n_updates==1
        model.save(tmp_path/"adaptive.zip")
        loaded=MaskablePPO.load(tmp_path/"adaptive.zip",env=env,device="cpu")
        obs,_=env.reset()
        a,_=loaded.predict(obs,action_masks=env.action_masks())
        assert env.action_space.contains(a)
    finally:
        torch.set_num_threads(prev)
