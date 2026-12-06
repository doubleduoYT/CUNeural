from pathlib import Path
import numpy as np
import pytest
from cuneural.actions import ActionConfig
from cuneural.demonstrations import (KEYS,label_interval,DemoWriter,load_chunks,read_chunk,
                                   behavior_clone,offline_model)
from cuneural.structured_survival import STATE_SIZE,TERRAIN_SIZE
from cuneural.water_safety import WATER_FEATURES
from cuneural.adaptive_navigation import FEATURES


def config():
    keys=("tab","r","c","w","s","x","q","t","f","ctrl","shift")
    return ActionConfig(hold_ticks=(1,4,16),aim_grid=7,aim_span=3*7.75/1024,
        aim_span_y=3*7.75/768,keys=keys,verified_keys=keys,aim_enabled=True,
        verified_jump=True,verified_mouse=("none","left_click","left_hold","right_click","right_hold","right_drag"),
        screen_aim=True,drag_enabled=True)


def interval(held=None,down=None,up=None,**kwargs):
    d=dict(frames=10,invalid_frames=0,body_id=42,
           held={k:0 for k in KEYS},down={k:0 for k in KEYS},up={k:0 for k in KEYS},
           pointer_start=[.5,.5],pointer_end=[.5,.5],pointer_world=[0.,-3.])
    d["held"].update(held or {});d["down"].update(down or {});d["up"].update(up or {})
    d.update(kwargs)
    a=dict(depth_identity=("game",42),body_id=42,pos_x=0.,pos_y=0.)
    return a,dict(a,demo_input=d)


def test_movement_and_mining_labels_match_action_space():
    c=config()
    a,b=interval(held={"d":10,"mouse0":10},down={"mouse0":1})
    action,mask=label_interval(a,b,c,.1,.4)
    assert action.tolist()==[2,0,1,46,2,0,0]
    assert mask.tolist()==[True,True,True,True,True,True,False]


def test_idle_rest_and_short_jump_tap():
    c=config()
    a,b=interval()
    action,mask=label_interval(a,b,c,.1,.4)
    assert action.tolist()==[0,0,1,0,0,0,0]
    assert not mask[3] and not mask[6]
    a,b=interval(held={"space":1},down={"space":1},up={"space":1})
    assert label_interval(a,b,c,.1,.4)[0][1]==1


def test_pointer_drag_and_ui_pulse():
    c=config()
    a,b=interval(held={"mouse1":5},down={"mouse1":1},up={"mouse1":1},
                 pointer_start=[.1,.1],pointer_end=[.9,.9],pointer_world=[100.,100.])
    action,mask=label_interval(a,b,c,.1,.4)
    assert action[4]==5 and action[3]==50 and action[6]==48 and mask[6]
    a,b=interval(down={"r":1})
    assert label_interval(a,b,c,.1,.4)[0][5]==2


def test_reject_focus_loss_conflicting_or_mixed_controls():
    c=config()
    for a,b in (interval(invalid_frames=1),interval(held={"a":10,"d":10}),
                interval(held={"a":4}),interval(down={"q":1,"t":1}),
                interval(held={"mouse0":10,"mouse1":10})):
        assert label_interval(a,b,c,.1,.4) is None
    a,b=interval()
    assert label_interval(a,b,c,.1,3.1) is None
    b["depth_identity"]=("game",43)
    assert label_interval(a,b,c,.1,.4) is None


def spec():
    import gymnasium as gym
    return gym.spaces.Dict({
        "image":gym.spaces.Box(0,255,(7,84,84),dtype=np.uint8),
        "state":gym.spaces.Box(-1,1,(STATE_SIZE+WATER_FEATURES+FEATURES,),dtype=np.float32),
        "terrain":gym.spaces.Box(0,1,(TERRAIN_SIZE,),dtype=np.float32)})


def test_chunks_validate_and_preserve_partial_recording(tmp_path):
    c=config();s=spec()
    writer=DemoWriter(tmp_path/"demo","profile",c,s,chunk_size=2)
    a,b=interval(held={"a":10})
    action,mask=label_interval(a,b,c,.1,.4)
    for _ in range(3):writer.add(s.sample(),action,mask)
    writer.flush()
    assert writer.total==3 and writer.chunks==2
    paths=load_chunks(writer.root,"profile",c,s)
    assert len(paths)==2 and len(read_chunk(paths[1],s,c)["action"])==1
    with pytest.raises(ValueError,match="profile mismatch"):
        load_chunks(writer.root,"wrong",c,s)


def test_behavior_cloning_then_live_ppo_mock(tmp_path):
    import gymnasium as gym
    import torch
    from sb3_contrib import MaskablePPO
    from cuneural.adaptive_features import AdaptiveExtractor
    c=config();s=spec()
    writer=DemoWriter(tmp_path/"demo","profile",c,s,chunk_size=4)
    a,b=interval(held={"d":10})
    action,mask=label_interval(a,b,c,.1,.4)
    for _ in range(12):writer.add(s.sample(),action,mask)
    writer.flush()
    prev=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model=offline_model(c,s,"cpu",4,AdaptiveExtractor)
        before=model.policy.action_net.weight.detach().clone()
        reports=[]
        behavior_clone(model,load_chunks(writer.root,"profile",c,s),s,c,epochs=2,
                       report=lambda **kw:reports.append(kw))
        assert reports[0]["event"]=="imitation_dataset"
        assert len(reports)==3 and reports[-1]["validation"]["labels"]>0
        assert len(reports[-1]["validation"]["head_accuracy"])==7
        assert not torch.equal(before,model.policy.action_net.weight.detach())
        path=tmp_path/"cloned.zip";model.save(path)
        class LiveMock(gym.Env):
            observation_space=s
            action_space=gym.spaces.MultiDiscrete(c.nvec)
            def reset(self,*,seed=None,options=None):
                super().reset(seed=seed);return s.sample(),{}
            def step(self,a):return s.sample(),.1,False,False,{}
            def action_masks(self):return c.mask()
        live=MaskablePPO.load(path,env=LiveMock(),device="cpu")
        live.learn(4)
        assert live.num_timesteps==4 and live._n_updates>0
    finally:
        torch.set_num_threads(prev)


def test_continuity_recovers_from_large_position_change():
    from cuneural.demonstrations import DemoContinuity
    gate=DemoContinuity()
    def frame(x,t,ident=("game",42)):
        return dict(pos_x=x,pos_y=0.,bridge_realtime=t,depth_identity=ident)
    assert gate.advance(frame(0,0),True)==(False,None)
    assert gate.advance(frame(1,.4),True)==(False,None)
    assert gate.advance(frame(2,.8),True)==(False,None)
    assert gate.advance(frame(3,1.2),True)==(True,None)
    assert gate.advance(frame(500,1.6),True)==(False,"position_discontinuity")
    assert gate.advance(frame(501,2.),True)==(False,None)
    assert gate.advance(frame(502,2.4),True)==(False,None)
    assert gate.advance(frame(503,2.8),True)==(True,None)


def test_continuity_handles_scene_pause_and_missing_state():
    from cuneural.demonstrations import DemoContinuity
    gate=DemoContinuity()
    def frame(t,ident=("game",42)):
        return dict(pos_x=0.,pos_y=0.,bridge_realtime=t,depth_identity=ident)
    gate.advance(frame(1.),True)
    assert gate.advance(frame(1.4,("game",43)),True)==(False,"body_or_scene_changed")
    assert gate.advance({},False)==(False,"capture_or_readiness")
    assert gate.previous is None
    assert gate.advance(frame(2.),True)==(False,None)
    assert gate.advance(frame(9.),True)==(False,"observation_gap")
    gate.advance(frame(9.4),True)
    gate.advance(frame(9.8),True)
    assert gate.advance(frame(10.2),True)==(True,None)
    gate.reset()
    assert gate.advance(frame(11.),True)==(False,None)
    assert gate.advance(dict(frame(11.4),pos_x=float("nan")),True)==(False,"missing_observation")
