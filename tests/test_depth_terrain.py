from types import SimpleNamespace
import pytest

from cuneural.depth_frontier import DepthFrontier
from cuneural.terrain_memory import TerrainMemory, material_map
from cuneural.actions import ActionConfig, decode
from scripts.run_background import Channel


def state(x=0., y=0., grounded=True, drop=0., identity=("game", 1), grid=None):
    return {"pos_x": x, "pos_y": y, "player_found": True,
            "depth_identity": identity, "grounded": grounded, "consciousness": 100,
            "since_last": {"max_drop": drop},
            "terrain": {"player_block": [0, 0],
                        "material_ids": grid if grid is not None else [[0,0,0],[1,0,2],[1,1,2]]}}


def test_lower_frontier_not_repeatable_and_upward_detour_allowed():
    f = DepthFrontier()
    assert f.update(state()) == 0
    assert f.update(state(y=4)) == 0
    assert f.update(state(y=-4)) == 0
    assert f.update(state(y=-4)) == pytest.approx(.18)
    assert f.update(state(y=0)) == 0
    assert f.update(state(y=-4)) == 0


def test_no_airborne_or_unsafe_landing_reward():
    f = DepthFrontier()
    f.update(state())
    assert f.update(state(y=-20, grounded=False, drop=20)) == 0
    assert f.update(state(y=-20, drop=1)) == 0
    assert f.update(state(y=-20)) == 0


def test_discontinuity_latched():
    f = DepthFrontier()
    f.update(state())
    assert f.update(state(y=-445)) == 0
    assert f.invalid
    assert f.update(state(y=-446)) == 0


def test_identity_change_latched():
    f = DepthFrontier()
    f.update(state())
    f.update(state(y=-4, identity=("game",2)))
    assert f.invalid


def test_material_map_coordinates():
    m=material_map(state())
    assert m[(-1,0)] == 1 and m[(1,0)] == 2
    assert m[(0,-1)] == 1 and m[(0,1)] == 0
    assert material_map(state(grid=[[1,2]])) == {}


@pytest.mark.parametrize("y", [-8,8])
def test_escape_both_directions(y):
    t=TerrainMemory()
    a=SimpleNamespace(move="left", jump=False, mouse="none")
    s=state()
    for i in range(8):
        reward, info=t.update(s,s,a,{})
    assert info["trapped_candidate"]
    reward, info=t.update(s,state(y=y),a,{})
    assert info["escaped"] and reward==pytest.approx(.25)


def test_material_effort_requires_observed_removal():
    t=TerrainMemory()
    a=SimpleNamespace(move="none",jump=False,mouse="left_hold")
    before=state()
    after=state(grid=[[0,0,0],[0,0,2],[1,1,2]])
    after["since_last"]["block_damage_calls"]=5
    after["terrain_removed_delta"]=1
    t.update(before,after,a,{"mouse_reads":0,"cursor_reads":1})
    assert not t.effort
    t.update(before,after,a,{"mouse_reads":1,"cursor_reads":1})
    assert t.effort=={1:5}


def test_extended_action_shape_and_drag_encoding(tmp_path,monkeypatch):
    cfg=ActionConfig(aim_grid=7,screen_aim=True,drag_enabled=True,
        aim_enabled=True,verified_mouse=("none","right_drag"))
    cfg.validate()
    assert cfg.nvec==[3,2,3,99,6,7,49]
    d=decode([0,0,0,50,5,0,48],cfg)
    assert d.mouse=="right_drag" and d.screen_target and d.drag_target
    ch=Channel(tmp_path)
    monkeypatch.setattr(ch,"call",lambda s:s)
    assert ch.extended_action(d,.17).startswith("drag 0 0 3 0 0 ")
    assert len(ActionConfig().nvec)==6


def test_oscillation_detects_trap_without_consecutive_stationary_steps():
    t=TerrainMemory()
    a=SimpleNamespace(move="left",jump=True,mouse="none")
    before=state()
    for i in range(16):
        after=state(x=1.5*(i%2),y=2*(i%2))
        _,info=t.update(before,after,a,{})
        before=after
    assert info["trapped_candidate"]
    assert info["local_oscillation"]


def test_mining_click_effort_sample():
    t=TerrainMemory()
    a=SimpleNamespace(move="none",jump=False,mouse="left_click")
    before=state()
    after=state(grid=[[0,0,0],[0,0,2],[1,1,2]])
    after["since_last"]["block_damage_calls"]=3
    after["terrain_removed_delta"]=1
    _,info=t.update(before,after,a,{"mouse_reads":1,"cursor_reads":1})
    assert t.effort=={1:3}
    assert info["effort_samples"]=={1:1}


def test_channel_closed_game_is_not_timeout(tmp_path):
    from scripts.run_background import GameExited
    ch=Channel(tmp_path)
    ch.game_alive=lambda:False
    with pytest.raises(GameExited):
        ch.call("capture")


def test_navigation_candidates_floor_sides_and_trapped_overhead():
    from cuneural.terrain_memory import local_mining_candidates
    cfg=ActionConfig(aim_grid=7,aim_span=3*7.75/1024,aim_span_y=3*7.75/768)
    grid=[[0]*9 for _ in range(9)]
    grid[1][4]=3
    grid[7][4]=1
    grid[4][6]=2
    s=state(grid=grid)
    assert local_mining_candidates(s,cfg)==[27,46]
    assert local_mining_candidates(s,cfg,trapped=True)==[4,27,46]


def test_navigation_prefers_measured_lower_effort_but_keeps_unknown():
    from cuneural.terrain_memory import local_mining_candidates
    cfg=ActionConfig(aim_grid=7,aim_span=3*7.75/1024,aim_span_y=3*7.75/768)
    grid=[[0]*9 for _ in range(9)]
    grid[7][3:6]=[1,2,3]
    s=state(grid=grid)
    assert local_mining_candidates(s,cfg,{1:2,2:20},{1:3,2:3})==[45,47]
    assert local_mining_candidates(s,cfg,{1:2,2:20},{1:3,2:1})==[45,46,47]


def test_navigation_empty_grid_falls_back_to_ordinary_aim():
    from cuneural.terrain_memory import local_mining_candidates
    cfg=ActionConfig(aim_grid=7)
    assert local_mining_candidates(state(grid=[[0]*9 for _ in range(9)]),cfg)==[]


def test_effort_checkpoint_roundtrip_and_identity_change():
    t=TerrainMemory()
    t.load_effort({"1":[2,4,3],"2":[None,False,-1],"bad":[5],"0":[7]})
    idle=SimpleNamespace(move="none",jump=False,mouse="none")
    a=state()
    t.update(a,a,idle,{})
    assert t.effort=={1:3}
    assert t.export_effort()=={"1":[2,4,3]}
    b=state(identity=("game",2))
    t.update(b,b,idle,{})
    assert t.export_effort()=={}
