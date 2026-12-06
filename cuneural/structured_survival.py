"""Opt-in structured observations and provisional stamina-aware training.

The bridge's stamina field is present but v1.0.1 recovery/range is not yet
validated in real play. The configurable scale defaults to the community
documented 0..100. Missing/invalid values never masquerade as exhaustion.
No time-scale writes, game-state mutation, or desktop input.
"""
import math
import numpy as np
from .terrain_memory import material_map

BODY_FIELDS = ("stamina","consciousness","brain_health","blood_volume",
               "blood_oxygen","shock","pain_avg","bleed_rate","internal_bleeding",
               "hunger","thirst","energy","temperature","sickness","radiation")
LIMB_FIELDS = ("skin","muscle","broken","dislocated","infected","infection",
               "pain","bleed","dismembered")
# Each scalar has a separate presence bit; limb data is aggregated, not
# ordered by nondeterministic Unity instance enumeration.
STATE_SIZE = 2*(len(BODY_FIELDS)+len(LIMB_FIELDS)*3+6)+5
TERRAIN_SIZE = 81*4


def number(v):
    if type(v) is bool:
        return float(v)
    return float(v) if type(v) in (int,float) and math.isfinite(v) else None


def encode(v):
    n=number(v)
    return (0.,0.) if n is None else (math.copysign(min(1.,math.log1p(abs(n))/12.),n),1.)


class StaminaControl:
    def __init__(self, maximum=100.):
        if maximum not in (1.,100.):
            raise ValueError("stamina scale must be 1 or 100")
        self.maximum=maximum
        self.resting=False
        self.rest_steps=0

    def fraction(self,s):
        raw=s.get("stamina")
        v=number(raw) if type(raw) in (int,float) else None
        if v is None or not 0<=v<=self.maximum:
            return None
        return v/self.maximum

    def exertion_proxy(self,s):
        f=self.fraction(s)
        if f is None: return None
        if f<=.15: return "totally_exhausted"
        if f<.35: return "highly_exerted"
        if f<.50: return "exerted"
        if f<.70: return "slightly_exerted"
        return "none"

    def observe(self,s):
        f=self.fraction(s)
        if f is None:
            self.resting=False
            self.rest_steps=0
        elif f<=.35 and not self.resting:
            self.resting=True
            self.rest_steps=0
        elif f>=.70:
            self.resting=False
            self.rest_steps=0
        return f

    def mask(self,mask,cfg,state,local_targets):
        """Mask choices before sampling, never substitute a sampled action."""
        m=mask.copy()
        f=self.fraction(state)
        offs=np.concatenate(([0],np.cumsum(cfg.nvec)))
        def only(head,indices):
            lo,hi=offs[head],offs[head+1]
            allow=m[lo:hi].copy()
            m[lo:hi]=False
            for i in indices:
                if 0<=i<len(allow):
                    m[lo+i]=allow[i]
            if not m[lo:hi].any():
                m[lo:hi]=allow
        if local_targets is False:
            for i,key in enumerate(cfg.mouse_actions):
                if key in ("left_click","left_hold"):
                    m[offs[4]+i]=False
        if f is not None and (self.resting or f<.50):
            for i,key in enumerate(cfg.mouse_actions):
                if key in ("left_click","left_hold"):
                    m[offs[4]+i]=False
            if state.get("grounded") is True and self.rest_steps<8:
                only(1,[0])
        # A bounded neutral rest window, not indefinite paralysis. Without
        # verified nearby hazards, never assume grounded means entirely safe.
        if self.resting and self.rest_steps<8 and state.get("grounded") is True:
            for head in (0,1,3,4,5):
                only(head,[0])
            only(2,[len(cfg.hold_ticks)-1])
        return m

    def feedback(self,before,after,action,removed,trapped):
        a,b=self.fraction(before),self.fraction(after)
        idle=(action.move=="none" and not action.jump and action.mouse=="none" and action.key is None)
        mining=action.mouse in ("left_hold","left_click")
        low=a is not None and a<.70
        resting=low and idle and before.get("grounded") is True
        if self.resting and resting:
            self.rest_steps+=1
        # Symmetric bounded potential difference: draining then restoring the
        # same stamina cannot repeatedly produce net positive reward.
        fatigue=0. if a is None or b is None else .5*(min(b,.7)-min(a,.7))
        exertion=-.02 if mining else 0.
        if low and not idle:
            exertion-=.03*(1.-a)
        dy=number(after.get("pos_y"))
        prev=number(before.get("pos_y"))
        useful=bool(removed>0 and (trapped or (dy is not None and prev is not None and prev-dy>=1.)))
        self.observe(after)
        return {"stamina_before":a,"stamina_after":b,"resting":resting,
                "rest_steps":self.rest_steps,"rest_latched":self.resting,
                "stamina_reward":fatigue,"exertion_cost":exertion,
                "useful_mining":useful,"mining_credit":int(useful)}


def observations(state,terrain_memory,controller,origin=None):
    v=[]
    for key in BODY_FIELDS:
        v.extend(encode(state.get(key)))
    limbs=state.get("limbs")
    limbs=limbs if isinstance(limbs,list) else []
    for key in LIMB_FIELDS:
        vals=[number(x.get(key)) for x in limbs if isinstance(x,dict)]
        vals=[x for x in vals if x is not None]
        for value in ((min(vals),max(vals),sum(vals)/len(vals)) if vals else (None,None,None)):
            v.extend(encode(value))
    x,y=number(state.get("pos_x")),number(state.get("pos_y"))
    ox,oy=origin if origin is not None else (None,None)
    since=state.get("since_last") or {}
    for val in (None if x is None or ox is None else x-ox,
                None if y is None or oy is None else y-oy,
                state.get("grounded"),since.get("max_drop"),
                since.get("airborne_frames"),len(limbs) if "limbs" in state else None):
        v.extend(encode(val))
    f=controller.fraction(state)
    # Inventory and actual moodle identifiers are not in the current bridge.
    # Do not invent items or infer actual moodle flags from missing fields.
    v.extend((0. if f is None else f,float(f is not None),
              float(controller.resting),float(terrain_memory.trap is not None),
              min(1.,controller.rest_steps/8.)))
    grid=material_map(state)
    center=(state.get("terrain") or {}).get("player_block")
    t=[]
    for row in range(9):
        for col in range(9):
            mat=grid.get((center[0]+col-4,center[1]+4-row)) if center and len(center)==2 else None
            if mat is None:
                t.extend((0.,0.,0.,0.))
                continue
            effort=terrain_memory.effort.get(mat)
            count=len(terrain_memory.effort_samples.get(mat,()))
            t.extend((min(1.,math.log1p(mat)/12.),1.,0. if effort is None else min(1.,math.log1p(effort)/12.),min(1.,count/12.)))
    return np.asarray(v,dtype=np.float32),np.asarray(t,dtype=np.float32)
