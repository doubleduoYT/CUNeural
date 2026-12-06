"""Provisional water/oxygen controller. No state writes or time acceleration.

Candidate bool fields must be validated in dry/wet live samples. A selected
candidate is experimental; absent readings remain unknown.
Wetness, oxygen decline and grounded alone do not establish submersion.
"""
import math
import numpy as np

WATER_FIELDS = tuple(f"{part}.{name}" for part in ("body","head") for name in
                     ("inWater","isInWater","underwater","underWater","submerged","isSubmerged"))
WATER_FEATURES = 14


def num(x):
    return float(x) if type(x) in (int,float) and math.isfinite(x) else None


class WaterSafety:
    def __init__(self, signal="auto"):
        if signal not in ("auto","off",*WATER_FIELDS):
            raise ValueError("unknown water signal")
        self.signal=signal
        self.wet=None
        self.seconds=0.
        self.oxygen_risk=False
        self.oxygen_delta=None
        self.stalled=0
        self.health_deltas=[None,None,None]

    def read(self,state):
        candidates=state.get("water_candidates")
        if not isinstance(candidates,dict) or self.signal=="off":
            return None
        if self.signal!="auto":
            v=candidates.get(self.signal)
            return v if type(v) is bool else None
        # A head-specific flag is useful when the rest of the body is wet.
        # For exit-from-water use body flags, not only head flags.
        body=[candidates.get(k) for k in WATER_FIELDS if k.startswith("body.")]
        head=[candidates.get(k) for k in WATER_FIELDS if k.startswith("head.")]
        vals=[v for v in body+head if type(v) is bool]
        # Conservative true if any explicit submersion candidate is true.
        # False requires a body reading; a dry head can be above the surface.
        if any(v is True for v in vals):
            return True
        if any(type(v) is bool for v in body):
            return False
        return None

    def observe(self,state):
        self.wet=self.read(state)

    def mask(self,base,stamina_mask,cfg,state):
        """Prioritize escape before sampling; preserve valid base-mask entries."""
        if self.wet is not True and not self.oxygen_risk:
            return stamina_mask
        m=base.copy()
        off=np.concatenate(([0],np.cumsum(cfg.nvec)))
        def only(h,ids):
            a=m[off[h]:off[h+1]].copy()
            keep=np.zeros_like(a)
            for i in ids:
                if 0<=i<len(a): keep[i]=a[i]
            if keep.any(): m[off[h]:off[h+1]]=keep
        # Restore movement options even when stamina is low. Avoid random
        # menus/crouching and mining while trying to get out of water.
        # Permit emergency excavation after repeated lack of movement.
        if self.wet is True:
            if self.stalled<6:
                only(4,[0]); only(3,[0])
            only(5,[0]+[i for i,k in enumerate(cfg.keys,1) if k=="w"])
            # A wet escape action must try to move or surface; after a few
            # unsuccessful attempts allow lateral escape and emergency digging.
            if self.stalled<3:
                only(1,[1])
            else:
                only(0,[1,2])
            # Short steps allow frequent fresh hazard observations.
            only(2,[i for i,t in enumerate(cfg.hold_ticks) if t<=4])
        else:
            # Oxygen decline is a general danger signal, not evidence of water.
            only(4,[0])
            only(2,[i for i,t in enumerate(cfg.hold_ticks) if t<=4])
        return m

    def feedback(self,before,after,action,elapsed):
        a,b=self.read(before),self.read(after)
        elapsed=num(elapsed)
        elapsed=0. if elapsed is None else min(5.,max(0.,elapsed))
        if b is True:
            self.seconds=(self.seconds if a is True else 0.)+elapsed
        else:
            self.seconds=0.
        oa,ob=num(before.get("blood_oxygen")),num(after.get("blood_oxygen"))
        self.oxygen_delta=None if oa is None or ob is None or oa<0 or ob<0 else (ob-oa)/max(abs(oa),abs(ob),1e-6)
        # Recovery clears risk; unknown leaves it conservative for one step.
        if self.oxygen_delta is not None:
            self.oxygen_risk=(self.oxygen_delta<-.02 or
                              (self.oxygen_risk and self.oxygen_delta<=0))
        # Relative changes avoid guessing absolute scales. These signals are
        # observational proxies, not a diagnosis of injury or death.
        self.health_deltas=[]
        for key in ("consciousness","brain_health","blood_volume"):
            u,v=num(before.get(key)),num(after.get(key))
            self.health_deltas.append(None if u is None or v is None or u<0 or v<0 else
                                      (v-u)/max(abs(u),abs(v),1e-6))
        x,y=num(after.get("pos_x")),num(after.get("pos_y"))
        px,py=num(before.get("pos_x")),num(before.get("pos_y"))
        moved=None if None in (x,y,px,py) else math.hypot(x-px,y-py)
        if b is True and moved is not None and moved<.25:
            self.stalled+=1
        else:
            self.stalled=0
        # No entry/exit bonus: cycling in and out cannot farm rewards.
        wet_cost=-min(.35,.035*elapsed*(1+min(4.,self.seconds/5.))) if a is True or b is True else 0.
        oxygen_cost=0. if self.oxygen_delta is None else min(0.,max(-.30,self.oxygen_delta*1.5))
        injury_cost=max(-.35,sum(min(0.,v)*.5 for v in self.health_deltas if v is not None))
        drop=num((after.get("since_last") or {}).get("max_drop"))
        fall_cost=0. if drop is None else -min(.20,max(0.,drop-12.)*.01)
        self.wet=b
        return {"water_before":a,"water_after":b,"water_seconds":self.seconds,
                "water_stall":self.stalled,"oxygen_delta":self.oxygen_delta,
                "oxygen_risk":self.oxygen_risk,"water_cost":wet_cost,"oxygen_cost":oxygen_cost,
                "injury_cost":injury_cost,"fall_cost":fall_cost}

    def features(self):
        extra=[]
        for v in self.health_deltas:
            extra.extend((0. if v is None else max(-1.,min(1.,v)),float(v is not None)))
        return np.asarray((float(self.wet is True),float(self.wet is not None),
            min(1.,self.seconds/30.),float(self.oxygen_risk),
            0. if self.oxygen_delta is None else max(-1.,min(1.,self.oxygen_delta)),
            float(self.oxygen_delta is not None),min(1.,self.stalled/12.),
            float(self.signal!="off"),*extra),dtype=np.float32)
