"""Bounded, episode-local navigation memory and conservative route suggestions.

This is a heuristic guide for the masked PPO policy, not a physics simulator.
Known air is not proof of traversability (liquid, hazards and body clearance
are separate). Unknown cells are never treated as safe. No game state writes.
"""
from collections import OrderedDict, deque
import math
import numpy as np
from .terrain_memory import material_map, local_mining_candidates

FEATURES=28
DIRECTIONS=("left","right")


def point(s):
    x,y=s.get("pos_x"),s.get("pos_y")
    if all(type(v) in (int,float) and math.isfinite(v) for v in (x,y)):
        return x,y
    return None


class Navigator:
    def __init__(self):
        self.identity=None
        self.clock=0
        self.tiles=OrderedDict()
        self.visits=OrderedDict()
        self.failures=OrderedDict()
        self.history=deque(maxlen=12)
        self.last=None
        self.routes={}
        self.goal="explore"
        self.target=None
        self.preferred=None
        self.mining_targets=[]
        self.blocked=0

    @staticmethod
    def region(p):
        return math.floor(p[0]/4),math.floor(p[1]/4)

    @staticmethod
    def put(d,k,v,limit):
        d[k]=v
        d.move_to_end(k)
        while len(d)>limit:
            d.popitem(last=False)

    def read(self,p):
        val=self.tiles.get(p)
        return val[0] if val is not None and self.clock-val[1]<=160 else None

    def observe(self,state):
        ident=state.get("depth_identity")
        if not ident:
            return
        if self.identity!=ident:
            self.__init__()
            self.identity=ident
        self.clock+=1
        for p,mat in material_map(state).items():
            self.put(self.tiles,p,(mat,self.clock),4096)
        p=point(state)
        if p is not None:
            reg=self.region(p)
            self.put(self.visits,reg,min(100,self.visits.get(reg,0)+1),1024)

    def clearance(self,x,y):
        # Approximate body column (three cells). Require observed air in
        # the column. A tile grid is not a collision or swimming oracle.
        return all(self.read((x,y+d))==0 for d in (-1,0,1))

    def route(self,start,direction):
        """Search observed supported/short-drop body-center cells only.

        Bounded first-direction BFS. No diagonal corner cutting through
        solids and no speculative digging or large drops.
        """
        sign=-1 if direction=="left" else 1
        x,y=start
        queue=deque()
        seen={start}
        def support(a,b):
            return self.read((a,b-2)) not in (None,0) or self.read((a,b-3)) not in (None,0)
        def neighbors(p,first=False):
            a,b=p
            for dx in ((sign,) if first else (-1,1)):
                for dy in (0,-1,1,-2,2):
                    q=(a+dx,b+dy)
                    if q in seen or abs(q[0]-x)>8 or abs(q[1]-y)>6:
                        continue
                    if not self.clearance(*q) or not support(*q):
                        continue
                    # Need clearance along the vertical leg of a step.
                    if dy and not all(self.clearance(a+dx,b+k) for k in range(min(0,dy),max(0,dy)+1)):
                        continue
                    yield q
        for q in neighbors(start,True):
            seen.add(q);queue.append((q,1))
        best=None
        while queue and len(seen)<=96:
            q,n=queue.popleft()
            reg=self.region(q)
            visits=self.visits.get(reg,0)
            score=.75*(y-q[1])+.25*min(5,abs(q[0]-x))-.12*n-.12*min(10,visits)
            if best is None or score>best[0]:
                best=(score,q,n)
            if n<8:
                for nxt in neighbors(q):
                    seen.add(nxt);queue.append((nxt,n+1))
        return best

    def plan(self,state,cfg,terrain,water,stamina):
        self.routes={}; self.preferred=None; self.target=None; self.mining_targets=[]
        center=(state.get("terrain") or {}).get("player_block")
        if water.wet is True or water.oxygen_risk:
            self.goal="hazard_escape";return
        if stamina.resting and stamina.rest_steps<8 and state.get("grounded") is True:
            self.goal="rest";return
        self.goal="escape" if terrain.trap is not None else "explore"
        p=point(state)
        if not material_map(state) or not center or p is None:
            return
        reg=self.region(p)
        for d in DIRECTIONS:
            route=self.route(tuple(center),d)
            if route is None: continue
            failed,when=self.failures.get((reg,d),(0,0))
            penalty=min(3.,failed*.8) if self.clock-when<=16 else 0.
            self.routes[d]=(route[0]-penalty,route[1],route[2])
        if self.routes:
            self.preferred=max(self.routes,key=lambda d:self.routes[d][0])
            self.target=self.routes[self.preferred][1]
            if self.target[1]<center[1]: self.goal="descend"
        self.mining_targets=local_mining_candidates(state,cfg,terrain.effort,
            {k:len(v) for k,v in terrain.effort_samples.items()},trapped=terrain.trap is not None)
        # When both known open routes repeatedly fail, allow a new tactic.
        # A lack of known paths does not prove that the player is trapped.
        if terrain.trap is not None and (not self.routes or self.blocked>=3) and self.mining_targets:
            self.goal="dig_escape"

    def mask(self,base,cfg,state,terrain,navigation):
        m=base.copy()
        if self.goal in ("hazard_escape","rest"):
            return m
        off=np.concatenate(([0],np.cumsum(cfg.nvec)))
        def restrict(h,indices):
            old=m[off[h]:off[h+1]].copy()
            keep=np.zeros_like(old)
            for i in indices:
                if 0<=i<len(old):keep[i]=old[i]
            if keep.any():m[off[h]:off[h+1]]=keep
        if navigation:
            # In observed traversable terrain, avoid mining for its own sake.
            # Keep free exploration if no reliable route exists.
            if self.routes and self.goal!="dig_escape" and self.blocked<3:
                restrict(4,[i for i,k in enumerate(cfg.mouse_actions) if not k.startswith("left")])
            elif self.goal=="dig_escape" and self.mining_targets:
                restrict(3,self.mining_targets)
            if self.preferred is not None and len(self.routes)==2:
                alt="right" if self.preferred=="left" else "left"
                p=point(state)
                if p is not None:
                    failed,when=self.failures.get((self.region(p),alt),(0,0))
                    if failed>=2 and self.clock-when<=8 and self.clock%4!=0:
                        restrict(0,[0,1 if self.preferred=="left" else 2])
            if self.blocked>=3:
                restrict(2,[i for i,t in enumerate(cfg.hold_ticks) if t<=4])
        return m

    def feedback(self,before,after,action,removed):
        a,b=point(before),point(after)
        if a is None or b is None or before.get("depth_identity")!=after.get("depth_identity"):
            return 0.
        dx,dy=b[0]-a[0],b[1]-a[1]
        if math.hypot(dx,dy)>120:
            return 0.
        d=action.move
        moving=d in DIRECTIONS or action.jump
        failed=moving and math.hypot(dx,dy)<.25
        self.blocked=self.blocked+1 if failed else (0 if moving or removed else self.blocked)
        if d in DIRECTIONS:
            key=(self.region(a),d)
            n,when=self.failures.get(key,(0,0))
            n=n if self.clock-when<=16 else 0
            progress=dx if d=="right" else -dx
            self.put(self.failures,key,(min(8,n+1) if progress<.25 else max(0,n-1),self.clock),512)
        self.history.append((dx,dy,int(failed),int(removed>0),d))
        # No reward for following a proposed route. Only charge repeated
        # failed attempts; avoid punishing neutral recovery steps.
        return -.015 if failed and self.blocked>=3 else 0.

    def features(self,state):
        p=point(state)
        c=(state.get("terrain") or {}).get("player_block")
        f=[]
        for d in DIRECTIONS:
            route=self.routes.get(d)
            f.extend((float(route is not None),0. if route is None else math.tanh(route[0]/4),
                      0. if route is None or not c else (route[1][1]-c[1])/8))
            fail,when=self.failures.get((self.region(p),d),(0,0)) if p is not None else (0,0)
            f.append(min(1.,fail/8.) if self.clock-when<=16 else 0.)
        for goal in ("explore","descend","escape","dig_escape","rest","hazard_escape"):
            f.append(float(self.goal==goal))
        f.extend((float(self.preferred=="left"),float(self.preferred=="right"),
                  min(1.,self.blocked/12.),min(1.,len(self.mining_targets)/49.),
                  min(1.,len(self.tiles)/4096.),min(1.,self.visits.get(self.region(p),0)/20.) if p is not None else 0.))
        recent=list(self.history)[-4:]
        n=len(recent)
        f.extend((math.tanh(sum(x[0] for x in recent)/12),math.tanh(sum(x[1] for x in recent)/12),
                  sum(x[2] for x in recent)/max(1,n),sum(x[3] for x in recent)/max(1,n),
                  float(bool(recent) and recent[-1][4]=="left"),
                  float(bool(recent) and recent[-1][4]=="right"),
                  float(bool(recent)),min(1.,len(self.history)/12.)))
        return np.clip(np.asarray(f,dtype=np.float32),-1,1)

    def diagnostic(self):
        return {"goal":self.goal,"preferred":self.preferred,"target":self.target,
                "known_tiles":len(self.tiles),"blocked":self.blocked,
                "routes":{d:round(r[0],3) for d,r in self.routes.items()},
                "mining_targets":len(self.mining_targets)}
