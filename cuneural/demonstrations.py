"""Private, chunked manual demonstration labels and offline behavior cloning.

Only game-local allowlisted controls are used. Ambiguous intervals are
discarded rather than silently labeled as idle. The sampled action is an
approximation of the dominant input over a render/state window.
"""
from pathlib import Path
import json
import math
import os
import numpy as np

SCHEMA="cuneural-demo-v1"
KEYS=("a","d","space","w","s","x","tab","r","c","q","t","f","ctrl","shift","mouse0","mouse1")


def pair(v):
    return isinstance(v,(list,tuple)) and len(v)==2 and all(type(x) in (float,int) and math.isfinite(x) for x in v)


class DemoContinuity:
    """Reject boundary-crossing labels, but resume labeling on the third stable interval.

    The game can move the body hundreds of units during pod/scene transitions.
    A discontinuity is not death. Start a new observation segment instead of
    joining unrelated positions, image stacks, or navigation memories.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous=None
        self.stable=0

    def advance(self,after,valid):
        if not valid or not isinstance(after,dict):
            self.reset()
            return False,"capture_or_readiness"
        p=(after.get("pos_x"),after.get("pos_y"))
        ident=after.get("depth_identity")
        now=after.get("bridge_realtime")
        if not pair(p) or not ident or type(now) not in (int,float) or not math.isfinite(now):
            self.reset()
            return False,"missing_observation"
        before=self.previous
        self.previous=after
        if before is None:
            return False,None
        dt=now-before["bridge_realtime"]
        if before.get("depth_identity")!=ident:
            reason="body_or_scene_changed"
        elif math.dist(p,(before["pos_x"],before["pos_y"]))>120:
            reason="position_discontinuity"
        elif not .05<=dt<=3.0:
            reason="observation_gap"
        else:
            self.stable=min(3,self.stable+1)
            return self.stable>=3,None
        # This valid observation is the first observation of a new segment.
        self.stable=0
        return False,reason


def label_interval(before,after,cfg,tick,elapsed):
    """Return (action, supervised heads), or None for ambiguous intervals."""
    d=after.get("demo_input")
    if (not isinstance(d,dict) or d.get("invalid_frames")!=0 or not before.get("depth_identity")
            or before.get("depth_identity")!=after.get("depth_identity")):
        return None
    if type(d.get("body_id")) is not int or d["body_id"]!=after.get("body_id"):
        return None
    n=d.get("frames")
    if type(n) is not int or n<2 or not .05<=elapsed<=3.0:
        return None
    arrays=[d.get(k) for k in ("held","down","up")]
    if any(not isinstance(a,dict) or any(type(a.get(k)) is not int or not 0<=a[k]<=n for k in KEYS) for a in arrays):
        return None
    held,down,up=arrays
    def stable(k,pulse=False):
        h=held[k]/n
        if down[k]>1 or up[k]>1:return None
        if pulse:return bool(down[k])
        if h>=.60:return True
        if h==0 and down[k]==0:return False
        return None
    left,right,jump=[stable(k) for k in ("a","d","space")]
    # A brief single jump tap is a legitimate jump, not idle.
    if jump is None and down["space"]==1 and up["space"]<=1:jump=True
    if None in (left,right,jump) or (left and right):
        return None
    chosen=[]
    for k in cfg.keys:
        v=stable(k,pulse=k not in ("w","s","x","ctrl","shift"))
        if v is None:return None
        if v:chosen.append(k)
    if len(chosen)>1:return None
    buttons=[k for k in ("mouse0","mouse1") if held[k] or down[k]]
    if len(buttons)>1:return None
    key=chosen[0] if chosen else None
    move=1 if left else 2 if right else 0
    hold=min(range(len(cfg.hold_ticks)),key=lambda i:abs(cfg.hold_ticks[i]*tick-elapsed))
    action=[move,int(jump),hold,0,0,0,0]
    supervise=[True,True,True,False,True,True,False]
    if key is not None:action[5]=list(cfg.keys).index(key)+1
    if buttons:
        k=buttons[0]
        if down[k]>1 or up[k]>1:return None
        h=held[k]/n
        if h<.60 and down[k]!=1:return None
        if h<.60 and up[k]!=1:return None
        start,end,world=[d.get(k) for k in ("pointer_start","pointer_end","pointer_world")]
        if not all(pair(v) for v in (start,end,world)) or not all(0<=v<=1 for v in (*start,*end)):
            return None
        mouse=("left_" if k=="mouse0" else "right_")+("hold" if h>=.60 else "click")
        drag=math.dist(start,end)>.08 and k=="mouse1" and down[k]==1 and up[k]==1
        if k=="mouse1" and math.dist(start,end)>.08 and not drag:return None
        if drag:mouse="right_drag"
        if mouse not in cfg.mouse_actions:return None
        action[4]=cfg.mouse_actions.index(mouse)
        g=cfg.aim_grid; half=g//2; cells=g*g
        def screen(v):
            return min(g-1,int(v[1]*g))*g+min(g-1,int(v[0]*g))
        px,py=before.get("pos_x"),before.get("pos_y")
        if not pair((px,py)):return None
        dx,dy=(world[0]-px)*7.75/1024,-(world[1]-py)*7.75/768
        sy=cfg.aim_span_y if cfg.aim_span_y is not None else cfg.aim_span
        if not drag and abs(dx)<=cfg.aim_span and abs(dy)<=sy:
            col=max(0,min(g-1,round(dx/cfg.aim_span*half+half)))
            row=max(0,min(g-1,round(dy/sy*half+half)))
            action[3]=1+row*g+col
        else:
            action[3]=1+cells+screen(start)
        supervise[3]=True
        if drag:
            action[6]=screen(end);supervise[6]=True
    if len(cfg.nvec)!=7 or any(not 0<=a<v for a,v in zip(action,cfg.nvec)):
        return None
    base=cfg.mask();off=np.concatenate(([0],np.cumsum(cfg.nvec)))
    if any(not base[off[i]+a] for i,a in enumerate(action)):return None
    return np.asarray(action,dtype=np.int64),np.asarray(supervise,dtype=np.bool_)


class DemoWriter:
    def __init__(self,root,profile,config,obs_space,chunk_size=64):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        self.profile=profile;self.nvec=list(config.nvec)
        self.shapes={k:list(s.shape) for k,s in obs_space.spaces.items()}
        self.chunk_size=chunk_size;self.samples=[];self.chunks=0;self.total=0
        self.manifest()

    def manifest(self):
        tmp=self.root/"manifest.tmp"
        tmp.write_text(json.dumps({"schema":SCHEMA,"profile":self.profile,
            "nvec":self.nvec,"shapes":self.shapes,"chunks":self.chunks,
            "samples":self.total},indent=2),encoding="utf-8")
        os.replace(tmp,self.root/"manifest.json")

    def add(self,obs,action,supervise):
        self.samples.append({**{k:np.asarray(v).copy() for k,v in obs.items()},
                             "action":action.copy(),"supervise":supervise.copy()})
        if len(self.samples)>=self.chunk_size:self.flush()

    def flush(self):
        if not self.samples:return
        data={k:np.stack([s[k] for s in self.samples]) for k in self.samples[0]}
        name=self.root/f"chunk_{self.chunks:05d}.npz"
        tmp=self.root/"pending.npz"
        np.savez_compressed(tmp,**data);os.replace(tmp,name)
        self.chunks+=1;self.total+=len(self.samples);self.samples.clear()
        self.manifest()


def load_chunks(root,profile,config,obs_space):
    root=Path(root)
    meta=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    shapes={k:list(v.shape) for k,v in obs_space.spaces.items()}
    if (meta.get("schema")!=SCHEMA or meta.get("profile")!=profile or
        meta.get("nvec")!=list(config.nvec) or meta.get("shapes")!=shapes):
        raise ValueError("Demonstration profile mismatch; use the matching adaptive configuration")
    count=meta.get("chunks")
    if type(count) is not int or not 1<=count<=10000:raise ValueError("No valid demonstration chunks")
    paths=[root/f"chunk_{i:05d}.npz" for i in range(count)]
    if not all(p.is_file() for p in paths):raise ValueError("Missing demonstration chunk")
    return paths


def read_chunk(path,obs_space,config):
    with np.load(path,allow_pickle=False) as z:
        a={k:z[k] for k in ("image","state","terrain","action","supervise")}
    n=len(a["action"])
    if not 1<=n<=64 or a["action"].shape!=(n,len(config.nvec)) or a["supervise"].shape!=a["action"].shape:
        raise ValueError("Invalid demonstration batch")
    if a["action"].dtype!=np.int64 or a["supervise"].dtype!=np.bool_ or not a["supervise"].any(axis=1).all():
        raise ValueError("Invalid action labels")
    if any(np.any((a["action"][:,i]<0)|(a["action"][:,i]>=v)) for i,v in enumerate(config.nvec)):
        raise ValueError("Action outside configured space")
    mask=config.mask();off=np.concatenate(([0],np.cumsum(config.nvec)))
    if any(not mask[off[i]+a["action"][:,i]].all() for i in range(len(config.nvec))):
        raise ValueError("Masked action in demonstration")
    for k,s in obs_space.spaces.items():
        if a[k].shape!=(n,*s.shape) or a[k].dtype!=s.dtype or not np.all(np.isfinite(a[k])) or np.any(a[k]<s.low) or np.any(a[k]>s.high):
            raise ValueError("Invalid observation "+k)
    return a


def adaptive_kwargs(extractor):
    return dict(policy_kwargs={"features_extractor_class":extractor,
                 "net_arch":{"pi":[128,128],"vf":[128,128]}},
                gamma=.995,gae_lambda=.95,n_epochs=5,target_kl=.025)


def offline_model(config,obs_space,device,rollout,extractor):
    import gymnasium as gym
    from sb3_contrib import MaskablePPO
    class Spec(gym.Env):
        observation_space=obs_space
        action_space=gym.spaces.MultiDiscrete(config.nvec)
        def reset(self,*,seed=None,options=None):
            super().reset(seed=seed)
            return {k:np.zeros(s.shape,dtype=s.dtype) for k,s in obs_space.spaces.items()},{}
        def step(self,a):
            raise RuntimeError("Offline imitation has no game environment")
        def action_masks(self):return config.mask()
    return MaskablePPO("MultiInputPolicy",Spec(),n_steps=rollout,batch_size=min(32,rollout),
        learning_rate=2.5e-4,ent_coef=.01,seed=0,device=device,verbose=0,**adaptive_kwargs(extractor))


def behavior_clone(model,paths,obs_space,config,epochs=5,report=lambda **kw:None):
    import torch
    rng=np.random.default_rng(0)
    paths=list(paths)
    # Hold out the final contiguous chunk, rather than randomly splitting
    # neighboring frames. This is still a same-session validation metric.
    train,val=(paths[:-1],paths[-1:]) if len(paths)>=3 else (paths,[])
    optimizer=torch.optim.Adam(model.policy.parameters(),lr=3e-4)
    base=config.mask()
    counts=[np.zeros(n,dtype=np.int64) for n in config.nvec]
    sample_count=0
    for p in train:
        a=read_chunk(p,obs_space,config);sample_count+=len(a["action"])
        for j in range(len(counts)):
            counts[j]+=np.bincount(a["action"][a["supervise"][:,j],j],minlength=len(counts[j]))
    weights=[]
    for c in counts:
        observed=c>0
        mean=c.sum()/max(1,observed.sum())
        weights.append(torch.as_tensor(np.clip(np.sqrt(mean/np.maximum(c,1)),.5,3.),
                                       dtype=torch.float32,device=model.device))
    report(event="imitation_dataset",training_samples=sample_count,validation_chunks=len(val),
           movement_counts=counts[0].tolist(),mouse_counts=counts[4].tolist())
    def process(files,training):
        loss_sum=correct=count=0
        head_correct=np.zeros(len(config.nvec),dtype=np.int64)
        head_count=np.zeros_like(head_correct)
        model.policy.set_training_mode(training)
        for p in files:
            a=read_chunk(p,obs_space,config)
            ids=rng.permutation(len(a["action"])) if training else np.arange(len(a["action"]))
            for i in range(0,len(ids),32):
                ix=ids[i:i+32]
                obs,_=model.policy.obs_to_tensor({k:a[k][ix] for k in obs_space.spaces})
                labels=torch.as_tensor(a["action"][ix],device=model.device)
                valid=torch.as_tensor(a["supervise"][ix],device=model.device)
                with torch.set_grad_enabled(training):
                    dist=model.policy.get_distribution(obs,action_masks=np.repeat(base[None,:],len(ix),axis=0))
                    # MaskableMultiCategoricalDistribution stores one distribution per head.
                    parts=dist.distributions
                    if len(parts)!=len(config.nvec):
                        raise RuntimeError("Unexpected policy action distribution")
                    losses=torch.stack([-d.log_prob(labels[:,j]) for j,d in enumerate(parts)],dim=1)
                    if not valid.any():continue
                    if training:
                        w=torch.stack([weights[j][labels[:,j]] for j in range(len(weights))],dim=1)
                        loss=(losses[valid]*w[valid]).sum()/w[valid].sum().clamp_min(1e-6)
                    else:
                        loss=losses[valid].mean()
                    if training:
                        optimizer.zero_grad();loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.policy.parameters(),1.)
                        optimizer.step()
                pred=torch.stack([d.probs.argmax(dim=1) for d in parts],dim=1)
                n=int(valid.sum())
                loss_sum+=float(loss.detach())*n;correct+=int(((pred==labels)&valid).sum());count+=n
                head_correct+=((pred==labels)&valid).sum(dim=0).detach().cpu().numpy()
                head_count+=valid.sum(dim=0).detach().cpu().numpy()
        return dict(loss=loss_sum/max(1,count),accuracy=correct/max(1,count),labels=count,
                    head_accuracy=[float(a/b) if b else None for a,b in zip(head_correct,head_count)])
    for epoch in range(epochs):
        tr=process([train[i] for i in rng.permutation(len(train))],True)
        va=process(val,False) if val else None
        report(event="imitation_epoch",epoch=epoch+1,train=tr,validation=va)
    model.policy.set_training_mode(False)
