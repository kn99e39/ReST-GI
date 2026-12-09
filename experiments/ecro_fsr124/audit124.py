
"""Attribution on primary held probes and immutable historical comparison streams."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from backend124 import C, D115, F, S, U, dr, mi, deflate
from basis124 import design, grid_index
from oracle124 import metrics, read
from evaluate124 import high_metrics
from render124 import State, configure, load_heads, views
from train124 import load_base

ARMS=("pc16","fsr9","fsr16")


def held_reference(path):
    z=read(path)
    y=z["ref"].sum(-2)
    w=z["count"].mean(0)
    return z,y,w


def unblended(state,rep,q):
    pp,sub,bn=(q[k].astype(np.int64) for k in ("pid","cell","bin"))
    loc=np.full((state.ctx.N,16),-1,dtype=np.int64)
    ex=state.rep.extra
    loc[ex["ap"],ex["asub"]]=np.arange(len(ex["ap"]))
    active=loc[pp,sub]
    assert (active>=0).all()
    k=rep["knots"]
    d=design(q["xy"],k) if rep["functional"] else np.eye(16)[grid_index(q["xy"])]
    table=rep["coeff_owner"].cpu().numpy().transpose(0,2,1,3)
    return (table[active,bn]*d[...,None]).sum(1)


@torch.no_grad()
def geometry(root,seed):
    v=views()
    model=load_base(seed)
    heads=load_heads(root,seed,model)
    keys=("F4","N5","N6","N7","N8")
    rows={}
    for key in keys:
        view=next(x for x in v.values() if x["key"]==key)
        state=State(view,model)
        y=state.activate({})
        dense,_=state.baseline(y["combined"],{})
        x,t,w=held_reference(root/"oracle"/f"oracle_{key}_held.npz")
        out={}
        for arm,h in heads.items():
            rep=state.compact(h,y["combined"],dense,{},blend=False)
            est=unblended(state,rep,x)
            pred=np.stack([est,est])
            comp=metrics(pred,t,w)
            comp["by_angular_ring"]=[metrics(pred[:,m],t[:,m],w[m]) for k in np.unique(x["bin"]//8)
                                        if (m:=x["bin"]//8==k).any() and w[m].sum()>0.0]
            # Use the actual GPU capture layout to test a deterministic camera-query permutation.
            rng=np.random.default_rng(124886)
            ix=rng.permutation(len(est))[:4096]
            pp,sub,bn=(x[k][ix] for k in ("pid","cell","bin"))
            uv=x["xy"][ix]
            cap=dict(pid=U(pp),bin=U(bn),a=F((sub%4+uv[:,0])/4),b=F((sub//4+uv[:,1])/4),
                     act=dr.full(mi.Bool,True,len(ix)))
            a=np.stack([np.asarray(q) for q in state.ctx.lookup(rep,cap)],-1)
            reindexed={k:dr.gather(type(z),z,U(np.arange(len(ix)-1,-1,-1,dtype=np.uint32)))
                           for k,z in cap.items()}
            b=np.stack([np.asarray(q) for q in state.ctx.lookup(rep,reindexed)],-1)[::-1]
            comp["camera_query_permutation_max_abs"]=float(np.max(np.abs(a-b)))
            assert comp["camera_query_permutation_max_abs"]<=1e-6
            out[arm]=comp
        rows[key]=out
        print("independent learned point audit",seed,key,flush=True)
    seq={}
    for i in (0,2,6,7):
        state=State(v[f"SEQ_E_fresh_{i}_W0"],model)
        y=state.activate({})["combined"]
        dense,_=state.baseline(y,{})
        seq[i]={k:state.compact(h,y,dense,{})["coeff_owner"].cpu().numpy() for k,h in heads.items()}
    revisit={}
    for a,b in ((0,7),(2,6)):
        revisit[f"{a}-{b}"]={k:float(np.max(np.abs(seq[a][k]-seq[b][k]))/
            max(float(np.abs(seq[a][k]).max()),1e-15)) for k in ARMS}
    return dict(points=rows,return_states=revisit)


def hist_streams(root,seed):
    rows={}
    for tag,v in views().items():
        for i in range(2):
            path=root/"render"/str(seed)/f"{tag}_{i}.npz"
            old=D115/"stageD"/f"stream_{tag}_{i}.npz"
            with np.load(path) as a,np.load(old) as b:
                a_,b_=a["hl|car_historical"],b[f"hl|CAR{seed}"]
                rd=lambda p,q: float(np.abs(p-q).sum()/max(np.abs(q).sum(),1e-12))
                rows[f"{tag}/{i}"]={"same_CAR_checkpoint_rel_l1":rd(a_,b_),
                                    "low_pairing_rel_l1":max(rd(a[k],b[k]) for k in ("ro_e1","ro_e2")),
                                    "CAR_over_historical_B_rel_l1":rd(a_,b[f"hl|B{seed}"])}
    return rows


@torch.no_grad()
def independent_light(root):
    """Same N5 geometry and camera, one source drawn from a reserved seed."""
    base=views()["N5_W0"]
    gen=C._fresh_scene(124)
    light=next(l for _,l in gen if C.light_valid(l[0]["pos"],base["g"]))
    view={**base,"l":light}
    res,spp=256,1024
    seeds=(12499110,12499111)
    cam=dict(view["cam"],res=res)
    models={seed:load_base(seed) for seed in (1,2)}
    reference=[]
    states={seed:State(view,m) for seed,m in models.items()}
    state=states[1]
    gb=state.ctx.gbuffer(cam,res)
    # The frozen 512px helper also computes a fixed-resolution erosion.
    # This diagnostic needs only its original world-space near predicate.
    centre=np.asarray(view["g"]["S"]["c"])
    radius=np.linalg.norm(gb["p"][...,:2]-centre[:2],axis=-1)
    floor=(gb["sid"]==0)&(radius<.18)
    lower=(gb["sid"]==S.SID_SPHERE)&(gb["p"][...,2]<centre[2])
    near=gb["ok"]&(floor|lower)
    assert near.any()
    for j,draw in enumerate(seeds):
        path=root/f"independent_light_ref_{j}.npz"
        if path.exists():
            ref=read(path)
        else:
            img,_=state.ctx.deep_pass(state.light,cam,res,spp,draw,24,b=64)
            ref={"high":img["h"]+img["c7_12"]+img["c13_24"],"e1":img["e1"],"e2":img["e2"]}
            deflate(path,ref)
        reference.append(ref)
    report={"geometry":"N5","camera":"W0","res":res,"spp":spp,"seeds":seeds,"new_source":light,
            "arms":{}}
    for seed,model in models.items():
        state=states[seed]
        y=state.activate({})["combined"]
        dense,_=state.baseline(y,{})
        reps={k:state.compact(h,y,dense,{}) for k,h in load_heads(root,seed,model).items()}
        reps["car_historical"]=state.historical(y,dense,{})
        torch.cuda.empty_cache()
        prediction=[state.ctx.readout_multi(state.light,cam,res,spp,draw,reps,b=64)
                    for draw in seeds]
        report["arms"][seed]={k:high_metrics([p[k] for p in prediction],[r["high"] for r in reference],near)
                              for k in reps}
        report["arms"][seed]["low_pair_error"]=max(
            float(np.abs(p[k]-r[k]).sum()/np.maximum(np.abs(r[k]).sum(),1e-20))
            for p,r in zip(prediction,reference) for k in ("e1","e2"))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    args=p.parse_args()
    configure()
    out={}
    for seed in (1,2):
        out[seed]=dict(same_query=geometry(args.root,seed),historical=hist_streams(args.root,seed))
    out["fixed_geometry_independent_light"]=independent_light(args.root)
    (args.root/"same_coordinate_audit.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
