
"""Numerical contracts for the real learned and GPU readout paths."""
import json
import argparse
from pathlib import Path

import numpy as np
import torch

from backend124 import T, C, F, U, dr
from basis124 import design, grid_index
from model124 import Refinement
from render124 import Context, State, configure, views
from train124 import load_base


def maximum(a,b):
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


@torch.no_grad()
def check():
    rng=np.random.default_rng(124471)
    p=rng.random((4096,2),dtype=np.float32)
    p[:4]=(0,0),(1,0),(0,1),(1,1)
    v=views()["N5_W0"]
    model=load_base(1)
    state=State(v,model)
    y=state.activate({})["combined"]
    ys=state.gen.activations(state.f,state.gs,state.source,state.cache)[0]
    rel=lambda a,b: float((a-b).abs().max()/b.abs().max().clamp_min(1e-18))
    old=state.source
    state.source=old*0
    zero=state.activate({})["combined"]
    state.source=2.75*old
    scaled=state.activate({})["combined"]
    state.source=.37*old
    low=state.activate({})["combined"]
    state.source=.63*old
    high=state.activate({})["combined"]
    state.source=old
    other_config=next(light for _,light in C._fresh_scene(124)
                      if C.light_valid(light[0]["pos"],v["g"]))
    new_source=torch.as_tensor(state.ctx.source(T.PT.Lights(other_config)),device="cuda").unsqueeze(0)
    physical_outputs=[]
    for source in (new_source,old+new_source):
        state.source=source
        physical_outputs.append(state.activate({})["combined"])
    state.source=old
    result={"native_activation_relative":rel(y,ys),"source_zero":float(zero.abs().max()),
            "scale_relative":rel(scaled,2.75*y),"superposition_relative":rel(low+high,y)}
    report={}
    dense,coarse=state.baseline(y,report)
    for arm in ("pc16","fsr9","fsr16"):
        h=Refinement(model,arm,124301).cuda().eval()
        t=state.compact(h,y,dense,{},blend=False)
        resident=state.compact(h,y,dense,{})
        a=391 % len(state.ap)
        pp,ss=int(state.ap[a]),int(state.a_sub[a])
        bins=rng.integers(0,64,size=len(p),dtype=np.uint32)
        ac=np.full(len(p),a,np.uint32)
        pp_=np.full(len(p),pp,np.uint32)
        # Endpoints belong to the neighboring parent when that parent exists.
        # Use interior limits for isolated active-child queries.
        interior=np.clip(p,1e-5,1-1e-5)
        qa=(ss%4+interior[:,0])/4
        qb=(ss//4+interior[:,1])/4
        cap=dict(pid=U(pp_),bin=U(bins),a=F(qa),b=F(qb),
                 act=dr.full(T.mi.Bool,True,len(p)))
        actual=np.stack([np.asarray(x) for x in state.ctx.lookup(t,cap)],-1)
        paired=np.stack([np.asarray(x) for x in state.ctx.lookup(resident,cap)],-1)
        cp=t["coeff_owner"].cpu().numpy()[a]
        K=h.knots
        d=design(interior,K) if h.functional else np.eye(16)[grid_index(interior)]
        coeff=cp[:,bins].transpose(1,0,2)
        weight=state.rep.extra["w"][pp,ss]
        fallback=dense["T_owner"][pp,ss,bins].cpu().numpy()
        expected=(1-weight)*fallback+weight*np.sum(d[...,None]*coeff,1)
        bin_t=torch.as_tensor(bins.astype(np.int64),device="cuda")
        tok=state.active_token[a][None].expand(len(p),-1)
        desc=state.gs.cdesc[a][None].expand(len(p),-1,-1)
        bb=dict(token=tok,be=state.be[bin_t],se=state.se[a][None].expand(len(p),-1),
                pd=state.pdesc[a][None].expand(len(p),-1),nodes=h.node_desc(desc),
                xy=torch.as_tensor(interior,device="cuda"))
        own=torch.stack((y[pp],torch.zeros_like(y[pp])),0).expand(len(p),-1,-1,-1)
        direct=h.training_query(bb,own)[:,0].cpu().numpy()
        off=state.ctx.lookup({**t,"weight":F(np.zeros(state.ctx.N*16,np.float32))},cap)
        item=dict(gpu_lookup_absolute=maximum(actual,expected),preblend_absolute=maximum(actual,paired),direct_relative=maximum(
            direct,np.sum(d[...,None]*coeff,1))/max(float(direct.max()),1e-18),
                  inactive_absolute=maximum(np.stack([np.asarray(x) for x in off],-1),fallback),
                  minimum=float(actual.min()),
                  reversed_camera_order_absolute=maximum(actual,np.stack([np.asarray(x) for x in
                    state.ctx.lookup(t,{**cap,"act":cap["act"]})],-1)))
        def transfer(activation):
            fallback,_=state.baseline(activation,{},include_coarse=False)
            full=state.compact(h,activation,fallback,{})
            return np.stack([np.asarray(x) for x in state.ctx.lookup(full,cap)],-1)

        zero_value=transfer(zero)
        sum_expected=paired+transfer(physical_outputs[0])
        sum_actual=transfer(physical_outputs[1])
        item["decoded_zero_source_abs"]=float(np.max(np.abs(zero_value)))
        item["decoded_two_distinct_sources_rel"]=maximum(sum_actual,sum_expected)/max(float(sum_expected.max()),1e-18)
        assert item["decoded_zero_source_abs"] == 0
        assert item["decoded_two_distinct_sources_rel"] < 5e-6
        if h.functional:
            g=np.arange(K)/(K-1)
            grid=np.array([(x,z) for z in g for x in g])
            analytic=lambda uv: 2+uv[:,0]+4*uv[:,1]+2*uv[:,0]*uv[:,1]
            d=design(p,K)
            item["partition_absolute"]=maximum(d.sum(1),1)
            item["constant_absolute"]=maximum(d@np.full(K*K,7.),7.)
            item["bilinear_field_absolute"]=maximum(d@analytic(grid),analytic(p))
            x=1/(K-1)
            seams=np.array([[x-1e-6,.32],[x+1e-6,.32]])
            localized=np.zeros(K*K);localized[K+1]=1
            item["localized_seam_absolute"]=maximum(*(design(seams,K)@localized))
            item["sharp_jump_fit_rmse"]=float(np.sqrt(np.mean(
                (d@(grid[:,0]>.41)-(p[:,0]>.41))**2)))
        assert item["gpu_lookup_absolute"] <= 5e-6 * max(float(actual.max()),1)
        assert item["direct_relative"] <= 5e-6
        assert item["preblend_absolute"] <= 5e-6 * max(float(actual.max()),1)
        assert item["inactive_absolute"] == 0 and item["minimum"] >= 0
        if h.functional:
            assert item["partition_absolute"] < 2e-7 and item["constant_absolute"] < 2e-6
            assert item["bilinear_field_absolute"] < 2e-6 and item["localized_seam_absolute"] < 5e-6
        result[arm]=item
    assert result["source_zero"] == 0 and max(result[k] for k in
        ("native_activation_relative","scale_relative","superposition_relative")) < 5e-6
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    configure()
    result=check()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)
