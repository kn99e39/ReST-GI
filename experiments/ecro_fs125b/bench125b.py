"""Repeat native-vs-functional light and geometry lifecycles without GPU contention."""
import argparse
import copy
from pathlib import Path

import torch

from source125b import C,T,DEV,K,NB,Source,acquire,configure,encode,json_write
from bench124 import Sample,quiet
from bench125a import timings
from gpu125a import Kernel
from learn125b import take_source
from model125b import apply_atoms,load_trained
from render124 import State,measured
from render125 import registry
from render125b import ARMS,Pipeline,build_sss
from spatial125b import FSR,load_heads,read_shapes
from train124 import load_base


def geometry(v,m,params,fsr,kernel,mode,t):
    parts,gains,recv=params
    state=measured(t,"legacy_geometry_and_native_factors",lambda:State(v,m))
    p=Pipeline(state,parts,gains,recv,kernel,scope=mode)
    t.update(p.t)
    if mode not in "ABC":
        p.cache_shapes=measured(t,"car_and_fsr_shape_prepare",lambda:read_shapes(state,fsr))
    return state,p


def render(v,state,p,fsr,mode,t,config,res,spp,atoms=None):
    _,record,yg,act=p.run(config,(mode,),record=t,stored=atoms,bench=True)
    reps,children,global_=measured(t,"spatial_refinement_and_global_decoder",
                                   lambda:build_sss(p,act,yg,fsr,(mode,)))
    result=measured(t,"camera_low_plus_high",lambda:state.ctx.readout_multi(
        T.PT.Lights(config),dict(v["cam"],res=res),res,spp,v["seeds"][0],reps,b=min(32,spp),group=1))
    return record,children[mode],global_


def payload(state,p,local,tail,source,mode):
    networks=(*p.model.parameters(),*p.model.buffers())
    base=dict(native_factors=sum(x.nbytes for x in state.f.values()),
              native_relation_cache=sum(x.nbytes for x in state.cache.values()),
              native_model=sum(x.nbytes for x in networks),
              geometry_tokens=state.token.nbytes,
              native_relation_addresses=state.gs.hit.nbytes+state.gs.dbin.nbytes,
              geometry_metadata=sum(getattr(state.gs,k).nbytes for k in ("cen","nrm","tan","area","mat")),
              native_source=state.source.nbytes,
              global_rgb=tail["T_owner"].nbytes+tail["coeff_owner"].nbytes,
              local_rgb=local["T_owner"].nbytes+local["coeff_owner"].nbytes)
    if source is not None:
        base["retained_atomic_light_state"]=source.payload_bytes
    if p.sender is not None:
        base["generated_functional_sender"]=p.sender.nbytes
    if p.receiver is not None:
        base["generated_functional_receiver"]=p.receiver.nbytes
    if p.rank:
        base["generated_enriched_factors"]=sum(x.nbytes for x in p.rank)
    if mode in "DEFGH":
        base["resident_spatial_shape_tables"]=sum(x["T_owner"].nbytes+x["coeff_owner"].nbytes
                                                for x in p.cache_shapes[0])+p.cache_shapes[1].nbytes
    if mode in "FGH":
        base["sources_gain_weights"]=sum(x.nbytes for x in p.gains["rank16" if mode=="H" else "B7"].parameters())
    return dict(bytes_by_component=base,sum_bytes=sum(base.values()),
                logical_unstreamed_beta=state.gs.N*NB*K*3*4 if mode in "FGH" else None,
                resident_beta_bytes=0)


@torch.no_grad()
def bench(root,seed,res,spp,repeats):
    configure()
    m=load_base(seed)
    params=load_trained(root,"sss",seed)
    fsr=load_heads(FSR,seed,m)["fsr9"]
    reg=registry()
    v0,v1=(reg[f"SEQ_E_fresh_{i}_W0"] for i in (0,2))
    kernel=Kernel()
    store={}
    for mode in ARMS:
        state,p=geometry(v0,m,params,fsr,kernel,mode,{})
        atoms=acquire(state.ctx,v0["l"])
        intensity=copy.deepcopy(v0["l"])
        for lamp in intensity:
            lamp["rgb"]=[1.2*x for x in lamp["rgb"]]
        next_atoms=Source(atoms.slot,atoms.uv,atoms.power*1.2,atoms.visible)
        moved=copy.deepcopy(v0["l"])
        moved[0]["pos"][0]+=.21
        render(v0,state,p,fsr,mode,{},intensity,res,spp,next_atoms)
        render(v0,state,p,fsr,mode,{},moved,res,spp)
        edit_state,edit_pipe=geometry(v1,m,params,fsr,kernel,mode,{})
        render(v1,edit_state,edit_pipe,fsr,mode,{},v1["l"],res,spp)
        del edit_state,edit_pipe
        quiet()
        q={k:[] for k in ("intensity","position","geometry")}
        memory={k:[] for k in q}
        for _ in range(repeats):
            for name in q:
                t={}
                torch.cuda.reset_peak_memory_stats()
                with Sample() as mem:
                    if name=="intensity":
                        rec,child,tail=measured(t,"to_frame",lambda:render(v0,state,p,fsr,mode,t,intensity,res,spp,next_atoms))
                    elif name=="position":
                        rec,child,tail=measured(t,"to_frame",lambda:render(v0,state,p,fsr,mode,t,moved,res,spp))
                    else:
                        def full():
                            a,b=geometry(v1,m,params,fsr,kernel,mode,t)
                            return render(v1,a,b,fsr,mode,t,v1["l"],res,spp)
                        measured(t,"to_frame",full)
                q[name].append(t)
                memory[name].append(mem.report())
        footprint=payload(state,p,child,tail,atoms,mode)
        control=None
        if mode in "FGH":
            times=[]
            ix=torch.arange(96,device=DEV)
            s=take_source(atoms,ix,state.gs.N)
            gain=p.gains["rank16" if mode=="H" else "B7"]
            for _ in range(repeats):
                t={}
                beta=measured(t,"beta_materialize",lambda:encode(s,len(ix)))
                measured(t,"beta_weight",lambda:gain.apply(beta,p.token[ix]))
                measured(t,"fused_weight",lambda:apply_atoms(gain,s,p.token[ix]))
                t["diagnostic_beta_bytes"]=beta.nbytes
                times.append(t)
            control=timings(times)
        store[mode]=dict(stages={k:timings(v) for k,v in q.items()},memory=memory,payload=footprint,
                         beta_control=control)
        print("Runtime",seed,mode,{k:round(v["to_frame"]["median_s"],5) for k,v in store[mode]["stages"].items()},flush=True)
        del state,p,child,tail,atoms,next_atoms,rec
        quiet()
    json_write(root/f"runtime_{seed}.json",dict(seed=seed,res=res,spp=spp,repeats=repeats,arms=store))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--res",type=int,default=256)
    p.add_argument("--spp",type=int,default=32)
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    bench(a.root,a.seed,a.res,a.spp,a.repeats)
