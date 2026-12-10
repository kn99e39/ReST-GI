"""Synchronized, repeated, single-arm state and execution accounting."""
import argparse
import copy
from pathlib import Path
import statistics
import time

import torch

from block125a import CAP,DEV,configure,dictionary,entries,json_write,to_native
from bench124 import Sample,cap_for,quiet
from data125a import gpu
from backend124 import dr
from ecro125 import native_global
from gpu125a import Kernel
from render124 import RP,T,State,measured
from render125 import registry
from render125a import ARMS,Senders,rep
from train125a import load_heads,model_for


def timings(rows):
    return {k:dict(median_s=statistics.median(x[k] for x in rows),
                  min_s=min(x[k] for x in rows),max_s=max(x[k] for x in rows)) for k in rows[0]}


def account(state,send,rep_,mode,heads):
    # Use a parameter-free placeholder because state_bytes expects a learned head.
    holder=torch.nn.Identity()
    holder.knots=rep_["knots"]
    data=state.state_bytes(rep_,rep_,holder)
    common=data["common_accounted"]
    common.pop("learned_head_parameters")
    common["dense_rgbs"]=rep_["T_owner"].nbytes
    common["child_rgbs"]=rep_["coeff_owner"].nbytes
    common["native_receiver_c"]=state.f["c"].nbytes
    common["native_global_PQ"]=state.f["P"].nbytes+state.f["Q"].nbytes
    common["native_dense_decoder"]=state.f["a_sub"].nbytes
    common["shared_factors"]=sum(x.nbytes for k,x in state.f.items() if k not in ("c","P","Q","a_sub"))
    common["sender_payload"]=(state.f["a"].nbytes if mode=="historical" else
                              sum(x.nbytes for x in send.payload[mode]) if mode=="rank16" else send.payload[mode].nbytes)
    common["shared_factors"]-=common["sender_payload"] if mode=="historical" else 0
    if mode!="historical":
        h=heads[mode]
        common["candidate_network_and_buffers"]=sum(x.nbytes for x in (*h.parameters(),*h.buffers()))
    if mode in CAP:
        common["packed_mask_bank"]=send.bits.nbytes
        common["compiled_storage_address_maps"]=2*64*4
    isolated=state.f["c"].nbytes+common["sender_payload"] if mode=="historical" else common["sender_payload"]
    return dict(accounted_resident=common,logical_payload_bytes=sum(common.values()),isolated_operator_bytes=isolated,
                notes="Enumerated patch/operator/decoder storage. Device samples include renderer and allocator state.")


def prepare(v,model,mode,h,kernel,t):
    st=measured(t,"geometry_original_including_native_heads",lambda:State(v,model))
    s=Senders(model,h,st.token,st.f,st.gs,st.cache,kernel)
    t["native_factor_generation"]=st.timing["shared_factor"]
    if mode!="historical":
        t["candidate_generation"]=s.prep[mode]
        # Native a is a construction temporary for B4/B7; rank16 also keeps only its generated sender pair.
        st.f.pop("a")
    return st,s


def frame(v,st,s,cfg,mode,t,res,spp):
    def encode():
        l=T.PT.Lights(cfg)
        return l,gpu(st.ctx.source(l))
    l,src=measured(t,"source_encoding",encode)
    b,e,y=s.activate(src,mode,t)
    yg=measured(t,"native_global",lambda:native_global(s.model,st.f,st.gs,src))
    final=measured(t,"decode_high",lambda:rep(st,y+yg,{}))
    measured(t,"complete_camera",lambda:st.ctx.readout_multi(l,dict(v["cam"],res=res),res,spp,v["seeds"][0],
                                                             {"x":final},b=min(32,spp),group=1))
    return final


@torch.no_grad()
def run(root,seed,repeats,res,spp):
    configure()
    m=model_for("sss",seed)
    heads=load_heads(root,"sss",seed)
    kernel=Kernel()
    views=registry()
    a,b=(views[f"SEQ_E_fresh_{i}_W0"] for i in (0,2))
    edited=copy.deepcopy(a["l"])
    edited[0]["rgb"]=[x*y for x,y in zip(edited[0]["rgb"],(.8,1.2,.9))]
    report={}
    for mode in ARMS:
        h={mode:heads[mode]} if mode!="historical" else {}
        st,s=prepare(a,m,mode,h,kernel,{})
        frame(a,st,s,edited,mode,{},res,spp)
        st1,s1=prepare(b,m,mode,h,kernel,{})
        frame(b,st1,s1,b["l"],mode,{},res,spp)
        del st1,s1
        quiet()
        light=[];geom=[];memory=[]
        for _ in range(repeats):
            tt={}
            torch.cuda.reset_peak_memory_stats()
            with Sample() as tracker:
                final=measured(tt,"light_update_to_frame",lambda:frame(a,st,s,edited,mode,tt,res,spp))
            memory.append(tracker.report())
            q=cap_for(st,a,res,min(spp,16))
            measured(tt,"HIGH_camera_lookup",lambda:dr.eval(st.ctx.lookup(final,q)))
            light.append(tt)
            gg={}
            def lifecycle():
                ns,z=prepare(b,m,mode,h,kernel,gg)
                out=frame(b,ns,z,b["l"],mode,gg,res,spp)
                return ns,z,out
            ns,z,out=measured(gg,"geometry_edit_to_frame",lifecycle)
            geom.append(gg)
            del ns,z,out
        state=account(st,s,final,mode,h)
        dense=[]
        if mode in CAP:
            pp=s.payload[mode]
            _,bank=dictionary(DEV)
            def expand():
                return to_native(entries(pp,bank))
            mtx=expand()
            for _ in range(repeats):
                tt={}
                pre=measured(tt,"dense_expansion",expand)
                measured(tt,"dense_only_application",lambda:torch.einsum("noic,nic->noc",mtx,st.source[0]))
                tt["dense_materialized_bytes"]=pre.nbytes
                dense.append(tt)
                del pre
        report[mode]=dict(light=timings(light),edit=timings(geom),runs=memory,storage=state,
                          dense_control=timings(dense) if dense else None)
        print("RTX benchmark",seed,mode,report[mode]["light"]["light_update_to_frame"],flush=True)
        del st,s,final
        quiet()
    json_write(root/f"runtime_{seed}.json",dict(seed=seed,res=res,spp=spp,repeats=repeats,arms=report))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--res",type=int,default=256)
    p.add_argument("--spp",type=int,default=64)
    a=p.parse_args()
    run(a.root,a.seed,a.repeats,a.res,a.spp)
