"""Shared camera readouts for all frozen and refitted WL125B module combinations."""
import argparse
import gc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from source125b import ASSETS,DEV,NB,T,PT,U,F,mi,dr,acquire,configure,json_write,native_scalar
from backend124 import D115,G,deflate
from data125a import anchors,load_base,load_glossy,pt86,read
from ecro125 import capture
from fit125a import rel_l1
from gpu125a import Kernel
from model125b import load_trained
from modules125b import HISTORY,HISTORICAL,TRAIN,Modules,PathChoice,cube,params
from render124 import State
from render125 import registry
from spatial125b import FSR,load_heads
import analyzeB115 as AB
import masks86

SSS_TAGS=("F4_W0","N5_W0","N7_W0","SEQ_E_fresh_0_W0","SEQ_E_fresh_2_W0")
ER_TAGS=("E2_T0","E2_T1")


def arm_sets(root,work,seed,mode,individual):
    steps={}
    fixed=individual if individual is not None else cube(work=="sss")
    choose=TRAIN[work] if individual is None else tuple(p for p in individual if p in TRAIN[work])
    if mode in ("both","frozen"):
        steps["F"]=(fixed,None)
    if mode in ("both","trained"):
        if not choose:
            raise ValueError("This path has no matched refit. Use a frozen mode for that substitution.")
        steps["J"]=(choose,params(root,work,seed,choose))
    if work!="sss" and any(p.spatial for paths,_ in steps.values() for p in paths):
        raise ValueError("E2 supplies coarse readout only")
    return steps


def recorded_scene(root,work,seed,tag,mode,data):
    dst=root/"render"/work/str(seed)
    if mode!="both":
        mode_folder=mode+"_"+"_".join(data)
        dst=dst/mode_folder
    dst.mkdir(parents=True,exist_ok=True)
    return dst


def read_ref_sss(root,tag,v,i):
    out=root/"reference"/"sss"
    out.mkdir(parents=True,exist_ok=True)
    dst=out/f"{tag}_{i}.npz"
    if dst.exists():
        return read(dst)
    streams,gb=AB.load_refs(D115,tag,v)
    r=streams[i]
    hi=r["phys_h"]+r["phys_c7_12"]+r["phys_c13_24"]
    if tag=="N5_W0":
        archived=read(FSR/f"physical_e3_{i}.npz")
        e3=archived["phys_single"]
        e1,e2=archived["e1"],archived["e2"]
    else:
        ctx=T.Ctx115(v["g"],"C")
        img,_=ctx.deep_pass(PT.Lights(v["l"]),dict(v["cam"],res=512),512,4096,v["seeds"][i],3,b=64)
        e3,e1,e2=(img[k].astype(np.float32) for k in ("h","e1","e2"))
    phys_low=r["phys_e1"]+r["phys_e2"]
    low_error=float(np.abs(e1+e2-phys_low).sum()/max(np.abs(phys_low).sum(),1e-18))
    assert low_error<5e-6,(tag,i,low_error)
    with np.load(D115/"stageD"/f"stream_{tag}_{i}.npz") as f:
        controls={str(seed):phys_low+f[f"hl|B{seed}"] for seed in (1,2)}
    g,regions,_=AB.MX.gate_masks(gb,v["g"],v["l"][0]["pos"])
    roi=g["near"]|g["win_sphere_low"]
    opaque=(g["wall"]|g["off_target"])&np.isin(gb["sid"],[0,1,2,3,4])
    d=dict(low=phys_low,event3=e3,tail=hi-e3,high=hi,full=phys_low+hi,
           roi=roi,opaque=opaque,mask_floor=regions["floor"],control1=controls["1"],control2=controls["2"])
    deflate(dst,d)
    return d


def recheck(d,ref,scene,seed,tag,i):
    measured_low=d["low"]
    delta=float(np.abs(measured_low-ref["low"]).sum()/max(np.abs(ref["low"]).sum(),1e-18))
    if delta>=5e-6:
        raise RuntimeError((scene,tag,i,"physical LOW mismatch",delta))
    old=read(HISTORY/"render"/scene/str(seed)/f"{tag}_{i}.npz")
    errors={}
    for p,k in HISTORICAL.items():
        arm="F"+p
        if arm not in d:
            continue
        name="hl|"+k if scene=="sss" else k
        if name not in old:
            continue
        v=old[name]
        y=d[arm]+d["tail"]
        e=float(np.abs(v-y).sum()/max(np.abs(v).sum(),1e-18))
        if e>=5e-6:
            raise RuntimeError((scene,tag,i,arm,"historical overlap",e))
        errors[arm]=e
    return delta,errors


def delivery(root,work,seed,tag,key,pipe,choices):
    lookup=HISTORY/"plots"/f"{tag}_{seed}_communication.npz"
    if not lookup.exists() or (work=="sss" and tag!="N5_W0"):
        return
    packet=read(lookup)
    rays=capture(pipe.state.ctx)
    ids=torch.as_tensor(rays.hit[rays.loc].astype(np.int64)*NB+rays.bn[rays.loc],device=DEV)
    strat=(np.asarray(rays.sid)[rays.loc]==5 if work=="er" else pipe.state.ctx.G.PMAT[rays.hit[rays.loc]]==2)
    z=torch.as_tensor(strat,device=DEV)
    p=torch.as_tensor(packet["reference"],device=DEV)
    e=torch.as_tensor(packet["receiver_reference"],device=DEV)
    assert p.shape[1]==int(z.sum())
    cases={}
    for choice in choices:
        bq,inc=pipe.tx(choice)
        ray=bq.reshape(-1,3)[ids[z]]
        cases[choice.code]=dict(Bq_stress=[rel_l1(ray,x) for x in p],E1=[rel_l1(inc,x) for x in e])
    json_write(root/"delivery"/f"{work}_{tag}_{seed}_{key}.json",cases)


def sss(root,seed,tags,mode,individual,smoke):
    model=load_base(seed)
    heads,gain,recv=load_trained(HISTORY,"sss",seed)
    fsr=load_heads(FSR,seed,model)["fsr9"]
    ker=Kernel()
    sets=arm_sets(root,"sss",seed,mode,individual)
    arms=[label+p.code for label,(paths,_) in sets.items() for p in paths]
    dst=recorded_scene(root,"sss",seed,None,mode,arms)
    res,spp=(64,16) if smoke else (512,4096)
    for tag in (tags or SSS_TAGS):
        v=registry()[tag]
        todo=[i for i in (0,1) if not (dst/f"{tag}_{i}.npz").exists()]
        if not todo:
            continue
        st=State(v,model)
        records=acquire(st.ctx,v["l"])
        scalar=native_scalar(records,st.gs.N)
        assert rel_l1(scalar,st.source[0])<5e-6
        tables={}
        pipes=[]
        global_=None
        for label,(paths,cal) in sets.items():
            pipe=Modules(st,heads,gain,recv,ker,paths,cal)
            pipes.append(pipe)
            pipe.set_light(v["l"],records,scalar)
            e3,gl=pipe.sss_reps(paths,fsr,global_=global_)
            tables.update({label+k:x for k,x in e3.items()})
            global_=gl
            if not smoke:
                delivery(root,"sss",seed,tag,label,pipe,paths)
        tables["tail"]=global_
        for i in todo:
            refs=read_ref_sss(root,tag,v,i) if not smoke else None
            x=st.ctx.readout_multi(st.light,dict(v["cam"],res=res),res,spp,v["seeds"][i],tables,b=min(64,spp),group=4)
            d={"low":(x.pop("e1")+x.pop("e2")).astype(np.float32),
               **{k:q.astype(np.float32) for k,q in x.items()}}
            if refs:
                low,agree=recheck(d,refs,"sss",seed,tag,i)
                json_write(root/"checks"/f"sss_{tag}_{seed}_{i}.json",dict(low=low,historical=agree))
            deflate(dst/f"{tag}_{i}.npz",d)
            print("Ablation SSS",seed,tag,i,len(arms),flush=True)
        del tables,pipes,pipe,st
        gc.collect()
        torch.cuda.empty_cache()


class CoarseCapture(pt86.Ctx):
    """Use the existing ER shader and capture only its native event-2 address."""
    capture_address=False

    def patch_bin(self,*args):
        a,b=super().patch_bin(*args)
        if self.capture_address:
            self.native_address=a*NB+b
        return a,b


def coarse_multi(ctx,ls,cam,res,spp,seed,tables):
    payload={k:pt86.fl(v.detach().cpu().numpy()) for k,v in tables.items()}
    unit=F(np.ones((ctx.N*64*3,),dtype=np.float32))
    result={}
    for launch,n in enumerate(range(0,spp,16)):
        b=min(16,spp-n)
        N=res*res*b
        sd=dr.opaque(mi.UInt64,seed*1000003+launch)
        rng=mi.PCG32(size=N,initstate=sd,initseq=mi.UInt64(0))
        ray,pix=pt86.gen_rays(cam,res,b,rng)
        ctx.capture_address=True
        out,_=ctx.trace(ray,N,rng,sd,"ER",2,ls,"ecro",B=unit)
        ctx.capture_address=False
        address=ctx.native_address*3
        w=[out[f"hl{k}"] for k in range(3)]
        dr.eval(address,w,pix)
        z=ctx.accum({f"low{c}":out[f"e1{c}"]+out[f"e2{c}"] for c in range(3)},pix,res*res)
        keys=list(payload)
        for start in range(0,len(keys),4):
            vals={f"{k}{c}":w[c]*dr.gather(F,payload[k],address+c,w[c]>0) for k in keys[start:start+4] for c in range(3)}
            z.update(ctx.accum(vals,pix,res*res))
        for k,v in z.items():
            result[k]=result.get(k,0)+v
    return {k:np.stack([(result[k+str(c)]/spp).reshape(res,res) for c in range(3)],-1).astype(np.float32)
            for k in ("low",*payload)}


def read_ref_er(root,tag,seed,i,masks):
    out=root/"reference"/"er"
    out.mkdir(parents=True,exist_ok=True)
    p=out/f"{tag}_{i}.npz"
    if p.exists():
        return read(p)
    old=read(HISTORY/"render"/"er"/str(seed)/f"{tag}_{i}.npz")
    low=old["e1"]+old["e2"]
    d=dict(low=low,event3=old["event3_ref"],tail=old["high"]-old["event3_ref"],
           high=old["high"],full=low+old["high"],roi=masks["C"],opaque=masks["obj_floor"])
    deflate(p,d)
    return d


def er(root,seed,tags,mode,individual,smoke):
    model=load_glossy(seed)
    heads,gain,recv=load_trained(HISTORY,"er",seed)
    ker=Kernel()
    sets=arm_sets(root,"er",seed,mode,individual)
    arms=[label+p.code for label,(paths,_) in sets.items() for p in paths]
    dst=recorded_scene(root,"er",seed,None,mode,arms)
    res,spp=(64,16) if smoke else (256,1024)
    masks,_=masks86.compute("E2",res=res)
    for tag in (tags or ER_TAGS):
        todo=[i for i in (0,1) if not (dst/f"{tag}_{i}.npz").exists()]
        if not todo:
            continue
        geom,lk=pt86.config(tag)
        cfg=pt86.S.FX["light_sets"][lk]
        ls=pt86.Lights(cfg)
        ctx=CoarseCapture(geom)
        ctx.cvec=mi.Point3f(*ctx.SC)
        ctx.subcoord=lambda si,pid:T.Ctx115.subcoord(ctx,si,pid)
        gs,t,f=anchors(model,ctx)
        cache=G.Gen117(model,"coarse").prepare(gs)
        st=SimpleNamespace(model=model,gs=gs,token=t,f=f,cache=cache,ctx=ctx)
        s=acquire(ctx,cfg)
        scalar=native_scalar(s,gs.N)
        assert rel_l1(scalar,torch.as_tensor(ctx.source(ls),device=DEV))<5e-6
        tables={}
        tail=None
        for label,(paths,cal) in sets.items():
            pipe=Modules(st,heads,gain,recv,ker,paths,cal)
            pipe.set_light(cfg,s,scalar)
            e3,tail=pipe.coarse_reps(paths)
            tables.update({label+k:x for k,x in e3.items()})
            if not smoke:
                delivery(root,"er",seed,tag,label,pipe,paths)
        tables["tail"]=tail
        cam=dict(pt86.S.FX["camera"],res=res)
        for i in todo:
            ref=read_ref_er(root,tag,seed,i,masks) if not smoke else None
            d=coarse_multi(ctx,ls,cam,res,spp,(869201,869753)[i],tables)
            if ref:
                low,agree=recheck(d,ref,"er",seed,tag,i)
                json_write(root/"checks"/f"er_{tag}_{seed}_{i}.json",dict(low=low,historical=agree))
            deflate(dst/f"{tag}_{i}.npz",d)
            print("Ablation ER",seed,tag,i,len(arms),flush=True)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("root",type=Path)
    q.add_argument("scene",choices=("sss","er"))
    q.add_argument("--seed",type=int,default=1)
    q.add_argument("--mode",choices=("both","frozen","trained"),default="both")
    q.add_argument("--tags",nargs="+")
    q.add_argument("--paths",nargs="+",type=PathChoice.parse)
    q.add_argument("--source",choices=("scalar","functional"))
    q.add_argument("--sender",choices=("native","functional"))
    q.add_argument("--receiver",choices=("native","functional"))
    q.add_argument("--spatial",choices=("car","fsr9"))
    q.add_argument("--smoke",action="store_true")
    a=q.parse_args()
    flags=(a.source,a.sender,a.receiver,a.spatial)
    if any(f is not None for f in flags):
        if a.paths:
            q.error("Choose either the named module flags or --paths")
        a.paths=(PathChoice(*(int(f==target) for f,target in zip(flags,("functional","functional","functional","fsr9")))),)
    if a.paths and a.mode=="both":
        a.mode="frozen"
    configure()
    with torch.no_grad():
        (sss if a.scene=="sss" else er)(a.root,a.seed,a.tags,a.mode,a.paths,a.smoke)
