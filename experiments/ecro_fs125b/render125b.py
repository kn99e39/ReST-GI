"""Actual native LOW/HIGH integration for scalar and enriched source controls."""
import argparse
import copy
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from source125b import ASSETS,DEV,NB,KA,T,PT,mi,acquire,configure,encode,json_write,native_scalar,npz_write
from backend124 import D115,G,deflate
from block125a import Parameters,dictionary
from data125a import anchors,load_base,load_glossy,pt86,read
from ecro125 import native_global
from fit125a import rel_l1
from gpu125a import Kernel
from learn125b import take_source
from model125b import apply_atoms,distinct_out,load_trained
from render124 import State,measured
from render125 import high_metrics,registry
from render125a import compare,communicate
from review124 import portable
from spatial125b import FSR,SplitContext,junction,load_heads,original,read_shapes,render_shapes
from train125a import native

import analyzeB115 as AB
import masks86

ARMS=tuple("ABCDEFGH")
ER=tuple("ACDFH")
OWN="N5_W0"


def section(p,ix):
    return Parameters(p.coeff[ix].contiguous(),p.selector[ix].contiguous(),p.mode)


class Pipeline:
    def __init__(self,state,parts,gains,receiver,kernel,scope=None):
        self.st=state
        self.model=state.model
        self.gs,self.f,self.cache,self.token=state.gs,state.f,state.cache,state.token
        self.kernel=kernel
        self.gains=gains
        self.bits,_=dictionary(DEV)
        self.t={}
        self.sender=measured(self.t,"functional_sender_coefficients",lambda:parts["B7"].compact(self.token)) if scope not in ("A","B") else None
        self.rank=measured(self.t,"enriched_native_factor_coefficients",lambda:parts["rank16"].factors(self.token,self.f)) if scope in (None,"H") else None
        self.receiver=measured(self.t,"functional_receiver_coefficients",lambda:receiver.compact(self.token)) if scope not in ("A","B","C") else None

    def apply(self,params,source):
        return self.kernel.apply(params,self.bits,source)

    def rich(self,src,modes,t):
        wanted="F" in modes or "G" in modes
        native_= "H" in modes
        values={k:[] for k,flag in (("F",wanted),("H",native_)) if flag}
        if not values:
            return values
        time=dict()
        for ix in torch.arange(self.gs.N,device=DEV).split(96):
            s=take_source(src,ix,self.gs.N)
            if wanted:
                def functional():
                    pars=section(self.sender,ix)
                    pos=measured(time,"encode",lambda:apply_atoms(self.gains["B7"],s,self.token[ix])) if t is not None else apply_atoms(self.gains["B7"],s,self.token[ix])
                    return distinct_out([self.apply(pars,b) for b in pos.unbind(1)])
                f=measured(time,"apply",functional) if t is not None else functional()
                values["F"].append(f)
                if t is not None:
                    t["functional_encode_and_weight"]=t.get("functional_encode_and_weight",0.)+time["encode"]
                    t["enriched_sender_application"]=t.get("enriched_sender_application",0.)+time["apply"]-time["encode"]
            if native_:
                def factorized():
                    pos=measured(time,"encode",lambda:apply_atoms(self.gains["rank16"],s,self.token[ix])) if t is not None else apply_atoms(self.gains["rank16"],s,self.token[ix])
                    a,c=self.rank
                    return distinct_out([native(a[ix],c[ix],b) for b in pos.unbind(1)])
                f=measured(time,"apply",factorized) if t is not None else factorized()
                values["H"].append(f)
                if t is not None:
                    t["functional_encode_and_weight"]=t.get("functional_encode_and_weight",0.)+time["encode"]
                    t["enriched_sender_application"]=t.get("enriched_sender_application",0.)+time["apply"]-time["encode"]
        return {k:torch.cat(v) for k,v in values.items()}

    def run(self,cfg,modes=ARMS,record=None,stored=None,bench=False):
        adj=lambda k,fn:fn() if record is None else measured(record,k,fn)
        if bench and stored is None and set(modes)<=set("ABC"):
            s=adj("native_source_acquisition",lambda:torch.as_tensor(self.st.ctx.source(T.PT.Lights(cfg)),device=DEV))
            src=None
        else:
            src=stored if stored is not None else adj("physical_source_and_visibility",lambda:acquire(self.st.ctx,cfg))
            s=adj("native_scalar_projection",lambda:native_scalar(src,self.gs.N))
        b={}
        if set(modes)&set("AB"):
            b["A"]=adj("native_sender",lambda:native(self.f["a"],self.f["c"],s))
        if set(modes)&set("CDE"):
            b["C"]=adj("functional_scalar_sender",lambda:self.apply(self.sender,s))
        if src is not None:
            b.update(self.rich(src,modes,record))
        out={}
        yg=adj("native_global",lambda:native_global(self.model,self.f,self.gs,s))
        local_map={"A":"A","B":"A","C":"C","D":"C","E":"C","F":"F","G":"F","H":"H"}
        for k in modes:
            bq=b[local_map[k]]
            e=adj("native_coupling",lambda:communicate(self.gs,self.cache,bq))
            lat=adj("native_receiver",lambda:torch.einsum("nmcr,nmc->ncr",self.f["c"],e))
            local=lat if k in "ABC" else adj("functional_receiver",lambda:self.apply(self.receiver,e))
            out[k]=(bq,e,lat,local)
        return s,src,yg,out


def audit(pipe,v,src,s,activated,model):
    native_s=torch.as_tensor(pipe.st.ctx.source(T.PT.Lights(v["l"])),device=DEV)
    proj=rel_l1(s,native_s)
    gen=pipe.st.gen
    expected=gen.activations(pipe.f,pipe.gs,s[None],pipe.cache)[0]
    delta=rel_l1(expected,activated["A"][2]+native_global(model,pipe.f,pipe.gs,s))
    assert proj<5e-6 and delta<5e-6
    # Cached positive flux components compose across distinct source locations.
    light2=copy.deepcopy(v["l"][:1])
    light2[0]["pos"][0]+=.21
    light2[0]["rgb"]=[float(x*.8) for x in light2[0]["rgb"]]
    first=acquire(pipe.st.ctx,v["l"][:1])
    second=acquire(pipe.st.ctx,light2)
    from source125b import Source
    merge=lambda a,b:Source(*(torch.cat((x,y)) for x,y in zip(vars(a).values(),vars(b).values())))
    fused=merge(first,second)
    cases=[]
    for x in (first,second,fused,Source(first.slot,first.uv,first.power*1.7,first.visible),
              Source(first.slot,first.uv,first.power*0.,first.visible)):
        _,_,g,o=pipe.run(v["l"],("F","G","H"),stored=x)
        cases.append((g,*o["F"],*o["G"],*o["H"]))
    p,q,b,scaled,z=cases
    ix=torch.arange(96,device=DEV)
    term=take_source(src,ix,pipe.gs.N)
    beta=encode(term,len(ix))
    dense_equiv={k:rel_l1(apply_atoms(g,term,pipe.token[ix]),g.apply(beta,pipe.token[ix])) for k,g in pipe.gains.items()}
    assert max(dense_equiv.values())<5e-6
    lin=max(rel_l1(c,a+d) for a,d,c in zip(p,q,b))
    scale=max(rel_l1(a*1.7,d) for a,d in zip(p,scaled))
    zero=max(float(w.abs().max()) for w in z)
    assert lin<5e-6 and scale<5e-6 and zero==0.
    assert all(x[0].shape[-2:]==(NB,3) and x[1].shape[-2:]==(NB,3) for x in activated.values())
    return dict(native_source_error=proj,native_activation_error=delta,
                explicit_beta_equivalence=dense_equiv,additive=lin,scale=scale,zero=zero,geometry_rays_per_bin=KA)


def build_sss(pipe,o,yg,fsr,requested=ARMS):
    state=pipe.st
    state.ctx.__class__=SplitContext
    refine=any(k not in "ABC" for k in requested)
    if refine:
        shapes,norm=pipe.cache_shapes if hasattr(pipe,"cache_shapes") else read_shapes(state,fsr)
    global_=original(state,yg)
    small={}
    for k in requested:
        local=o[k][3]
        if k in "ABC":
            small[k]=original(state,local,fsr if k=="B" else None)
        else:
            small[k]=render_shapes(state,shapes,norm,local,"fsr" if k in "EG" else "car")
    reps={k:junction(p,global_) for k,p in small.items()}
    return reps,small,global_


def diagnostics(root,pipe,key,seed,l,o,kind):
    live={k:v[:3] for k,v in o.items()}
    actual=compare(pipe,pipe.st.ctx,None,l,live,root,key,seed,kind)
    # A common physical E1 is an independent interface substitution for the
    # functional receiver and retains the scalar E1 contract.
    packet=read(root/"plots"/f"{key}_{seed}_communication.npz")
    exact=torch.as_tensor(packet["receiver_reference"],device=DEV).mean(0)
    return actual,pipe.apply(pipe.receiver,exact)


@torch.no_grad()
def render_sss(root,seed,spp,res,tags):
    model=load_base(seed)
    hs,g,rec=load_trained(root,"sss",seed)
    fsr=load_heads(FSR,seed,model)["fsr9"]
    kernel=Kernel()
    out=root/"render"/"sss"/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    for tag,v in registry().items():
        if tags and tag not in tags:
            continue
        todo=[i for i in (0,1) if not (out/f"{tag}_{i}.npz").is_file()]
        if not todo:
            continue
        state=State(v,model)
        pipe=Pipeline(state,hs,g,rec,kernel)
        s,src,global_,o=pipe.run(v["l"])
        reps,local,tail=build_sss(pipe,o,global_,fsr)
        if tag==OWN:
            proof=audit(pipe,v,src,s,o,model)
            a,j=diagnostics(root,pipe,tag,seed,v["l"],o,"sss")
            z,_,_=build_sss(pipe,{"F":(*o["F"][:3],j)},global_,fsr,("F",))
            reps["physical_sender_receiver"]=junction(original(state,a),tail)
            reps["physical_sender_functional"]=z["F"]
            reps.update({"event3_"+k:q for k,q in local.items()})
            reps["global"]=tail
            json_write(root/f"contracts_{seed}.json",proof)
        for i in todo:
            d=state.ctx.readout_multi(state.light,dict(v["cam"],res=res),res,spp,v["seeds"][i],
                                     reps,b=min(64,spp),group=4)
            low=dict(ro_e1=d.pop("e1").astype(np.float32),ro_e2=d.pop("e2").astype(np.float32))
            deflate(out/f"{tag}_{i}.npz",dict(**low,**{f"hl|{k}":q.astype(np.float32) for k,q in d.items()}))
            print("SSS",seed,tag,i,flush=True)
        del reps,local,tail,state,pipe,src,o
        gc.collect()
        torch.cuda.empty_cache()


def sss_quality(root):
    rows=[]
    for seed in (1,2):
        for tag,v in registry().items():
            src=root/"render"/"sss"/str(seed)
            im=[read(src/f"{tag}_{j}.npz") for j in (0,1)]
            refs,gb=AB.load_refs(D115,tag,v)
            high=[x["phys_h"]+x["phys_c7_12"]+x["phys_c13_24"] for x in refs]
            for i in (0,1):
                with np.load(D115/"stageD"/f"stream_{tag}_{i}.npz") as z:
                    im[i]["hl|dense_control"]=z[f"hl|B{seed}"]
            arms=(*ARMS,"dense_control")
            if tag==OWN:
                arms=(*arms,"physical_sender_receiver","physical_sender_functional")
            gate,g,reg,full,cam,kap=AB.view_gate(refs,gb,v,arms,im)
            near=g["near"]|g["win_sphere_low"]
            opaque=(g["wall"]|g["off_target"])&np.isin(gb["sid"],[0,1,2,3,4])
            gate.update(seed=seed,tag=tag,cls=v["cls"])
            for k in arms:
                d=AB.arm_metrics(cam[k],full,g,kap,cam["dense_control"],gate["contact_valid"])
                p=[z["hl|"+k] for z in im]
                d.update(high_near=high_metrics(p,high,near),high_opaque=high_metrics(p,high,opaque),
                         full=high_metrics(cam[k],full,gb["sid"]>=0))
                gate["arms"][k]=d
            if tag==OWN:
                physical3=[read(FSR/f"physical_e3_{t}.npz")["phys_single"] for t in (0,1)]
                tail=[x-y for x,y in zip(high,physical3)]
                gate["components"]={k:high_metrics([z["hl|event3_"+k] for z in im],physical3,near) for k in ARMS}
                gate["components"]["global"]=high_metrics([z["hl|global"] for z in im],tail,near)
                gate["component_closure"]={k:[float(np.abs(z["hl|event3_"+k]+z["hl|global"]-z["hl|"+k]).sum()
                                                        /np.abs(z["hl|"+k]).sum()) for z in im] for k in ARMS}
                assert max(max(v) for v in gate["component_closure"].values())<5e-6
            if seed==1 and tag in (OWN,"F4_W0","N8_W0"):
                pack=dict(high_ref=np.mean(high,0),full_ref=np.mean(full,0),near=near,opaque=opaque)
                for k in arms:
                    pack["high_"+k]=np.mean([z["hl|"+k] for z in im],0)
                    pack["full_"+k]=np.mean(cam[k],0)
                if tag==OWN:
                    pack.update(event3_ref=np.mean(physical3,0),tail_ref=np.mean(tail,0),
                                tail_pred=np.mean([z["hl|global"] for z in im],0))
                    for k in ARMS:
                        pack["event3_"+k]=np.mean([z["hl|event3_"+k] for z in im],0)
                npz_write(root/"plots"/f"{tag}_image.npz",**pack)
            rows.append(gate)
    json_write(root/"sss_quality.json",portable(rows))


@torch.no_grad()
def render_er(root,seed,spp,res):
    m=load_glossy(seed)
    hs,g,rec=load_trained(root,"er",seed)
    kernel=Kernel()
    summary={}
    mask,_=masks86.compute("E2",res=res)
    for tag in ("E2_T0","E2_T1"):
        geom,key=pt86.config(tag)
        cfg=pt86.S.FX["light_sets"][key]
        cam=dict(pt86.S.FX["camera"],res=res)
        ls=pt86.Lights(cfg)
        ctx=pt86.Ctx(geom)
        ctx.cvec=mi.Point3f(*ctx.SC)
        ctx.subcoord=lambda si,pid:T.Ctx115.subcoord(ctx,si,pid)
        gs,t,f=anchors(m,ctx)
        gen=G.Gen117(m,"coarse")
        cache=gen.prepare(gs)
        state=SimpleNamespace(model=m,gs=gs,token=t,f=f,cache=cache,ctx=ctx,gen=gen)
        pipe=Pipeline(state,hs,g,rec,kernel)
        s,src,gy,o=pipe.run(cfg,ER)
        assert rel_l1(s,torch.as_tensor(ctx.source(ls),device=DEV))<5e-6
        assert rel_l1(o["A"][2]+gy,gen.activations(f,gs,s[None],cache)[0])<5e-6
        base=lambda x:torch.einsum("ndcr,ncr->ndc",f["a"],x)
        tail=base(gy)
        table={k:base(x[3]) if k in "AC" else x[3] for k,x in o.items()}
        u,z=diagnostics(root,pipe,tag,seed,ls,o,"er")
        table["physical_sender"]=base(u)
        table["physical_sender_functional"]=z
        dest=root/"render"/"er"/str(seed)
        dest.mkdir(parents=True,exist_ok=True)
        for i,draw in enumerate((869201,869753)):
            destfile=dest/f"{tag}_{i}.npz"
            if destfile.exists():
                continue
            def render(mode,tab=None,k=None):
                b=None if tab is None else pt86.fl(tab.cpu().numpy())
                d,_=ctx.render(ls,"ER",cam,res,spp,draw,mode,B=b,b=min(16,spp),kmax=k)
                return pt86.pack(d,res,spp)
            p=render("cam")
            ref3=render("cam",None,3)["h"]
            got={k:render("ecro",x+tail) for k,x in table.items()}
            global_=render("ecro",tail)["hl"]
            err=max(float(np.abs(r["e1"]-p["e1"]).sum()+np.abs(r["e2"]-p["e2"]).sum()) for r in got.values())
            low=float(np.abs(p["e1"]+p["e2"]).sum())
            d=dict(high=p["h"],e1=p["e1"],e2=p["e2"],global_high=global_,event3_ref=ref3,
                   pair_rel=np.array(err/max(low,1e-15)),**{k:z["hl"] for k,z in got.items()})
            deflate(destfile,d)
            print("ER",seed,tag,i,flush=True)
        h=[read(dest/f"{tag}_{i}.npz") for i in (0,1)]
        hi=[x["high"] for x in h]
        low=[x["e1"]+x["e2"] for x in h]
        full=[x+y for x,y in zip(hi,low)]
        q={}
        for k in table:
            b=[x[k] for x in h]
            q[k]={roi:dict(high=high_metrics(b,hi,mask[roi]),
                full=high_metrics([x+y for x,y in zip(low,b)],full,mask[roi]),
                event3=high_metrics([z[k]-z["global_high"] for z in h],[z["event3_ref"] for z in h],mask[roi]))
                for roi in ("C","obj_floor","frame")}
        q.update(low=max(float(z["pair_rel"]) for z in h),
                 split=float(np.abs(hi[0][mask["C"]]-hi[1][mask["C"]]).sum()/max(np.abs(hi[0][mask["C"]]).sum(),1e-15)))
        summary[tag]=q
        if seed==1:
            pack=dict(high_ref=np.mean(hi,0),full_ref=np.mean(full,0),near=mask["C"],opaque=mask["obj_floor"])
            for k in table:
                pack["high_"+k]=np.mean([x[k] for x in h],0)
                pack["full_"+k]=np.mean([x[k]+s for x,s in zip(h,low)],0)
            npz_write(root/"plots"/f"{tag}_image.npz",**pack)
    json_write(root/f"er_quality_{seed}.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("work",choices=("sss","er","quality"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--spp",type=int)
    p.add_argument("--res",type=int)
    p.add_argument("--tags",nargs="*")
    a=p.parse_args()
    configure()
    if a.work=="sss":
        render_sss(a.root,a.seed,a.spp or 4096,a.res or 512,a.tags)
    elif a.work=="er":
        render_er(a.root,a.seed,a.spp or 1024,a.res or 256)
    else:
        sss_quality(a.root)
