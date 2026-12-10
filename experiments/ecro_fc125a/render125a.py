"""Sender-only integration into unchanged CAR and WL86 camera paths."""
import argparse
import copy
import gc
import hashlib
from pathlib import Path

import numpy as np
import torch

from block125a import ASSETS,CAP,DEV,configure,dictionary,entries,json_write,native_matrix,npz_write,to_native
from data125a import KA,NB,anchors,gpu,projections,pt86,read,reference_sender,capture
from backend124 import C,D115,RP,T,mi,deflate
from ecro125 import as_columns,native_global
from fit125a import rel_l1
from gpu125a import Kernel
from render124 import State,measured
from render125 import high_metrics,registry
from review124 import portable
from train125a import load_heads,model_for,native

import analyzeB115 as AB
import masks86

ARMS=("historical","rank16","B4","B7","smooth7")
OWN="N5_W0"


def apply_operator(parameters,source_64,kernel,bits):
    """Apply the compact parameterization to every original direction."""
    return kernel.apply(parameters,bits,source_64)


def communicate(gs,cache,bq):
    x=bq.reshape(-1,3)[cache["gidx"]]*cache["gw"]
    return x.reshape(gs.N,NB,KA,3).sum(2)


class Senders:
    def __init__(self,model,heads,token,f,gs,cache,kernel):
        self.model,self.f,self.gs,self.cache=model,f,gs,cache
        self.bits,_=dictionary(DEV)
        self.kernel=kernel
        self.payload={}
        self.prep={}
        for k,h in heads.items():
            if k=="rank16":
                self.payload[k]=measured(self.prep,k,lambda:h.factors(token,f))
            else:
                self.payload[k]=measured(self.prep,k,lambda:h.compact(token))

    def activate(self,s,mode,t=None):
        if t is None:
            z=lambda name,fn:fn()
        else:
            z=lambda name,fn:measured(t,name,fn)
        if mode=="historical":
            b=z("operator_apply",lambda:native(self.f["a"],self.f["c"],s))
        elif mode=="rank16":
            b=z("operator_apply",lambda:native(*self.payload[mode],s))
        else:
            b=z("operator_apply",lambda:apply_operator(self.payload[mode],s,self.kernel,self.bits))
        e=z("C_G",lambda:communicate(self.gs,self.cache,b))
        y=z("receiver",lambda:torch.einsum("nmcr,nmc->ncr",self.f["c"],e))
        return b,e,y

    def assert_native(self,state,source,b,e,y,yg):
        ref=state.gen.activations(state.f,state.gs,source[None],state.cache)[0]
        direct_ref=state.model.rw.view(1,NB,KA,1)*(
            b[state.gs.hit.clamp_min(0),state.gs.dbin]*(state.gs.hit>=0)[...,None]
        ).view(state.gs.N,NB,KA,3)
        delta=dict(activation=rel_l1(y+yg,ref),coupling=rel_l1(e,direct_ref.sum(2)))
        assert max(delta.values())<5e-6
        return delta


def compare(sender,ctx,s,lights,live,root,tag,seed,kind="sss"):
    rays=capture(ctx)
    if kind=="er":
        old=ASSETS/".claude"/"worktrees"/"d01"/"results"/"if123c"/"primary"/f"physical_{tag}_d256.npz"
        if old.exists():
            x=read(old)
            assert np.array_equal(rays.loc,x["loc"]) and np.max(np.abs(rays.endpoint-x["position"]))<2e-5
            ref=x["ref"]
            provenance=dict(path=str(old),sha256=hashlib.sha256(old.read_bytes()).hexdigest())
        else:
            parts=[]
            for draw in (1251200,1985203):
                rand=mi.UInt64(draw)
                rng=mi.PCG32(size=len(rays.hit),initstate=rand,initseq=mi.UInt64(0))
                values,_=ctx.trace(rays.ray,len(rays.hit),rng,rand,"ER",1,lights,"cam",plain=True)
                parts.append(as_columns(*(values[f"tot{k}"] for k in range(3)))[rays.loc])
            ref=np.stack(parts)
            provenance=dict(renderer="ER one event",seeds=[1251200,1985203])
    else:
        ref,viol=reference_sender(ctx,rays,lights,128,12555017)
        provenance=dict(renderer="SSS pinned native relation first event",draws=128,seed=12555017,
                        violations=viol.tolist())
    bs,es,count=projections(rays,ref,sender.model,ctx.N)
    ids=gpu(rays.hit[rays.loc].astype(np.int64)*NB+rays.bn[rays.loc])
    patch_mat=sender.gs.mat
    ray_mat=patch_mat[ids//NB]
    material=np.asarray(rays.sid)[rays.loc] if kind=="er" else ray_mat.cpu().numpy()
    subset=gpu(material==5 if kind=="er" else material==2)
    yr=torch.einsum("nmcr,hnmc->hncr",sender.f["c"],es)
    rp=gpu(rays.loc,torch.long)//KA
    weights=sender.model.rw[gpu(rays.loc,torch.long)%len(sender.model.rw)]
    diag,pack={},{"reference":ref[:,subset.cpu().numpy()],"receiver_reference":es.cpu().numpy()}
    labels=gpu(ref)
    for k,(b,e,y) in live.items():
        q=b.reshape(-1,3)[ids]
        diag[k]=dict(ray_l1=[rel_l1(q,l) for l in labels],
                     stress_ray_l1=[rel_l1(q[subset],l[subset]) for l in labels],
                     other_ray_l1=[rel_l1(q[~subset],l[~subset]) for l in labels],
                     bin_l1=[rel_l1(b[count>0],v[count>0]) for v in bs],
                     receiver_l1=[rel_l1(e,v) for v in es],activation_l1=[rel_l1(y,v) for v in yr])
        pack[k]=q[subset].cpu().numpy()
        pack["receiver_"+k]=e.cpu().numpy()
    diag["split"]=dict(ray=rel_l1(labels[0],labels[1]),stress=rel_l1(labels[0,subset],labels[1,subset]),
                       E1=rel_l1(es[0],es[1]),activation=rel_l1(yr[0],yr[1]))
    assert torch.bincount(rp,minlength=ctx.N*NB).numel()==ctx.N*NB
    assert weights.numel()==len(rays.loc)
    npz_write(root/"plots"/f"{tag}_{seed}_communication.npz",**pack)
    json_write(root/"diagnostic"/f"{tag}_{seed}.json",dict(cases=diag,provenance=provenance,
                                                         n_rays=len(rays.loc),stress=int(subset.sum())))
    return yr.mean(0)


def rep(state,y,t):
    d,_=state.baseline(y,t,include_coarse=False)
    return state.historical(y,d,t)


@torch.no_grad()
def render_sss(root,seed,spp,res,tags=None):
    m=model_for("sss",seed)
    hs=load_heads(root,"sss",seed)
    kernel=Kernel()
    dest=root/"render"/"sss"/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    for tag,v in registry().items():
        if tags and tag not in tags:
            continue
        todo=[j for j in (0,1) if not (dest/f"{tag}_{j}.npz").exists()]
        if not todo:
            continue
        state=State(v,m)
        original=state.source[0]
        source=original.clone()
        sender=Senders(m,hs,state.token,state.f,state.gs,state.cache,kernel)
        t={}
        yg=native_global(m,state.f,state.gs,source)
        live={k:sender.activate(source,k,t.setdefault(k,{})) for k in ARMS}
        assert torch.equal(source,original) and source.shape==(state.ctx.N,NB,3)
        delta=sender.assert_native(state,source,*live["historical"],yg)
        if tag==OWN:
            altered=v["l"][0]["rgb"]
            new_cfg=copy.deepcopy(v["l"])
            new_cfg[0]["rgb"]=[float(x*y) for x,y in zip(altered,(.61,1.32,1.18))]
            second=gpu(state.ctx.source(T.PT.Lights(new_cfg)))
            for mode in ARMS:
                x=sender.activate(second,mode)
                z=sender.activate(source+second,mode)
                for got,u,w in zip(z,live[mode],x):
                    assert rel_l1(got,u+w)<5e-6
                if mode in CAP:
                    fresh=hs[mode].compact(state.token)
                    p=sender.payload[mode]
                    assert torch.equal(fresh.coeff,p.coeff) and torch.equal(fresh.selector,p.selector)
        reps={k:rep(state,y+yg,t[k]) for k,(_,_,y) in live.items()}
        if tag==OWN:
            actual=compare(sender,state.ctx,source,v["l"],live,root,tag,seed)
            reps["physical_sender"]=rep(state,actual+yg,{})
            reps["global"]=rep(state,yg,{})
            for k,(_,_,y) in live.items():
                reps[k+"_event3"]=rep(state,y,{})
        for j in todo:
            output=state.ctx.readout_multi(state.light,dict(v["cam"],res=res),res,spp,v["seeds"][j],
                                           reps,b=min(64,spp),group=4)
            arrays={"ro_e1":output.pop("e1").astype(np.float32),"ro_e2":output.pop("e2").astype(np.float32),
                    **{f"hl|{k}":x.astype(np.float32) for k,x in output.items()}}
            deflate(dest/f"{tag}_{j}.npz",arrays)
            print("SSS frame",seed,tag,j,flush=True)
        json_write(dest/f"{tag}_prep.json",dict(timing=t,head=sender.prep,replay=delta))
        del live,reps,state,sender
        gc.collect()
        torch.cuda.empty_cache()


def sss_quality(root,seeds=(1,2)):
    rows=[]
    for seed in seeds:
        for tag,v in registry().items():
            src=root/"render"/"sss"/str(seed)
            if not (src/f"{tag}_1.npz").exists():
                continue
            im=[read(src/f"{tag}_{j}.npz") for j in (0,1)]
            refs,gb=AB.load_refs(D115,tag,v)
            truth=[x["phys_h"]+x["phys_c7_12"]+x["phys_c13_24"] for x in refs]
            for j in (0,1):
                with np.load(D115/"stageD"/f"stream_{tag}_{j}.npz") as z:
                    im[j]["hl|dense_control"]=z[f"hl|B{seed}"]
            arms=(*ARMS,"dense_control")
            if tag==OWN:
                arms=(*arms,"physical_sender")
            gate,g,reg,full,cam,kap=AB.view_gate(refs,gb,v,arms,im)
            near=g["near"]|g["win_sphere_low"]
            opaque=(g["wall"]|g["off_target"])&np.isin(gb["sid"],[0,1,2,3,4])
            gate.update(seed=seed,tag=tag,cls=v["cls"])
            for k in arms:
                a=AB.arm_metrics(cam[k],full,g,kap,cam["dense_control"],gate["contact_valid"])
                high=[x["hl|"+k] for x in im]
                a.update(high=high_metrics(high,truth,gb["sid"]>=0),
                         near_high=high_metrics(high,truth,near),opaque_high=high_metrics(high,truth,opaque),
                         full=high_metrics(cam[k],full,gb["sid"]>=0))
                gate["arms"][k]=a
            if tag==OWN:
                src3=[read(ASSETS/"results"/"fsr124"/"primary"/f"physical_e3_{j}.npz") for j in (0,1)]
                e3=[z["phys_single"] for z in src3]
                gt=[h-f for h,f in zip(truth,e3)]
                gate["split"]=dict(global_tail=high_metrics([x["hl|global"] for x in im],gt,near),
                    event3={k:high_metrics([x[f"hl|{k}_event3"] for x in im],e3,near) for k in ARMS},
                    closure={k:[float(np.abs(x[f"hl|{k}_event3"]+x["hl|global"]-x["hl|"+k]).sum()
                            / max(np.abs(x["hl|"+k]).sum(),1e-20)) for x in im] for k in ARMS})
            if seed==1 and tag in (OWN,"N8_W0","F4_W0"):
                pack=dict(high_ref=np.mean(truth,axis=0),full_ref=np.mean(full,axis=0),near=near,opaque=opaque)
                for k in arms:
                    pack["high_"+k]=np.mean([z["hl|"+k] for z in im],axis=0)
                    pack["full_"+k]=np.mean(cam[k],axis=0)
                if tag==OWN:
                    pack.update(event3_ref=np.mean(e3,axis=0),global_ref=np.mean(gt,axis=0),
                                global_high=np.mean([x["hl|global"] for x in im],axis=0))
                    for k in ARMS:
                        pack["event3_"+k]=np.mean([x[f"hl|{k}_event3"] for x in im],axis=0)
                npz_write(root/"plots"/f"{tag}_image.npz",**pack)
            rows.append(gate)
    json_write(root/"sss_quality.json",portable(rows))


@torch.no_grad()
def render_er(root,seed,spp,res):
    model=model_for("er",seed)
    hs=load_heads(root,"er",seed)
    kernel=Kernel()
    summaries={}
    masks,_=masks86.compute("E2",res=res)
    for tag in ("E2_T0","E2_T1"):
        geom,light=pt86.config(tag)
        ctx=pt86.Ctx(geom)
        ls=pt86.Lights(pt86.S.FX["light_sets"][light])
        gs,tok,f=anchors(model,ctx)
        gen=RP.G.Gen117(model,"coarse")
        ca=gen.prepare(gs)
        ctx.cvec=mi.Point3f(*ctx.SC)
        ctx.subcoord=lambda si,pid:T.Ctx115.subcoord(ctx,si,pid)
        src=gpu(ctx.source(ls))
        sender=Senders(model,hs,tok,f,gs,ca,kernel)
        yg=native_global(model,f,gs,src)
        live={k:sender.activate(src,k) for k in ARMS}
        hist=gen.activations(f,gs,src[None],ca)[0]
        assert rel_l1(live["historical"][2]+yg,hist)<5e-6
        physical=compare(sender,ctx,src,ls,live,root,tag,seed,"er")
        table=lambda y:pt86.fl(torch.einsum("ndcr,ncr->ndc",f["a"],y).cpu().numpy())
        b={k:table(y+yg) for k,(_,_,y) in live.items()}
        out=root/"render"/"er"/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        for i in (0,1):
            p=out/f"{tag}_{i}.npz"
            if p.exists():
                continue
            draw=(869201,869753)[i]
            cam=dict(pt86.S.FX["camera"],res=res)
            def render(mode,tab=None,kmax=None):
                x,_=ctx.render(ls,"ER",cam,res,spp,draw,mode,B=tab,b=min(16,spp),kmax=kmax)
                return pt86.pack(x,res,spp)
            ref=render("cam")
            e3=render("cam",kmax=3)["h"]
            learned={k:render("ecro",v) for k,v in b.items()}
            phys=render("ecro",table(physical+yg))
            pred_e3={k:render("ecro",table(y))["hl"] for k,(_,_,y) in live.items()}
            pred_g=render("ecro",table(yg))["hl"]
            d={**{k:v for k,v in ref.items() if k in ("e1","e2","h","tot")},"e3":e3,
               **{k:v["hl"] for k,v in learned.items()},**{k+"_event3":v for k,v in pred_e3.items()},
               "global":pred_g,"physical_sender":phys["hl"]}
            pairing=max(float(np.abs(v["e1"]-ref["e1"]).sum()+np.abs(v["e2"]-ref["e2"]).sum()) for v in learned.values())
            deflate(p,{**d,"low_absolute_pairing":np.array(pairing)})
            print("ER frame",tag,seed,i,flush=True)
        half=[read(out/f"{tag}_{i}.npz") for i in (0,1)]
        h=[z["h"] for z in half]
        full=[z["e1"]+z["e2"]+z["h"] for z in half]
        d={}
        for k in (*ARMS,"physical_sender"):
            high=[z[k] for z in half]
            d[k]={q:{"high":high_metrics(high,h,masks[q]),"full":high_metrics(
                [x+z["e1"]+z["e2"] for x,z in zip(high,half)],full,masks[q])}
                for q in ("C","obj_panel","obj_floor","frame")}
        d["physical_split"]={q:float(np.abs(h[0][masks[q]]-h[1][masks[q]]).sum()/max(np.abs(h[0][masks[q]]).sum(),1e-20))
                             for q in ("C","obj_panel","obj_floor","frame")}
        d["event3"]={k:high_metrics([z[k+"_event3"] for z in half],[z["e3"] for z in half],masks["C"])
                     for k in ARMS}
        d["global"]=high_metrics([z["global"] for z in half],[z["h"]-z["e3"] for z in half],masks["C"])
        d["low_absolute_pairing"]=[float(z["low_absolute_pairing"]) for z in half]
        summaries[tag]=d
        if seed==1:
            pack=dict(high_ref=np.mean(h,axis=0),full_ref=np.mean(full,axis=0),near=masks["C"],opaque=masks["obj_floor"])
            for k in (*ARMS,"physical_sender"):
                pack["high_"+k]=np.mean([z[k] for z in half],axis=0)
                pack["full_"+k]=np.mean([z[k]+z["e1"]+z["e2"] for z in half],axis=0)
            npz_write(root/"plots"/f"{tag}_image.npz",**pack)
    json_write(root/f"er_quality_{seed}.json",summaries)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("work",choices=("sss","er","quality"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--spp",type=int)
    p.add_argument("--res",type=int)
    p.add_argument("--tags",nargs="+")
    a=p.parse_args()
    configure()
    if a.work=="er":
        render_er(a.root,a.seed,a.spp or 1024,a.res or 256)
    elif a.work=="sss":
        render_sss(a.root,a.seed,a.spp or 4096,a.res or 512,a.tags)
    else:
        sss_quality(a.root)
