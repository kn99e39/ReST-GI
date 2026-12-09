
"""Camera-independent learned IBFT state consumed by actual WL115 rendering."""
import argparse
import copy
import gc
from pathlib import Path
import time

import numpy as np
import torch

from backend125 import DEV,configure,json_write,npz_write
from backend124 import C,T,RP,D115,NB
from render124 import State,measured,views as wl124_views
from train124 import load_base
from bench124 import Sample,cap_for
from model124 import parts
from ecro125 import (LEARN,FactorHead,Geometry,capture,contract,reference_sender,
                     replay_source,source_records,native_global,gpu,csr_bytes)
from state125 import moment,reconstruct

import analyzeB115 as AB

LUM=np.array([.2126,.7152,.0722])
TAGS=("F4_W0","N5_W0","N5_W2","N6_W0","N7_W0","N8_W0",
      "SEQ_E_fresh_0_W0","SEQ_E_fresh_2_W0","SEQ_E_fresh_5_W0","SEQ_E_fresh_7_W0")
ARMS=("historical",*LEARN)


def registry():
    x=wl124_views()
    return {k:x[k] for k in TAGS}


def load_heads(root,seed,model):
    heads={}
    for mode in LEARN:
        obj=torch.load(root/"learn"/str(seed)/f"{mode}.pt",map_location=DEV,weights_only=True)
        assert obj["seed"]==seed and obj["mode"]==mode
        m=FactorHead(model).to(DEV).eval()
        m.load_state_dict(obj["head"])
        heads[mode]=m
    return heads


def rel(a,b):
    return float((a-b).abs().sum()/b.abs().sum().clamp_min(1e-20))


class Scene:
    def __init__(self,v,model,arms,keep=False):
        t={}
        state=measured(t,"inherited_geometry_material_factors",lambda:State(v,model))
        self.state=state
        self.keep=keep
        self.v=v
        self.model=model
        self.t=t
        self.graph={}
        self.factors={}
        self.b=None
        if arms:
            ray=measured(t,"relation_coordinates",lambda:capture(state.ctx))
            geo=measured(t,"fit_geometry_boundaries",lambda:Geometry(state.ctx,ray))
            n=state.ctx.N
            self.b=geo.b
            self.nnz={}
            for k,h in arms.items():
                p=measured(t,k+"_geometry_graph",lambda:geo.graph(k,keep=keep))
                self.graph[k]=p
                self.factors[k]=measured(t,k+"_coefficient_factors",lambda:h(state.token,state.f,p))
            if keep:
                self.geo=geo
                self.ray=ray

    def activation(self,cfg,report,arm=None):
        ctx=self.state.ctx
        s=self.state
        if arm=="historical":
            raw=measured(report,"native_source_encode",lambda:gpu(ctx.source(T.PT.Lights(cfg))))
            y=measured(report,"native_activation",lambda:s.gen.activations(s.f,s.gs,raw[None],s.cache)[0])
            return {arm:y},{}
        rec=measured(report,"source_physical_acquisition",lambda:source_records(ctx,cfg))
        raw=measured(report,"native_global_source_encode",lambda:replay_source(ctx.N,rec))
        yg=measured(report,"global_native_activation",lambda:native_global(self.model,s.f,s.gs,raw))
        base_report={}
        if arm is None:
            y=measured(report,"native_anchor_activation",lambda:s.gen.activations(s.f,s.gs,raw[None],s.cache)[0])
            ys={"historical":y}
        else:
            ys={}
        selected=self.graph if arm is None else (arm,)
        for k in selected:
            p=self.graph[k]
            source=measured(report,k+"_encode",lambda:p.encode(rec,self.b))
            b,e,single=measured(report,k+"_compose",lambda:contract(p,self.factors[k],source))
            ys[k]=single+yg
            if self.keep:
                base_report[k]=(b,e,single,source)
        return ys,base_report

    def representations(self,y,t):
        s=self.state
        out={}
        for arm,yy in y.items():
            timings={}
            dense,_=s.baseline(yy,timings,include_coarse=False)
            out[arm]=s.historical(yy,dense,timings)
            t[arm+"_final"]=timings
        return out

    def accounting(self,arm,rep):
        s=self.state
        # Exact logical payload of live readout plus byte sizes of shared
        # tensors, alongside allocator/device measurements at each lifecycle.
        g=self.graph.get(arm)
        common=dict(legacy_caPQ_dense=sum(x.nbytes for x in s.f.values()),
                    inherited_gather=sum(x.nbytes for x in s.cache.values()),
                    legacy_network=sum(x.nbytes for x in (*self.model.parameters(),*self.model.buffers())),
                    final_dense_rgb=rep["T_owner"].nbytes,final_child_rgb=rep["coeff_owner"].nbytes,
                    final_address_blend=s.ctx.N*16*8,
                    geometry_repr_host=sum(np.asarray(getattr(s.ctx.G,key)).nbytes
                      for key in ("PC","PN","PT","PAREA","PMAT")),
                    generator_inputs=s.token.nbytes+s.gs.cdesc.nbytes+s.gs.desc.nbytes,
                    source_and_activations=s.source.nbytes+s.ctx.N*3*self.model.R*4*2)
        if g:
            common.update(g.persistent())
            common["local_factors"]=sum(x.nbytes for x in self.factors[arm])
        return {"items":common,"logical_payload_bytes":sum(common.values())}


def rms_rel(x,r):
    return float(np.abs(x-r).sum()/max(np.abs(r).sum(),1e-18))


def high_metrics(x,r,m):
    t=np.stack([v[m]@LUM for v in r])
    u=np.stack([v[m]@LUM for v in x])
    return dict(l1=[rms_rel(a,b) for a,b in zip(u,t)],
                bias=[float((a-b).sum()/max(b.sum(),1e-18)) for a,b in zip(u,t)],
                cross_energy=float(np.mean((u[0]-t[0])*(u[1]-t[1]))/max(np.mean(t[0]*t[1]),1e-18)))


def native_address(geo):
    r=geo.rays
    b=r.bn[r.loc]
    return gpu(r.hit[r.loc]*NB+b,torch.long)


def diagnostic(scene,real,yg):
    """Native anchor replay and a cross-interface substitution at real coordinates."""
    result={}
    st=scene.state
    g=scene.geo
    y=reference_sender(st.ctx,scene.ray,scene.v["l"],64,12540433)
    labels=gpu(y[0]).mean(0)
    back=native_address(g)
    extra={}
    recidx=(g.loc//T.S.KAPPA).long()
    native_gamma=torch.zeros(st.ctx.N*NB,3,device=DEV).index_add_(0,recidx,labels*g.ww[:,None])
    s0=torch.einsum("nmcr,nmc->ncr",st.f["c"],native_gamma.view(st.ctx.N,NB,3))
    extra["physical_sender_native_receiver"]=s0+yg
    paired=gpu(y[0])
    for k,goal in real.items():
        graph=scene.graph[k]
        sender,e,single,_=goal
        per_ray=reconstruct(graph.send,graph.sweight,sender)
        gt=torch.stack([moment(graph.recv,graph.rweight,x*g.ww[:,None],graph.n) for x in paired])
        gamma_native=torch.zeros_like(native_gamma).index_add_(0,recidx,per_ray*g.ww[:,None])
        x=torch.einsum("nmcr,nmc->ncr",st.f["c"],gamma_native.view(st.ctx.N,NB,3))
        result[k]={"per_ray_rel_l1":rel(per_ray,labels),"native_target_rel_l1":rel(gamma_native,native_gamma),
                   "functional_receiver_rel_l1":rel(e,gt.mean(0)),
                   "functional_receiver_split":rel(gt[0],gt[1]),
                   "receiver_substitution_activation_relative":rel(single,x),
                   "trace_violation":y[1].tolist()}
        if k=="ibft4":
            extra["ibft4_native_receiver"]=x+yg
    return result,extra


@torch.no_grad()
def render(root,seed,res,spp,tags):
    model=load_base(seed)
    heads=load_heads(root,seed,model)
    out=root/"render"/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    for tag,v in registry().items():
        if tags and tag not in tags:
            continue
        shots=[j for j in (0,1) if not (out/f"{tag}_{j}.npz").exists()]
        if not shots:
            continue
        st=Scene(v,model,heads,keep=tag=="N5_W0")
        hist={}
        y,real=st.activation(v["l"],hist)
        if st.keep:
            native=replay_source(st.state.ctx.N,source_records(st.state.ctx,v["l"]))
            yg=native_global(model,st.state.f,st.state.gs,native)
            diag,more=diagnostic(st,real,yg)
            y.update(more)
            json_write(out/f"{tag}_transport.json",diag)
        reps=st.representations(y,hist)
        torch.cuda.empty_cache()
        for j in shots:
            t0=time.perf_counter()
            img=st.state.ctx.readout_multi(T.PT.Lights(v["l"]),dict(v["cam"],res=res),res,spp,
                                            v["seeds"][j],reps,b=min(64,spp),group=4)
            meta=dict(res=res,spp=spp,seed=v["seeds"][j],seconds=time.perf_counter()-t0,
                      source_and_render=hist,geometry=st.t)
            npz_write(out/f"{tag}_{j}.npz",meta=json_meta(meta),
                      **{k:x.astype(np.float32) for k,x in img.items()})
            print("rendered",seed,tag,j,round(meta["seconds"],2),flush=True)
        del st,rep,fixed_caps
        gc.collect()


def json_meta(obj):
    import json
    return json.dumps(obj)


def evaluate(root,tags=None,seeds=(1,2)):
    R=[]
    for seed in seeds:
        for tag,v in registry().items():
            if tags and tag not in tags:
                continue
            d=root/"render"/str(seed)
            ref,gb=AB.load_refs(D115,tag,v)
            truth=[x["phys_h"]+x["phys_c7_12"]+x["phys_c13_24"] for x in ref]
            paths=[d/f"{tag}_{j}.npz" for j in (0,1)]
            im=[]
            for j,r in enumerate(paths):
                with np.load(r) as z,np.load(D115/"stageD"/f"stream_{tag}_{j}.npz") as old:
                    keep={k:z[k] for k in z.files if k not in ("meta","e1","e2")}
                    keep["dense_historical"]=old[f"hl|B{seed}"]
                    im.append({"ro_e1":z["e1"],"ro_e2":z["e2"],**{f"hl|{k}":x for k,x in keep.items()}})
            arms=[k[3:] for k in im[0] if k.startswith("hl|")]
            base,g,reg,rf,mc,kap=AB.view_gate(ref,gb,v,arms,im)
            near=g["near"]|g["win_sphere_low"]
            far=(g["wall"]|g["off_target"])&np.isin(gb["sid"],[0,1,2,3,4])
            for a in arms:
                v_=AB.arm_metrics(mc[a],rf,g,kap,mc["dense_historical"],base["contact_valid"])
                base["arms"][a]=v_
                v_["near_high"]=high_metrics([x[f"hl|{a}"] for x in im],truth,near)
                v_["opaque_high"]=high_metrics([x[f"hl|{a}"] for x in im],truth,far)
            base.update(seed=seed,view=tag,test_class=v["cls"])
            R.append(base)
            if seed==1 and tag in ("N5_W0","N8_W0","F4_W0"):
                actual={"high_reference":np.mean(truth,axis=0),"full_reference":np.mean(rf,axis=0),
                        "near":near,"floor":reg["floor"],
                        "r_m":np.linalg.norm(gb["p"][...,:2]-np.array(v["g"]["S"]["c"][:2]),axis=2)}
                for a in arms:
                    actual["high_"+a]=np.mean([x[f"hl|{a}"] for x in im],axis=0)
                    actual["full_"+a]=np.mean(mc[a],axis=0)
                npz_write(root/"fig_data"/f"{tag}.npz",**actual)
    # Historical metrics use NaN for absent ancillary regions. Package JSON
    # uses null for these rather than non-standard JavaScript numerals.
    from review124 import portable
    json_write(root/"quality.json",portable({"rows":R}))
    print("paired full-depth analyses",len(R),flush=True)


@torch.no_grad()
def compatibility(root):
    v=registry()["N5_W0"]
    model=load_base(1)
    h=FactorHead(model).cuda().eval()
    scene=Scene(v,model,{"native":h,"ibft4":h})
    st=scene.state
    a=source_records(st.ctx,v["l"])
    cfg_alt=next(l for _,l in C._fresh_scene(125) if C.light_valid(l[0]["pos"],v["g"]))
    b=source_records(st.ctx,cfg_alt)
    combined=tuple(np.concatenate((x,y),0) for x,y in zip(a,b))
    source0=replay_source(st.ctx.N,a)
    s_orig=gpu(st.ctx.source(T.PT.Lights(v["l"])))
    s0,sg=parts(st.f,st.gs,s_orig[None])
    scores={"native_encoded_source_rel":rel(source0,s_orig)}
    for key,p in scene.graph.items():
        def chain(x):
            raw=replay_source(st.ctx.N,x)
            e=contract(p,scene.factors[key],p.encode(x,scene.b))[-1]
            return e+native_global(model,st.f,st.gs,raw)
        y1=chain(a)
        y2=chain(b)
        both=chain(combined)
        zero=chain((*a[:-1],np.zeros_like(a[-1])))
        k={"superposition_rel":rel(both,y1+y2),"zero_max":float(zero.abs().max()),
           "new_source_nonnegative":float(both.min())>=0}
        assert k["zero_max"]==0 and k["superposition_rel"]<5e-6 and k["new_source_nonnegative"]
        if key=="native":
            k["native_anchor_rel"]=rel(y1,(s0+sg)[0])
            assert k["native_anchor_rel"]<5e-6
        scores[key]=k
    json_write(root/"native_contracts.json",scores)
    print(scores,flush=True)


@torch.no_grad()
def bench(root,seed,n,res,spp):
    model=load_base(seed)
    heads=load_heads(root,seed,model)
    variants=registry()
    v=variants["SEQ_E_fresh_0_W0"]
    ve=variants["SEQ_E_fresh_2_W0"]
    alt=copy.deepcopy(v["l"])
    alt[0]["rgb"]=[float(i)*.68 for i in alt[0]["rgb"]]
    stats={}
    rng=np.random.default_rng(1259462+seed)
    for key in rng.permutation(ARMS):
        h={key:heads[key]} if key!="historical" else {}
        st=Scene(v,model,h)
        empty={}
        z,_=st.activation(v["l"],empty,key)
        rep=st.representations(z,empty)[key]
        warm=st.accounting(key,rep)
        fixed_cap=cap_for(st.state,v,res,min(spp,16))
        timing=[]
        e_stats={}
        rb=None
        for i in range(n+1):
            def frame(s,cam,light,rep_):
                return s.state.ctx.readout_multi(T.PT.Lights(light),dict(cam,res=res),res,spp,12495,
                                           {"arm":rep_},b=spp)
            r={}
            measured(r,"warm_frame",lambda:frame(st,v["cam"],v["l"],rep))
            from backend124 import dr,U
            fixed_cap["bin"]=fixed_cap["bin"]+dr.opaque(U,0)
            dr.eval(fixed_cap["bin"])
            measured(r,"isolated_HIGH_lookup",lambda:dr.eval(st.state.ctx.lookup(rep,fixed_cap)))
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with Sample() as m:
                start=time.perf_counter()
                z,_=st.activation(alt,r,key)
                x=st.representations(z,r)[key]
                measured(r,"light_frame",lambda:frame(st,v["cam"],alt,x))
                r["light_to_frame"]=time.perf_counter()-start
            r["light_memory"]=m.report()
            del z,x
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with Sample() as m:
                t0=time.perf_counter()
                edited=measured(r,"edit_build",lambda:Scene(ve,model,h))
                t={}
                zz,_=edited.activation(ve["l"],t,key)
                t1=edited.representations(zz,t)[key]
                measured(r,"edit_frame",lambda:frame(edited,ve["cam"],ve["l"],t1))
                r["edit_to_frame"]=time.perf_counter()-t0
            r["edit_memory"]=m.report()
            r["edited_geometry_stages"]=edited.t
            r["edit_transport_stages"]=t
            if h:
                delta=(st.b.index!=edited.b.index)|(st.b.threshold!=edited.b.threshold)
                e_stats["changed_boundaries"]=int(delta.sum())
                e_stats["domains"]=int(delta.numel())
                local0,local1=st.factors[key],edited.factors[key]
                e_stats["coeff_rows_changed"]=int(sum(
                    ((a-b).abs().amax(dim=(1,2))>2e-6).sum() for a,b in zip(local0,local1)))
                e_stats["coeff_rows"]=sum(len(a) for a in local0)
                a,b=st.graph[key].matrix,edited.graph[key].matrix
                e_stats["relation_nnzs"]=[a._nnz(),b._nnz()]
            if i:
                timing.append(r)
            del edited,zz,t1
            gc.collect()
        stats[key]=dict(trials=timing,state=warm,edit=e_stats,geometry=st.t)
        print("synchronized benchmark",seed,key,flush=True)
        del st,rep,fixed_cap
        gc.collect()
    json_write(root/f"runtime_{seed}.json",{"res":res,"spp":spp,"n":n,"arms":stats})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("render","quality","bench","contracts"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--res",type=int,default=C.RES)
    p.add_argument("--spp",type=int,default=4096)
    p.add_argument("--tags",nargs="+")
    p.add_argument("--n",type=int,default=5)
    p.add_argument("--quality-seeds",nargs="+",type=int,default=(1,2))
    a=p.parse_args()
    configure()
    if a.mode=="render":
        render(a.root,a.seed,a.res,a.spp,a.tags)
    elif a.mode=="bench":
        bench(a.root,a.seed,a.n,a.res,a.spp)
    else:
        evaluate(a.root,a.tags,a.quality_seeds) if a.mode=="quality" else compatibility(a.root)
