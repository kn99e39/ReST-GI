"""WL138B evidence harness. The same compose function renders every fixture."""

import argparse
import time

import numpy as np

from train import ROOT, RAW, P, add, digest, record, save

add("ecro_mch130")
import fixtures


def package_digest():
    return {p:digest(RAW/f"{p}.npz") for p in ("coat","surface","medium")}


def render_frames(item,depth,spp,seeds):
    import drjit as dr
    import mitsuba as mi
    import torch
    from transport138b import CHANNELS, colors, compose

    sides=P["resolution"]
    n=sides*sides
    batch=4
    frames=[]
    times=[]
    torch.cuda.reset_peak_memory_stats()
    free0,total=torch.cuda.mem_get_info()
    for seed in seeds:
        start=time.perf_counter()
        acc=np.zeros((n,len(CHANNELS),3),dtype=np.float64)
        for done in range(0,spp,batch):
            count=min(batch,spp-done)
            state=dr.opaque(mi.UInt64,seed*1000003+done)
            ray,pixels=item.rays(seed*104729+done,count)
            rng=mi.PCG32(size=n*count,initstate=state)
            out=compose(item.scene,item.bind,item.source,ray,rng,depth,getattr(item,"sphere",None),
                        getattr(item,"sphere_ptr",None),getattr(item,"finite",False))
            dr.eval(*out)
            for j,value in enumerate(out):
                dst=dr.zeros(mi.Color3f,n)
                dr.scatter_reduce(dr.ReduceOp.Add,dst,value,pixels)
                dr.eval(dst)
                acc[:,j]+=colors(dst)
        frames.append((acc/spp).reshape(sides,sides,len(CHANNELS),3).astype("f"))
        times.append(time.perf_counter()-start)
        print("half",seed,spp,round(times[-1],2),flush=True)
    free1,_=torch.cuda.mem_get_info()
    return np.stack(frames),dict(seconds=times,film_accumulator_bytes=acc.nbytes,
                                cuda_used_before=int(total-free0),cuda_used_after=int(total-free1),
                                torch_peak_allocated=torch.cuda.max_memory_allocated(),
                                torch_peak_reserved=torch.cuda.max_memory_reserved())


def linear_stats(a,b,mask):
    a,b=a[:,mask].astype(float),b[:,mask].astype(float)
    x,y=a.mean(0),b.mean(0)
    norm=max(np.linalg.norm(y),1e-25)
    s=float(np.sum((a[0]-b[0])*(a[1]-b[1]))/norm**2)
    return dict(raw_l2=float(np.linalg.norm(x-y)/norm),signed_corrected_sq=s,
                corrected_l2=float(np.sqrt(max(0,s))),reference_noise=float(np.linalg.norm(b[0]-b[1])/(2*norm)),
                learned_noise=float(np.linalg.norm(a[0]-a[1])/(2*norm)),
                energy_ratio=float(x.sum()/max(y.sum(),1e-25)),pixels=int(mask.sum()))


def historical(family,name):
    prefix=ROOT/"results/coflo138/wl130b_materials"
    if family=="coat":
        with np.load(prefix/f"wl84_{name}.npz") as data:
            return data["learned"].mean(0)
    if family=="tour":
        k,idx=name.split("_")
        with np.load(prefix/f"wl101_{k}.npz") as data:
            return data["base" if idx=="0" else "edit"][...,:3,:].sum(-2).mean(0)
    return np.load(ROOT/f"results/coflo138/quick_edit_4096/{name}.npy")


def case_run(family,name,item,spp,depth,probe):
    from transport138b import CHANNELS
    before=package_digest()
    learned,resource=render_frames(item,depth,spp,P["seeds"])
    total=learned[...,:4,:].sum(-2)
    assert np.isfinite(learned).all() and total.sum()>0 and learned[...,4,:].sum()>0
    if probe:
        print(name,"scope smoke",float(total.mean()),float(learned[...,5,:].sum()/total.sum()),flush=True)
        return
    resource["scene_bind_seconds"]=item.binding_seconds
    resource["edit_to_first_complete_half_seconds"]=item.binding_seconds+resource["seconds"][0]
    r0_spp=P["fixtures"]["area"]["independent_reference_samples_per_half"] if family=="area" else P["samples_per_half"]
    t0=time.perf_counter()
    ref=np.stack([item.reference(r0_spp,s) for s in P["reference_seeds"]]).astype("f")
    reference_seconds=time.perf_counter()-t0
    r0=ref.sum(-2) if ref.ndim==5 else ref
    assert np.isfinite(r0).all()
    assert before==package_digest()
    full=np.ones(total.shape[1:3],bool)
    masks={"full":full,**item.masks}
    metrics,history={},{}
    r1=historical(family,name)
    for label,mask in masks.items():
        metrics[label]={"total":linear_stats(total,r0,mask)}
        if ref.ndim==5:
            for k in range(1,4):
                metrics[label][CHANNELS[k]]=linear_stats(learned[...,k,:],ref[...,k,:],mask)
        a,b=r1[mask],r0.mean(0)[mask]
        history[label]=dict(raw_l2=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                            energy_ratio=float(a.sum()/b.sum()),
                            role="WL138 fitted response" if family!="area" else "archived 4096-spp physical witness")
    fractions={v:float(learned[...,j,:].sum(dtype=float)/total.sum(dtype=float)) for j,v in enumerate(CHANNELS)}
    identity=item.identity
    sources={}
    if family=="area":
        sources["original_fixture"]=digest(ROOT/"results/coflo138/quick_edit_4096/render.py")
    if family=="tour":
        sources["original_configs"]=digest(ROOT/"results/ecro_material100/configs.json")
    f=save(name,learned=learned,reference=ref,comparison=r1,**{f"mask_{k}":v for k,v in item.masks.items()})
    summary=dict(case=name,family=family,identity=identity,sources=sources,assets_sha256=f,
                 parameters=before,weights_frozen=True,spp_per_half=spp,reference_spp_per_half=r0_spp,
                 metrics=metrics,history=history,path_energy_fraction=fractions,resources=resource,reference_seconds=reference_seconds)
    record(name,summary)
    print(name,metrics["full"],fractions,flush=True)


def run(family,probe):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    budgets=P["fixtures"]
    spp=4 if probe else P["area_samples_per_half"] if family=="area" else P["samples_per_half"]

    def build(factory,*args):
        start=time.perf_counter()
        result=factory(*args)
        result.binding_seconds=time.perf_counter()-start
        return result

    if family=="coat":
        for name in budgets["wl84"]["cases"][:1 if probe else None]:
            case_run(family,name,build(fixtures.coat,name),spp,budgets["wl84"]["depth"],probe)
    elif family=="tour":
        for case in ("near","sss"):
            for state in budgets["wl101"][case][:1 if probe else None]:
                case_run(family,f"{case}_{state}",build(fixtures.tour,case,state),spp,budgets["wl101"]["depth"],probe)
    elif family=="area":
        for name in budgets["area"]["cases"][:1 if probe else None]:
            case_run(family,name,build(fixtures.area,name),spp,budgets["area"]["depth"],probe)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("family",choices=("coat","tour","area"))
    cli.add_argument("--probe",action="store_true")
    args=cli.parse_args()
    run(args.family,args.probe)
