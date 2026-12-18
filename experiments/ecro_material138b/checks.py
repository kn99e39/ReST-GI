"""Focused transport checks and a coating capacity control."""

import argparse
import time

import numpy as np

from train import P, ROOT, RAW, add, coating_dirs, decode_coat, medium_histogram, record, save


def dielectric():
    add("ecro_hist130b")
    import tests130b as t
    rows={}
    for key in ("T1_scene_compatibility","T4_lens_ports","T5_frozen_checkpoints","T6_lens_chain_closure"):
        try:
            start=time.perf_counter()
            rows[key]=t.TESTS[key]()
            rows[key]["seconds"]=time.perf_counter()-start
        except Exception as e:
            rows[key]={"pass":False,"error":repr(e)}
        print(key,rows[key]["pass"],flush=True)
    record("dielectric_checks",rows)


def coating_capacity():
    """Use the same angular chart, but independently acquire per-material coefficients."""
    from scipy.ndimage import gaussian_filter

    add("fnto_compiled84","fnto_compiled83","ecro_mch130")
    import render84 as ref
    import data81 as teacher
    from conditioned130 import CoatingKernel
    from material130 import rgb,vector

    ref.dr.set_flag(ref.dr.JitFlag.LoopRecord,True)
    teacher.LANES=1 << 20
    import json
    rows=json.loads((RAW/"coat_fit.json").read_text())["held"][:3]
    s=P["coating"]
    grid=np.stack(np.meshgrid(*(np.linspace(0,1,n) for n in s["grid"]),indexing="ij"),-1).reshape(-1,3)
    result=[]
    for j,row in enumerate(rows):
        d=np.asarray(row["descriptor"])
        i,o=coating_dirs(grid,min(1,d[1]*d[9]))
        a,b=teacher.ref_eval(d[None],np.zeros(len(i),np.uint32),i,o,s["walks"],P["training_seed"]+400+j,max_depth=64)
        outer=CoatingKernel(np.zeros((2,2,2,3)),d)
        residual=np.maximum((.5*(a+b)-np.asarray(outer.outer(vector(i),vector(o)))[:,None])/o[:,2,None],0)
        candidate=CoatingKernel(gaussian_filter(residual.reshape(*s["grid"],3),(.35,.35,.35,0)),d)
        seed=P["held_seed"]+j
        rng=np.random.default_rng(seed)
        wi=teacher.uniform_dirs(rng.random((s["held_pairs"],2)))
        wo,q,use=teacher.mixture(np.broadcast_to(d,(len(wi),len(d))),wi,rng)
        i,o,q=wi[use],wo[use],q[use,None]
        a,b=teacher.ref_eval(d[None],np.zeros(len(i),np.uint32),i,o,s["held_walks"],P["held_seed"]+40+j,max_depth=64)
        a,b=a/q,b/q
        expected=.5*(a+b)
        fitted=rgb(candidate.eval(vector(i),vector(o)))/q
        norm=np.linalg.norm(expected)
        delta=float(np.sum((fitted-a)*(fitted-b))/norm**2)
        info=dict(case=row["name"],conditional_l2=row["debiased_l2"],oracle_l2=float(np.sqrt(max(delta,0))),
                  oracle_energy_ratio=float(fitted.sum()/expected.sum()),role="per-material capacity control, not R2")
        print(info,flush=True)
        result.append(info)
    record("coat_capacity",result)


def semantics():
    add("ecro_mch130")
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from conditioned130 import CoatingKernel
    from material130 import vector,rgb
    from transport138b import SphereBoundaryKernel

    with np.load(RAW/"coat.npz") as z:
        model=dict(z)
    first=np.asarray(json_descriptors()[0]["descriptor"])
    a=decode_coat(model,first)
    b=decode_coat(model,np.asarray(json_descriptors()[1]["descriptor"]))
    assert not np.allclose(a,b)
    response=CoatingKernel(a,first)
    rng=mi.PCG32(size=1<<16,initstate=mi.UInt64(P["held_seed"]+700))
    measures=[]
    for mu in (.02,.15,.4,.7,.98):
        wi=mi.Vector3f(float(np.sqrt(1-mu*mu)),0,mu)
        wo,_,weight,ok=response.sample(wi,rng.next_float32(),mi.Point2f(rng.next_float32(),rng.next_float32()),mi.Bool(True))
        valid=np.asarray(ok)
        f=rgb(response.eval(wi,wo,ok))[valid]/np.asarray(wo.z)[valid,None]
        g=rgb(response.eval(wo,wi,ok))[valid]/mu
        x=rgb(weight)
        measures.append(dict(cosine=mu,energy=x.mean(0).tolist(),stderr=(x.std(0)/np.sqrt(len(x))).tolist(),
                             reciprocity=float(np.linalg.norm(f-g)/np.linalg.norm(f))))
    mass=np.full((2,4,4,3),.25/16,dtype="f")
    sphere=SphereBoundaryKernel(mass,(2,2,2,2),[.01,1.],[0,0,0],1.,1.)
    p,dr_in=mi.Point3f(0,0,1),mi.Vector3f(0,0,-1)
    t,ballistic=sphere.ballistic(p,dr_in)
    pos,w,q,_,_=sphere.sample(p,dr_in,rng,mi.Bool(True))
    sample_mean=rgb(q).mean(0)
    outgoing_error=float(np.max(np.abs(np.asarray(dr.norm(pos))-1)))
    assert abs(float(t[0])-2)<1e-6 and outgoing_error<1e-5
    assert np.max(np.abs(sample_mean-(.25+float(ballistic[0]))))<.01
    translated=SphereBoundaryKernel(mass,(2,2,2,2),[.01,1.],[2,-1,.5],1.,1.)
    t2,_=translated.ballistic(mi.Point3f(2,-1,1.5),dr_in)
    assert abs(float(t2[0])-float(t[0]))<1e-6
    def rotated(v):
        return np.stack((-np.asarray(v.y),np.asarray(v.x),np.asarray(v.z)),-1)

    def flight(d):
        rs=mi.PCG32(size=4096,initstate=mi.UInt64(P["held_seed"]+701))
        return sphere.sample(p,d,rs,mi.Bool(True))[:3]

    a0,b0,w0=flight(mi.Vector3f(.6,0.,-.8))
    a1,b1,w1=flight(mi.Vector3f(0.,.6,-.8))
    equivariant_error=max(float(np.max(np.abs(rotated(a0)-rgb(a1)))),
                          float(np.max(np.abs(rotated(b0)-rgb(b1)))),
                          float(np.max(np.abs(rgb(w0)-rgb(w1)))))
    assert equivariant_error<1e-5
    record("semantics",dict(distinct_bound_materials=True,continuous=measures,delta_mass=float(ballistic[0]),
                            nonlocal_mass=.25,measured_combined_mass=sample_mean.tolist(),
                            max_boundary_error=outgoing_error,translation_invariant_chord=float(t2[0]),
                            transformed_atom_error=equivariant_error))


def ablation():
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import fixtures
    from render import render_frames

    name=P["fixtures"]["wl84"]["cases"][0]
    results=[]
    for key,binding,depth in ((name,fixtures.coat(name,omit_residual=True),3),
                              ("sss_0",fixtures.tour("sss",0,omit_scatter=True),6)):
        candidate,_=render_frames(binding,depth,P["samples_per_half"],P["seeds"])
        without=candidate[...,:4,:].sum(-2).mean(0)
        with np.load(RAW/(key+".npz")) as z:
            complete=z["learned"][...,:4,:].sum(-2).mean(0)
        mask=next(iter(binding.masks.values()))
        row=dict(case=key,role="paired attribution diagnostic; intact R2 retained",
                 region=list(binding.masks)[0],
                 full_removed_energy=float((complete-without).sum()/complete.sum()),
                 region_removed_energy=float((complete[mask]-without[mask]).sum()/complete[mask].sum()),
                 full_relative_l2=float(np.linalg.norm(complete-without)/np.linalg.norm(complete)),
                 region_relative_l2=float(np.linalg.norm(complete[mask]-without[mask])/np.linalg.norm(complete[mask])))
        print(key,row,flush=True)
        results.append(row)
    record("ablation",results)


def medium_capacity():
    """Use an exact-descriptor, higher-count table with the same boundary chart."""
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import fixtures
    from render import render_frames,linear_stats

    seed=P["held_seed"]+1800
    original=fixtures.tour("sss",0)
    d=original.identity["medium"]
    grid=np.linspace(.01,1,P["medium"]["incidence"])
    count=P["medium"]["paths_per_incidence"]*4
    masses=medium_histogram(d["radius"]*d["extinction"],d["albedo"],grid,count,seed)
    sha=save("medium_oracle",mass=masses)
    same_chart=fixtures.tour("sss",0,medium_oracle=True)
    frame,resources=render_frames(same_chart,6,P["samples_per_half"],P["seeds"])
    with np.load(RAW/"sss_0.npz") as data:
        ref=data["reference"].sum(-2)
        total=frame[...,:4,:].sum(-2)
        comparison=linear_stats(total,ref,original.masks["stationary"])
        full=linear_stats(total,ref,np.ones(total.shape[1:3],bool))
    print("medium same-chart control",comparison,flush=True)
    record("medium_capacity",dict(role="post-primary diagnosis, exact descriptor on same chart, 4× local target paths; never used in R2",
                                  seed=seed,paths_per_incidence=count,checkpoint=sha,region=comparison,full=full,
                                  resources=resources))


def resources():
    import importlib.metadata
    import platform
    import re
    import subprocess

    import drjit as dr
    import mitsuba as mi
    import torch
    mi.set_variant("cuda_ad_rgb")
    import fixtures
    from render import render_frames

    scene=fixtures.tour("sss",0)
    _,arena=render_frames(scene,6,32,P["seeds"][:1])
    dr.whos()
    samples=(RAW.parent/"gpu_samples.csv").read_text(encoding="utf-8").splitlines()
    samples=[v.split(",") for v in samples if re.search(r"\d+ MiB\s*$",v)]
    profile=dict(scope="Device-wide one-second samples, started during WL101 rendering",
                 first=samples[0][0],last=samples[-1][0],count=len(samples),
                 maximum_mib=max(int(a[-1].strip().split()[0]) for a in samples),
                 driver=samples[0][-2].strip())
    versions={k:importlib.metadata.version(k) for k in ("numpy","mitsuba","drjit","torch","scipy")}
    record("resources",dict(
        repo_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        runtime=dict(platform=platform.platform(),python=platform.python_version(),versions=versions,
                     cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)),
        representative_32spp_sss=dict(torch_allocator_and_state=arena,
                                      drjit_allocator_log="results/coflo138b/inbox/24-resources-verified.log"),
        profile=profile,
        checkpoint_bytes={p.name:p.stat().st_size for p in (RAW/"coat.npz",RAW/"surface.npz",RAW/"medium.npz")}
    ))


def json_descriptors():
    import json
    return json.loads((RAW/"coat_fit.json").read_text())["held"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("dielectric","capacity","semantics","ablation","medium-capacity","resources"))
    {"dielectric":dielectric,"capacity":coating_capacity,"semantics":semantics,
     "ablation":ablation,"medium-capacity":medium_capacity,"resources":resources}[p.parse_args().scope]()
