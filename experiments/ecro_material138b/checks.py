"""Focused transport checks and a coating capacity control."""

import argparse
import time

import numpy as np

from train import P, ROOT, RAW, add, coating_dirs, decode_coat, record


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
    record("semantics",dict(distinct_bound_materials=True,continuous=measures,delta_mass=float(ballistic[0]),
                            nonlocal_mass=.25,measured_combined_mass=sample_mean.tolist(),
                            max_boundary_error=outgoing_error,translation_invariant_chord=float(t2[0])))


def json_descriptors():
    import json
    return json.loads((RAW/"coat_fit.json").read_text())["held"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scope",choices=("dielectric","capacity","semantics"))
    {"dielectric":dielectric,"capacity":coating_capacity,"semantics":semantics}[p.parse_args().scope]()
