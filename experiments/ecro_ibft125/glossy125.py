
"""Physical held relation-ray replay for WL86/WL123C's sharp panel."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from backend125 import ASSETS,configure,json_write,npz_write
from backend124 import T,PT,dr,mi
from ecro125 import Geometry,as_columns,capture,gpu
from state125 import COUNTS,decode,moment,reconstruct,stencil

import pt86


def metrics(x,y,w):
    a,b=y.unbind(0)
    d=(a+b)*.5
    mu=(d*w).sum().clamp_min(1e-18)
    return dict(l1=float(((x-d).abs()*w).sum()/mu),
        flux_ratio=float((x*w).sum()/mu),split_relative=float(((a-b).abs()*w).sum()/(2*mu)),
        peak_ratio=float(x.max()/d.max().clamp_min(1e-18)))


def nnls_pairs(ids,w,values,n):
    """Optimal positive two-node fits for the fixed regions (oracle only).

    Each side has two adjacent coefficient IDs. Test the interior solution,
    both axes and zero under the identical least-squares objective.
    """
    group=ids[:,0]//2
    u,v=w.unbind(1)
    g00,g01,g11=(w.new_zeros(n//2).index_add_(0,group,z)
                 for z in (u.square(),u*v,v.square()))
    p0,p1=(values.new_zeros((n//2,3)).index_add_(0,group,values*z[:,None]) for z in (u,v))
    eps=(g00+g11).clamp_min(1.)*1e-7
    a,b,c=(g00+eps)[:,None],g01[:,None],(g11+eps)[:,None]
    det=(a*c-b.square()).clamp_min(1e-20)
    x=(c*p0-b*p1)/det
    y=(a*p1-b*p0)/det
    zero=torch.zeros_like(x)
    plans=torch.stack((torch.stack((x,y),-1),torch.stack((p0/a,zero),-1),
                       torch.stack((zero,p1/c),-1),torch.stack((zero,zero),-1)))
    x,y=plans.unbind(-1)
    score=a*x.square()+2*b*x*y+c*y.square()-2*p0*x-2*p1*y
    score=torch.where((plans>=0).all(-1),score,float("inf"))
    best=score.argmin(0)
    selected=plans.gather(0,best[None,:,:,None].expand(1,-1,-1,2))[0]
    return selected.transpose(1,2).reshape(n,3)

def glossy(root,key,fit_diagnostic=False):
    g,lightkey=pt86.config(key)
    light=pt86.Lights(pt86.S.FX["light_sets"][lightkey])
    ctx=pt86.Ctx(g)
    ctx.cvec=mi.Point3f(*ctx.SC)
    ctx.subcoord=lambda si,pid:T.Ctx115.subcoord(ctx,si,pid)
    r=capture(ctx)
    h,b,_=ctx.state_rays()
    assert np.array_equal(h,r.hit) and np.array_equal(b[r.loc],r.bn[r.loc])
    geom=Geometry(ctx,r)
    target=np.asarray(r.sid)[r.loc]==5
    assert target.any()
    archive=ASSETS/".claude"/"worktrees"/"d01"/"results"/"if123c"/"primary"/f"physical_{key}_d256.npz"
    if archive.exists():
        with np.load(archive) as z:
            assert np.array_equal(r.loc,z["loc"])
            assert np.max(np.abs(r.endpoint-z["position"]))<2e-5
            labels=z["ref"]
        provenance=dict(archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    else:
        other=[]
        n=len(r.hit)
        for i in (0,1):
            seed=1251200+i*734003
            sd=mi.UInt64(seed)
            rng=mi.PCG32(size=n,initstate=sd,initseq=mi.UInt64(0))
            vals,_=ctx.trace(r.ray,n,rng,sd,"ER",1,light,"cam",plain=True)
            other.append(as_columns(*(vals[f"tot{k}"] for k in range(3)))[r.loc])
        labels=np.stack(other)
        provenance=dict(regenerated="pt86 ER, native pinned-prefix relation rays",seeds=[1251200,1985203])
    rg=np.random.default_rng(12517000)
    hold=rg.random(len(r.loc))<.35
    fit=gpu(~hold)
    held=gpu(hold & target)
    y=gpu(labels,torch.float32)
    weight=torch.ones_like(gpu(r.send),dtype=torch.float32)
    out={"fixture":key,"physical_inputs":provenance,"fit_rays":int(fit.sum()),
         "independent_panel_rays":int(held.sum()),"results":{}}
    obs=y[:,held]
    q=geom.sq[held]
    avg=obs.mean(0)
    pack=dict(ref=avg.cpu().numpy(),local=q.cpu().numpy(),
              world=r.endpoint[hold & target])
    w0=geom.ww[held]
    coarse=geom.rdom[geom.loc[held]]
    for k,ncoef in COUNTS.items():
        i,w=stencil(k,geom.sdom,geom.sq,geom.b)
        mass=moment(i[fit],w[fit],weight[fit],geom.domains*ncoef)
        b=decode(moment(i[fit],w[fit],y[:,fit].mean(0),geom.domains*ncoef),mass)
        pred=reconstruct(i[held],w[held],b)
        # Use precisely the same independent geometry rays for both sides.
        # Reduced receiver means are evaluation reports, never fitted targets.
        recv=torch.zeros((geom.domains,3),device=q.device).index_add_(0,coarse,pred*w0[:,None])
        actual=torch.stack([torch.zeros_like(recv).index_add_(0,coarse,x*w0[:,None]) for x in obs])
        out["results"][k]={"held_direct":metrics(pred,obs,torch.ones_like(pred[:,:1])),
                           "one_flight_receiver":metrics(recv,actual,torch.ones_like(recv[:,:1])),
                           "payload_bytes":b.nbytes+(geom.b.nbytes if k.startswith("ibft") else 0),
                           "unsupported_held":float(((mass[i[held]]<=0)*w[held]).sum()/held.sum())}
        pack[k]=pred.cpu().numpy()
        if fit_diagnostic and k in ("fixed","ibft4"):
            optimum=nnls_pairs(i[fit],w[fit],y[:,fit].mean(0),geom.domains*ncoef)
            q=reconstruct(i[held],w[held],optimum)
            e=torch.zeros_like(recv).index_add_(0,coarse,q*w0[:,None])
            out["results"][k]["nnls_oracle_only"]={"held_direct":metrics(q,obs,torch.ones_like(q[:,:1])),
                "one_flight_receiver":metrics(e,actual,torch.ones_like(e[:,:1])),"minimum_node":float(optimum.min())}
    npz_write(root/"glossy"/f"{key}.npz",**pack)
    json_write(root/"glossy"/f"{key}.json",out)
    print("qualified glossy holdout",key,out["independent_panel_rays"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("case",choices=("E2_T0","E2_T1"))
    p.add_argument("--fit-diagnostic",action="store_true")
    a=p.parse_args()
    configure()
    glossy(a.out,a.case,a.fit_diagnostic)
