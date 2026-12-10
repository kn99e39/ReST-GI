
"""Analytic boundary, quadrature and complete two-transfer contracts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from backend125 import DEV, configure, json_write
from state125 import COUNTS,decode,fit_boundary,moment,reconstruct,stencil,transfer


def rel(p,t,w):
    return float(((p-t).abs()*w).sum()/(t.abs()*w).sum().clamp_min(1e-18))


def shadow(q,moved):
    # Rays o=(u,v,0), d=(slope_x,slope_y,1) intersect a real Lambert
    # occluder sphere. Use the exact ray/sphere discriminant and positive ray time.
    direction=torch.stack(((q[:,2]-.5)*1.6,(q[:,3]-.5)*1.3,torch.ones_like(q[:,0])),1)
    origin=torch.stack((q[:,0],q[:,1],torch.zeros_like(q[:,0])),1)
    centre=q.new_tensor((.48+moved,.52,.75))
    delta=origin-centre
    b=(delta*direction).sum(1)
    a=direction.square().sum(1)
    c=delta.square().sum(1)-.23**2
    return ((b**2-a*c)>=0)&(b<0)


def fields(q):
    s=q[:,0]+q[:,2]>=1
    blocked=shadow(q,0.)
    yield "constant",torch.ones_like(q[:,0]),s.float()
    yield "smooth",.2+q[:,0]*.7+q[:,3]*.3,s.float()
    yield "affine_boundary",.1+.7*s,s.float()
    yield "two_boundaries",.05+.4*s+.7*(q[:,1]+q[:,3]>=1.13),s.float()
    yield "angular_peak",.01+torch.exp(-((q[:,2]-.70)/.035).square()),s.float()
    yield "spatial_angular",.05+.90*(q[:,0]+q[:,2]>=1)*q[:,3],s.float()
    yield "sphere_occlusion",(~blocked).float(),blocked.float()


def test():
    rng=torch.Generator(device=DEV).manual_seed(1252201)
    q,t=[torch.rand((1<<16,4),device=DEV,dtype=torch.float64,generator=rng) for _ in range(2)]
    z=torch.zeros(len(q),device=DEV,dtype=torch.long)
    weight=.25+.75*q[:,2]
    held=.25+.75*t[:,2]
    rows={}
    for (name,v,guide),(_,r,rguide) in zip(fields(q),fields(t)):
        b=fit_boundary(q[None],guide[:,None][None])
        each={}
        for mode,k in COUNTS.items():
            id,ww=stencil(mode,z,q,b)
            ref,w=stencil(mode,z,t,b)
            measure=moment(id,ww,weight,k)
            c=decode(moment(id,ww,weight*v,k),measure)
            value=reconstruct(ref,w,c)
            wt=(r<=.11).to(held.dtype)
            leakage=None if not wt.any() else float((value*wt*held).sum()/(wt*held).sum())
            each[mode]={"l1":rel(value,r,held),"relative_flux":float((value*held).sum()/(r*held).sum()),
                        "leakage_in_low_region":leakage,"peak_ratio":float(value.max()/r.max())}
            assert value.amin()>=0 and (ww.sum(1)-1).abs().amax()<1e-12
            if name=="constant":
                assert (value-1.).abs().max()<1e-12
        rows[name]=each
    assert rows["affine_boundary"]["ibft4"]["l1"]<1.e-6
    assert rows["two_boundaries"]["ibft4"]["l1"]>.01

    f=lambda x: torch.roll(x,1,1)
    ga=lambda a:(a[:,0]+a[:,2]>=1).double()[None,:,None]
    b0,b1,b2=[fit_boundary(x[None],ga(x)) for x in (q,f(q),f(f(q)))]
    bma=fit_boundary(q[None],shadow(q,0.).double()[None,:,None])
    bmb=fit_boundary(q[None],shadow(q,.19).double()[None,:,None])
    def st(a,b):
        return stencil("ibft4",z,a,b)
    s=st(q,b0)
    mid=st(f(q),b1)
    out=st(f(f(q)),b2)
    lane=torch.arange(len(q),device=DEV)
    m0=transfer(s,[(lane,mid,.67+.05*q[:,0])],4,4,weight)
    m1=transfer(mid,[(lane,out,.80-.06*q[:,2])],4,4,weight)
    fa=(.2+q[:,2].square())[:,None]
    fb=(.6*(q[:,3]>.42)).double()[:,None]
    def solve(f):
        x=moment(*s,f*weight[:,None],4)
        m=m1(m0(x))
        return reconstruct(*out,decode(m,m1.source_measure))
    u=solve(fa)+solve(fb)
    pair=solve(fa+fb)
    zz=solve(torch.zeros_like(fa))
    h=float((u-pair).abs().max())
    zero=float(zz.abs().max())
    cols=m0.matrix.to_dense().sum(0)
    assert cols.max()<.73 and cols.min()>=0
    assert h < 1e-10 and zero==0.
    assert float((solve(fa*1.9)-solve(fa)*1.9).abs().max())<1e-10
    # Explicit quadrature and operator agree on exactly the same approximate field.
    a=moment(*s,fa*weight[:,None],4)
    outbound=reconstruct(*s,decode(a,m0.source_measure))
    direct=moment(*mid,outbound*weight[:,None]*(.67+.05*q[:,0,None]),4)
    agreement=float((m0(a)-direct).abs().max()/direct.max())
    assert agreement<1e-10

    # Different geometry, same training incident-field amplitudes and query bank.
    cur=(~shadow(q,.19)).double()
    held_ref=(~shadow(t,.19)).double()
    edit={}
    for label,b in (("rebuild",bmb),("stale",bma)):
        ids,wt=st(q,b)
        testid,testw=st(t,b)
        y=decode(moment(ids,wt,cur*weight,4),moment(ids,wt,weight,4))
        edit[label]=rel(reconstruct(testid,testw,y),held_ref,held)
    return dict(fields=rows, source_zero=zero, distinct_source_superposition_abs=h,
                composed_operator_quadrature_relative=agreement, edit=edit,
                edit_changed_boundary=bool((bma.index!=bmb.index).any() or
                                            (bma.threshold!=bmb.threshold).any()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    configure()
    json_write(a.out,test())
