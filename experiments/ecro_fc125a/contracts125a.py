
"""Explicit independent 64-address and compact execution contracts."""
import argparse
from pathlib import Path

import torch

from block125a import (CAP,COORD,INV,MAP,NTEMPL,DEV,Parameters,apply_training,
                      configure,dictionary,entries,evaluate_entry,json_write,to_native)
from fit125a import fit,matrix_metrics
from gpu125a import Kernel


def test():
    assert len(set(MAP))==64 and (MAP[INV]==range(64)).all()
    g=Kernel()
    bits,ds=dictionary(DEV)
    rng=torch.Generator(device=DEV).manual_seed(125810)
    records={}
    for mode,k in CAP.items():
        n=64
        c=torch.rand((n,256,3,k),device=DEV,generator=rng)
        j=torch.randint(0,NTEMPL,(n,256),device=DEV,dtype=torch.uint8,generator=rng)
        p=Parameters(c,j,mode)
        m=to_native(entries(p,ds))
        ids=torch.arange(n,device=DEV)
        eye=torch.eye(n,device=DEV)[:,:,None].expand(-1,64,3)
        output=g.apply(p,bits,eye)
        expected=m[ids,:,ids]
        assert output.shape==(64,64,3)
        onehot=float((output-expected).abs().max())
        x=torch.rand((n,64,3),device=DEV,generator=rng)
        y=torch.rand((n,64,3),device=DEV,generator=rng).square()
        actual=g.apply(p,bits,x+y)
        calc=torch.einsum("noic,nic->noc",m,x+y)
        same=float((actual-calc).abs().max()/calc.max())
        s=float((actual-g.apply(p,bits,x)-g.apply(p,bits,y)).abs().max()/actual.max())
        zero=float(g.apply(p,bits,torch.zeros_like(x)).abs().max())
        lut=ds[torch.arange(256,device=DEV)[None],j.long()]
        differentiable=apply_training(c,lut,x+y,mode)
        equiv=float((differentiable-calc).abs().max()/calc.max())
        assert max(same,s,equiv)<5e-6 and zero==0.
        assert onehot<5e-6 and actual.min()>=0 and m.min()>=0
        grid=torch.stack([torch.stack([evaluate_entry(p,o,i,bits)[0] for i in range(64)]) for o in range(64)])
        assert (m[0]-grid).abs().max()<5e-6
        records[mode]=dict(onehot_maximum=onehot,compact_equivalence=same,
                          positive=bool(actual.min()>=0),zero=zero,two_sources_relative=s,
                          train_vs_dense=equiv,independent_same_group=bool((m[0,:,0]-m[0,:,1]).abs().sum()>0))
        assert records[mode]["independent_same_group"]
    u=torch.arange(64,device=DEV).float()
    phase=(u%16)*2*torch.pi/16
    z=(u//16+.5)/4
    d=torch.abs(phase[:,None]-phase[None])
    d=torch.minimum(d,2*torch.pi-d)
    zz=z[:,None]-z
    cases={"smooth":.15+z[:,None]*z[None],"diagonal_peak":.04+torch.exp(-110*(zz.square()+d.square())),
           "curved_boundary":.03+.9*((zz.square()+.04*d.square())<.08),
           "localized_jump":.05+.5*(zz+d*.2>.21)*(z[:,None]>.35),
           "direction_correlated":.4*torch.cos(d).clamp_min(0).square()*torch.exp(-6*zz.square())}
    m=torch.stack(list(cases.values()))[...,None].expand(-1,-1,-1,3).contiguous()
    f={k:to_native(entries(fit(m,k,ds),ds)) for k in CAP}
    results={k:{label:matrix_metrics(a[i:i+1],m[i:i+1],x[:1,None])
             for i,label in enumerate(cases)} for k,a in f.items()}
    return dict(contracts=records,synthetic_capacity=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    configure()
    json_write(a.out,test())
