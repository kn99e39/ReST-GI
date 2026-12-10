"""Locate rank-one modulation and native outgoing projection errors."""
import argparse
from pathlib import Path

import numpy as np
import torch

from source125b import ASSETS,C,DEV,T,configure,json_write,mi
from data125a import load_base,load_glossy,projections,pt86,read
from ecro125 import capture,reference_sender
from fit125a import rel_l1


def alignment_bound(root):
    witness=read(root/"plots"/"witness.npz")["reference"].mean(0)
    # For a single active native input, the source modifier multiplies a
    # fixed outgoing profile by one scalar per ring and RGB channel.
    y=witness.reshape(2,6,4,16,3).transpose(1,2,4,0,3)
    s=np.linalg.svd(y,compute_uv=False)
    return {str(i):float(np.sqrt(np.sum(s[i,...,1]**2)/np.sum(s[i]**2))) for i in range(len(s))}


def floor(case):
    if case=="N5":
        g,cfg=C.fixture(case)
        ctx=T.Ctx115(g,"C")
        m=load_base(1)
        r=capture(ctx)
        reference,v=reference_sender(ctx,r,cfg,128,12555017)
        sel=r.sid
        mask=ctx.G.PMAT[r.hit[r.loc]]==2
    else:
        g,cfg=pt86.config("E2_T1")
        ctx=pt86.Ctx(g)
        ctx.cvec=mi.Point3f(*ctx.SC)
        ctx.subcoord=lambda si,pid:T.Ctx115.subcoord(ctx,si,pid)
        m=load_glossy(1)
        r=capture(ctx)
        path=ASSETS/".claude"/"worktrees"/"d01"/"results"/"if123c"/"primary"/"physical_E2_T1_d256.npz"
        if not path.is_file():
            return None
        a=read(path)
        assert np.array_equal(r.loc,a["loc"]) and np.max(np.abs(r.endpoint-a["position"]))<2e-5
        reference=a["ref"]
        mask=np.asarray(r.sid)[r.loc]==5
    native,_,_=projections(r,reference,m,ctx.N)
    ids=torch.as_tensor(r.hit[r.loc].astype(np.int64)*64+r.bn[r.loc],device=DEV)
    obs=torch.as_tensor(reference,device=DEV)
    pred=native.reshape(2,-1,3)[:,ids]
    scope={}
    keep=torch.as_tensor(mask,device=DEV)
    for k,q in (("all",torch.ones_like(keep)),("stress",keep)):
        scope[k]=dict(two_half_reference_l1=rel_l1(obs[0,q],obs[1,q]),
            cross_projected_means_ray_l1=[rel_l1(pred[i,q],obs[1-i,q]) for i in (0,1)],
            rays=int(q.sum()))
    return scope


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    configure()
    json_write(a.root/"information_limits.json",dict(
        per_ring_rank1_best_relative_Frobenius=alignment_bound(a.root),
        independent_ray_cross_projection={k:floor(k) for k in ("N5","E2_T1")}))
