
"""Physical labels under the original LR3 directional and event contracts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from block125a import ASSETS,DEV,MAP,INV,configure,json_write,npz_write
from backend124 import C,D114,T,RP,G,NB,KA,dr,mi,PT,F,U
from ecro125 import capture,gpu,reference_sender
from train124 import load_base

import pt86

BANK=ASSETS/"results"/"ibft125"/"primary"/"learn_data"
GLOSSY=ASSETS/"results"/"ecro86"/"results"/"models"


def read(p):
    with np.load(p) as x:
        return {k:x[k] for k in x.files}


def load_glossy(seed):
    m=RP.M.ECRO().to(DEV)
    m.load_state_dict(torch.load(GLOSSY/f"ecro_s860{seed}.pt",map_location=DEV,weights_only=True))
    return m.eval().requires_grad_(False)


def anchors(model,ctx,desc=False):
    hit,bin_,_=ctx.state_rays()
    gs=RP.M.GeoState(ctx.G,hit,bin_,DEV)
    gen=G.Gen117(model,"coarse")
    cache=gen.prepare(gs)
    token=gen.tokens(gs,cache)
    f=gen.factors(gs,cache)
    return gs,token,f


def sss_labels(split,index,model):
    n=f"g{index:05d}.npz"
    h=read(D114/"stageC"/"data"/split/n)
    q=read(BANK/split/n)
    m=json.loads(str(q["meta"]))
    if m["config_hash"]!=str(h["config_hash"]):
        raise RuntimeError("Mismatched WL125/native training geometry")
    geom=SimpleNamespace(N=len(h["pc"]),PC=h["pc"],PN=h["pn"],PT=h["pt"],PAREA=h["parea"],PMAT=h["pmat"])
    gs=RP.M.GeoState(geom,h["hit"],h["dbin"],DEV)
    valid=np.flatnonzero(h["hit"]>=0)
    is_sphere=geom.PMAT[h["hit"][valid]]==2
    rng=np.random.default_rng(1253300+index+(1000 if split=="val" else 0))
    ix=[]
    for sel,share in ((is_sphere,.4),(~is_sphere,.6)):
        loc=np.flatnonzero(sel)
        ix.append(rng.choice(loc,min(len(loc),int(65536*share)),replace=False))
    ix=np.sort(np.concatenate(ix))
    assert len(ix)==m["samples"] and np.array_equal(is_sphere[ix],q["sample_material"])
    selected=valid[ix]
    dst=h["hit"][selected].astype(np.int64)*NB+h["dbin"][selected].astype(np.int64)
    count=np.bincount(dst,minlength=gs.N*NB).astype(np.float32)
    labels=[]
    for x in q["ref"].mean(1):
        b=np.stack([np.bincount(dst,weights=x[:,i],minlength=gs.N*NB) for i in range(3)],1)
        labels.append((b/np.maximum(count[:,None],1)).astype(np.float32).reshape(gs.N,NB,3))
    gen=G.Gen117(model,"coarse")
    ca=gen.prepare(gs)
    tok=gen.tokens(gs,ca)
    f=gen.factors(gs,ca)
    return dict(token=tok,ca={k:f[k] for k in ("a","c")},src=gpu(h["s"][:len(labels)]),
                y=gpu(np.stack(labels)),weights=gpu(count.reshape(gs.N,NB)),
                material=gs.mat,case=f"{split}/{index}")


def native_relations(gs,bq,rw):
    h=gs.hit
    ids=h.clamp_min(0)*NB+gs.dbin
    x=bq.reshape(-1,3)[ids]*(h>=0)[...,None]
    return (x.reshape(gs.N,NB,KA,3)*rw.view(1,NB,KA,1)).sum(2)


def projections(rays,reference,model,n):
    word=gpu(rays.loc,torch.long)
    rp=word//KA
    si=gpu(rays.hit[rays.loc].astype(np.int64)*64+rays.bn[rays.loc])
    wt=model.rw[word%len(model.rw)]
    count=torch.zeros(n*64,device=DEV).index_add_(0,si,wt)
    a=[];b=[]
    for x in gpu(reference):
        y=torch.zeros(n*64,3,device=DEV).index_add_(0,si,wt[:,None]*x)
        z=torch.zeros(n*64,3,device=DEV).index_add_(0,rp,wt[:,None]*x)
        a.append((y/count[:,None].clamp_min(1e-20)).reshape(n,64,3))
        b.append(z.reshape(n,64,3))
    return torch.stack(a),torch.stack(b),count.reshape(n,64)


def sss_probe(root,tag,draws,nlights):
    path=root/"physical"/f"sss_{tag}.npz"
    if path.exists():
        return
    t=time.perf_counter()
    g,_=C.fixture(tag)
    ctx=T.Ctx115(g,"C")
    m=load_base(1)
    rays=capture(ctx)
    rng=C._fresh_scene(125135+(5 if tag=="N5" else 7))
    lights=[]
    while len(lights)<nlights:
        _,light=next(rng)
        if C.light_valid(light[0]["pos"],g):
            lights.append(light)
    labels=[];src=[];err=[]
    for j,l in enumerate(lights):
        ref,viol=reference_sender(ctx,rays,l,draws,12574000+j*714)
        a,_,count=projections(rays,ref,m,ctx.N)
        labels.append(a.cpu().numpy())
        src.append(ctx.source(PT.Lights(l)))
        err.append(viol.tolist())
    d=dict(source=np.stack(src),ref=np.stack(labels),count=count.cpu().numpy(),
           meta=json.dumps(dict(tag=tag,lights=lights,draws=draws,violations=err,seconds=time.perf_counter()-t)))
    npz_write(path,**d)
    print("SSS conditional source actions",tag,len(src),round(time.perf_counter()-t,2),flush=True)


def material_matrices(model,seed,draws):
    """ER response to constant radiance in each existing planar angular bin.

    Input irradiance per bin is the source variable. Cosine-weighted
    incoming draws divide ER's eval by cosine to retrieve BRDF. Outgoing
    samples are independent uniform solid-angle directions in the native bin.
    This estimator is for homogeneous planar ER materials. It is not an SSS
    transport matrix or a rebinning of image/point-volume measurements.
    """
    gen=np.random.default_rng(seed)
    mats=model.mat_states.detach().cpu().numpy()
    mids=len(mats)
    acc=np.zeros((mids,64,64,3),np.float64)
    for j in range(0,draws,8):
        n=min(8,draws-j)
        nrows=mids*n*64*64
        ar=np.arange(nrows)
        cid=ar//(n*64*64)
        ii=ar%64
        oo=ar//64%64
        q=gen.random((4,nrows),dtype=np.float32)
        cin=lambda idx:(idx//16)/4
        z0=cin(ii);z1=z0+.25
        zi=np.sqrt((1-q[0])*z0*z0+q[0]*z1*z1).astype(np.float32)
        zo=(cin(oo)+q[2]*.25).astype(np.float32)
        pi=(ii%16+q[1])*(2*np.pi/16)-np.pi
        po=(oo%16+q[3])*(2*np.pi/16)-np.pi
        def dirs(z,a):
            r=np.sqrt(np.maximum(1-z*z,0))
            return mi.Vector3f(F((r*np.cos(a)).astype(np.float32)),
                               F((r*np.sin(a)).astype(np.float32)),F(z))
        cl=PT.CD.DrClosure83("ER",mats,U(cid.astype(np.uint32)))
        f=cl.eval(dirs(zo,po),dirs(zi,pi))/F(zi)
        dr.eval(f)
        dr.sync_thread()
        a=np.column_stack([np.asarray(f[k]) for k in range(3)]).reshape(mids,n,64,64,3)
        acc+=a.sum(1,dtype=np.float64)
    return torch.as_tensor(acc/draws,device=DEV,dtype=torch.float32)


@torch.no_grad()
def physical_glossy(out,draws):
    path=out/"physical"/"glossy_er.npz"
    m=load_glossy(1)
    # Distinct reference streams, and a separate fitting stream.
    data={k:material_matrices(m,1258500+83*i,draws).cpu().numpy()
          for i,k in enumerate(("fit","held0","held1"))}
    npz_write(path,**data)
    print("Planar ER independent 64×64 quadrature",data["fit"].shape,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("case",choices=("N5","N7","ER"))
    p.add_argument("--draws",type=int,default=64)
    p.add_argument("--lights",type=int,default=16)
    a=p.parse_args()
    configure()
    if a.case=="ER":
        physical_glossy(a.out,a.draws)
    else:
        sss_probe(a.out,a.case,a.draws,a.lights)
