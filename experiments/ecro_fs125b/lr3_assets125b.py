"""Native LR3 stack bridge. Keep the authenticated room mesh and original sampling."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ecro_rt117"))
import rt117_lr3 as R

BASE=HERE.parents[1]
MODEL=BASE/"results"/"ecro_lr3_114c"/"server"/"VDEN"/"F_10202"/"model.pt"


def setup():
    return R.LR3(str(MODEL),mode="B3",graph=False,res=(640,360))


@torch.no_grad()
def acquire(directory,lr):
    assert lr.geo_identity["pmat_equal"] and max(lr.geo_identity[k] for k in ("pc","pn","pt","parea"))<1e-4
    c=lr.ctx
    n=c.N
    m=lr.L.m
    Np=n*R.PSRC*m
    dr,mi,F,U=R.dr,R.mi,R.F,R.U
    lane=dr.arange(U,Np)
    pt=lane//m
    pid=pt//R.PSRC
    a,b=(dr.gather(F,c.UP[i],pt) for i in (0,1))
    p,nn,(t,v,z)=c.patch_point(pid,a,b)
    rng=mi.PCG32(size=Np,initstate=mi.UInt64(7),initseq=mi.UInt64(0))
    it=dr.zeros(mi.Interaction3f,Np)
    it.p=p+nn*1e-4
    it.n=nn
    ds,ew=lr.scene.sample_emitter_direction(it,mi.Point2f(rng.next_float32(),rng.next_float32()),True)
    cs=dr.dot(ds.d,nn)
    on=(ds.pdf>0)&(cs>1e-6)
    xx,yy,zz=dr.dot(ds.d,t),dr.dot(ds.d,v),dr.dot(ds.d,z)
    bn=c.bin_of(xx,yy,zz)
    sl=pid*64+bn
    az=dr.clamp((dr.atan2(yy,xx)+dr.pi)/(2*dr.pi),0,1-1e-7)*16-bn%16
    ze=4*dr.clamp(zz,0,1-1e-7)-bn//16
    rgb=[dr.select(on,ch*cs,0.) for ch in (ew.x,ew.y,ew.z)]
    idx=dr.compress(on & ((rgb[0]+rgb[1]+rgb[2])>0))
    values=(dr.gather(U,sl,idx),*[dr.gather(F,q,idx) for q in (a,b,ze,az,*rgb)])
    dr.eval(values)
    dr.sync_thread()
    slot=values[0].torch().long().flatten()
    uv=torch.stack([q.torch().flatten() for q in values[1:5]],1).clamp(0,1)
    power=torch.stack([q.torch().flatten() for q in values[5:]],1)/(R.PSRC*m)
    s=power.new_zeros((n*64,3)).index_add_(0,slot,power).reshape(n,64,3)
    reference=lr.source()[0]
    error=float((s-reference).abs().sum()/reference.abs().sum())
    assert error<5e-6,error
    lr.set_relation(*lr.relation_full())
    cache=lr.gen.prepare(lr.gs)
    t=lr.gen.tokens(lr.gs,cache)
    f=lr.gen.factors(lr.gs,cache)
    # Native emitter lanes are ordered by patch, essential for the later streaming.
    data={"slot":slot.to(torch.int32),"uv":uv,"power":power,"source":reference,"token":t,
          "area":lr.gs.area,"gidx":cache["gidx"].to(torch.int32),"gw":cache["gw"],
          **{k:v for k,v in f.items() if k in ("a","c","Q","P")}}
    np.savez(directory/"lr3_state.npz",**{k:v.cpu().numpy() for k,v in data.items()},source_error=error)
    print("Full LR3 source projection",n,error,"visible atoms",len(slot),flush=True)


@torch.no_grad()
def camera(directory,lr,spp):
    p=directory/"lr3_tables.npz"
    with np.load(p) as z:
        tables={k:lr.handoff(torch.as_tensor(z[k],device=R.DEV)) for k in z.files}
    out={}
    for i,seed in enumerate((5001,5002)):
        a,_=lr.ctx.render_deep(lr.L,spp,seed,24,b=4)
        ref=R.P.pack(a,lr.W,lr.H,spp)
        out[f"ref_high_{i}"]=sum(ref[x] for x in ("h","c7_12","c13_24"))
        out[f"ref_full_{i}"]=ref["e1"]+ref["e2"]+out[f"ref_high_{i}"]
        for k,tab in tables.items():
            frame=lr.readout(tab,spp,seed,b=4)
            for band,im in frame.items():
                out[f"{k}_{band}_{i}"]=im
    # Scene guide associations are reported descriptively. The amended brief
    # gives no owner-marked pillar mask or pixel coordinates.
    W,H=lr.W,lr.H
    sx,sy=np.meshgrid(np.arange(W),np.arange(H))
    sensor=lr.scene.sensors()[0]
    xy=R.mi.Point2f(R.F(((sx+.5)/W).ravel().astype(np.float32)),R.F(((sy+.5)/H).ravel().astype(np.float32)))
    ray,_=sensor.sample_ray(0.,.5,xy,R.mi.Point2f(.5,.5))
    si=lr.scene.ray_intersect(R.mi.Ray3f(ray))
    height=np.asarray(si.p.y).reshape(H,W)
    sid=R.dr.reinterpret_array(R.U,si.shape)
    raw=np.asarray(sid).reshape(H,W)
    scene_names={s.id():int(R.dr.reinterpret_array(R.U,R.mi.ShapePtr(s))[0]) for s in lr.scene.shapes()}
    paint=np.isin(raw,[v for k,v in scene_names.items() if k.startswith("WhitePaint")])
    floors=np.isin(raw,[v for k,v in scene_names.items() if k in ("Floor","Rug")])
    if floors.any():
        base=float(np.median(height[floors]))
        out["vertical_contact_proxy"]=paint&(np.abs(height-base)<.12)
    out["floor"]=floors
    np.savez(directory/"lr3_frames.npz",**out)
    print("Read actual LR3 native frames",list(tables),spp,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=("acquire","camera"))
    p.add_argument("--spp",type=int,default=128)
    a=p.parse_args()
    lr=setup()
    (acquire(a.root,lr) if a.stage=="acquire" else camera(a.root,lr,a.spp))
