"""Acquire matched first-event fields on native geometry, before discretization."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from ports126 import DEV,NB,KA,ASSETS,configure,json_write,npz_write
from source125b import C,T,S,PT,mi,dr,U,F
from data125a import pt86,read
from ecro125 import as_columns,capture,reference_sender

PRIMARY=("N5","N7","E2_T0","E2_T1")
LANES=1<<16


def make(tag):
    if tag.startswith("E2"):
        geom,light=pt86.config(tag)
        ctx=pt86.Ctx(geom)
        ctx.cvec=mi.Point3f(*ctx.SC)
        ctx.subcoord=lambda si,pid:T.Ctx115.subcoord(ctx,si,pid)
        return ctx,pt86.S.FX["light_sets"][light],False
    geom,light=C.fixture(tag)
    return T.Ctx115(geom,"C"),light,True


def choose(ctx,r,sss):
    # Stratify by existing geometry and support counts before accessing labels.
    hit=r.hit[r.loc]
    mass=np.bincount(hit,minlength=ctx.N)
    coords=ctx.G.PC
    result={}
    def take(name,selector,n,key):
        ix=np.flatnonzero(selector&(mass>=12))
        assert len(ix)>=n,(name,len(ix))
        order=ix[np.argsort(key[ix],kind="stable")]
        result[name]=order[np.linspace(0,len(order)-1,n,dtype=int)]
    sid=ctx.G.PSID
    if sss:
        c=np.asarray(ctx.SC[:2])
        rho=np.linalg.norm(coords[:,:2]-c,axis=1)
        take("sphere",sid==S.SID_SPHERE,8,coords[:,2]+coords[:,0]*.002)
        take("boxB",sid==S.SID_BOXB,6,coords[:,2]+coords[:,0]*.002)
        take("floor",(sid==0)&(rho<.85),5,rho)
    else:
        take("panel",sid==5,10,coords[:,2]+coords[:,1]*.002)
        take("opaque",sid==0,5,coords[:,0]+coords[:,1]*.002)
    return result


def rows(ctx,patch,per,seed,extend):
    u=torch.quasirandom.SobolEngine(4,scramble=True,seed=seed).draw(64*per).numpy().reshape(64,per,4)
    b=np.arange(64,dtype=np.int64)
    x=u.copy()
    x[:,:,2]=(x[:,:,2]+b[:,None]//16)*.25
    x[:,:,3]=(x[:,:,3]+b[:,None]%16)/16
    w=np.ones((64,per),np.float32)
    if extend:
        m=per//3
        x[:16,:m,2]=u[:16,:m,2]-1
        w[:16,:m]=per/m*4
        w[:16,m:]=per/(per-m)
    return np.repeat(b,per),x.reshape(-1,4),w.ravel()


def sampling(ctx,pid,q,sss):
    p=U(np.ascontiguousarray(pid,dtype=np.uint32))
    u,v,z,f=(F(np.ascontiguousarray(a,dtype=np.float32)) for a in q.T)
    az=(2*f-1)*math.pi
    t,b,n=ctx.patch_frame(p)
    h=dr.sqrt(dr.maximum(1-z*z,0.))
    w=t*(h*dr.cos(az))+b*(h*dr.sin(az))+n*z
    if sss:
        si,sid,nn=ctx.first_si(p,u,v,w)
        valid=~ctx.buried(si.p,sid,nn)&~ctx.singular_point(si.p,sid,nn)&si.is_valid()&(si.to_local(w).z>1e-6)
        ray=mi.Ray3f(si.p+2e-3*w,-w)
    else:
        point,nn,_=ctx.patch_point(p,u,v)
        front=dr.dot(w,nn)>1e-6
        ray=mi.Ray3f(point+1e-3*w,-w)
        si=ctx.scene.ray_intersect(ray,front)
        sid=ctx.shape_id(si)
        valid=front&si.is_valid()&(dr.norm(si.p-point)<2e-5)
    dst,bn=ctx.patch_bin(si,sid,w)
    return ray,si,sid,valid&dr.eq(dst,p),bn


def response(ctx,ray,si,sid,ix,cfg,sss,draws,seed):
    if sss:
        desc=SimpleNamespace(ray=ray,si=si,sid=sid,loc=ix.astype(np.int32))
        value,viol=reference_sender(ctx,desc,cfg,draws,seed)
        return value,viol
    n=len(ix)
    subset=dr.gather(mi.Ray3f,ray,U(np.ascontiguousarray(ix,dtype=np.uint32)))
    l=pt86.Lights(cfg)
    sd=mi.UInt64(seed)
    rng=mi.PCG32(size=n,initstate=sd)
    values,_=ctx.trace(subset,n,rng,sd,"ER",1,l,"cam",plain=True)
    a=as_columns(*(values[f"tot{c}"] for c in range(3)))
    return np.stack((a,a)),np.zeros(2)


def measure(ctx,p,q,b,cfg,sss,draws,seed):
    result=np.zeros((2,len(p),3),np.float32)
    accept=np.zeros(len(p),bool)
    invalid=0
    owner=np.zeros(2)
    for start in range(0,len(p),LANES):
        s=slice(start,min(start+LANES,len(p)))
        ray,si,sid,active,bn=sampling(ctx,p[s],q[s],sss)
        aa,beta=as_columns(active,bn).T
        keep=aa.astype(bool)&(beta==b[s])
        invalid+=int(np.sum(aa.astype(bool)&~keep))
        ix=np.flatnonzero(keep)
        if len(ix):
            z,viol=response(ctx,ray,si,sid,ix,cfg,sss,draws,seed+start*11)
            result[:,start+ix]=z
            owner+=viol
        accept[s]=keep
    return result,accept,dict(invalid_bin=invalid,bad_origins=owner.tolist())


def pinned(ctx,r,patches,cfg,sss,seed,draws):
    ix=np.flatnonzero(np.isin(r.hit[r.loc],patches))
    lane=r.loc[ix]
    p=r.hit[lane]
    b=r.bn[lane].astype(np.int64)
    u=U(np.ascontiguousarray(lane,dtype=np.uint32))
    si=dr.gather(mi.SurfaceInteraction3f,r.si,u)
    ray=dr.gather(mi.Ray3f,r.ray,u)
    sid=dr.gather(U,r.sid,u)
    pp=U(np.ascontiguousarray(p,dtype=np.uint32))
    x,y=ctx.subcoord(si,pp)
    t,v,n=ctx.patch_frame(pp)
    w=-ray.d
    z=dr.dot(w,n)
    az=(dr.atan2(dr.dot(w,v),dr.dot(w,t))+math.pi)/(2*math.pi)
    q=as_columns(x,y,z,az).astype(np.float32)
    q[:,:2]=q[:,:2].clip(0,1)
    d=as_columns(dr.dot(t,n),dr.dot(v,n),dr.dot(t,v),dr.squared_norm(w))
    assert np.max(np.abs(d-np.array([0,0,0,1])))<5e-6
    at=np.arange(len(ix),dtype=np.int32)
    y,viol=response(ctx,ray,si,sid,at,cfg,sss,draws,seed)
    return dict(slot=lane,patch=p,bin=b,coord=q,ref=y,bad_origins=viol)


def collect(root,tag,levels,phase):
    file=root/"physical"/f"{tag}.npz"
    if file.exists():
        return
    t=time.perf_counter()
    ctx,cfg,sss=make(tag)
    a=capture(ctx)
    h,b,_=ctx.state_rays()
    assert np.array_equal(a.hit,h) and np.array_equal(a.bn[a.loc],b[a.loc])
    group=choose(ctx,a,sss)
    pids=np.concatenate(list(group.values()))
    case=PRIMARY.index(tag)
    pack={}
    stats={}
    for code,per,draws,shift in levels:
        ps=[]; bs=[]; qs=[]; ws=[]
        for j,p in enumerate(pids):
            b,q,w=rows(ctx,p,per,1260700+case*10733+shift+j*47,sss and ctx.G.PSID[p]==S.SID_SPHERE)
            ps.append(np.full(len(q),p,dtype=np.int32))
            bs.append(b);qs.append(q);ws.append(w)
        p,b,q,w=map(np.concatenate,(ps,bs,qs,ws))
        ref,on,info=measure(ctx,p,q,b,cfg,sss,draws,1262000+case*87211+shift)
        n=len(pids)
        pack.update({code+"_q":q.reshape(n,64*per,4),code+"_b":b.reshape(n,-1),
                     code+"_w":(w*on).reshape(n,-1),code+"_ref":ref.reshape(2,n,64*per,3)})
        stats[code]=dict(requested=len(p),valid=int(on.sum()),draws_per_half=draws,**info)
        print(tag,code,len(p),"valid",int(on.sum()),"elapsed",round(time.perf_counter()-t,1),flush=True)
    p=pinned(ctx,a,pids,cfg,sss,1267210+case*1331,128 if phase=="dev" else 256)
    pack.update({"pin_"+k:x for k,x in p.items()})
    pack["pids"]=pids
    pack["meta"]=np.array(json.dumps(dict(phase=phase,tag=tag,groups={k:z.tolist() for k,z in group.items()},
        fixture_source=cfg,geometry_patches=ctx.N,native_rays=ctx.N*64*8,native_valid_hit=len(a.loc),
        independent=stats,seconds=time.perf_counter()-t)))
    npz_write(file,**pack)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--phase",choices=("dev","primary"),default="primary")
    p.add_argument("--tags",nargs="+",choices=PRIMARY,default=PRIMARY)
    a=p.parse_args()
    configure()
    levels=(("fit",48,8,0),("held",24,16,483998)) if a.phase=="dev" else (
        ("fit",768,24,0),("held",128,128,483998))
    for tag in a.tags:
        collect(a.root,tag,levels,a.phase)
