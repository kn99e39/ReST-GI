"""Pinned continuous spatial HIGH labels under the historical WL115 U measure."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from backend124 import C, T, CA, PT, S, NB, dr, mi, U, F, fixture, deflate, D115

ARM_SEEDS={"F0":1240200,"F4":1240240,"N5":1240250,"N6":1240260,"N7":1240270,"N8":1240280}


def physical(ctx, lights, pid, sub, bins, xy, draws, seed, lanes=1<<19):
    """Fixed position, independent angular/path sampling within the same retained bin.

    Reuses every physical event, including the WL115 first-ring sphere support.
    Labels are exact-position conditional means over valid draws, carried separately
    for camera event 3 and camera events 4..24. The sampling probability stays external
    to the candidate and no per-query physical data is used at inference.
    """
    q=len(pid)
    if q<1 or draws<1:
        raise ValueError("A positive number of queries and samples is required")
    c_each=max(1,lanes//draws)
    rgb=np.zeros((q,2,3),np.float64)
    count=np.zeros(q,np.float64)
    evidence={"bad_origin":0,"bad_floor":0,"invalid_address":0,"draws":int(q*draws)}
    tail=("fh",)+tuple(T.T114.deep_through(24))
    for start in range(0,q,c_each):
        end=min(start+c_each,q)
        n=end-start
        m=n*draws
        lane=dr.arange(U,m)
        slot=lane % n
        def spread(kind,a):
            return dr.gather(kind,kind(np.ascontiguousarray(a[start:end])),slot)
        p=spread(U,pid)
        b=spread(U,bins)
        subid=spread(U,sub)
        u= (F(subid%4)+spread(F,xy[:,0])) * .25
        v= (F(subid//4)+spread(F,xy[:,1])) * .25
        sd=mi.UInt64(int(seed)*1000003+start)
        rng=mi.PCG32(size=m,initstate=sd,initseq=dr.arange(mi.UInt64,m))
        az, zz = rng.next_float32(),rng.next_float32()
        loc=ctx.dir_in_bin(b,zz,az)
        sid=dr.gather(U,ctx.PSIDU,p)
        pz=1.25*zz-1
        phi=(F(b%S.NPHI)+az)*(2*math.pi/S.NPHI)-math.pi
        rr=dr.sqrt(dr.maximum(1-pz*pz,0.0))
        loc=dr.select(dr.eq(sid,S.SID_SPHERE)&(b<S.NPHI),mi.Vector3f(rr*dr.cos(phi),rr*dr.sin(phi),pz),loc)
        t,bb,norm=ctx.patch_frame(p)
        w=t*loc.x+bb*loc.y+norm*loc.z
        si,_,nn=ctx.first_si(p,u,v,w)
        pre=~ctx.buried(si.p,sid,nn)&~ctx.singular_point(si.p,sid,nn)
        act=pre&si.is_valid()&(si.to_local(w).z>1e-6)
        pid2,b2=ctx.patch_bin(si,sid,w)
        wrong=dr.neq(pid2,p)|dr.neq(b2,b)|dr.neq(ctx.subcell_k(si,pid2,4),subid)
        evidence["invalid_address"]+=int(dr.count(act&wrong))
        # Match WL115 address semantics. Exclude cross-address round-off from new labels.
        pre=pre&~wrong
        act=act&~wrong
        ray=mi.Ray3f(si.p+w*2e-3,-w)
        wt=dr.select(act,F(1),F(0))
        out,cnt,diag=ctx.trace_deep(ray,m,rng,sd,lights,"probe",23,slot,n,wt=wt,first=si,first_ok=pre)
        if dr.any(dr.neq(cnt,act)):
            raise RuntimeError("Pinned valid-support mask differs from the WL115 trace")
        mask=np.asarray(act,np.bool_).reshape(draws,n)
        count[start:end]=mask.sum(0)
        for i in range(3):
            rgb[start:end,0,i]=out.get(f"f2{i}",0.)
            rgb[start:end,1,i]=sum(out.get(f"{bname}{i}",0.) for bname in tail)
        for name in ("bad_origin","bad_floor"):
            evidence[name]+=float(diag[name])
    return (rgb/np.maximum(count[:,None,None],1)).astype(np.float32),count.astype(np.uint16),evidence


def chosen_domains(ctx, w, limit):
    """Geometry-only quotas by spatial ownership, no target/radiance selection."""
    pid, sub = np.nonzero(w>0)
    s=ctx.G.PSID[pid]
    xy=ctx.G.PC[pid,:2]
    r=np.linalg.norm(xy-ctx.G.SC[:2],axis=1)
    order=np.lexsort((sub,pid,-w[pid,sub],r))
    quota=max(1,limit//3)
    sel=[]
    for mask in (s==0,s==S.SID_SPHERE,(s!=0)&(s!=S.SID_SPHERE)):
        sel.extend(order[mask[order]][:quota].tolist())
    return pid[sel],sub[sel]


def uniform_queries(pid,sub,rows,seed):
    """Independent stratified directions use the same original angular bins."""
    rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(pid),size=rows)
    bn=rng.integers(0,NB,size=rows,dtype=np.uint32)
    xy=rng.random((rows,2),dtype=np.float32)
    return pid[ix],sub[ix],bn,xy


def balanced_queries(pid,sub,spatial,seed):
    """Uniform stratified positions per domain/bin, jittered independently by bank."""
    k=int(round(spatial**.5))
    assert k*k==spatial
    r=np.random.default_rng(seed)
    rows=np.repeat(np.arange(len(pid)),NB*spatial)
    d=np.tile(np.repeat(np.arange(NB),spatial),len(pid))
    ix=np.tile(np.arange(spatial),len(pid)*NB)
    cell=np.stack((ix%k,ix//k),-1)
    xy=((cell+r.random((len(rows),2),dtype=np.float32))/k).astype(np.float32)
    return pid[rows],sub[rows],d,xy


def store(path,q,ys,counts,meta):
    p,a,b,x=q
    deflate(path,dict(pid=np.asarray(p,np.uint32),cell=np.asarray(a,np.uint32),bin=np.asarray(b,np.uint32),
                      xy=x,ref=np.asarray(ys,np.float32),count=np.asarray(counts,np.uint16),
                      meta=json.dumps(meta)))


def oracle_case(out,tag,domains,spatial,draws):
    g,ls=fixture(tag)
    ctx=T.Ctx115(g,"C")
    w,_,_=CA.support(ctx)
    pid,sub=chosen_domains(ctx,w,domains)
    rng=ARM_SEEDS[tag]
    for name,offset in (("fit",0),("held",1)):
        path=out/f"oracle_{tag}_{name}.npz"
        if path.exists():
            continue
        start=time.perf_counter()
        q=balanced_queries(pid,sub,spatial,rng+offset+500)
        refs,counts,details=[],[],[]
        for rep in range(2):
            ref,c,diag=physical(ctx,PT.Lights(ls),*q,draws,rng+offset*6+rep)
            refs.append(ref)
            counts.append(c)
            details.append(diag)
        store(path,q,refs,counts,dict(fixture=tag,split=name,seed=rng,draws=draws,spp_depth=24,
                                     seconds=time.perf_counter()-start,diagnostics=details))
        print(path.name,len(q[0]),round(time.perf_counter()-start,2),flush=True)


def learn_case(out,split,index,rows,draws):
    path=out/f"{split}_{index:05d}.npz"
    if path.exists():
        return
    cfg=C.C114.train_config(split,index)
    ctx=T.Ctx115(cfg["geom"],"C")
    with np.load(D115/"stageC"/"d115"/split/f"g{index:05d}.npz") as z:
        assert str(z["config_hash"])==C.C114.digest(cfg)
        w=z["w"]
    pid,sub=np.nonzero(w>0)
    rng=12420000+index*173+(900000 if split=="val" else 0)
    q=uniform_queries(pid,sub,rows,rng)
    refs,counts,details=[],[],[]
    start=time.perf_counter()
    for i,l in enumerate(cfg["lights"]):
        reps=2 if split=="val" else 1
        rgb,ct,di=zip(*(physical(ctx,PT.Lights(l),*q,draws,rng+i*13+j) for j in range(reps)))
        refs.append(rgb)
        counts.append(ct)
        details.append(di)
    store(path,q,refs,counts,dict(split=split,index=index,config_hash=C.C114.digest(cfg),seed=rng,
                                draws=draws,spp_depth=24,seconds=time.perf_counter()-start,diagnostics=details))
    print(path.name,len(q[0]),round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("mode",choices=("oracle","train","val"))
    p.add_argument("case")
    p.add_argument("--domains",type=int,default=9)
    p.add_argument("--spatial",type=int,default=64)
    p.add_argument("--draws",type=int,default=128)
    p.add_argument("--rows",type=int,default=8192)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=="oracle":
        oracle_case(a.out,a.case,a.domains,a.spatial,a.draws)
    else:
        for i in a.case.split(","):
            learn_case(a.out,a.mode,int(i),a.rows,a.draws)
