"""A geometry-only nonnegative partition of unity for the local HIGH oracle."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from retained118i import HERE, G, T, F, scene, corpus

COUNT = 8


def samples_of_patch(g,p):
    first = g.P_TOFF[p]
    last = first+g.P_TCNT[p]
    a,e,f = g.T_V0[first:last],g.T_E1[first:last],g.T_E2[first:last]
    normals = np.cross(e,f)
    area = np.linalg.norm(normals,axis=1)
    valid = area>0
    a,e,f = a[valid],e[valid],f[valid]
    normals = normals[valid]/area[valid,None]*g.PSIDE[p]
    points = np.concatenate([a+u*e+v*f for u,v in ((1/3,1/3),(.15,.15),(.7,.15),(.15,.7))])
    origin = points.mean(0)
    scale = max(np.ptp(np.concatenate((a,a+e,a+f)),axis=0).max(),1e-6)
    return points,np.tile(normals,(4,1)),origin,scale


def geometry_layout(lr,c):
    g, bank, q = lr.ctx.G,c["bank"],c["q"]
    pp = np.unique(bank["parent"])
    geometry = []
    for p in pp:
        xyz,n,center,scale = samples_of_patch(g,p)
        normalized = np.concatenate(((xyz-center)/scale, .25*n),axis=1)
        first = int(np.argmin(np.square(normalized-normalized.mean(0)).sum(1)))
        seen = [first]
        near = np.square(normalized-normalized[first]).sum(1)
        for _ in range(1,COUNT):
            i = int(np.argmax(near)); seen.append(i)
            near = np.minimum(near,np.square(normalized-normalized[i]).sum(1))
        chosen = normalized[seen]
        sqdist = np.square(chosen[:,None]-chosen[None]).sum(2)
        np.fill_diagonal(sqdist,np.inf)
        width2 = max(float(np.median(sqdist.min(1))*.65**2),1e-8)
        geometry.append((chosen,center,scale,width2))
    anchor = np.stack([x[0] for x in geometry]).astype(np.float32)
    center = np.stack([x[1] for x in geometry]).astype(np.float32)
    scale = np.array([x[2] for x in geometry],dtype=np.float32)
    width2 = np.array([x[3] for x in geometry],dtype=np.float32)
    row_parent = np.searchsorted(pp,bank["parent"])
    for k in ("area","parent","bin"): assert len(bank[k])==len(row_parent)
    view = -q["direction"]
    p = q["slot"]//T.P.NB
    bn = q["slot"]%T.P.NB
    x,y,z = [np.sum(view*t[p],axis=1) for t in (g.PT,g.PB,g.PN)]
    nz,nphi = T.P.S.NZ,T.P.S.NPHI
    a = z*nz-bn//nphi
    b = (np.arctan2(y,x)+np.pi)*(nphi/(2*np.pi))-bn%nphi
    coords = np.clip(np.stack([a,b],axis=1),0,1)
    layout = dict(anchor=anchor,center=center,scale=scale,width2=width2,parents=pp.astype(np.uint32),
                  row_parent=row_parent,query_row=bank["row"],query_angles=coords,
                  query_clamp=(np.abs(np.stack([a,b],axis=1)-coords)>1e-5).any(1),
                  reference_rgb_bytes=len(pp)*64*COUNT*4*12)
    layout["query_spatial"] = spatial(layout,np.searchsorted(pp,p),q["position"],q["normal"])
    return layout


def spatial(layout,parent,xyz,normals):
    encoded = np.concatenate(((xyz.astype(np.float64)-layout["center"][parent])/layout["scale"][parent,None],
                              .25*normals),axis=1)
    d2 = np.square(encoded[:,None]-layout["anchor"][parent]).sum(2)
    weight = np.exp(-(d2-d2.min(1,keepdims=True))/layout["width2"][parent,None])
    return weight/weight.sum(1,keepdims=True)


def angular(ab):
    a,b = ab.T
    return np.stack(((1-a)*(1-b),(1-a)*b,a*(1-b),a*b),axis=1)


def joint(sp,an):
    return (sp[:,:,None]*an[:,None,:]).reshape(len(sp),32)


def estimate(lr, ptr, bank, layout, spp, seed):
    """Independent area × solid angle bank, shared by C/S/A/J and the fit."""
    b = G.gpu_address(bank)
    n = len(bank["parent"])
    mass = np.zeros((n,COUNT*4))
    rhs = np.zeros((n,COUNT*4,3))
    gram = np.zeros((n,COUNT*4,COUNT*4))
    peaks = np.zeros(n)
    dr,mi,U = T.dr,T.mi,T.U
    for start in range(0,spp,256):
        repeat = min(256,spp-start)
        lanes = n*repeat
        row = dr.arange(U,lanes)%n
        rng = T.rng_for(lanes,seed,start//256)
        prim,uv = G.draw_piece(b,row,rng)
        parent,bin_,obj = [dr.gather(U,b[k],row) for k in ("parent","bin","object")]
        a,az = rng.next_float32(),rng.next_float32()
        t,v,norm = lr.ctx.patch_frame(parent)
        direction = lr.ctx.dir_in_bin(bin_,a,az)
        w = t*direction.x+v*direction.y+norm*direction.z
        side = dr.gather(mi.Bool,b["side"],row)
        ray,si = G.exact_interaction(ptr,obj,prim,uv,side,w,mi.Bool(True))
        ok = (dr.dot(w,si.n)>1e-6)&(si.wi.z>1e-6)
        value,_ = T.suffix(lr,ray,si,T.rng_for(lanes,seed+20,start//256),ok,mi.Color3f(1.))
        rgb = T.rgb(sum(value))
        pos,normals = T.rgb(si.p),T.rgb(si.n)
        angles = np.column_stack([np.asarray(a),np.asarray(az)])
        phi = joint(spatial(layout,np.tile(layout["row_parent"],repeat),pos,normals),angular(angles))
        feat = phi.reshape(repeat,n,32).transpose(1,0,2).astype(float)
        target = rgb.reshape(repeat,n,3).transpose(1,0,2).astype(float)
        mass += feat.sum(1)
        rhs += feat.transpose(0,2,1)@target
        gram += feat.transpose(0,2,1)@feat
        peaks = np.maximum(peaks,target.sum(2).max(1))
    assert np.isfinite(rhs).all() and (rhs>=0).all()
    np.testing.assert_allclose(mass.sum(1),spp,rtol=5e-7)
    return dict(mass=mass,rhs=rhs,gram=gram,max_sample_rgb_sum=peaks,spp=spp,seed=seed)


def subset(data,keys,names):
    return {k:v[keys] if k in names else v for k,v in data.items()}


def run(out,replica,source,target=None):
    c = corpus(True)
    lr,ptr,xml,_,_ = scene()
    if source:
        lr.L,_ = F.choose_light(lr,"bmw",xml,1,lr.L)
    layout = G.pack(out/"layout.npz")
    bank = c["bank"]
    if target is None:
        spp = 4096
        tag = f"source{source}_r{replica}"
        seed = 1761900000 + 10000*source+replica*100
    else:
        spp = 16384
        tag = f"extend_source{source}_key{target}_r{replica}"
        seed = 1763900000+10000*source+replica*100
        chosen = [target]
        bank = subset(bank,chosen,("parent","bin","object","side","start","end"))
        layout = subset(layout,chosen,("row_parent",))
    path = out/f"{tag}.npz"
    if path.exists():
        return
    tick = time.perf_counter()
    fields = estimate(lr,ptr,bank,layout,spp,seed)
    elapsed = time.perf_counter()-tick
    T.save(path,**fields,seconds=elapsed)
    print("BASIS",tag,elapsed,flush=True)


def prep(out):
    lr,_,_,_,_ = scene()
    tick = time.perf_counter()
    layout = geometry_layout(lr,corpus(True))
    positive = layout["query_spatial"]
    assert (positive>=0).all()
    np.testing.assert_allclose(positive.sum(1),1.,rtol=1e-7)
    T.save(out/"layout.npz",**layout,geometry_seconds=time.perf_counter()-tick)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=int,choices=(0,1))
    parser.add_argument("--replica",type=int,choices=range(4))
    parser.add_argument("--target",type=int)
    a = parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.source is None:
        if not (a.out/"layout.npz").exists():
            prep(a.out)
    else:
        run(a.out,a.replica,a.source,a.target)
