"""Controlled port contracts and inherited Fresnel footprint diagnostic."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from ports126 import ASSETS,HERE,BASES,DEV,Basis,configure,dense,evaluate,fit,json_write,npz_write
from physical126 import rows
from measure126 import metrics,tensor
from data125a import read

sys.path.insert(0,str(HERE.parent/"ecro_rc121"))
import geom121 as G
import eval121 as E
from layout121 import ObjectLayout


def between(pred,ref):
    return float((pred-ref).abs().sum()/ref.abs().sum().clamp_min(1e-18))


def fields(q):
    x,y,z,p=q.T
    base=.3+.25*x+.22*y
    def bump(cz,ca):
        dp=(p-ca+.5).remainder(1)-.5
        return torch.exp(-((z-cz)/.11).square()-(dp/.025).square())
    return {"constant":torch.ones_like(x),"spatial":base,
            "angular_smooth":.25+.6*z+.1*torch.cos(p*2*math.pi),
            "sharp_shifted":.015+1.2*bump(.58+.22*(x-.5),.44+.12*(y-.5)),
            "joint_shadow":(.14+.72*(x<.25+.42*y))*bump(.53+.18*y,.23+.14*x)}


def cross_coordinates(q,b):
    # The receiver uses four independently varying modes, instead of treating
    # outgoing coefficients as receiver expansion coordinates.
    return dense(q,b,Basis("sh",degree=2,xy=2))


def contracts():
    b,q,w=rows(None,0,384,126990,False)
    h,u,v=rows(None,0,192,126991,False)
    b,h=(tensor(x,torch.long) for x in (b,h))
    q,u,w,v=(tensor(x) for x in (q,u,w,v))
    Y=fields(q)
    refs=fields(u)
    result={}
    for name,s in BASES.items():
        scores={}
        for test,f in Y.items():
            y=f[:,None].expand(-1,3).contiguous()
            coef,_=fit(q,b,y,w,s)
            x=evaluate(u,h,coef,s)
            target=refs[test][:,None].expand_as(x)
            scores[test]=dict(error=between(x,target),negative_fraction=float((x< -1e-7).float().mean()))
            if test=="constant":
                assert between(x,target)<5e-6
        zero=evaluate(u,h,torch.zeros_like(coef),s)
        assert torch.count_nonzero(zero)==0
        # Mathematical application and coupling are linear in expansion
        # coefficients. Positive oracle fitting itself is constrained.
        a=evaluate(u,h,coef,s)
        b2=evaluate(u,h,coef.roll(1,0),s)
        both=evaluate(u,h,coef+2*coef.roll(1,0),s)
        lin=between(both,a+2*b2)
        assert lin<5e-6
        result[name]=dict(controlled=scores,linear=lin,zero=float(zero.abs().max()))
    R=cross_coordinates(u,h).double()
    weight=u[:,2].double()*v.double()
    X=R*weight.sqrt()[:,None]
    gram=X.T@X
    y=R@torch.linspace(.2,1.,R.shape[1],device=DEV,dtype=torch.float64)
    coeff=torch.linalg.lstsq(gram,(R.T@(weight*y))[:,None]).solution
    replay=(R@coeff).flatten()
    dual=between(replay,y)
    assert dual<2e-7
    return dict(bases=result,cosine_weighted_gram_replay=dual,receiver_gram_condition=float(torch.linalg.cond(gram)))


def shoot(body,lay,patch,ib,center,n,seed):
    shape=[(round(a/.25),round(b/.25)) for a,b in G.FACE_SIZE]
    offs=np.cumsum([0]+[a*b*256 for a,b in shape])
    out=torch.zeros(offs[-1],device=DEV,dtype=torch.float64)
    q=torch.quasirandom.SobolEngine(4,scramble=True,seed=seed).draw(n).to(DEV,dtype=torch.float64)
    t=torch.as_tensor(center,device=DEV,dtype=q.dtype)+(q-.5)*.21
    for ps in t.split(1<<15):
        pid=torch.full((len(ps),),patch,device=DEV,dtype=torch.long)
        bn=torch.full_like(pid,ib)
        p,nn,face=lay.patch_point(pid,ps[:,0],ps[:,1])
        w=lay.bin_dir(pid,bn,ps[:,2],ps[:,3])
        assert bool((G.dot(w,nn)>0).all())
        for _,origin,direction,tau in G.object_exits(body,p,face,-w):
            face,x,y,_=G.room_hit(origin,direction,None)
            for f,(a,b) in enumerate(shape):
                k=face==f
                ix=(x[k]*64).floor().long().clamp(0,a*16-1)
                iy=(y[k]*64).floor().long().clamp(0,b*16-1)
                out.index_add_(0,offs[f]+iy*a*16+ix,tau[k]/n)
    return [out[lo:hi].reshape(b*16,a*16).reshape(b,16,a,16).permute(0,2,1,3).contiguous()
            for (a,b),lo,hi in zip(shape,offs[:-1],offs[1:])]


def spatial_design(k):
    r=(torch.arange(16,device=DEV,dtype=torch.float32)+.5)/16
    v=torch.cartesian_prod(r,r)
    q=torch.cat((v,torch.full_like(v,.25)),1)
    return dense(q,torch.zeros(len(q),device=DEV,dtype=torch.long),Basis("spatial",xy=k))


def footprint(root):
    answer={}
    pplot={}
    for name in ("S","LZ"):
        form,ctr,kind,*_=E.OBJECTS[name]
        lay=ObjectLayout(form,ctr,"E")
        assert lay.NB==64
        body=G.sphere_body(ctr,kind) if form=="sphere" else G.lens_body(ctr,kind)
        pid=int(lay.PN[:,1].argmax())
        outputs=[]
        for j,center in enumerate(((.22,.38,.26,.25),(.75,.65,.74,.81))):
            c,a,b=(shoot(body,lay,pid,51,center,1<<17,126115+j*1127+i*659) for i in range(3))
            held=[.5*(u+v) for u,v in zip(a,b)]
            ref=torch.cat([y.flatten() for y in held])
            results={}
            split=between(torch.cat([y.flatten() for y in a]),torch.cat([y.flatten() for y in b]))
            for key in ("A0_scalar","A1_SH7","A2_spatial8","A3_xy2_SH3","A3_xy3_SH5","A4_local81","A4_local441"):
                spec=BASES[key]
                models=[]
                for p in c:
                    if spec.xy==0:
                        est=p.mean((-2,-1),keepdim=True).expand_as(p)
                    else:
                        # Receives Lambertian footprint density; its directional
                        # fiber is constant so only each port's spatial quotient
                        # participates. This is not an internal transport fit.
                        D=spatial_design(spec.xy).double()
                        yy=p.reshape(-1,256).T
                        # Fit an ordinary linear projection. Keep negative
                        # values visible for all footprint basis diagnostics.
                        g=D.T@D
                        train=torch.linalg.solve(g+torch.eye(len(g),device=DEV,dtype=g.dtype)*1e-6,D.T@yy)
                        est=(D@train).T.reshape_as(p)
                    models.append(est)
                jface=max(range(5),key=lambda f:float(held[f].sum()))
                est=torch.cat([y.flatten() for y in models])
                val=between(est,ref)
                flux=float((est.sum()-ref.sum()).abs()/ref.sum().clamp_min(1e-18))
                results[key]={"l1":val,"negative_mass":float((-est.clamp_max(0)).sum()/ref.sum()),"energy_l1":flux}
                if key in ("A0_scalar","A2_spatial8","A4_local441"):
                    aa=models[jface]
                    pplot[f"{name}_{j}_{key}"]=aa.permute(0,2,1,3).reshape(aa.shape[0]*16,aa.shape[1]*16).float().cpu().numpy()
            r=held[jface]
            pplot[f"{name}_{j}_ref"]=r.permute(0,2,1,3).reshape(r.shape[0]*16,r.shape[1]*16).float().cpu().numpy()
            outputs.append(dict(native_object_patch=pid,native_incident_bin=51,room_face=jface,samples_per_bank=1<<17,
                                held_split=split,flux=float(ref.sum()),fits=results))
        answer[name]=outputs
    npz_write(root/"plots"/"footprint.npz",**pplot)
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--no-optics",action="store_true")
    a=p.parse_args()
    configure()
    json_write(a.root/"contracts.json",contracts())
    if not a.no_optics:
        json_write(a.root/"footprint.json",footprint(a.root))
    print("Port contracts and physical footprint finished",flush=True)
