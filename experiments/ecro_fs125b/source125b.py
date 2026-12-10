"""Matched native-lane source acquisition and positive localized source tests."""
from dataclasses import dataclass
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ecro_fc125a"))
from block125a import ASSETS,DEV,NB,configure,json_write,npz_write
from backend124 import C,D114,D115,KA,T,PT,S,F,U,dr,mi

SHAPE=(7,7,3,3)
K=SHAPE[0]*SHAPE[1]*SHAPE[2]*SHAPE[3]
NATIVE_RAYS=8
assert (NB,KA,S.NZ,S.NPHI)==(64,NATIVE_RAYS,4,16)


@dataclass
class Source:
    slot: torch.Tensor
    uv: torch.Tensor
    power: torch.Tensor
    visible: torch.Tensor

    @property
    def payload_bytes(self):
        return sum(x.nbytes for x in (self.slot,self.uv,self.power,self.visible))


def th(x):
    # Dr.Jit CUDA exports its evaluated tensor through device interop.
    dr.eval(x)
    return x.torch()


def acquire(ctx,cfg):
    """One row per original spatial point and emitter, including shadow status."""
    lights=PT.Lights(cfg)
    count=PT.PSRC
    lane=dr.arange(U,ctx.N*count)
    pid=lane//count
    a,b=(dr.gather(F,ctx.UP[i],lane) for i in (0,1))
    p,nn,(t,v,n)=ctx.patch_point(pid,a,b)
    slots=[];coordinates=[];rgb=[];flags=[]
    for i in range(lights.n):
        d=lights.pos[i]-p
        d2=dr.squared_norm(d)
        dist=dr.sqrt(d2)
        w=d*dr.rcp(dist)
        cosine=dr.dot(w,nn)
        on=(cosine>1e-6)&(dr.dot(-w,lights.axis[i])>lights.cc[i])
        r=mi.Ray3f(p+nn*1e-4,w)
        r.maxt=dist*(1.-1e-4)
        vis=on&~ctx.scene.ray_test(r,on)
        z,tan,bitan=dr.dot(w,n),dr.dot(w,t),dr.dot(w,v)
        address=ctx.bin_of(tan,bitan,z)
        cz=dr.clamp(z,0.,1.-1e-7)*S.NZ
        ph=dr.clamp((dr.atan2(bitan,tan)+dr.pi)/(2*dr.pi),0.,1.-1e-7)*S.NPHI
        energy=(dr.select(vis,cosine*dr.rcp(d2),0.)/count)
        slots.append(th(pid*NB+address).to(torch.long))
        coordinates.append(torch.stack([th(q).float() for q in (a,b,cz-F(address//S.NPHI),ph-F(address%S.NPHI))],-1))
        rgb.append(torch.stack([th(energy*q).float() for q in (lights.rgb[i].x,lights.rgb[i].y,lights.rgb[i].z)],-1))
        flags.append(th(vis).bool())
    return Source(torch.cat(slots),torch.cat(coordinates).clamp(0,1),torch.cat(rgb),torch.cat(flags))


def native_scalar(src,n):
    out=torch.zeros(n*NB,3,device=src.power.device,dtype=src.power.dtype)
    return out.index_add_(0,src.slot,src.power).reshape(n,NB,3)


def features(uv,ablation="joint"):
    pos=uv
    if ablation=="space":
        pos=torch.cat((uv[:,:2],torch.ones_like(uv[:,2:])*.5),-1)
    elif ablation=="angle":
        pos=torch.cat((torch.ones_like(uv[:,:2])*.5,uv[:,2:]),-1)
    top=torch.tensor(SHAPE,device=uv.device)-1
    q=pos.clamp(0,1)*top
    i=torch.minimum(q.floor().long(),top-1)
    f=q-i
    offset=torch.arange(16,device=uv.device)[:,None]>>torch.arange(4,device=uv.device)[None,:]&1
    value=torch.where(offset.bool(),f[:,None,:],1.-f[:,None,:]).prod(-1)
    index=((i[:,None,:]+offset)*torch.tensor((63,9,3,1),device=uv.device)).sum(-1)
    return index,value


def encode(src,n,ablation="joint"):
    """Accumulate the integral against each positive test. No density recovery."""
    dest=torch.zeros(n*NB*K,3,device=src.power.device,dtype=src.power.dtype)
    for slot,uv,pwr in zip(src.slot.split(32768),src.uv.split(32768),src.power.split(32768)):
        index,value=features(uv,ablation)
        loc=(slot[:,None]*K+index).flatten()
        dest.index_add_(0,loc,(value[...,None]*pwr[:,None]).reshape(-1,3))
    return dest.reshape(n,NB,K,3)


def quadrature_xyz(device=DEV):
    return torch.cartesian_prod(*[torch.linspace(0,1,n,device=device) for n in SHAPE])
