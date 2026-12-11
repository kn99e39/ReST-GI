"""Geometry-independent expansion bases on the native patch footprint."""
import math
from dataclasses import dataclass
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
for label in ("ecro_fc125a","ecro_fs125b"):
    sys.path.insert(0,str(HERE.parent/label))
from source125b import ASSETS,DEV,NB,KA,configure,json_write,npz_write

FP=torch.float32
assert (NB,KA)==(64,8)


@dataclass(frozen=True)
class Basis:
    kind: str
    degree: int=0
    xy: int=0
    angle: int=0

    @property
    def size(self):
        if self.kind=="scalar":
            return 64
        if self.kind=="spatial":
            return self.xy**2
        if self.kind=="local":
            return self.xy**2*self.angle**2*64
        return (self.xy**2 if self.xy else 1)*(self.degree+1)**2

    @property
    def per_bin(self):
        return self.size//64 if self.kind=="local" else self.size


BASES={
    "A0_scalar":Basis("scalar"),
    "A1_SH7":Basis("sh",degree=7),
    "A2_spatial8":Basis("spatial",xy=8),
    "A3_xy2_SH3":Basis("sh",degree=3,xy=2),
    "A3_xy3_SH5":Basis("sh",degree=5,xy=3),
    "A4_local81":Basis("local",xy=3,angle=3),
    "A4_local441":Basis("local",xy=3,angle=7),
}


def angles(q):
    """True patch-frame cosine and periodic azimuth, without horizon clamping."""
    return q[...,2].clamp(-1,1),q[...,3]*2*math.pi-math.pi


def harmonic(z,phi,degree):
    """Orthonormal real full-sphere Y_lm. Projection builds a sampled Gram."""
    p0=torch.ones_like(z)
    u=(1-z.square()).clamp_min(0).sqrt()
    value={}
    for m in range(degree+1):
        if m:
            p0=-(2*m-1)*u*p0
        rows=[p0]
        if m<degree:
            rows.append((2*m+1)*z*p0)
        for n in range(m+2,degree+1):
            rows.append(((2*n-1)*z*rows[-1]-(n+m-1)*rows[-2])/(n-m))
        for k,p in enumerate(rows):
            n=k+m
            c=math.sqrt((2*n+1)/(4*math.pi)*math.factorial(n-m)/math.factorial(n+m))
            if m:
                q=math.sqrt(2)*c*p
                value[n,m]=q*torch.cos(m*phi)
                value[n,-m]=q*torch.sin(m*phi)
            else:
                value[n,m]=c*p
    return torch.stack([value[n,m] for n in range(degree+1) for m in range(-n,n+1)],-1)


def stencil(x,sizes):
    hi=torch.as_tensor(sizes,device=x.device)-1
    q=x.clamp(0,1)*hi
    i=torch.minimum(q.floor().long(),hi-1)
    frac=q-i
    m=len(sizes)
    off=(torch.arange(1<<m,device=x.device)[:,None]>>torch.arange(m,device=x.device)[None,:])&1
    w=torch.where(off.bool(),frac[...,None,:],1-frac[...,None,:]).prod(-1)
    stride=[math.prod(sizes[k+1:]) for k in range(m)]
    ix=((i[...,None,:]+off)*torch.tensor(stride,device=x.device)).sum(-1)
    return ix,w


def local_stencil(q,bn,basis):
    n=basis.xy
    k=basis.angle
    r=bn//16
    p=bn%16
    z=q[...,2]
    # The canonical first native address includes true-front rays below its
    # parent-frame horizon. The continuous port gives them separate support.
    z0=torch.where(z<0,(z+1)*.5,.5+2*z)
    zz=torch.where(r==0,z0,4*z-r)
    pp=16*q[...,3]-p
    x=torch.stack((q[...,0],q[...,1],zz,pp),-1)
    return stencil(x,(n,n,k,k))


def dense(q,bn,basis):
    if basis.kind=="scalar":
        return torch.nn.functional.one_hot(bn,64).to(q.dtype)
    if basis.kind=="local":
        ix,w=local_stencil(q,bn,basis)
        return w.new_zeros((*bn.shape,basis.per_bin)).scatter_add_(-1,ix,w)
    if basis.xy:
        ix,w=stencil(q[...,:2],(basis.xy,basis.xy))
        h=w.new_zeros((*bn.shape,basis.xy**2)).scatter_add_(-1,ix,w)
        if basis.kind=="spatial":
            return h
    z,p=angles(q)
    y=harmonic(z,p,basis.degree)
    return (h[...,None]*y[...,None,:]).flatten(-2) if basis.xy else y


def evaluate(q,bn,co,basis):
    if basis.kind=="scalar":
        return co[bn]
    if basis.kind=="local":
        ix,w=local_stencil(q,bn,basis)
        return (co[bn[...,None],ix]*w[...,None]).sum(-2)
    return dense(q,bn,basis)@co


def scalar_projection(q,bn,y,w):
    num=y.new_zeros((64,3)).index_add_(0,bn,y*w[:,None])
    mass=w.new_zeros(64).index_add_(0,bn,w)
    return num/mass.clamp_min(1e-12)[:,None]


def solve(x,weight,target,ridge=5e-5):
    """Sampled and normalized Gram expansion in the declared measure."""
    X=x*weight.sqrt()[...,None]
    Q=target*weight.sqrt()[...,None]
    gram=X.transpose(-1,-2)@X
    rhs=X.transpose(-1,-2)@Q
    diag=gram.diagonal(dim1=-2,dim2=-1)
    norm=diag.clamp_min(diag.amax(-1,keepdim=True).clamp_min(1e-15)*1e-7).sqrt()
    H=gram/norm[...,None,:]/norm[...,:,None]
    penalty=torch.eye(H.shape[-1],device=X.device,dtype=X.dtype)*ridge
    solved=torch.linalg.solve_ex(H+penalty,rhs/norm[...,None]).result/norm[...,None]
    return solved,diag


def positive_fit(b,y,w,steps=48):
    """Fit positive endpoint amplitudes in an oracle; runtime evaluation is linear."""
    bt=(b*w[...,None]).transpose(-1,-2)
    gram=bt@b
    rhs=bt@y
    diag=gram.diagonal(dim1=-2,dim2=-1)
    alpha=diag.amax(-1,keepdim=True).clamp_min(1e-9)*.002
    mass=bt.sum(-1)
    # Anchor sparse/empty supports to their physical bin mean.
    mean=(w[...,None]*y).sum(-2)/w.sum(-1,keepdim=True).clamp_min(1e-12)
    rhs=rhs+alpha[...,None]*mean[:,None,:]
    diag.add_(alpha)
    lip=gram.sum(-1).amax(-1).clamp_min(1e-9)
    gram=gram/lip[:,None,None]
    rhs=rhs/lip[:,None,None]
    old=mean[:,None,:].expand(-1,gram.shape[-1],-1).contiguous()
    v=old
    t=1.
    for _ in range(steps):
        x=(v-gram@v+rhs).clamp_min(0)
        tt=(1+(1+4*t*t)**.5)*.5
        v=x+(t-1)/tt*(x-old)
        old=x
        t=tt
    return old,mass

def fit(q,bn,y,w,basis,detail=False):
    if basis.kind=="scalar":
        return scalar_projection(q,bn,y,w),{}
    if basis.kind=="local":
        # Registered samples are laid out in 64 equal-length blocks.
        block=bn.reshape(64,-1)
        assert torch.equal(block[:,0],torch.arange(64,device=bn.device))
        L=basis.per_bin
        coef=[]
        meta=[]
        for i in range(0,64,8):
            j=slice(i,i+8)
            bq=q.reshape(64,-1,4)[j]
            bx=dense(bq,block[j],basis)
            bw=w.reshape(64,-1)[j]
            t=y.reshape(64,-1,3)[j]
            v,diag=positive_fit(bx,t,bw)
            coef.append(v)
            meta.append((diag<=diag.amax(-1,keepdim=True)*1e-6).float().mean())
        return torch.cat(coef),{"unobserved_coefficient_fraction":float(torch.stack(meta).mean())}
    X=dense(q,bn,basis)
    measure=w
    dc=(y*w[:,None]).sum(0)/w.sum().clamp_min(1e-12)
    v,d=solve(X,measure,y-dc,ridge=5e-5)
    if basis.kind=="spatial":
        v=v+dc
    else:
        v[::(basis.degree+1)**2]+=dc*math.sqrt(4*math.pi)
    if not detail:
        return v,{}
    positive=measure>0
    H=X[positive].T@X[positive]
    spectrum=torch.linalg.eigvalsh(H).clamp_min(0)
    return v,dict(gram_effective_rank=int((spectrum>spectrum[-1]*1e-5).sum()),
                  gram_condition_at_cut=float(spectrum[-1]/spectrum[spectrum>spectrum[-1]*1e-5][0]))
