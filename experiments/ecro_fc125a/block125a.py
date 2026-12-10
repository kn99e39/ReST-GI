
"""Resolution-preserving 4×4 block functions for the native ECRO matrix."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
for folder in ("ecro_fsr124","ecro_ibft125","ecro86"):
    sys.path.insert(0,str(HERE.parent/folder))
from backend125 import ASSETS,DEV,configure,json_write,npz_write
from backend124 import NB,S

CAP={"B4":4,"B7":7,"smooth7":7}
NTEMPL=23

# Order the original cosine ring / azimuth lattice into physical neighbours.
# Within each group, use (low Z low phi, low Z high phi, high Z low phi, high Z high phi).
assert (NB,S.NZ,S.NPHI)==(64,4,16)
MAP=np.array([16*(2*r+a)+2*t+b for r in range(2) for t in range(8)
              for a in range(2) for b in range(2)],np.int64)
INV=np.argsort(MAP)
COORD=(0.,.25,.75,1.)


@dataclass
class Parameters:
    coeff: torch.Tensor                     # [patch, 256, 3, K], float32
    selector: torch.Tensor                  # [patch, 256], uint8
    mode: str

    @property
    def nbytes(self):
        return self.coeff.nbytes+self.selector.nbytes


def dictionary(device,dtype=torch.float32):
    """Shared bit-packed regions and their offline dense design equivalent."""
    dirs=np.asarray(S.bin_dirs(),np.float64)[MAP].reshape(16,4,3)
    out=np.repeat(dirs[:,None,:,None],16,axis=1)
    inc=np.repeat(dirs[None,:,None,:],16,axis=0)
    reflected=inc*np.array([-1,-1,1])
    dot=lambda y:(out*y).sum(-1).reshape(256,16)
    caps=[dot(reflected)>math.cos(math.radians(x)) for x in (9,19,33)]
    caps += [dot(inc)>math.cos(math.radians(x)) for x in (12,26)]
    r=np.array(COORD)
    z=r[:,None]-r[None,:]
    caps += [np.broadcast_to((np.abs(z-d)<.27).reshape(1,16),(256,16)) for d in (-.5,.5)]
    caps += [np.broadcast_to(row,(256,16)) for row in np.eye(16,dtype=bool)]
    assert len(caps)==NTEMPL
    b=np.asarray(caps,dtype=np.int32).transpose(1,0,2)
    bits=(b*(1<<np.arange(16,dtype=np.int32))).sum(-1).astype(np.uint16)
    return (torch.as_tensor(np.ascontiguousarray(bits),device=device),torch.as_tensor(b,device=device,dtype=dtype))


def basis(mode,device,dtype):
    r=torch.as_tensor(COORD,device=device,dtype=dtype)
    p,q=torch.meshgrid(r,r,indexing="ij")
    if mode=="B4":
        x=(p+q)/2
        vals=((1-x)**2,2*x*(1-x),x**2)
    else:
        x=( (1-p)**2,2*p*(1-p),p**2 )
        vals=tuple(v*t for v in x for t in (1-q,q))
    base=torch.stack(vals,-1).reshape(16,-1)
    smooth=(16*p*(1-p)*q*(1-q)).reshape(16)
    return base,smooth


def permute_native(m):
    ind=torch.as_tensor(MAP,device=m.device)
    return m[:,ind][:,:,ind].reshape(-1,16,4,16,4,3).permute(0,1,3,2,4,5).reshape(-1,256,16,3)


def to_native(b):
    ind=torch.as_tensor(INV,device=b.device)
    m=b.reshape(-1,16,16,4,4,3).permute(0,1,3,2,4,5).reshape(-1,64,64,3)
    return m[:,ind][:,:,ind]


def entries(p,tmpl):
    c=p.coeff
    w,test=basis(p.mode,c.device,c.dtype)
    v=torch.einsum("hvk,tk->hvt",c[...,:-1].flatten(0,1),w).reshape(len(c),256,3,16)
    if p.mode=="smooth7":
        h=test
    else:
        j=torch.arange(256,device=c.device)[None]
        h=tmpl[j,p.selector.long()][:,:,None]
    return (v+c[...,-1,None]*h).transpose(-1,-2)


def evaluate_entry(p,out_id,in_id,bits):
    """Scalar logical address lookup over all represented patches."""
    r,j=int(INV[out_id]),int(INV[in_id])
    block=(r//4)*16+j//4
    addr=(r%4)*4+j%4
    base,test=basis(p.mode,p.coeff.device,p.coeff.dtype)
    raw=p.coeff[:,block]
    if p.mode=="smooth7":
        f=test[addr]
    else:
        f=((bits.to(torch.int32)[block,p.selector[:,block].long()]>>addr)&1).to(raw.dtype)[:,None]
    return (raw[...,:-1]*base[addr]).sum(-1)+raw[...,-1]*f


def apply_training(c,mask,s,mode):
    """Vectorized differentiable contraction, without a full XYZ matrix.

    The smooth contribution contracts through the 4×4 source subvector.
    The mask acts on independently sampled original input addresses.
    """
    k=c.shape[-1]
    ind=torch.as_tensor(MAP,device=c.device)
    b,smooth=basis(mode,c.device,c.dtype)
    src=s[:,ind].reshape(-1,16,4,3)
    c=c.reshape(-1,16,16,3,k)
    weights=b.reshape(4,4,k-1)
    pu=torch.einsum("njqc,pqa->njcpa",src,weights)
    bq=torch.einsum("nijca,njcpa->nipc",c[...,:-1],pu)
    if mode=="smooth7":
        z=torch.einsum("pq,njqc->njpc",smooth.reshape(4,4),src)
        bq+=torch.einsum("nijc,njpc->nipc",c[...,-1],z)
    else:
        w=mask.reshape(-1,16,16,4,4)
        dz=torch.einsum("nijpq,njqc->nijpc",w,src)
        bq+=torch.einsum("nijc,nijpc->nipc",c[...,-1],dz)
    return bq.reshape(-1,64,3)[:,torch.as_tensor(INV,device=c.device)]


def native_matrix(a,c):
    return torch.einsum("nocr,nicr->noic",a,c)
