
"""Source -> learned local factors -> directional C_G -> receiver moments.

The relation rays are identical to the LR3 CAR baseline. The geometry
sparse matrix is the product of sender reconstruction and receiver moment
weights on each ray, including its native cosine quadrature. The existing
global Q/P path consumes the original encoded source and factors.
"""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from backend125 import DEV, sync
from backend124 import C,T,RP,PT,S,dr,mi,F,U,NB,K,KA
from state125 import Boundary,COUNTS,directions,fit_boundary,moment,stencil

MODES=("native","coarse","fixed","ibft2","ibft4")
LEARN=("native","fixed","ibft2","ibft4")
NZ,NP=S.NZ//2,S.NPHI//2
COARSE=NZ*NP


def gpu(x,dtype=None):
    return torch.as_tensor(np.ascontiguousarray(x),device=DEV,dtype=dtype)


def as_columns(*x):
    dr.eval(x)
    dr.sync_thread()
    return np.column_stack([np.asarray(a) for a in x])


def address(ctx,pid,a,b,w):
    t,v,n=ctx.patch_frame(pid)
    z=dr.clamp(dr.dot(w,n),0.,1.-1e-7)*NZ
    ph=dr.clamp((dr.atan2(dr.dot(w,v),dr.dot(w,t))+math.pi)/(2*math.pi),0.,1.-1e-7)*NP
    l=dr.floor(z)
    m=dr.floor(ph)
    dom=pid*COARSE+U(l)*NP+U(m)
    return dom,(dr.clamp(a,0.,1.),dr.clamp(b,0.,1.),z-l,ph-m)


def capture(ctx):
    """WL86 native ray construction with coordinates recorded before binning.

    This reproduces the native addresses, validated against the archived
    scene geometry records. Use the original incoming ray weight binned in
    the receiver patch centre frame, including for the new stencils.
    """
    n=ctx.N*K
    lane=dr.arange(U,n)
    pid=lane//K
    native=lane%K//KA
    u=[dr.gather(F,p,lane) for p in ctx.US]
    p,nn,(t,bv,norm)=ctx.patch_point(pid,u[0],u[1])
    z=ctx.dir_in_bin(native,u[2],u[3])
    w=t*z.x+bv*z.y+norm*z.z
    ok=dr.dot(w,nn)>1e-3
    ray=mi.Ray3f(p+nn*1e-4,w)
    si=ctx.scene.ray_intersect(ray,ok)
    valid=ok&si.is_valid()&(si.to_local(-w).z>1e-6)
    sid=ctx.shape_id(si)
    hit,bn=ctx.patch_bin(si,sid,-w)
    a,b=ctx.subcoord(si,hit)
    out,xy=address(ctx,hit,a,b,-w)
    rec=pid*COARSE+(native//S.NPHI//2)*NP+native%S.NPHI//2
    uv=(u[0],u[1],(F(native//S.NPHI%2)+u[2])*.5,(F(native%2)+u[3])*.5)
    h,b_,o,active=as_columns(dr.select(valid,mi.Int32(hit),mi.Int32(-1)),bn,out,valid).T.astype(np.int32)
    loc=np.flatnonzero(active).astype(np.int32)
    mesh=as_columns(si.p.x,si.p.y,si.p.z)[loc].astype(np.float32)
    return SimpleNamespace(hit=h,bn=b_,recv=np.asarray(rec).astype(np.int32),
                           rec_q=as_columns(*uv).astype(np.float32),send=o[loc],send_q=as_columns(*xy)[loc],
                           loc=loc,endpoint=mesh,ray=ray,si=si,sid=sid,valid=valid)


def source_records(ctx, cfg):
    """Original direct-source importance/visibility estimate at every point.

    Each physical flux lane is encoded with a positive test stencil.
    A separate replay to native bins exists solely for Q/P anchoring.
    """
    light=PT.Lights(cfg)
    psrc=PT.PSRC
    lane=dr.arange(U,ctx.N*psrc)
    pid=lane//psrc
    a,b=(dr.gather(F,ctx.UP[i],lane) for i in (0,1))
    p,nn,(t,bv,norm)=ctx.patch_point(pid,a,b)
    parts=[]
    for i in range(light.n):
        dl=light.pos[i]-p
        r2=dr.squared_norm(dl)
        dist=dr.sqrt(r2)
        w=dl*dr.rcp(dist)
        c=dr.dot(w,nn)
        active=(c>1e-6)&(dr.dot(-w,light.axis[i])>light.cc[i])
        ray=mi.Ray3f(p+nn*1e-4,w)
        ray.maxt=dist*(1.-1e-4)
        vis=active&~ctx.scene.ray_test(ray,active)
        e=dr.select(vis,c*dr.rcp(r2)/psrc,0.)
        d,q=address(ctx,pid,a,b,w)
        native=ctx.bin_of(dr.dot(w,t),dr.dot(w,bv),dr.dot(w,norm))
        jj,u,idx,ok=as_columns(d,pid*NB+native,lane,vis).T.astype(np.int32)
        keep=ok.astype(bool)
        parts.append((jj[keep],u[keep],as_columns(*q)[keep].astype(np.float32),
                      as_columns(e*light.rgb[i].x,e*light.rgb[i].y,e*light.rgb[i].z)[keep].astype(np.float32)))
    return tuple(np.concatenate(item,0) for item in zip(*parts))


def reference_sender(ctx,raydata,light_cfg,draws,seed):
    """Pinned one-event labels as in WL123C. Opaque lanes need one draw."""
    light=PT.Lights(light_cfg)
    loc=raydata.loc
    sid=np.asarray(raydata.sid)[loc]
    sphere=sid==S.SID_SPHERE
    r=[]
    violation=np.zeros(2)
    for i in range(2):
        result=np.zeros((len(loc),3),np.float32)
        for which,count in ((~sphere,1),(sphere,draws)):
            at=np.flatnonzero(which)
            if not len(at):
                continue
            # Batch pinned draws and keep the original forward-side validity.
            max_repeat=max(1,(1<<18)//len(at))
            labels=np.zeros((len(at),3),np.float32)
            for start in range(0,count,max_repeat):
                nr=min(max_repeat,count-start)
                idx=U(np.tile(loc[at].astype(np.uint32),nr))
                si=dr.gather(mi.SurfaceInteraction3f,raydata.si,idx)
                ray=dr.gather(mi.Ray3f,raydata.ray,idx)
                n=len(at)*nr
                sd=mi.UInt64(seed+i*1000003+start*131)
                rng=mi.PCG32(size=n,initstate=sd,initseq=dr.arange(mi.UInt64,n))
                values,_=ctx.trace112(ray,n,rng,sd,1,light,"cam",first=si,
                                      first_ok=dr.full(mi.Bool,True,n))
                rgb=as_columns(*(values[f"e1{c}"] for c in range(3))).reshape(nr,len(at),3)
                labels+=rgb.sum(0)
                violation+=[float(dr.sum(values[k])[0]) for k in ("bad_origin","bad_floor")]
            result[at]=labels/count
        r.append(result)
    return np.stack(r),violation


def csr_coo(row,col,value,n):
    coo=torch.sparse_coo_tensor(torch.stack((row,col)),value,(n,n)).coalesce()
    csr=coo.to_sparse_csr()
    return torch.sparse_csr_tensor(csr.crow_indices().int(),csr.col_indices().int(),
                                   csr.values(),size=csr.shape)


def csr_bytes(csr):
    return csr.crow_indices().nbytes+csr.col_indices().nbytes+csr.values().nbytes


def memory_tensor(t):
    return int(t.nbytes)


@dataclass
class Graph:
    mode: str
    matrix: torch.Tensor
    feature: torch.Tensor
    nearest: torch.Tensor
    sid: torch.Tensor
    recv: torch.Tensor | None
    rweight: torch.Tensor | None
    send: torch.Tensor | None
    sweight: torch.Tensor | None
    boundary_bytes: int

    @property
    def k(self):
        return COUNTS[self.mode]

    @property
    def n(self):
        return self.feature.shape[0]

    def encode(self,record,b):
        dom,native,xy,rgb=(gpu(v) for v in record)
        ids,w=stencil(self.mode,dom.long(),xy,b)
        return moment(ids,w,rgb,self.n)

    def persistent(self):
        return dict(geometry_matrix=csr_bytes(self.matrix),boundary=self.boundary_bytes,
                    generator_geometry=self.feature.nbytes+self.nearest.nbytes+self.sid.nbytes,
                    live_sender_and_receiver_rgb=self.n*6*4)


class Geometry:
    def __init__(self,context,rays):
        self.ctx=context
        self.rays=rays
        self.domains=context.N*COARSE
        self.rdom=gpu(rays.recv,torch.long)
        self.sdom=gpu(rays.send,torch.long)
        self.rq=gpu(rays.rec_q,torch.float32)
        self.sq=gpu(rays.send_q,torch.float32)
        self.loc=gpu(rays.loc,torch.long)
        w=np.tile(RP.M.ray_weights(),context.N)
        self.ww=gpu(w[rays.loc])
        local=np.zeros((len(rays.hit),8),np.float32)
        prop=context.G.PMAT
        r=rays.hit[rays.loc]
        local[rays.loc,:4]=np.eye(4,dtype=np.float32)[np.minimum(prop[r],3)]
        local[rays.loc,4:7]=rays.endpoint/3
        local[rays.loc,7]=1.
        order=torch.argsort(self.rdom,stable=True)
        assert len(order)%self.domains==0
        self.b=fit_boundary(self.rq[order].reshape(self.domains,-1,4),
                            gpu(local)[order].reshape(self.domains,-1,8))
        self.patch=torch.arange(context.N,device=DEV)

    def graph(self,mode,keep=True):
        k=COUNTS[mode]
        n=self.domains*k
        r,w=stencil(mode,self.rdom,self.rq,self.b)
        s,v=stencil(mode,self.sdom,self.sq,self.b)
        rr,ww=r[self.loc],w[self.loc]
        outer=ww[:,:,None]*v[:,None,:]*self.ww[:,None,None]
        rkey=rr[:,:,None].expand_as(outer).flatten()
        skey=s[:,None,:].expand_as(outer).flatten()
        val=outer.flatten()
        ok=val>0
        mat=csr_coo(rkey[ok],skey[ok],val[ok],n)
        # Per-node geometric context from the geometry quadrature. It is
        # independent of both the current light and the physical labels.
        mu=moment(r,w,torch.ones(len(r),device=DEV),n)
        xyz=moment(r,w,self.rq,n)/mu[:,None].clamp_min(1e-9)
        c=torch.arange(self.domains,device=DEV).repeat_interleave(k)
        pid=c//COARSE
        xy=xyz[:,2:]
        az=((c%NP)+xy[:,1])/NP*2*math.pi-math.pi
        zz=(c%COARSE//NP+xy[:,0])/NZ
        xyz=torch.cat((xyz,torch.stack((torch.cos(az),torch.sin(az),zz,mu/KA),1)),1)
        if mode.startswith("ibft"):
            normals=directions(DEV,xyz.dtype)[self.b.index[c].long()]
            cuts=self.b.threshold[c,None].float()
        else:
            normals=xyz.new_zeros((n,4))
            cuts=xyz.new_full((n,1),.5)
        node=(torch.arange(n,device=DEV)%k).float()/max(k-1,1)
        ft=torch.cat((xyz,normals,cuts,node[:,None]),1)
        ar=(zz*S.NZ).floor().long().clamp(0,S.NZ-1)
        ap=((az+math.pi)*(S.NPHI/(2*math.pi))).floor().long().clamp(0,S.NPHI-1)
        near=ar*S.NPHI+ap
        if mode=="native":
            # Exact nested address even when an incidental centroid is on a boundary.
            j=torch.arange(n,device=DEV)%4
            near=((c%COARSE//NP)*2+j//2)*S.NPHI+(c%NP)*2+j%2
        return Graph(mode,mat,ft,near,pid,rr if keep else None,ww if keep else None,
                     s if keep else None,v if keep else None,self.b.nbytes if mode.startswith("ibft") else 0)

    def resident_geometry(self):
        return int(self.ctx.N),int(self.loc.numel())


class FactorHead(nn.Module):
    """Source-independent positive factor generator anchored in native rank-16.

    The frozen token and nearby native factor establish an exact initialization
    for the native control. All arms learn the same residual parameterization.
    The native factor support, latent rank and fixed HIGH readout are shared.
    """
    def __init__(self,model):
        super().__init__()
        size=model.head_a[0].out_features
        self.hidden=nn.Sequential(nn.Linear(size+14,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.residual=nn.Linear(64,6*model.R)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self,token,orig,graph):
        x=torch.cat((token[graph.sid],graph.feature),1)
        v=torch.exp(1.25*torch.tanh(self.residual(self.hidden(x))))
        c,a=v.unflatten(1,(2,3,-1)).unbind(1)
        return c*orig["c"][graph.sid,graph.nearest],a*orig["a"][graph.sid,graph.nearest]


def contract(graph,factors,src):
    c,a=factors
    n=graph.n//(COARSE*graph.k)
    v=c.shape[-1]
    c_=c.reshape(n,-1,3,v)
    a_=a.reshape(n,-1,3,v)
    U=torch.einsum("nmcr,nmc->ncr",c_,src.reshape(n,-1,3))
    sender=torch.einsum("nmcr,ncr->nmc",a_,U).flatten(0,1)
    e=torch.sparse.mm(graph.matrix,sender)
    y=torch.einsum("nmcr,nmc->ncr",c_,e.reshape(n,-1,3))
    return sender,e,y


def native_global(model,f,gs,src):
    u=torch.einsum("nmcr,nmc->ncr",f["c"],src)
    q=torch.einsum("ncpr,ncr,n->cp",f["Q"],u,gs.area)
    return torch.einsum("ncrp,cp->ncr",f["P"],q)


def replay_source(n,rec):
    _,native,_,rgb=rec
    return torch.zeros(n*NB,3,device=DEV).index_add_(0,gpu(native,torch.long),gpu(rgb)).view(n,NB,3)
