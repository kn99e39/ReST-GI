"""Frozen CAR/FSR9 spatial shapes and a common native global-tail readout."""
import torch

from source125b import ASSETS,DEV,F,U,mi,dr,th
from backend124 import G
from render124 import Context,State,load_heads
from data125a import read

FSR=ASSETS/"results"/"fsr124"/"primary"


class SplitContext(Context):
    def lookup(self, rep, cap):
        if rep["kind"]=="sum":
            a=self.lookup(rep["event3"],cap)
            b=self.lookup(rep["global"],cap)
            return [x+y for x,y in zip(a,b)]
        return super().lookup(rep,cap)


def original(state,y,fsr=None):
    dense,_=state.baseline(y,{},include_coarse=False)
    return state.historical(y,dense,{}) if fsr is None else state.compact(fsr,y,dense,{})


def read_shapes(state,head):
    # Positivity and source-linearity follow from a frozen unit activation and
    # a per-direction geometry-only normalizer. Runtime applies it after M E1.
    p=torch.ones((state.gs.N,3,state.model.R),device=DEV)
    car=original(state,p)
    spl=original(state,p,head)
    return (car,spl),state.f["a"].sum(-1).clamp_min(1e-10)


def render_shapes(state,shapes,norm,y,kind):
    part=shapes[0 if kind=="car" else 1]
    mult=y/norm
    dense=part["T_owner"]*mult[:,None]
    child=part["coeff_owner"]*mult[state.ap,None]
    out=state.on_gpu(dense,state.uniform)
    return state.on_gpu(child,{**out,**{k:part[k] for k in
        ("kind","knots","functional","preblended","address","weight")}},"coeff")


def junction(local,global_):
    return {"kind":"sum","event3":local,"global":global_}


@torch.no_grad()
def samples(state,head,path):
    arrays=read(path)
    p,sub,bn,xy=(arrays[k] for k in ("pid","cell","bin","xy"))
    shapes,norm=read_shapes(state,head)
    n=len(p)
    cap=dict(pid=U(p.astype("uint32")),bin=U(bn.astype("uint32")),act=dr.full(mi.Bool,True,n),
             a=F(((sub%4+xy[:,0])/4).astype("float32")),b=F(((sub//4+xy[:,1])/4).astype("float32")))
    pi=torch.as_tensor(p,device=DEV,dtype=torch.long)
    bi=torch.as_tensor(bn,device=DEV,dtype=torch.long)
    # Convert the geometry-only actual compact renderer evaluations to a
    # differentiable multiplier for sparse physical spatial supervision.
    gain=torch.stack([torch.stack([th(v) for v in state.ctx.lookup(k,cap)],1)/norm[pi,bi] for k in shapes],1)
    ref=torch.as_tensor(arrays["ref"][:2,...,0,:],device=DEV)
    count=torch.as_tensor(arrays["count"][:2],device=DEV,dtype=torch.float32)
    y=(ref*count[...,None]).sum(1)/count.sum(1)[...,None].clamp_min(1)
    return dict(pid=pi,bin=bi,scale=gain,target=y,count=count.sum(1)>0)
