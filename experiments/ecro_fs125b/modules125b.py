"""Independently selectable source, sender, receiver and spatial readout."""
from dataclasses import dataclass
from pathlib import Path
import itertools

import torch
from torch import nn
from torch.nn import functional as F

from source125b import ASSETS,DEV,NB,Source,acquire,native_scalar
from block125a import dictionary
from ecro125 import native_global
from fit125a import rel_l1
from learn125b import take_source
from model125b import SourceGain,apply_atoms,distinct_out,load_trained
from render125a import communicate
from render125b import section
from spatial125b import SplitContext,original,read_shapes,render_shapes
from train125a import native

HISTORY=ASSETS/"results"/"fs125b"/"primary"


@dataclass(frozen=True)
class PathChoice:
    source: int
    sender: int
    receiver: int
    spatial: int

    def __post_init__(self):
        if any(k not in (0,1) for k in self.bits):
            raise ValueError("Each module choice must be 0 or 1")

    @property
    def bits(self):
        return self.source,self.sender,self.receiver,self.spatial

    @property
    def pair(self):
        return self.source,self.sender

    @property
    def code(self):
        return "".join(map(str,self.bits))

    @classmethod
    def parse(cls,code):
        if len(code)!=4 or set(code)-{"0","1"}:
            raise ValueError(f"Expected source/sender/receiver/spatial bits: {code}")
        return cls(*map(int,code))


def cube(spatial=True):
    return tuple(PathChoice(*x,y) for x in itertools.product((0,1),repeat=3)
                 for y in ((0,1) if spatial else (0,)))


TRAIN={"sss":tuple(map(PathChoice.parse,("0000","0111","1011","1101","1110","1111"))),
       "er":tuple(map(PathChoice.parse,("0000","0110","1010","1100","1110")))}
HISTORICAL={"0000":"A","0001":"B","0100":"C","0110":"D","0111":"E","1110":"F","1111":"G"}


class DirectionScale(nn.Module):
    """Equal geometry-only calibration for native and block operator families."""
    def __init__(self,dim):
        super().__init__()
        self.token=nn.Linear(dim,24)
        self.direction=nn.Embedding(NB,24)
        self.out=nn.Linear(24,3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,t):
        h=F.silu(self.token(t)[:,None,:]+self.direction.weight[None,:,:])
        return self.out(h).clamp(-2,2).exp()


def params(root,scene,seed,paths):
    heads,gains,receiver=load_trained(HISTORY,scene,seed)
    tdim=heads["B7"].token.in_features
    pairs={}
    rec={}
    for p in paths:
        key="".join(map(str,p.pair))
        if key not in pairs:
            d=torch.load(root/"training"/scene/str(seed)/f"tx_{key}.pt",map_location=DEV,weights_only=True)
            scale=DirectionScale(tdim).to(DEV)
            scale.load_state_dict(d["scale"])
            gain=None
            if d["gain"] is not None:
                gain=SourceGain(tdim).to(DEV)
                gain.load_state_dict(d["gain"])
                gain.eval()
            pairs[key]=(scale.eval(),gain)
        d=torch.load(root/"training"/scene/str(seed)/f"rx_{p.code}.pt",map_location=DEV,weights_only=True)
        scale=DirectionScale(tdim).to(DEV)
        scale.load_state_dict(d["scale"])
        rec[p.code]=scale.eval()
    return pairs,rec


class Modules:
    """Geometry-owned base state and light-owned Bq/E1 caches."""
    def __init__(self,state,heads,gains,receiver,kernel,paths,calibration=None,sparse=False):
        self.state=state
        self.kernel=kernel
        self.token=state.token
        self.receiver=receiver.compact(self.token) if any(p.receiver for p in paths) else None
        self.sender=heads["B7"].compact(self.token) if any(p.sender for p in paths) else None
        self.gain={0:gains["rank16"],1:gains["B7"]}
        self.bits,_=dictionary(DEV)
        self.calibration=calibration
        self.sparse=sparse
        self.light=None
        self.reset()

    def reset(self):
        self.source=None
        self.scalar=None
        self.global_=None
        self.cached={}
        self.recv={}
        self.atom_ranges=None

    def set_light(self,cfg=None,records=None,scalar=None):
        self.reset()
        self.light=cfg
        self.source=records if records is not None else acquire(self.state.ctx,cfg)
        self.scalar=native_scalar(self.source,self.state.gs.N) if scalar is None else scalar
        s=self.state
        self.global_=native_global(s.model,s.f,s.gs,self.scalar)
        if self.sparse:
            order=torch.argsort(self.source.slot)
            result=self.source
            self.source=Source(result.slot[order],result.uv[order],result.power[order],result.visible[order])
            bounds=torch.arange(0,s.gs.N,96,device=DEV)*NB
            self.atom_ranges=torch.searchsorted(self.source.slot,bounds).cpu().tolist()+[len(result.slot)]

    def project(self,source,bq,tx):
        if tx:
            return self.kernel.apply(bq,self.bits,source)
        return native(*bq,source)

    def tx(self,p):
        pair=p.pair
        if pair in self.cached:
            return self.cached[pair]
        s=self.state
        f=s.f
        key="".join(map(str,pair))
        scale,gain=self.calibration[0][key] if self.calibration is not None else (None,self.gain[p.sender])
        if not p.source:
            bq=self.project(self.scalar,self.sender if p.sender else (f["a"],f["c"]),p.sender)
        else:
            rows=[]
            for j,ids in enumerate(torch.arange(s.gs.N,device=DEV).split(96)):
                if self.sparse:
                    a,b=self.atom_ranges[j:j+2]
                    sl=slice(a,b)
                    lane=Source(self.source.slot[sl]-j*96*NB,self.source.uv[sl],self.source.power[sl],self.source.visible[sl])
                else:
                    lane=take_source(self.source,ids,s.gs.N)
                src=apply_atoms(gain,lane,self.token[ids])
                sliced=section(self.sender,ids) if p.sender else (f["a"][ids],f["c"][ids])
                rows.append(distinct_out([self.project(x,sliced,p.sender) for x in src.unbind(1)]))
            bq=torch.cat(rows)
        if scale is not None:
            bq=bq*scale(self.token)
        e=communicate(s.gs,s.cache,bq)
        self.cached[pair]=(bq,e)
        return bq,e

    def local(self,p):
        key=p.code if self.calibration is not None else p.bits[:3]
        if key in self.recv:
            return self.recv[key]
        _,e=self.tx(p)
        value=self.kernel.apply(self.receiver,self.bits,e) if p.receiver else torch.einsum("nmcr,nmc->ncr",self.state.f["c"],e)
        self.recv[key]=value
        return value

    def scale_rx(self,p):
        return None if self.calibration is None else self.calibration[1][p.code](self.token)

    def sss_reps(self,paths,fsr,global_=None):
        s=self.state
        s.ctx.__class__=SplitContext
        if global_ is None:
            global_=original(s,self.global_)
        choices={}
        shapes,norm=None,None
        if any(p.receiver for p in paths):
            if not hasattr(s,"ablation_shapes"):
                s.ablation_shapes=read_shapes(s,fsr)
            shapes,norm=s.ablation_shapes
        for p in paths:
            y=self.local(p)
            scale=self.scale_rx(p)
            if not p.receiver:
                table=original(s,y,fsr if p.spatial else None)
                if scale is not None:
                    # Preserve the latent native spatial response and only apply
                    # the matched calibration to the final event-3 radiance.
                    table=scale_table(s,table,scale)
            else:
                if scale is not None:
                    y=y*scale
                table=render_shapes(s,shapes,norm,y,"fsr" if p.spatial else "car")
            choices[p.code]=table
        return choices,global_

    def coarse_reps(self,paths):
        s=self.state
        a=s.f["a"]
        global_=torch.einsum("ndcr,ncr->ndc",a,self.global_)
        choices={}
        for p in paths:
            if p.spatial:
                raise ValueError("This fixture has no compatible CAR/FSR9 support")
            y=self.local(p)
            if not p.receiver:
                y=torch.einsum("ndcr,ncr->ndc",a,y)
            scale=self.scale_rx(p)
            choices[p.code]=y if scale is None else y*scale
        return choices,global_


def scale_table(s,table,scale):
    dense=table["T_owner"]*scale[:,None]
    child=table["coeff_owner"]*scale[s.ap,None]
    rep=s.on_gpu(dense,s.uniform)
    return s.on_gpu(child,{**rep,**{k:table[k] for k in
        ("kind","knots","functional","preblended","address","weight")}},"coeff")
