"""Positive functional sender/receiver with a native-direction E1 restriction."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from source125b import ASSETS,DEV,NB,SHAPE
from block125a import Parameters,apply_training,dictionary
from train125a import Head,native

RINGS=4
MODEL_ROOT=ASSETS/"results"/"fc125a"/"primary"


def old_head(work,seed,mode):
    d=torch.load(MODEL_ROOT/"training"/work/str(seed)/f"{mode}.pt",map_location=DEV,weights_only=True)
    h=Head(d["dim"],mode,d["scale"]).to(DEV)
    h.load_state_dict(d["head"])
    return h


class SourceGain(nn.Module):
    """A positive rank-one response over the four coefficient axes per bin/ring."""
    def __init__(self,d):
        super().__init__()
        self.in_ = nn.Linear(d,32)
        self.direction=nn.Embedding(NB,32)
        self.out=nn.Linear(32,RINGS*sum(SHAPE))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def switches(self,token):
        z=F.silu(self.in_(token)[:,None]+self.direction.weight[None])
        g=self.out(z).reshape(len(token),NB,RINGS,sum(SHAPE)).permute(0,2,1,3)
        return g.clamp(-3,3).exp()

    def apply(self,source,token):
        a,b,c,d=self.switches(token).split(SHAPE,-1)
        beta=source.reshape(len(token),NB,*SHAPE,3)
        return torch.einsum("nrdi,nrdj,nrdk,nrdl,ndijklc->nrdc",a,b,c,d,beta)


def apply_atoms(gain,source,token):
    """Exactly commute the positive coefficients' sum through the basis tests."""
    segments=gain.switches(token).permute(0,2,1,3).flatten(0,1)
    row=segments[source.slot]
    hi=torch.tensor(SHAPE,device=token.device)-1
    p=source.uv*hi
    i=torch.minimum(p.floor().long(),hi-1)
    f=(p-i)[:,None,:]
    weight=torch.ones_like(row[...,0])
    for j,q in enumerate(row.split(SHAPE,-1)):
        coordinate=i[:,None,j:j+1].expand(-1,RINGS,-1)
        a=q.gather(-1,coordinate).squeeze(-1)
        b=q.gather(-1,coordinate+1).squeeze(-1)
        weight*=a*(1-f[:,:,j])+b*f[:,:,j]
    vals=weight[...,None]*source.power[:,None]
    out=vals.new_zeros((len(token)*NB,RINGS,3))
    return out.index_add_(0,source.slot,vals).reshape(len(token),NB,RINGS,3).transpose(1,2)

def distinct_out(x):
    # Four evaluations predict the four original 16-address output rings.
    return torch.cat([v[:,i*16:(i+1)*16] for i,v in enumerate(x)],dim=1)


def contract_head(head,t,f,s,bank,boost=None):
    if boost is None:
        return head.apply(t,f,s,bank)
    if head.mode=="rank16":
        a,c=head.factors(t,f)
        return distinct_out([native(a,c,q) for q in boost.unbind(1)])
    coef,logits=head.blocks(t)
    k=logits.argmax(-1)
    weight=bank[torch.arange(256,device=t.device),k]
    return distinct_out([apply_training(coef,weight,q,head.mode) for q in boost.unbind(1)])


def learned_receiver(head,t,e1,bank):
    return head.apply(t,{},e1,bank)


def load_trained(root,work,seed):
    d=torch.load(root/"training"/work/str(seed)/"model.pt",map_location=DEV,weights_only=True)
    parts={k:old_head(work,seed,k).eval().requires_grad_(False) for k in ("B7","rank16")}
    gains={k:SourceGain(parts[k].token.in_features).to(DEV) for k in parts}
    rec=old_head(work,seed,"B7")
    rec.load_state_dict(d["receiver"])
    for k,v in gains.items():
        v.load_state_dict(d["gains"][k])
        v.eval().requires_grad_(False)
    return parts,gains,rec.eval().requires_grad_(False)
