"""Train matched geometry-only senders on physical 64-address actions."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from block125a import CAP, DEV, MAP, NTEMPL, Parameters, S, apply_training, configure, dictionary, json_write
from data125a import anchors, load_base, load_glossy, pt86, read, sss_labels

ARMS=("rank16","B4","B7","smooth7")


def coordinates():
    q=torch.as_tensor(np.asarray(S.bin_dirs())[MAP].reshape(16,4,3).mean(1),device=DEV)
    q=F.normalize(q.float(),dim=-1)
    a=q[:,None].expand(-1,16,-1)
    b=q[None].expand(16,-1,-1)
    rev=b*torch.tensor([-1.,-1.,1.],device=DEV)
    return torch.cat((a,b,(a*b).sum(-1,keepdim=True),(a*rev).sum(-1,keepdim=True)),dim=-1).reshape(256,8)


class Head(nn.Module):
    def __init__(self,dim,mode,scale):
        super().__init__()
        self.mode=mode
        self.token=nn.Linear(dim,32)
        self.hidden=nn.Linear(32,32)
        self.register_buffer("scale",torch.tensor(float(scale)))
        if mode=="rank16":
            self.output=nn.Linear(32,2*64*3*16)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        else:
            self.register_buffer("coords",coordinates())
            self.direction=nn.Linear(8,32)
            self.output=nn.Linear(32,CAP[mode]*3+(NTEMPL if mode!="smooth7" else 0))
            nn.init.normal_(self.output.weight,std=.025)
            nn.init.zeros_(self.output.bias)
            with torch.no_grad():
                self.output.bias[:CAP[mode]*3].view(3,-1)[:,-1]=-.9

    def factors(self,t,ca):
        add=self.output(F.silu(self.hidden(F.silu(self.token(t))))).view(-1,2,64,3,16)
        z=torch.exp(add.clamp(-7,7))
        return ca["a"]*z[:,0],ca["c"]*z[:,1]

    def blocks(self,t):
        result=self.output(F.silu(self.hidden(F.silu(self.token(t)[:,None]+self.direction(self.coords)))))
        k=3*CAP[self.mode]
        coeff=F.softplus(result[...,:k].reshape(-1,256,3,CAP[self.mode]))*self.scale
        return coeff,result[...,k:]

    def compact(self,t,chunk=96):
        coefficients=[];selectors=[]
        for frag in t.split(chunk):
            coef,logits=self.blocks(frag)
            sel=(torch.zeros(coef.shape[:2],device=coef.device,dtype=torch.uint8)
                 if self.mode=="smooth7" else logits.argmax(-1).to(torch.uint8))
            coefficients.append(coef)
            selectors.append(sel)
        return Parameters(torch.cat(coefficients),torch.cat(selectors),self.mode)

    def apply(self,t,ca,src,bank):
        if self.mode=="rank16":
            a,c=self.factors(t,ca)
            return native(a,c,src)
        coef,logits=self.blocks(t)
        mask=None
        if self.mode!="smooth7":
            sel=logits.argmax(-1)
            if self.training:
                probs=logits.softmax(-1)
                ids=F.one_hot(sel,NTEMPL).to(coef.dtype)+probs-probs.detach()
                mask=torch.einsum("nbd,bdi->nbi",ids,bank)
            else:
                mask=bank[torch.arange(256,device=t.device),sel]
        return apply_training(coef,mask,src,self.mode)


def native(a,c,src):
    u=torch.einsum("nicr,nic->ncr",c,src)
    return torch.einsum("nocr,ncr->noc",a,u)


def model_for(work,seed):
    return load_base(seed) if work=="sss" else load_glossy(seed)


@torch.no_grad()
def er_data(model,split,count,ref):
    rng=np.random.default_rng(1255120 if split=="train" else 1257610)
    for index in range(count):
        geom=pt86.S.sample_geom(rng)
        ctx=pt86.Ctx(geom)
        gs,t,ca=anchors(model,ctx)
        material=gs.mat
        src=[torch.as_tensor(ctx.source(pt86.Lights(pt86.S.sample_light(rng,geom))),device=DEV) for _ in range(2)]
        for k in range(2):
            addr=torch.as_tensor(rng.integers(64,size=gs.N),device=DEV)
            x=F.one_hot(addr,64).float()
            if k:
                x=(x+x.roll(1,-1)+x.roll(16,-1))/3
            src.append(x[:,:,None].expand(-1,-1,3))
        x=torch.stack(src)
        y=torch.einsum("noic,lnic->lnoc",ref[material],x)
        yield dict(token=t,src=x,ca={k:ca[k] for k in ("a","c")},y=y,
                   weights=torch.ones(gs.N,64,device=DEV),material=material,case=f"{split}/{index}")


def batch_items(d,ix,j):
    return (d["token"][ix],{k:v[ix] for k,v in d["ca"].items()},d["src"][j,ix],
            d["y"][j,ix],d["weights"][ix])


def training_loss(pred,y,w):
    importance=(w>0).float()
    # Normalize per illuminated patch. The common floor stabilizes dark patches.
    energy=(y.abs()*importance[...,None]).mean((1,2))
    norm=energy+.06*energy.mean().clamp_min(1e-6)
    return (((pred-y).abs()*importance[...,None]).mean((1,2))/norm).mean()


@torch.no_grad()
def validate(data,heads,bank):
    nums={k:torch.zeros(2,device=DEV) for k in ("historical",*heads)}
    den=torch.zeros(2,device=DEV)
    for d in data:
        for j in range(len(d["src"])):
            for ix in torch.arange(len(d["token"]),device=DEV).split(96):
                t,ca,s,y,w=batch_items(d,ix,j)
                p={"historical":native(ca["a"],ca["c"],s)}
                p.update({k:h.apply(t,ca,s,bank) for k,h in heads.items()})
                for spec,sel in enumerate((d["material"][ix]!=2,d["material"][ix]==2)):
                    weights=(w[sel]>0)[...,None]
                    den[spec]+=(y[sel].abs()*weights).sum()
                    for k,pred in p.items():
                        nums[k][spec]+=((pred[sel]-y[sel]).abs()*weights).sum()
    return {k:dict(pooled=float(x.sum()/den.sum().clamp_min(1e-18)),
                   mat2=float(x[1]/den[1].clamp_min(1e-18)),other=float(x[0]/den[0].clamp_min(1e-18)))
            for k,x in nums.items()}


def load_heads(root,work,seed):
    output={}
    for mode in ARMS:
        path=root/"training"/work/str(seed)/f"{mode}.pt"
        d=torch.load(path,map_location=DEV,weights_only=True)
        h=Head(d["dim"],mode,d["scale"]).to(DEV)
        h.load_state_dict(d["head"])
        output[mode]=h.eval()
    return output


def train(root,work,seed,n_train,n_val,steps,interval):
    start=time.perf_counter()
    m=model_for(work,seed)
    if work=="sss":
        train_data=[sss_labels("train",i,m) for i in range(n_train)]
        held=list(sss_labels("val",i,m) for i in range(n_val))
    else:
        z=read(root/"physical"/"glossy_er.npz")
        data=lambda mode:torch.as_tensor(z[mode],device=DEV)
        train_data=list(er_data(m,"train",n_train,data("fit")))
        held=list(er_data(m,"val",n_val,(data("held0")+data("held1"))*.5))
    _,bank=dictionary(DEV)
    first=train_data[0]
    dim=first["token"].shape[1]
    aa,cc=first["ca"]["a"],first["ca"]["c"]
    scale=(float((aa.mean(1)*cc.mean(1)).sum(-1).mean()) if work=="sss"
           else float(torch.as_tensor(z["fit"]).mean()))
    torch.manual_seed(125190+seed)
    heads={k:Head(dim,k,scale).to(DEV) for k in ARMS}
    opt={k:torch.optim.AdamW(h.parameters(),lr=.002,weight_decay=1e-5) for k,h in heads.items()}
    prep=time.perf_counter()-start
    rng=np.random.default_rng(125877+seed)
    records=[]
    out=root/"training"/work/str(seed)
    best={k:float("inf") for k in ARMS}
    for i in range(steps+1):
        if i:
            d=train_data[int(rng.integers(len(train_data)))]
            ix=torch.as_tensor(rng.choice(len(d["token"]),64,replace=False),device=DEV)
            t,ca,x,y,w=batch_items(d,ix,int(rng.integers(len(d["src"]))))
            for k,h in heads.items():
                p=h.apply(t,ca,x,bank)
                opt[k].zero_grad(set_to_none=True)
                loss=training_loss(p,y,w)
                loss.backward()
                nn.utils.clip_grad_norm_(h.parameters(),5)
                opt[k].step()
                opt[k].param_groups[0]["lr"]=.002*(.25+.75*(1+math.cos(math.pi*i/steps))/2)
        if i%interval==0 or i==steps:
            for h in heads.values():
                h.eval()
            metrics=validate(held,heads,bank)
            train_metrics=validate(train_data[:min(len(train_data),4)],heads,bank)
            records.append(dict(step=i,held=metrics,train_subset=train_metrics,seconds=time.perf_counter()-start))
            for k,h in heads.items():
                if metrics[k]["pooled"]<best[k] and i>0:
                    best[k]=metrics[k]["pooled"]
                    out.mkdir(parents=True,exist_ok=True)
                    tmp=out/f"{k}.pt.tmp"
                    torch.save(dict(dim=dim,scale=scale,head=h.state_dict(),step=i,seed=seed,work=work),tmp)
                    tmp.replace(out/f"{k}.pt")
                h.train()
            json_write(out/"curves.json",dict(prep_seconds=prep,traces=records,best=best if i else None,
                train_geometries=n_train,val_geometries=n_val,parameters={k:sum(p.numel() for p in h.parameters())
                for k,h in heads.items()}))
            print(work,seed,i,{k:round(v["pooled"],4) for k,v in metrics.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("work",choices=("sss","er"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--train",type=int,default=32)
    p.add_argument("--val",type=int,default=8)
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--interval",type=int,default=200)
    a=p.parse_args()
    configure()
    train(a.out,a.work,a.seed,a.train,a.val,a.steps,a.interval)
