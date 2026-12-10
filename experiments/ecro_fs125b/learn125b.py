"""Matched source modulation and physical native-E1 receiver learning."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from source125b import ASSETS,C,D114,T,PT,DEV,K,NB,Source,acquire,configure,encode,json_write,native_scalar
from block125a import INV,dictionary
from data125a import BANK,anchors,load_base,load_glossy,pt86,read,sss_labels
from fit125a import rel_l1
from model125b import SourceGain,old_head,contract_head,learned_receiver,MODEL_ROOT
from train125a import native

MODES=("B7","rank16")


def take_source(d,ids,n):
    # Original lanes have contiguous PSRC slots per patch within each emitter.
    p=PT.PSRC
    index=(torch.arange(len(d.slot)//(n*p),device=DEV)[:,None,None]*(n*p)
           +ids[None,:,None]*p+torch.arange(p,device=DEV)[None,None,:]).flatten()
    nslot=(torch.arange(len(ids),device=DEV)[None,:,None]*NB)
    inside=(d.slot[index]%NB).reshape(-1,len(ids),p)
    return Source((nslot+inside).flatten(),d.uv[index],d.power[index],d.visible[index])


@torch.no_grad()
def sss_case(split,i,m,head=None):
    d=sss_labels(split,i,m)
    path=f"g{i:05d}.npz"
    x=read(D114/"stageC"/"data"/split/path)
    h=read(BANK/split/path)
    v=C.C114.train_config(split,i)
    ctx=T.Ctx115(v["geom"],"C")
    source=[acquire(ctx,cfg) for cfg in v["lights"][:2]]
    for j,s in enumerate(source):
        assert not torch.is_grad_enabled()
        assert rel_l1(native_scalar(s,ctx.N),d["src"][j])<5e-6
    near=h["native_nearest"].reshape(ctx.N,64)
    assert np.array_equal(near[0,INV],np.arange(64))
    physical=h["native_e1"].reshape(2,2,ctx.N,64,3)[:,:,:,INV]
    d.update(records=source,e=torch.as_tensor(physical.mean(1),device=DEV),
             e3=torch.as_tensor(x["c_f2"][:2],device=DEV),
             e3w=torch.as_tensor(x["c_m"][:2]>0,device=DEV))
    if head is not None:
        from spatial125b import samples, State, FSR
        state=State(dict(g=v["geom"],l=v["lights"][0]),m)
        d["spatial"]=samples(state,head,FSR/"targets"/f"{split}_{i:05d}.npz")
    return d


@torch.no_grad()
def er_case(split,i,model,ref):
    geomrng=np.random.default_rng(1258200+i+(40000 if split=="val" else 0))
    geom=pt86.S.sample_geom(geomrng)
    ctx=pt86.Ctx(geom)
    gs,t,f=anchors(model,ctx)
    n=ctx.N
    s=[];r=[];targets=[]
    from physics125b import planar,atom
    for j in range(3):
        if j==0:
            rec=acquire(ctx,pt86.S.sample_light(geomrng,geom))
            scalar=native_scalar(rec,n)
            y=torch.einsum("noic,nic->noc",ref[gs.mat],scalar)
        else:
            # Future-source directions are independently randomized within the
            # exact incident bin. Planar ER reference does not use the fitted M.
            bn=int(geomrng.integers(64))
            uv=geomrng.uniform(.04,.96,size=4)
            uv=np.broadcast_to(uv,(n,4)).copy()
            u=torch.as_tensor(uv,device=DEV,dtype=torch.float32)
            power=torch.ones((n,3),device=DEV)
            # Keep the original spatial draw lanes for batching, with one
            # active representative sample per patch for this unit atom.
            p=PT.PSRC
            ampl=torch.zeros((n,p,3),device=DEV)
            ampl[:,0]=power
            rec=Source((torch.arange(n,device=DEV)[:,None]*64+bn).expand(-1,p).flatten(),
                       u[:,None].expand(-1,p,-1).reshape(-1,4),ampl.reshape(-1,3),
                       (ampl[:,:,0]>0).flatten())
            scalar=native_scalar(rec,n)
            z=(bn//16+uv[0,2])/4
            phi=((bn%16+uv[0,3])/16*2-1)*np.pi
            mats=model.mat_states.cpu().numpy()
            y=torch.as_tensor(planar(mats,z,phi,125881+i*100+j,256),device=DEV)[gs.mat]
        s.append(scalar)
        r.append(rec)
        targets.append(y)
    src=torch.stack(s)
    with torch.no_grad():
        u=torch.einsum("nicr,lnic->lncr",f["c"],src)
        b=torch.einsum("nocr,lncr->lnoc",f["a"],u)
        cache=__import__("data125a").G.Gen117(model,"coarse").prepare(gs)
        e=(b.flatten(1,2)[:,cache["gidx"]]*cache["gw"]).reshape(len(s),n,64,8,3).sum(3)
        e3=torch.einsum("noic,lnic->lnoc",ref[gs.mat],e)
    return dict(token=t,ca={k:f[k] for k in ("a","c")},records=r,src=src,y=torch.stack(targets),
                weights=torch.ones((n,64),device=DEV),material=gs.mat,e=e,e3=e3,
                e3w=torch.ones((len(s),n,64),device=DEV,dtype=torch.bool))


def loss(x,y,w):
    weighted=w[...,None]
    scale=(y.abs()*weighted).mean((1,2))
    scale=scale+.10*scale.mean().clamp_min(2e-6)
    return (((x-y).abs()*weighted).mean((1,2))/scale).mean()


def infer_batch(d,ix,j,parts,gains,receiver,bank,grec=True,scalar=True):
    token=d["token"][ix]
    native_={k:v[ix] for k,v in d["ca"].items()}
    s=d["src"][j,ix]
    y=d["y"][j,ix]
    w=d["weights"][ix]>0
    rho=encode(take_source(d["records"][j],ix,len(d["token"])),len(ix))
    scores={}
    for k,h in parts.items():
        if scalar:
            scores[k+"_scalar"]=contract_head(h,token,native_,s,bank)
        scores[k+"_source"]=contract_head(h,token,native_,s,bank,gains[k].apply(rho,token))
    rec=learned_receiver(receiver,token,d["e"][j,ix],bank) if grec else None
    return scores,rec,y,w


@torch.no_grad()
def validation(data,parts,gains,receiver,bank):
    errors={}
    for d in data:
        for j in range(len(d["src"])):
            for ix in torch.arange(0,len(d["token"]),5,device=DEV).split(64):
                pred,rec,y,w=infer_batch(d,ix,j,parts,gains,receiver,bank)
                r=d["e3"][j,ix]
                yr=d["e3w"][j,ix]
                preds={**{k:(v,y,w) for k,v in pred.items()},"receiver":(rec,r,yr)}
                for name,(v,target,mask) in preds.items():
                    score=errors.setdefault(name,[0.,0.])
                    score[0]+=float(((v-target).abs()*mask[...,None]).sum())
                    score[1]+=float((target.abs()*mask[...,None]).sum())
    return {k:v[0]/max(v[1],1e-15) for k,v in errors.items()}


def train(root,work,seed,steps,nt,nv):
    configure()
    start=time.perf_counter()
    torch.manual_seed(125337+seed)
    model=load_base(seed) if work=="sss" else load_glossy(seed)
    ref=torch.as_tensor(read(MODEL_ROOT/"physical"/"glossy_er.npz")["fit"],device=DEV)
    head=None
    if work=="sss":
        from spatial125b import load_heads, FSR
        head=load_heads(FSR,seed,model)["fsr9"]
    maker=lambda split,i:sss_case(split,i,model,head) if work=="sss" else er_case(split,i,model,ref)
    training=[maker("train",i) for i in range(nt)]
    held=[maker("val",i) for i in range(nv)]
    prep=time.perf_counter()-start
    parts={k:old_head(work,seed,k).eval().requires_grad_(False) for k in MODES}
    gains={k:SourceGain(parts[k].token.in_features).to(DEV) for k in parts}
    receiver=old_head(work,seed,"B7").requires_grad_(True)
    opt=torch.optim.AdamW([*receiver.parameters(),*(p for g in gains.values() for p in g.parameters())],lr=.0015)
    _,bank=dictionary(DEV)
    rng=np.random.default_rng(1255100+seed)
    traces=[]
    out=root/"training"/work/str(seed)
    for i in range(steps+1):
        if i:
            d=training[int(rng.integers(nt))]
            j=int(rng.integers(len(d["src"])))
            ix=torch.tensor(rng.choice(len(d["token"]),48,replace=False),device=DEV)
            receiver.train()
            pred,rec,y,w=infer_batch(d,ix,j,parts,gains,receiver,bank,scalar=False)
            total=sum(loss(x,y,w) for x in pred.values())+loss(rec,d["e3"][j,ix],d["e3w"][j,ix])
            if "spatial" in d:
                z=d["spatial"]
                inverse=torch.full((len(d["token"]),),-1,device=DEV,dtype=torch.long)
                inverse[ix]=torch.arange(len(ix),device=DEV)
                local=inverse[z["pid"]]
                keep=(local>=0)&z["count"][j]
                query=rec[local[keep],z["bin"][keep]][:,None]*z["scale"][keep]
                target=z["target"][j,keep,None].expand_as(query)
                total+=.25*(query-target).abs().sum()/(target.abs().sum()+1e-5)
            opt.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_([*receiver.parameters(),*(p for g in gains.values() for p in g.parameters())],3.)
            opt.step()
        if i%200==0 or i==steps:
            receiver.eval()
            trace=dict(step=i,held=validation(held,parts,gains,receiver,bank),seconds=time.perf_counter()-start)
            traces.append(trace)
            print(work,seed,i,trace["held"],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(gains={k:v.state_dict() for k,v in gains.items()},
                    receiver=receiver.state_dict(),seed=seed,steps=steps),out/"model.pt.tmp")
    (out/"model.pt.tmp").replace(out/"model.pt")
    json_write(out/"curves.json",dict(traces=traces,work=work,seed=seed,steps=steps,build_seconds=prep,
                                     n_train=nt,n_held=nv,
                                     iterations_source_and_receiver=steps))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("work",choices=("sss","er"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--train",type=int,default=16)
    p.add_argument("--val",type=int,default=4)
    a=p.parse_args()
    train(a.root,a.work,a.seed,a.steps,a.train,a.val)
