"""Matched staged refits. Every receiver trains on its own sender's native E1."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from source125b import ASSETS,DEV,NB,T,PT,F,U,mi,dr,configure,encode,json_write,th
from backend124 import C,D114,G
from block125a import dictionary
from data125a import anchors,load_base,load_glossy,pt86,read
from gpu125a import Kernel
from learn125b import er_case,loss,sss_case,take_source
from model125b import MODEL_ROOT,SourceGain,apply_atoms,contract_head,distinct_out,load_trained
from modules125b import DirectionScale,HISTORY,TRAIN
from render124 import State
from spatial125b import FSR,load_heads,original,samples
from train125a import native


def relation(hit,dbin,rw):
    hit=torch.as_tensor(hit,device=DEV,dtype=torch.long).reshape(-1,512)
    dbin=torch.as_tensor(dbin,device=DEV,dtype=torch.long).reshape_as(hit)
    return (hit.clamp_min(0)*NB+dbin).flatten(),(rw[None,:]*(hit>=0)).reshape(-1,1)


def fixtures(scene,m,split,n):
    data=[]
    if scene=="er":
        r=torch.as_tensor(read(MODEL_ROOT/"physical"/"glossy_er.npz")["fit"],device=DEV)
    for i in range(n):
        if scene=="sss":
            d=sss_case(split,i,m)
            z=read(D114/"stageC"/"data"/split/f"g{i:05d}.npz")
            d["gidx"],d["gw"]=relation(z["hit"],z["dbin"],m.rw)
            d["fixture"]=C.C114.train_config(split,i)
            d["spatial_path"]=FSR/"targets"/f"{split}_{i:05d}.npz"
        else:
            d=er_case(split,i,m,r)
            rgen=np.random.default_rng(1258200+i+(40000 if split=="val" else 0))
            c=pt86.Ctx(pt86.S.sample_geom(rgen))
            hit,dbin,_=c.state_rays()
            d["gidx"],d["gw"]=relation(hit,dbin,m.rw)
        data.append(d)
    return data


def tx_predict(d,j,ix,pair,heads,gain,scale,bank):
    t=d["token"][ix]
    a,c=(d["ca"][k][ix] for k in ("a","c"))
    x=d["src"][j,ix]
    if not pair[0]:
        out=contract_head(heads["B7"],t,{},x,bank) if pair[1] else native(a,c,x)
    else:
        src=take_source(d["records"][j],ix,len(d["token"]))
        z=gain.apply(encode(src,len(t)),t)
        out=contract_head(heads["B7"],t,{},x,bank,z) if pair[1] else distinct_out([native(a,c,s) for s in z.unbind(1)])
    return out*scale(t)


def batches(data,steps,key,seed):
    r=np.random.default_rng(key+seed)
    for _ in range(steps):
        d=data[int(r.integers(len(data)))]
        j=int(r.integers(len(d["src"])))
        ix=torch.as_tensor(r.choice(len(d["token"]),48,False),device=DEV)
        yield d,j,ix


def candidates(data):
    for d in data:
        for j in range(len(d["src"])):
            for ix in torch.arange(0,len(d["token"]),7,device=DEV).split(64):
                yield d,j,ix


@torch.no_grad()
def tx_valid(data,pair,heads,gain,scale,bank):
    a=b=0.
    for d,j,ix in candidates(data):
        y=tx_predict(d,j,ix,pair,heads,gain,scale,bank)
        w=(d["weights"][ix]>0)[...,None]
        r=d["y"][j,ix]
        a+=float(((y-r).abs()*w).sum())
        b+=float((r.abs()*w).sum())
    return a/max(b,1e-18)


def store(file,obj):
    t=file.with_suffix(".tmp")
    torch.save(obj,t)
    t.replace(file)


def tx_train(path,data,held,pair,heads,bank,steps,seed):
    torch.manual_seed(125608+seed)
    width=data[0]["token"].shape[1]
    scale=DirectionScale(width).to(DEV)
    gain=SourceGain(width).to(DEV) if pair[0] else None
    opts=list(scale.parameters())+(list(gain.parameters()) if gain is not None else [])
    opt=torch.optim.AdamW(opts,lr=.001,weight_decay=1e-5)
    trace=[tx_valid(held,pair,heads,gain,scale,bank)]
    for i,(d,j,ix) in enumerate(batches(data,steps,125615,seed),1):
        y=tx_predict(d,j,ix,pair,heads,gain,scale,bank)
        err=loss(y,d["y"][j,ix],d["weights"][ix]>0)
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(opts,3.)
        opt.step()
        if i in (steps//2,steps):
            trace.append(tx_valid(held,pair,heads,gain,scale,bank))
    key="".join(map(str,pair))
    store(path/f"tx_{key}.pt",dict(scale=scale.state_dict(),gain=gain.state_dict() if gain else None,
                                  held=trace,steps=steps))
    print("Matched sender",key,seed,trace,flush=True)
    return scale.eval(),gain


@torch.no_grad()
def query_native(state,local,path,choices,fsr):
    a=read(path)
    n=len(a["pid"])
    p,sub,bn,xy=(a[k] for k in ("pid","cell","bin","xy"))
    cap=dict(pid=U(p.astype("uint32")),bin=U(bn.astype("uint32")),act=dr.full(mi.Bool,True,n),
             a=F(((sub%4+xy[:,0])/4).astype("float32")),b=F(((sub//4+xy[:,1])/4).astype("float32")))
    out={}
    for key,mode in choices:
        out[key]=torch.stack([torch.stack([th(q) for q in state.ctx.lookup(original(state,y,fsr if mode else None),cap)],1)
                              for y in local[key]])
    return out


@torch.no_grad()
def delivery(data,scene,m,heads,rx,fsr,selected,cache,kernel,bits):
    for d in data:
        token=d["token"]
        n=len(token)
        native_f=d["ca"]
        req={p.pair for p in selected}
        b7=heads["B7"].compact(token)
        b7rx=rx.compact(token)
        references={}
        for pair in req:
            scale,gain=cache[pair]
            b=[]
            for j,x in enumerate(d["src"]):
                if not pair[0]:
                    z=kernel.apply(b7,bits,x) if pair[1] else native(native_f["a"],native_f["c"],x)
                else:
                    from render125b import section
                    z0=[]
                    for ix in torch.arange(n,device=DEV).split(96):
                        src=take_source(d["records"][j],ix,n)
                        q=apply_atoms(gain,src,token[ix])
                        if pair[1]:
                            p=section(b7,ix)
                            zz=distinct_out([kernel.apply(p,bits,v) for v in q.unbind(1)])
                        else:
                            a,c=(native_f[k][ix] for k in ("a","c"))
                            zz=distinct_out([native(a,c,v) for v in q.unbind(1)])
                        z0.append(zz)
                    z=torch.cat(z0)
                b.append(z*scale(token))
            es=[(z.reshape(-1,3)[d["gidx"]]*d["gw"]).reshape(n,64,8,3).sum(2) for z in b]
            references[pair]=torch.stack(es)
        local={}
        coarse={}
        for p in selected:
            e=references[p.pair]
            if p.receiver:
                result=torch.stack([kernel.apply(b7rx,bits,x) for x in e])
                coarse[p.code]=result
            else:
                result=torch.einsum("nmcr,lnmc->lncr",native_f["c"],e)
                coarse[p.code]=torch.einsum("nmcr,lncr->lnmc",native_f["a"],result)
            local[p.code]=result
        d["coarse"]=coarse
        if scene=="sss":
            v=d["fixture"]
            s=State(dict(g=v["geom"],l=v["lights"][0]),m)
            d["spatial"]=samples(s,fsr,d["spatial_path"])
            q=d["spatial"]
            z={p.code:coarse[p.code][:,q["pid"],q["bin"]]*q["scale"][None,:,p.spatial,:]
               for p in selected if p.receiver}
            z.update(query_native(s,local,d["spatial_path"],[(p.code,p.spatial) for p in selected if not p.receiver],fsr))
            d["query"]=z
            del s


def rx_valid(data,key,scale):
    with torch.no_grad():
        a=b=c=e=0.
        for d,j,ix in candidates(data):
            y=d["coarse"][key][j,ix]*scale(d["token"][ix])
            r=d["e3"][j,ix]
            w=d["e3w"][j,ix][...,None]
            a+=float(((y-r).abs()*w).sum())
            b+=float((r.abs()*w).sum())
        for d in data:
            if "spatial" not in d:
                continue
            q=d["spatial"]
            g=scale(d["token"])[q["pid"],q["bin"]]
            y=d["query"][key]*g[None]
            w=q["count"][...,None]
            c+=float(((y-q["target"]).abs()*w).sum())
            e+=float((q["target"].abs()*w).sum())
        return dict(coarse=a/max(b,1e-18),spatial=c/e if e>0 else None)


def rx_train(path,data,held,p,steps,seed):
    torch.manual_seed(125627+seed)
    scale=DirectionScale(data[0]["token"].shape[1]).to(DEV)
    opt=torch.optim.AdamW(scale.parameters(),lr=.001,weight_decay=1e-5)
    key=p.code
    trace=[rx_valid(held,key,scale)]
    for i,(d,j,ix) in enumerate(batches(data,steps,125656,seed),1):
        gain=scale(d["token"][ix])
        coarse=d["coarse"][key][j,ix]*gain
        value=loss(coarse,d["e3"][j,ix],d["e3w"][j,ix])
        if "spatial" in d:
            q=d["spatial"]
            inv=torch.full((len(d["token"]),),-1,device=DEV,dtype=torch.long)
            inv[ix]=torch.arange(len(ix),device=DEV)
            ids=inv[q["pid"]]
            k=(ids>=0)&q["count"][j]
            y=d["query"][key][j,k]*gain[ids[k],q["bin"][k]]
            tar=q["target"][j,k]
            value+=.25*(y-tar).abs().sum()/(tar.abs().sum()+1e-6)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(scale.parameters(),3.)
        opt.step()
        if i in (steps//2,steps):
            trace.append(rx_valid(held,key,scale))
    store(path/f"rx_{key}.pt",dict(scale=scale.state_dict(),held=trace,steps=steps))
    print("Matched receiver",key,seed,trace,flush=True)


def train(root,scene,seed,steps,n_train,n_val):
    configure()
    ts=time.perf_counter()
    path=root/"training"/scene/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    m=load_base(seed) if scene=="sss" else load_glossy(seed)
    heads,gains,rx=load_trained(HISTORY,scene,seed)
    fsr=load_heads(FSR,seed,m)["fsr9"] if scene=="sss" else None
    data=fixtures(scene,m,"train",n_train)
    held=fixtures(scene,m,"val",n_val)
    prep=time.perf_counter()-ts
    bits,bank=dictionary(DEV)
    selected=TRAIN[scene]
    cache={}
    for pair in sorted({p.pair for p in selected}):
        cache[pair]=tx_train(path,data,held,pair,heads,bank,steps,seed)
    fit_tx=time.perf_counter()-ts-prep
    kernel=Kernel()
    delivery(data,scene,m,heads,rx,fsr,selected,cache,kernel,bits)
    delivery(held,scene,m,heads,rx,fsr,selected,cache,kernel,bits)
    cache_secs=time.perf_counter()-ts-prep-fit_tx
    for p in selected:
        rx_train(path,data,held,p,steps,seed)
    result={"work":scene,"seed":seed,"steps_each_stage":steps,"train_cases":n_train,"held_cases":n_val,
            "prepared_seconds":prep,"sender_fit_seconds":fit_tx,"delivery_cache_seconds":cache_secs,
            "receiver_fit_seconds":time.perf_counter()-ts-prep-fit_tx-cache_secs}
    for p in path.glob("*.pt"):
        m0=torch.load(p,map_location="cpu",weights_only=True)
        result[p.stem]={"held":m0["held"],"parameters":sum(v.numel() for v in m0["scale"].values())+
                        (sum(v.numel() for v in m0["gain"].values()) if m0.get("gain") else 0)}
    json_write(path/"summary.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("scene",choices=("sss","er"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--train",type=int,default=12)
    p.add_argument("--val",type=int,default=4)
    a=p.parse_args()
    train(a.root,a.scene,a.seed,a.steps,a.train,a.val)
