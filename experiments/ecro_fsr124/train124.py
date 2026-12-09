"""Matched frozen-backbone WL124 training with sampled continuous labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from backend124 import D114,D115,RP,G,CA,NB,checkpoint
from model124 import ARMS, Refinement, parts

DEV=torch.device("cuda")
CHILD=CA.child_index_maps()

def to(x, dtype=torch.float32):
    return torch.as_tensor(np.array(x,copy=True),device=DEV,dtype=dtype)


def load_base(seed):
    RP.ARMS[f"CAR{seed}"]=(checkpoint(seed),"car")
    m,_=RP.load_model(f"CAR{seed}")
    m.requires_grad_(False)
    return m


def collect(root,split,items,m,gen):
    """Precompute source, token and original activation once per geometry and seed."""
    data=[]
    total=0.
    for i in range(items):
        size=0
        p=D114/"stageC"/"data"/split/f"g{i:05d}.npz"
        q=D115/"stageC"/"d115"/split/f"g{i:05d}.npz"
        f=root/"targets"/f"{split}_{i:05d}.npz"
        with np.load(p) as h,np.load(q) as j,np.load(f) as z:
            meta=json.loads(str(z["meta"]))
            assert str(j["config_hash"])==meta["config_hash"]
            gg=type("FrozenGeometry",(),{})()
            gg.N=len(h["pc"])
            gg.PC,gg.PN,gg.PT,gg.PAREA,gg.PMAT=(h[k] for k in ("pc","pn","pt","parea","pmat"))
            gs=RP.M.GeoState(gg,h["hit"],h["dbin"],DEV)
            src=to(h["s"])
            with torch.no_grad():
                cache=gen.prepare(gs)
                tok=gen.tokens(gs,cache).cpu()
                fs=gen.factors(gs,cache)
                y=torch.stack(parts(fs,gs,src),2).cpu()
                del fs,src
            w=j["w"]
            ap,ac=np.nonzero(w>0)
            pids=j["pids"]
            loc=np.full(gg.N,-1,np.int64)
            loc[pids]=np.arange(len(pids))
            mat=j["cdesc"][loc[ap][:,None],CHILD[ac]]
            address=np.full((gg.N,16),-1,np.int64)
            address[ap,ac]=np.arange(len(ap))
            p_,a_,bin_=(z[k].astype(np.int64) for k in ("pid","cell","bin"))
            idx=address[p_,a_]
            if (idx<0).any():
                raise ValueError("WL124 query lies outside approved CAR support")
            yref=z["ref"]; count=z["count"].astype(np.float32)
            # Retain independent validation estimates and combine by accepted mass during training.
            valid=count.sum(1)
            t=(yref*count[...,None,None]).sum(1)/valid[...,None,None].clip(1)
            g=valid/max(1,count.shape[1]*meta["draws"])
            data.append(dict(tok=tok, own=y, pd=h["desc"][p_,a_], xy=z["xy"], p=p_,s=a_,bn=bin_, c=idx,
                             desc=mat, targets=t, weight=g, sec=meta["seconds"]))
            total+=meta["seconds"]
    return data,total


def pack(model,head,d,i,light):
    pid=d["p"][i]
    sub=d["s"][i]
    bn=to(d["bn"][i],torch.long)
    nodes=head.node_desc(to(d["desc"][d["c"][i]]))
    bb=dict(token=d["tok"][pid].to(DEV),be=torch.cat((model.bin_dirs[bn],model.bin_emb[bn]),-1),
            se=model.sub_emb[to(sub,torch.long)],pd=to(d["pd"][i]),nodes=nodes,xy=to(d["xy"][i]))
    y=d["own"][light,pid].to(DEV)
    tgt=to(d["targets"][light,i])
    weight=to(d["weight"][light,i])
    return bb,y,tgt,weight


def loss(pred,true,w):
    """The two components and their sum share the same relative light scale."""
    w=w[:,None,None]
    s=(true.sum(1,keepdim=True)*w).sum(0,keepdim=True)/w.sum().clamp_min(1)
    s=s+(.05*s.mean()).clamp_min(1e-5)
    eps=(pred-true)/s
    return ((eps.square().sum(1,keepdim=True)+eps.sum(1,keepdim=True).square())*w).sum()/(w.sum()*9).clamp_min(1)


@torch.no_grad()
def evaluate(model,heads,val):
    score={k:[0.0,0.0,0.0] for k in heads}
    for d in val:
        rng=np.random.default_rng(12439000)
        for l in range(len(d["targets"])):
            q=rng.permutation(len(d["p"]))[:2048]
            for label,head in heads.items():
                b,y,t,w=pack(model,head,d,q,l)
                pred=head.training_query(b,y)
                err=((pred-t).sum(1).abs()*w[:,None]).sum()
                energy=(t.sum(1)*w[:,None]).sum()
                score[label][0]+=float(err)
                score[label][1]+=float(energy)
                score[label][2]+=float(loss(pred,t,w))
    return {k:{"rel_l1":v[0]/max(v[1],1e-20), "mean_own_loss":v[2]/max(1,sum(len(d["targets"]) for d in val))}
            for k,v in score.items()}


def save_checkpoint(path,head,model_seed,arm,r,metric):
    tmp=path.with_suffix(".tmp")
    torch.save(dict(head=head.state_dict(),model_seed=model_seed,arm=arm,step=r,validation=metric),tmp)
    tmp.replace(path)


def train(root,seed,nt,nv,min_steps,max_steps,interval,batch,lr):
    out=root/"training"/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"summary.json").is_file():
        return
    start=time.perf_counter()
    model=load_base(seed)
    gen=G.Gen117(model,"coarse")
    source_train,target_sec=collect(root,"train",nt,model,gen)
    source_val,_=collect(root,"val",nv,model,gen)
    cache_sec=time.perf_counter()-start
    print("cached frozen training and validation activations",seed,cache_sec,flush=True)
    heads={k:Refinement(model,k,12430000+seed).to(DEV) for k in ARMS}
    opts={k:torch.optim.AdamW(h.parameters(),lr=lr,weight_decay=1e-5) for k,h in heads.items()}
    hist=[]
    best={k:float("inf") for k in heads}
    step0=0
    resume=out/"resume.pt"
    if resume.exists():
        state=torch.load(resume,map_location=DEV,weights_only=False)
        for k in heads:
            heads[k].load_state_dict(state["head"][k])
            opts[k].load_state_dict(state["opt"][k])
        hist,best,step0=state["hist"],state["best"],state["step"]
    counts={k:sum(p.numel() for p in h.parameters()) for k,h in heads.items()}
    running={k:0.0 for k in heads}
    tt0=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(step0+1,max_steps+1):
        rng=np.random.default_rng(12440000+seed*1000000+step)
        d=source_train[rng.integers(len(source_train))]
        light=rng.integers(len(d["targets"]))
        i=rng.integers(len(d["p"]),size=batch)
        for k,head in heads.items():
            b,y,t,w=pack(model,head,d,i,light)
            val=head.training_query(b,y)
            l=loss(val,t,w)
            if not torch.isfinite(l):
                raise RuntimeError(f"Nonfinite {k} loss at step {step}")
            o=opts[k]
            o.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.0)
            o.step()
            running[k]+=float(l.detach())
        if step%interval==0 or step==max_steps:
            v=evaluate(model,heads,source_val)
            h={"step":step,"train_loss":{k:q/interval for k,q in running.items()},"validation":v}
            hist.append(h)
            print(json.dumps(h),flush=True)
            running={k:0.0 for k in heads}
            for k,hh in heads.items():
                if v[k]["rel_l1"]<best[k]:
                    best[k]=v[k]["rel_l1"]
                    save_checkpoint(out/f"{k}.pt",hh,seed,k,step,v[k])
            state=dict(head={k:h.state_dict() for k,h in heads.items()},
                       opt={k:o.state_dict() for k,o in opts.items()},hist=hist,best=best,step=step)
            tmp=resume.with_suffix(".tmp")
            torch.save(state,tmp)
            tmp.replace(resume)
            if step>=min_steps and len(hist)>=4:
                stalled=all(min(x["validation"][k]["rel_l1"] for x in hist[-2:]) >=
                            .99*min(x["validation"][k]["rel_l1"] for x in hist[-4:-2]) for k in heads)
                if stalled:
                    break
    torch.cuda.synchronize()
    info=dict(seed=seed,best=best,hist=hist,trained_steps=hist[-1]["step"],parameters=counts,
              max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
              cache_seconds=cache_sec,training_seconds=time.perf_counter()-tt0,target_seconds=target_sec,
              base_checkpoint=str(checkpoint(seed)),
              checkpoint_sha256=hashlib.sha256(checkpoint(seed).read_bytes()).hexdigest())
    (out/"summary.json").write_text(json.dumps(info,indent=1),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("--train",type=int,default=96)
    p.add_argument("--val",type=int,default=16)
    p.add_argument("--min-steps",type=int,default=12288)
    p.add_argument("--max-steps",type=int,default=24576)
    p.add_argument("--interval",type=int,default=2048)
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--lr",type=float,default=0.0003)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    train(a.root,a.seed,a.train,a.val,a.min_steps,a.max_steps,a.interval,a.batch,a.lr)
