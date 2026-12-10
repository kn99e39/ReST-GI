
"""Matched physical sender + receiver + event-3 supervision for WL125."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
import torch.nn.functional as fn

from backend125 import DEV,configure,json_write,npz_write,sync
from backend124 import C,D114,T,RP,G,NB,checkpoint
from train124 import load_base
from ecro125 import (LEARN,Graph,Geometry,FactorHead,capture,contract,gpu,
                     reference_sender,replay_source,source_records)
from state125 import moment,reconstruct

NLIGHT=2


def refs_path(root,split,index):
    return root/"learn_data"/split/f"g{index:05d}.npz"


def archive_case(split,index):
    return D114/"stageC"/"data"/split/f"g{index:05d}.npz"


def gen_case(root,split,index,draws,nray):
    out=refs_path(root,split,index)
    if out.exists():
        return
    start=time.perf_counter()
    cfg=C.C114.train_config(split,index)
    with np.load(archive_case(split,index)) as z:
        assert str(z["config_hash"])==C.C114.digest(cfg)
        hit,bn=z["hit"],z["dbin"]
        s=z["s"][:NLIGHT]
        labels={"own":z["c_f2"][:NLIGHT], "own_measure":z["c_m"][:NLIGHT]}
    ctx=T.Ctx115(cfg["geom"],"C")
    rays=capture(ctx)
    assert np.array_equal(rays.hit,hit) and np.array_equal(rays.bn[rays.loc],bn[rays.loc])
    geom=Geometry(ctx,rays)
    generator=np.random.default_rng(1253300+index+(1000 if split=="val" else 0))
    is_sphere=ctx.G.PMAT[rays.hit[rays.loc]]==2
    # Fixed, material-stratified train bank. Keep every retained lane's geometry.
    choices=[]
    for selector,portion in ((is_sphere,.4),(~is_sphere,.6)):
        idx=np.flatnonzero(selector)
        choices.append(generator.choice(idx,min(len(idx),int(nray*portion)),replace=False))
    sample=np.sort(np.concatenate(choices))
    recs=[]
    reference=[]
    logs=[]
    ybase=[]
    for j,l in enumerate(cfg["lights"][:NLIGHT]):
        rec=source_records(ctx,l)
        ref,diag=reference_sender(ctx,rays,l,draws,1253300+index*200+j*13+(700000 if split=="val" else 0))
        measured=replay_source(ctx.N,rec)
        err=(measured-gpu(s[j])).abs().sum()/gpu(s[j]).abs().sum()
        if float(err)>1e-5:
            raise RuntimeError(f"Native source replay mismatch {float(err)}")
        ybase.append(measured.cpu().numpy())
        recs.append(rec)
        reference.append(ref)
        logs.append(dict(native_source_relative=float(err),invalid=diag.tolist()))
    pack=dict(labels,ref=np.stack(reference)[:,:,sample],sample_material=is_sphere[sample],
              baseline_source=np.stack(ybase),
              meta=json.dumps(dict(split=split,index=index,draws=draws,native_rays=len(rays.loc),
                                  samples=len(sample),config_hash=C.C114.digest(cfg),sources=logs)))
    for mode in LEARN:
        g=geom.graph(mode)
        mat=g.matrix
        mode_pack=dict(features=g.feature,nearest=g.nearest,patch=g.sid,
                       row=mat.crow_indices(),col=mat.col_indices(),val=mat.values(),
                       si=g.send[sample],sw=g.sweight[sample],
                       source=torch.stack([g.encode(rec,geom.b) for rec in recs]))
        inc=[]
        for ref in reference:
            m=torch.stack([moment(g.recv,g.rweight,gpu(x)*geom.ww[:,None],g.n) for x in ref])
            inc.append(m)
        mode_pack["e1"]=torch.stack(inc)
        pack.update({mode+"_"+k:v.cpu().numpy() for k,v in mode_pack.items()})
    npz_write(out,**pack)
    print("acquired",split,index,len(rays.loc),round(time.perf_counter()-start,2),flush=True)


def host_case(root,split,i,model,gen):
    with np.load(archive_case(split,i)) as z:
        material=SimpleNamespace(N=len(z["pc"]),PC=z["pc"],PN=z["pn"],PT=z["pt"],
                                 PAREA=z["parea"],PMAT=z["pmat"])
        gs=RP.M.GeoState(material,z["hit"],z["dbin"],DEV)
    with torch.no_grad():
        cache=gen.prepare(gs)
        token=gen.tokens(gs,cache).cpu()
        native={k:x.cpu() for k,x in gen.factors(gs,cache).items() if k in ("a","c")}
    # Retain source-independent frozen geometry tokens and rank factors across
    # geometry switches. Projected data stay on disk until a geometry is selected.
    return token,native


def device_case(root,split,i,anchor):
    tok,f0=anchor
    token=tok.to(DEV)
    native={k:x.to(DEV) for k,x in f0.items()}
    with np.load(refs_path(root,split,i)) as z:
        w={k:gpu(z[k]) for k in ("ref","own","own_measure","sample_material")}
        graphs={}
        for mode in LEARN:
            take=lambda k:gpu(z[mode+"_"+k])
            feature=take("features")
            mat=torch.sparse_csr_tensor(take("row"),take("col"),take("val"),
                                         size=(len(feature),len(feature)),device=DEV)
            graph=Graph(mode,mat,feature,take("nearest"),take("patch"),None,None,take("si"),take("sw"),0)
            graphs[mode]=(graph,take("source"),take("e1"))
    return token,native,w,graphs


def rel(pred,target):
    return (pred-target).abs().sum()/target.abs().sum().clamp_min(1e-12)


def error(pred,target,weights):
    w=weights
    scale=(target.abs()*w).sum()/w.sum().clamp_min(1.)/3
    return (fn.smooth_l1_loss(pred,target,beta=.30*max(float(scale),1e-6),reduction="none")*w).sum()/(target.abs()*w).sum().clamp_min(1e-9)


def response(batch,head,mode,j,do_grad):
    tok,native,w,graphs=batch
    graph,src,e=graphs[mode]
    cf=head(tok,native,graph)
    sender,e1,y=contract(graph,cf,src[j])
    ds=reconstruct(graph.send,graph.sweight,sender)
    phys=w["ref"][j].mean(0)
    e_=e[j].mean(0)
    b=torch.einsum("ndcr,ncr->ndc",native["a"],y)
    own=w["own"][j]
    seen=(w["own_measure"][j][...,None]>0).float()
    if do_grad:
        # Same physical labels in each branch. Equalize the sampled material
        # groups before combining first-event, incident and final terms.
        m=w["sample_material"]
        a,b0=[error(ds[sel],phys[sel],torch.ones_like(phys[sel,:1]))
              for sel in (~m,m)]
        objective=.25*(a+b0)+.25*error(e1,e_,torch.ones_like(e_[:,:1]))+.25*error(b,own,seen)
        return objective
    m=w["sample_material"]
    return [float(rel(ds,phys)),float(rel(ds[m],phys[m])),float(rel(e1,e_)),
            float(rel(b*seen,own*seen)),float(rel(w["ref"][j,0],w["ref"][j,1])),
            float(rel(e[j,0],e[j,1]))]


@torch.no_grad()
def validation(root,heads,anchors):
    scores={k:[] for k in heads}
    for i,a in enumerate(anchors):
        d=device_case(root,"val",i,a)
        for j in range(NLIGHT):
            for k,h in heads.items():
                scores[k].append(response(d,h,k,j,False))
    return {k:dict(zip(("direct","sphere_direct","receiver","event3","sender_split","receiver_split"),
                       np.mean(v,axis=0).tolist())) for k,v in scores.items()}


def train(root,seed,nt,nv,lo,hi,step_block,interval,data_root=None):
    data_root=root if data_root is None else data_root
    out=root/"learn"/str(seed)
    summary=out/"summary.json"
    if summary.exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    model=load_base(seed)
    gen=G.Gen117(model,"coarse")
    train_a=[host_case(root,"train",i,model,gen) for i in range(nt)]
    val_a=[host_case(root,"val",i,model,gen) for i in range(nv)]
    duration_cache=time.perf_counter()-start
    heads={}
    for k in LEARN:
        torch.manual_seed(1254010+seed)
        heads[k]=FactorHead(model).to(DEV)
    optim={k:torch.optim.AdamW(h.parameters(),lr=3e-4,weight_decay=1e-5) for k,h in heads.items()}
    best=dict.fromkeys(heads,float("inf"))
    initial=validation(data_root,heads,val_a)
    running=dict.fromkeys(heads,0.0)
    history=[]
    begin=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    step=0
    epoch=0
    done=False
    while not done:
        order=np.random.default_rng(1254040+epoch+37*seed).permutation(nt)
        for i in order:
            this=device_case(data_root,"train",int(i),train_a[i])
            for ix in range(step_block):
                step+=1
                j=(step+seed)%NLIGHT
                for k,h in heads.items():
                    o=optim[k]
                    o.zero_grad(set_to_none=True)
                    loss=response(this,h,k,j,True)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite WL125 objective at {k}, step {step}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(h.parameters(),1.)
                    o.step()
                    running[k]+=float(loss.detach())
                if step%interval==0:
                    v=validation(data_root,heads,val_a)
                    pick={k:.4*v[k]["direct"]+.25*v[k]["receiver"]+.35*v[k]["event3"] for k in heads}
                    history.append(dict(step=step,train_loss={k:x/interval for k,x in running.items()},validation_rows=v,score=pick))
                    running=dict.fromkeys(heads,0.0)
                    print(json.dumps(history[-1]),flush=True)
                    for k,h in heads.items():
                        if pick[k]<best[k]:
                            best[k]=pick[k]
                            dest=out/f"{k}.pt"
                            tmp=dest.with_suffix(".tmp")
                            torch.save(dict(head=h.state_dict(),mode=k,seed=seed,step=step,
                                            scores=v[k]),tmp)
                            tmp.replace(dest)
                    plateau=step>=lo and len(history)>=4 and all(
                        min(x["score"][k] for x in history[-2:])>=
                        .99*min(x["score"][k] for x in history[-4:-2]) for k in heads)
                    done=plateau or step>=hi
                    if done:
                        break
            del this
            if done:
                break
        epoch+=1
    sync()
    json_write(summary,dict(seed=seed,cases=[nt,nv],initial=initial,history=history,
              best=best,steps=step,plateau=plateau,seconds=time.perf_counter()-begin,prepare_seconds=duration_cache,
              peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              parameters={k:sum(p.numel() for p in h.parameters()) for k,h in heads.items()},
              base_checkpoint=str(checkpoint(seed)),base_sha256=hashlib.sha256(checkpoint(seed).read_bytes()).hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("mode",choices=("train","acq"))
    p.add_argument("--split",choices=("train","val"),default="train")
    p.add_argument("--cases",type=int,default=32)
    p.add_argument("--validation",type=int,default=8)
    p.add_argument("--draws",type=int,default=24)
    p.add_argument("--rays",type=int,default=65536)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--min",type=int,default=2048)
    p.add_argument("--max",type=int,default=4096)
    p.add_argument("--block",type=int,default=16)
    p.add_argument("--interval",type=int,default=512)
    p.add_argument("--data-root",type=Path)
    a=p.parse_args()
    configure()
    if a.mode=="train":
        train(a.out,a.seed,a.cases,a.validation,a.min,a.max,a.block,a.interval,a.data_root)
    else:
        for i in range(a.cases):
            gen_case(a.out,a.split,i,a.draws,a.rays)
