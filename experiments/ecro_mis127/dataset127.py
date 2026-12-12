"""Atomic datasets in the unchanged train118c target and source layout.

Every bank (one emitter, one estimator arm, one proposal budget, one seed) is an independent file under <scene>/banks, shared by
the probe and full datasets: the first 12 full items are the probe items (same configuration rng, same seeds), so they are
computed once. Banks and source encodings are produced by a process pool (execution only: each bank is a deterministic function
of its seed; the estimator, budgets and seeds are unchanged), then items are assembled from the bank files.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from area127 import G, T, source
from pilot127 import bank
from scene127 import digest, lights, save

WORKERS = 6
TRAIN_SPP, VAL_SPP, SOURCE_SAMPLES = 64, 512, 128
SEED_OFFSET = 0          # development runs only (test127); evidence uses 0
_LR = None


def weak_link(existing, link):
    if not link.exists():
        link.symlink_to(existing.resolve())
    assert link.resolve()==existing.resolve()


def configurations(kind,split,count):
    start=0 if split=="train" else (12 if split=="val" else 16)
    panels=np.arange(start,12 if split=="train" else start+4)
    rng=np.random.default_rng(12790200+start+1000*(kind=="lr3"))
    groups=[]
    for _ in range(count):
        ids=rng.choice(panels,4,replace=False)
        groups.append([dict(panel=int(k),scale=float(s)) for k,s in zip(ids,rng.uniform(.85,1.15,4))])
    return groups


def geometry(lr,path):
    if path.exists():
        return
    g=lr.ctx.G
    hit,dbin,_=lr.ctx.state_rays()
    rows,_=G.encoder_rows(lr.ctx)
    T.save(path,pc=g.PC,pn=g.PN,pt=g.PT,parea=g.PAREA,pmat=g.PMAT,pobj=g.POBJ,pside=g.PSIDE,
           hit=hit,dbin=dbin,rows=rows)


def source_job(lr,emitter,path,samples,seed):
    if path.exists():
        return
    tick=time.perf_counter()
    field=source(lr,emitter,samples,seed)
    assert field.sum()>0 and np.isfinite(field).all()
    T.save(path,s=field,seed=seed,samples=samples,seconds=time.perf_counter()-tick)
    print("SOURCE",path,flush=True)


def _init(xml):
    global _LR
    _LR=T.L3.LR3(xml)
    _LR.emitters=lights(_LR)


def _job(job):
    kind,path,panel=job[:3]
    if kind=="source":
        source_job(_LR,_LR.emitters[panel],Path(path),*job[3:])
    else:
        spp,seed,arm=job[3:]
        bank(Path(path),_LR,_LR.emitters[panel],spp,seed,arm)
    return path


def produce(xml,jobs,workers=WORKERS):
    todo=[j for j in jobs if not Path(j[1]).exists()]
    if not todo:
        return
    tick=time.perf_counter()
    with ProcessPoolExecutor(min(workers,len(todo)),mp_context=mp.get_context("spawn"),initializer=_init,initargs=(xml,)) as pool:
        for done,_ in enumerate(pool.map(_job,todo,chunksize=1),1):
            if done%20==0 or done==len(todo):
                print("PRODUCED",done,len(todo),round(time.perf_counter()-tick,1),flush=True)


def save_plain(path,**arrays):
    """Uncompressed atomic npz for items read every training step (the historical gen114a item format)."""
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**arrays)
    tmp.replace(path)


def encoded(src,index):
    with np.load(src/f"source_{index:02d}.npz",allow_pickle=False) as z:
        return z["s"]


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def materialize(root, kind, full=False, arms=("nee","mis"), workers=WORKERS):
    home=root/kind
    dst=home/("full" if full else "probe")
    dst.mkdir(exist_ok=True)
    xml=str(home/"scene.xml")
    geo=home/"geometry.npz"
    if not geo.exists():
        geometry(T.L3.LR3(xml),geo)
    with np.load(geo) as z:
        n=len(z["pc"])
    dim=(n,T.P.NB,3)
    src=home/"sources"
    src.mkdir(exist_ok=True)
    for arm in arms:
        c=dst/arm
        for sp in ("train","val"):
            (c/sp).mkdir(parents=True,exist_ok=True)
        weak_link(geo,c/"geometry.npz")
    val=dst/"validation"
    (val/"val").mkdir(parents=True,exist_ok=True)
    weak_link(geo,val/"geometry.npz")
    train_n=128 if full else 12
    val_n=16 if full else 4
    layout={sp:configurations(kind,sp,n_) for sp,n_ in (("train",train_n),("val",val_n))}
    save(dst/"split_config.json",layout)
    work=home/"banks"
    work.mkdir(exist_ok=True)
    domain=1280000000+1000000*(kind=="lr3")
    # Brightness-only variants share the held-out directional mixture. Their
    # number of independent physical directions remains four, not val_n*4.
    jobs=[("source",str(src/f"source_{i:02d}.npz"),i,SOURCE_SAMPLES,1279250000+SEED_OFFSET+i) for i in range(20)]
    val_panels=sorted({c["panel"] for config in layout["val"] for c in config})
    vb=lambda p,r: (str(work/f"validation_{p:02d}_{r}.npz"),p,VAL_SPP,SEED_OFFSET+domain+800000+p*10+r,"mis")
    jobs+=[("bank",*vb(p,r)) for p in val_panels for r in (0,1)]
    tb=lambda arm,item,j,p: (str(work/f"{arm}_{item:03d}_{j}.npz"),p,TRAIN_SPP,SEED_OFFSET+domain+item*10+j,arm)
    jobs+=[("bank",*tb(arm,item,j,c["panel"])) for item,config in enumerate(layout["train"])
           for j,c in enumerate(config) for arm in arms]
    produce(xml,jobs,workers)
    for item,config in enumerate(layout["val"]):
        target=val/"val"/f"g{item:03d}.npz"
        if not target.exists():
            s=[]; fields={key:[] for key in ("f2","fhF","f2b","fhFb")}
            for c in config:
                p,v=c["panel"],c["scale"]
                s.append(encoded(src,p)*v)
                for suffix,r in (("",0),("b",1)):
                    path,_,spp,seed,arm=vb(p,r)
                    b=load(path)
                    assert int(b["seed"])==seed and int(b["spp"])==spp and str(b["arm"])==arm
                    fields["f2"+suffix].append(b["f2"].reshape(dim)*v)
                    fields["fhF"+suffix].append(b["fhF"].reshape(dim)*v)
            save_plain(target,s=np.stack(s),**{k:np.stack(v) for k,v in fields.items()},
                   emitters=json.dumps(config),K_star=96)
        for arm in arms:
            weak_link(target,dst/arm/"val"/target.name)
    for item,config in enumerate(layout["train"]):
        for arm in arms:
            file=dst/arm/"train"/f"g{item:03d}.npz"
            if file.exists():
                continue
            t2=[]; th=[]; s=[]; counts=[]
            for j,c in enumerate(config):
                p,v=c["panel"],c["scale"]
                path,_,spp,seed,a=tb(arm,item,j,p)
                b=load(path)
                assert int(b["seed"])==seed and int(b["spp"])==spp and str(b["arm"])==a
                s.append(encoded(src,p)*v)
                t2.append(b["f2"].reshape(dim)*v)
                th.append(b["fhF"].reshape(dim)*v)
                counts.append(b["counts"].reshape(dim[:2]))
            save_plain(file,s=np.stack(s),f2=np.stack(t2),fhF=np.stack(th),counts=np.stack(counts),
                   emitters=json.dumps(config),K_star=96)
        if len(arms)==2:
            paths=[dst/arm/"train"/f"g{item:03d}.npz" for arm in arms]
            with np.load(paths[0],allow_pickle=False) as a, np.load(paths[1],allow_pickle=False) as b:
                for key in ("s","counts","emitters","K_star"):
                    np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    groups={x:{f.name:digest(f) for f in sorted((dst/x/"train").glob("*.npz"))} for x in arms}
    save(dst/"dataset.json",dict(geometry=digest(geo),splits=layout,arms=list(arms),paired=len(arms)==2,train_hashes=groups,
                                 independent_validation_panel_count=len(val_panels),
                                 val_hashes={f.name:digest(f) for f in sorted((val/"val").glob("*.npz"))},
                                 sources={f.name:digest(f) for f in sorted(src.glob("source_*.npz"))}))
    return dst


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("scene",choices=("bmw","lr3"))
    ap.add_argument("--full",action="store_true")
    ap.add_argument("--arms",default="nee,mis")
    ap.add_argument("--workers",type=int,default=WORKERS)
    a=ap.parse_args()
    materialize(a.root,a.scene,a.full,tuple(a.arms.split(",")),a.workers)
