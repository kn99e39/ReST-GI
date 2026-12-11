"""Held physical field evaluation and preregistered Stage-A decision."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ports126 import BASES,DEV,configure,dense,evaluate,fit,json_write,npz_write
from physical126 import PRIMARY
from data125a import read

GATE_ABSOLUTE={"sphere":.30,"panel":.36}
JOINT=("A3_xy2_SH3","A3_xy3_SH5","A4_local81","A4_local441")


def tensor(a,dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a),dtype=dtype,device=DEV)


def metrics(x,h,w):
    assert y_finite(x)
    truth=h.mean(0)
    norm=(truth.abs()*w[:,None]).sum().clamp_min(1e-18)
    e=(x-truth)*w[:,None]
    return dict(l1=float(e.abs().sum()/norm),bias=float(e.sum()/norm),
                split=float(((h[0]-h[1]).abs()*w[:,None]).sum()/norm),
                negative_mass=float((-x.clamp_max(0)*w[:,None]).sum()/norm),
                negative_fraction=float(((x.min(-1).values< -1e-7)&(w>0)).sum()/(w>0).sum().clamp_min(1)),
                exposure=float(norm),queries=int((w>0).sum()))


def y_finite(x):
    return bool(torch.isfinite(x).all())


def one(root,tag):
    d=read(root/"physical"/f"{tag}.npz")
    groups=json.loads(str(d["meta"]))["groups"]
    pids=d["pids"]
    tf={name:tensor(d[name]) for name in ("fit_q","fit_w","held_q","held_w","held_ref","pin_coord","pin_ref")}
    f=tensor(d["fit_ref"].mean(0))
    b={n:tensor(d[n],torch.long) for n in ("fit_b","held_b","pin_bin")}
    pins=tensor(d["pin_patch"],torch.long)
    records={}
    outputs={}
    for name,basis in BASES.items():
        torch.cuda.synchronize()
        t=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        alloc0=torch.cuda.memory_allocated()
        co=[]
        diag=[]
        for j in range(len(pids)):
            u,q=fit(tf["fit_q"][j],b["fit_b"][j],f[j],tf["fit_w"][j],basis,detail=(j==0))
            diag.append(q)
            co.append(u)
        torch.cuda.synchronize()
        time_fit=time.perf_counter()-t
        coef=torch.stack(co)
        t=time.perf_counter()
        held=[]
        pin=torch.zeros_like(tf["pin_ref"][0])
        for j,p in enumerate(pids):
            held.append(evaluate(tf["held_q"][j],b["held_b"][j],coef[j],basis))
            k=pins==p
            pin[k]=evaluate(tf["pin_coord"][k],b["pin_bin"][k],coef[j],basis)
        torch.cuda.synchronize()
        eval_s=time.perf_counter()-t
        held=torch.stack(held)
        details={}
        for g,p in groups.items():
            h=torch.isin(tensor(pids,torch.long),tensor(p,torch.long))
            sel=torch.isin(pins,tensor(p,torch.long))
            details[g]={"independent":metrics(held[h].flatten(0,1),tf["held_ref"][:,h].flatten(1,2),tf["held_w"][h].flatten()),
                        "pinned":metrics(pin[sel],tf["pin_ref"][:,sel],torch.ones_like(pin[sel,0]))}
            neg=sel&(tf["pin_coord"][:,2]<0)
            if neg.any():
                below=metrics(pin[neg],tf["pin_ref"][:,neg],torch.ones_like(pin[neg,0]))
                details[g]["below_parent_horizon"]=below
                details[g]["below_horizon_flux_share"]=below["exposure"]/details[g]["pinned"]["exposure"]
        records[name]=dict(coefficients_per_patch_channel=basis.size,stored_bytes=coef.nbytes,
            fit_s=time_fit,read_s=eval_s,observed_increase_peak_bytes=torch.cuda.max_memory_allocated()-alloc0,
            groups=details,diagnostics=diag)
        outputs[name+"_pin"]=pin.cpu().numpy()
        outputs[name+"_held"]=held.cpu().numpy()
        npz_write(root/"fits"/tag/f"{name}.npz",patches=pids,coeff=coef.cpu().numpy())
        print(tag,name,"fit",round(time_fit,2),flush=True)
        del coef,co,held,pin
    npz_write(root/"plots"/f"{tag}.npz",**outputs,**{k:d[k] for k in
        ("pin_coord","pin_ref","pin_patch","pin_bin","held_ref","held_q","held_w","pids","meta")})
    return dict(metadata=json.loads(str(d["meta"])),fits=records)


def gate(cases):
    require=list(PRIMARY)
    assert all(tag in cases for tag in require)
    result={}
    for k in JOINT:
        eligible=True
        checks={}
        for tag in require:
            stress="sphere" if tag.startswith("N") else "panel"
            n=cases[tag]["fits"][k]["groups"]
            a=cases[tag]["fits"]["A0_scalar"]["groups"]
            for qs in ("pinned","independent"):
                b=n[stress][qs]
                base=a[stress][qs]
                abs_lim=GATE_ABSOLUTE[stress]
                precision=b["split"]<=.125 and b["queries"]>=128
                gain=base["l1"]-b["l1"]
                checks[tag+"/"+qs]=dict(precision=precision,original=base["l1"],candidate=b["l1"],
                     passage=bool(precision and b["l1"]<=abs_lim and gain>=max(.20*base["l1"],.5*b["split"])
                                  and b["negative_mass"]<=.02))
                eligible &= checks[tag+"/"+qs]["passage"]
            for g in set(n)-{stress}:
                b=n[g]["pinned"]
                base=a[g]["pinned"]
                q=b["l1"]<=base["l1"]+.03 and b["negative_mass"]<=.02
                checks[tag+"/"+g]=dict(passage=bool(q),original=base["l1"],candidate=b["l1"])
                eligible &= q
        result[k]=dict(eligible=bool(eligible),checks=checks)
    winner=next((k for k in JOINT if result[k]["eligible"]),None)
    ref_ok=all(cases[t]["fits"]["A0_scalar"]["groups"]["sphere" if t.startswith("N") else "panel"][r]["split"]<=.125
               for t in require for r in ("pinned","independent"))
    return dict(stage="A",result="PASS" if winner else ("STOP_PORT_CAPACITY" if ref_ok else "INCONCLUSIVE_REFERENCE"),
                selected=winner,arms=result)


def run(root,tags,dev):
    configure()
    for tag in tags:
        p=root/f"stageA_{tag}.json"
        if not p.exists():
            json_write(p,one(root,tag))
    c={tag:json.loads((root/f"stageA_{tag}.json").read_text()) for tag in tags}
    if not dev:
        json_write(root/"decisionA.json",gate(c))
        print(gate(c)["result"],gate(c)["selected"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--dev",action="store_true")
    p.add_argument("--tags",nargs="+",choices=PRIMARY,default=PRIMARY)
    a=p.parse_args()
    run(a.root,a.tags,a.dev)
