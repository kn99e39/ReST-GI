"""Paired component scores, historical gates and factorial interaction contrasts."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from source125b import ASSETS,NB,S,json_write,npz_write
from backend124 import D115
from camera_ablation125b import SSS_TAGS,ER_TAGS
from data125a import read
from modules125b import TRAIN,cube
from render125 import high_metrics,registry
from review124 import portable
import analyzeB115 as AB

BANDS=("low","event3","tail","high","full")
FACTORS=("source","sender","receiver","spatial")


def box_base(gb,v):
    """Base and 120 mm neighborhood of the original floor-standing Box B post."""
    b=v["g"]["B"]
    dx=gb["p"][...,:2]-np.asarray(b["c"][:2])
    c,s=np.cos(b["yaw"]),np.sin(b["yaw"])
    uv=np.stack((c*dx[...,0]+s*dx[...,1],-s*dx[...,0]+c*dx[...,1]),-1)
    d=np.maximum(np.abs(uv)-np.asarray(b["h"][:2]),0)
    floor=(gb["sid"]==0)&(np.linalg.norm(d,axis=-1)<=.12)
    base=(gb["sid"]==S.SID_BOXB)&(gb["p"][...,2]<=b["c"][2]-b["h"][2]+.12)
    return floor|base


def images(d,k):
    return dict(low=d["low"],event3=d[k],tail=d["tail"],high=d[k]+d["tail"],
                full=d["low"]+d[k]+d["tail"])


def scores(pred,refs,mask):
    if not mask.any():
        return None
    result={k:high_metrics([d[k] for d in pred],[r[k] for r in refs],mask) for k in BANDS}
    result["pixels"]=int(mask.sum())
    return result


def scores_all(root):
    rows={}
    for scene,tags,seeds in (("sss",SSS_TAGS,(1,2)),("er",ER_TAGS,(1,2)),("lr3",("static",),(1,))):
        rows[scene]=[]
        exp=["F"+p.code for p in cube(scene=="sss")]
        if scene!="lr3":
            exp.extend("J"+p.code for p in TRAIN[scene])
        for seed in seeds:
            for tag in tags:
                ref=[read(root/"reference"/scene/f"{tag}_{i}.npz") for i in (0,1)]
                d=[read(root/"render"/scene/str(seed)/f"{tag}_{i}.npz") for i in (0,1)]
                mlo=float(np.abs(ref[0]["high"][ref[0]["roi"]]-ref[1]["high"][ref[1]["roi"]]).sum()/
                          max(np.abs(ref[0]["high"][ref[0]["roi"]]).sum(),1e-18))
                masks={"target":ref[0]["roi"],"opaque":ref[0]["opaque"],
                       "full_frame":np.ones_like(ref[0]["roi"],dtype=bool)}
                geometry_mask={}
                if scene=="sss":
                    v=registry()[tag]
                    physical,gb=AB.load_refs(D115,tag,v)
                    masks["post_base"]=box_base(gb,v)
                    masks["sphere"]=(gb["sid"]==S.SID_SPHERE)&gb["ok"]
                    geometry_mask["sphere_crop"]=masks["sphere"]|masks["target"]
                    ex=[{"ro_e1":physical[i]["phys_e1"],"ro_e2":physical[i]["phys_e2"],
                         **{f"hl|{k}":d[i][k]+d[i]["tail"] for k in exp}} for i in (0,1)]
                    status,g,reg,rf,mc,kap=AB.view_gate(physical,gb,v,exp,ex)
                    cs=[x[f"control{seed}"] for x in ref]
                else:
                    status={}
                data={}
                for arm in exp:
                    p=[images(z,arm) for z in d]
                    fitted={k:scores(p,ref,mask) for k,mask in masks.items()}
                    if scene=="sss":
                        o=AB.arm_metrics([v["full"] for v in p],rf,g,kap,cs,status["contact_valid"])
                        fitted["gate"]=dict(all_pass=o["all_pass"],r1l_count=o["R1L"]["failing"],passed=o["pass"])
                    data[arm]=fitted
                rows[scene].append(dict(tag=tag,seed=seed,roi_physical_half_l1=mlo,arms=data))
                if seed==1 and (tag in ("N5_W0","E2_T0","E2_T1","static")):
                    p={}
                    for arm in exp:
                        x=[images(z,arm) for z in d]
                        for comp in ("event3","high","full"):
                            p[f"{arm}_{comp}"]=np.mean([z[comp] for z in x],0,dtype=np.float32)
                    for comp in ("low","tail"):
                        p[f"common_{comp}"]=np.mean([z[comp] for z in d],0,dtype=np.float32)
                    for comp in BANDS:
                        p["ref_"+comp]=np.mean([z[comp] for z in ref],0,dtype=np.float32)
                    for k,mask in {**masks,**geometry_mask}.items():
                        p["mask_"+k]=mask
                    npz_write(root/"plots"/f"{scene}_{tag}.npz",**p)
    return rows


def abc_for(code,i,j=None):
    # Generate all bit vectors with nominated factors selected for differences.
    axes=[k for k in range(len(code)) if code[k] is None and k not in (i,j)]
    for context in itertools.product((0,1),repeat=len(axes)):
        state=list(code)
        for k,v in zip(axes,context):
            state[k]=v
        yield state


def arms_summary(rows,space):
    keys=tuple(rows[0]["arms"])
    rois=[k for k in rows[0]["arms"][keys[0]] if k!="gate"]
    final={}
    for k in keys:
        summary={}
        for roi in rois:
            active=[v["arms"][k][roi] for v in rows if v["arms"][k][roi] is not None]
            if not active:
                continue
            summary[roi]={b:float(np.mean([x[b]["l1"] for x in active])) for b in BANDS}
        if "gate" in rows[0]["arms"][k]:
            summary["gate"]=dict(all_pass=sum(v["arms"][k]["gate"]["all_pass"] for v in rows),
                                 windows=sum(v["arms"][k]["gate"]["r1l_count"] for v in rows),
                                 views=len(rows))
        final[k]=summary
    metrics={}
    n=4 if space else 3
    current=[None]*n
    key=lambda v:"F"+"".join(map(str,v))+("" if space else "0")
    affected=lambda p,c:final[key(p)][c[0]][c[1]]
    for roi in rois:
        if roi not in final["F0000"]:
            continue
        for band in ("event3","high","full"):
            unit=(roi,band)
            main={}
            pair={}
            for i in range(n):
                dif=[]
                for k in abc_for(current,i):
                    k[i]=1
                    q=affected(k,unit)
                    k[i]=0
                    dif.append(q-affected(k,unit))
                main[FACTORS[i]]=dict(mean=float(np.mean(dif)),min=min(dif),max=max(dif),contexts=dif)
            for i,j in itertools.combinations(range(n),2):
                dif=[]
                for state in abc_for(current,i,j):
                    u={}
                    for a,b in itertools.product((0,1),repeat=2):
                        state[i],state[j]=a,b
                        u[a,b]=affected(state,unit)
                    dif.append(u[1,1]-u[1,0]-u[0,1]+u[0,0])
                pair[f"{FACTORS[i]}×{FACTORS[j]}"]=dict(mean=float(np.mean(dif)),min=min(dif),max=max(dif),contexts=dif)
            metrics[f"{roi}/{band}"]=dict(main=main,interactions=pair)
    return final,metrics


def paired_contrasts(rows,space):
    result={}
    f="1111" if space else "1110"
    single=["1000","0100","0010"]+(["0001"] if space else [])
    up=["0000","1000","1100","1110"]+(["1111"] if space else [])
    removal=[f[:i]+"0"+f[i+1:] for i in range(4 if space else 3)]
    comparisons={"frozen_individual":[("F0000","F"+k) for k in single],
                 "frozen_incremental":[("F"+a,"F"+b) for a,b in zip(up,up[1:])],
                 "frozen_removals":[("F"+k,"F"+f) for k in removal]}
    if "J0000" in rows[0]["arms"]:
        comparisons["matched_endpoint"]=[("J0000","J"+f)]
        comparisons["matched_removals"]=[("J"+k,"J"+f) for k in removal]
    for k,pairs in comparisons.items():
        v={}
        for a,b in pairs:
            per={}
            for roi in ("target","opaque","post_base","sphere","full_frame"):
                for band in ("event3","high","full"):
                    seq=[]
                    for r in rows:
                        x=r["arms"][a].get(roi)
                        y=r["arms"][b].get(roi)
                        if x is None or y is None:
                            continue
                        seq.append(float(np.mean(y[band]["l1"])-np.mean(x[band]["l1"])))
                    if seq:
                        per[f"{roi}/{band}"]=dict(mean=float(np.mean(seq)),min=min(seq),max=max(seq),
                                                 improvements=int(sum(x<0 for x in seq)),pairs=len(seq))
            v[f"{a}→{b}"]=per
        result[k]=v
    return result


def score(root):
    rows=scores_all(root)
    modes={}
    for work,r in rows.items():
        arms,factor=arms_summary(r,work=="sss")
        modes[work]=dict(averages=arms,effects=factor,contrasts=paired_contrasts(r,work=="sss"),
                         reference_half_L1=[r0["roi_physical_half_l1"] for r0 in r])
    json_write(root/"scores.json",portable(rows))
    json_write(root/"effects.json",portable(modes))
    print("Finished ablation contrasts", {k:len(d) for k,d in rows.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    score(p.parse_args().root)
