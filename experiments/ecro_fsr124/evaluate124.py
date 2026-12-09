
"""WL115 paired physical quality, near-contact evidence and scoped attribution."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from backend124 import C, D115, T, deflate
from render124 import OWN_CASE, views
from oracle124 import read

import analyzeB115 as AB

SPP=4096
ARMS=("coarse","dense4","dense_historical","car_historical","pc4_oracle","car_oracle","pc16","fsr9","fsr16")
LUM=np.array([.2126,.7152,.0722])


def physical_components(root):
    v=views()[OWN_CASE]
    ctx=T.Ctx115(v["g"],"C")
    light=T.PT.Lights(v["l"])
    for i,seed in enumerate(v["seeds"]):
        path=root/f"physical_e3_{i}.npz"
        if path.exists():
            continue
        start=time.perf_counter()
        img,diag=ctx.deep_pass(light,dict(v["cam"],res=C.RES),C.RES,SPP,seed,3,b=64)
        assert set(img)=={"e1","e2","h"}
        deflate(path,dict(phys_single=img["h"].astype(np.float32),e1=img["e1"].astype(np.float32),
                          e2=img["e2"].astype(np.float32),meta=json.dumps(dict(seed=seed,spp=SPP,
                          depth=3,diag=diag,seconds=time.perf_counter()-start))))
        print("paired depth-3 component",i,round(time.perf_counter()-start,2),flush=True)


def high_metrics(est,ref,mask):
    obs=np.array([img[mask]@LUM for img in ref])
    e=np.array([img[mask]@LUM for img in est])-obs
    z=np.maximum(np.abs(obs).sum(axis=1),1e-20)
    signal=np.maximum(np.mean(obs,axis=0),0)
    return dict(rel_l1=[float(x) for x in np.abs(e).sum(axis=1)/z],
                bias=[float(x) for x in e.sum(axis=1)/z],
                cross_rmse=float(np.sqrt(max(np.mean(e[0]*e[1]),0.0))/max(signal.mean(),1e-20)),
                pixels=int(mask.sum()))


def subset(arm,base,max_factor,slack=0):
    return all(x<=max_factor*y+slack for x,y in zip(arm,base))


def evaluate_view(root,seed,tag,v,save):
    hist=[read(root/"render"/str(seed)/f"{tag}_{j}.npz") for j in range(2)]
    for i,o in enumerate(hist):
        m=json.loads(str(o["meta"]))
        assert (m["spp"],m["res"],m["seed"])==(SPP,C.RES,v["seeds"][i])
    for i,d in enumerate(hist):
        old=read(D115/"stageD"/f"stream_{tag}_{i}.npz")
        for k in ("ro_e1","ro_e2"):
            assert np.abs(d[k]-old[k]).sum()/max(float(np.abs(old[k]).sum()),1e-18)<1e-5
        d["hl|dense_historical"]=old[f"hl|B{seed}"]
    ref,gb=AB.load_refs(D115,tag,v)
    row,g,reg,rf,mc,kap=AB.view_gate(ref,gb,v,ARMS,hist)
    rh=[a["phys_h"]+a["phys_c7_12"]+a["phys_c13_24"] for a in ref]
    radiance={arm:[o[f"hl|{arm}"] for o in hist] for arm in ARMS}
    mask=g["near"]|g["win_sphere_low"]
    far=g["wall"]|((g["off_target"]) & np.isin(gb["sid"],[0,1,2,3,4]))
    assert mask.any() and far.any()
    for arm in ARMS:
        historical_ctrl=mc["pc4_oracle"] if arm.endswith("_oracle") else mc["dense_historical"]
        row["arms"][arm]=AB.arm_metrics(mc[arm],rf,g,kap,historical_ctrl,row["contact_valid"])
        row["arms"][arm]["near_HIGH"]=high_metrics(radiance[arm],rh,mask)
        row["arms"][arm]["opaque_far_HIGH"]=high_metrics(radiance[arm],rh,far)
    for a in ("fsr9","fsr16"):
        x=row["arms"][a]
        p=row["arms"]["pc16"]
        x["matched_noninferior"]=dict(
            near_high=subset(x["near_HIGH"]["rel_l1"],p["near_HIGH"]["rel_l1"],1.05,.002),
            far_high=subset(x["opaque_far_HIGH"]["rel_l1"],p["opaque_far_HIGH"]["rel_l1"],1.10,.002),
            window=x["R1L"]["failing"]<=p["R1L"]["failing"]+max(5,.05*p["R1L"]["failing"]),
            silhouette=x["R5a_sil_rmse"]<=1.10*p["R5a_sil_rmse"]+1e-9,
            off_target=x["R5b_off_rmse"]<=1.10*p["R5b_off_rmse"]+1e-9)
    if tag==OWN_CASE:
        own=[read(root/f"physical_e3_{j}.npz") for j in range(2)]
        for j in range(2):
            for k in ("e1","e2"):
                nom=np.abs(own[j][k]-ref[j][f"phys_{k}"]).sum()
                den=np.maximum(np.abs(ref[j][f"phys_{k}"]).sum(),1e-20)
                if nom/den>1e-5:
                    raise RuntimeError("Physical component pass does not share the same LOW")
        row["components"]={}
        for arm in ("pc16","fsr9","fsr16"):
            s=[h[f"hl|{arm}_single"] for h in hist]
            t=[h[f"hl|{arm}_global"] for h in hist]
            st=[o["phys_single"] for o in own]
            gt=[rh[i]-st[i] for i in range(2)]
            row["components"][arm]=dict(single=high_metrics(s,st,mask),global_tail=high_metrics(t,gt,mask),
                closure=high_metrics([s[i]+t[i] for i in range(2)],radiance[arm],mask)["rel_l1"])
    row.update(tag=tag,fixture=v["key"],test_class=v["cls"],seed=seed)
    if save:
        row_images={"high_reference":np.mean(rh,axis=0),"full_reference":np.mean(rf,axis=0),
                    "near":mask,"far_opaque":far,"floor":reg["floor"],
                    "r_m":np.linalg.norm(gb["p"][...,:2]-np.array(v["g"]["S"]["c"][:2]),axis=2)}
        for a in ("car_historical","pc16","fsr9","fsr16"):
            row_images[f"high_{a}"]=np.mean(radiance[a],axis=0)
            row_images[f"full_{a}"]=np.mean(mc[a],axis=0)
        if tag==OWN_CASE:
            row_images["single_reference"] = np.mean(st,axis=0)
            row_images["global_reference"] = np.mean(gt,axis=0)
            for a in ("pc16","fsr9","fsr16"):
                for component in ("single","global"):
                    row_images[f"{component}_{a}"]=np.mean([h[f"hl|{a}_{component}"] for h in hist],axis=0)
        out=root/"image_arrays"
        out.mkdir(exist_ok=True)
        deflate(out/f"{tag}_seed{seed}.npz",row_images)
    return row


def evaluate(root, seeds=(1,2)):
    rows=[]
    for seed in seeds:
        for tag,v in views().items():
            rows.append(evaluate_view(root,seed,tag,v,seed==1))
    data={"rows":rows,"counts":{}}
    for seed in seeds:
        entries=[r for r in rows if r["seed"]==seed]
        out={}
        for group in ("FRESH","HELD_SEEN","ALL"):
            test=[r for r in entries if r["test_class"]==group or group=="ALL"]
            out[group]={a:AB.summary(test,a) for a in ARMS}
            for a in ("fsr9","fsr16"):
                out[group][a]["matched_noninferiority"]={
                    k:sum(r["arms"][a]["matched_noninferior"][k] for r in test)
                    for k in test[0]["arms"][a]["matched_noninferior"]}
        data["counts"][seed]=out
    (root/"quality_historical.json").write_text(json.dumps(data,indent=1),encoding="utf-8")
    print("analyzed paired camera views",len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("kind",choices=("components","quality"))
    args=p.parse_args()
    {"components":physical_components,"quality":evaluate}[args.kind](args.root)
