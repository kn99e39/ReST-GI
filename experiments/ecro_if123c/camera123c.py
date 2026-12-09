"""Actual final HIGH readout of independent WL123C interventions and native controls."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from run123c import REF_ROOT, RP, T, C, to_gpu, loads
from factors123c import tensor_bytes

LUMA = np.array([0.2126, 0.7152, 0.0722])
PHYSICAL = ("phys_e1","phys_e2","phys_h","phys_c7_12","phys_c13_24")


def compact_rep(flat, kp, off):
    return {"kind":"pc","T":T.F(np.ascontiguousarray(flat,dtype=np.float32).ravel()),
            "Kp":T.U(np.asarray(kp,np.uint32)), "off":T.U(np.asarray(off,np.uint32))}


def camera(root, scene, ck):
    """Same historical 512², 4096 spp, b=64 and two seeds. Existing deep labels are external to the model."""
    from ref115 import fresh_views
    from analyzeB115 import view_gate, arm_metrics
    target = root / f"frame_{scene}_{ck}.json"
    if target.exists():
        return
    tag=scene+"_W0"
    _,g,l,cam,seeds=fresh_views()[tag]
    cam=dict(cam,res=C.RES)
    ctx=T.Ctx115(g,"C")
    light=RP.PT.Lights(l)
    with np.load(root/f"tables_{scene}_{ck}.npz") as z:
        kp,off=z["Kp"],z["off"]
        nr=len(kp)
        coarse_k=np.ones(nr,np.uint32)
        coarse_off=np.arange(nr,dtype=np.uint32)*T.NB
        reps={k:compact_rep(z[k],kp,off) for k in ("native","h1","h2_both")}
        reps.update({k:compact_rep(z[k],coarse_k,coarse_off) for k in ("pc","h2_intermediate")})
    import gc
    gc.collect()
    spans=[]
    pairs=[]
    reference=[]
    historical=[]
    for i, seed in enumerate(seeds):
        t=time.perf_counter()
        im=ctx.readout_multi(light,cam,C.RES,4096,seed,reps,b=64)
        RP.dr.sync_thread()
        spans.append(time.perf_counter()-t)
        pairs.append(dict(ro_e1=im["e1"],ro_e2=im["e2"],**{f"hl|{k}":im[k] for k in reps}))
        with np.load(REF_ROOT/"refs"/f"ref_{tag}_{i}.npz") as z:
            meta=json.loads(str(z["meta"]))
            assert meta["seed"] == seed and meta["spp"] == 4096 and meta["K_star"] == 24
            reference.append({k:z[k] for k in PHYSICAL})
        p=REF_ROOT/"stageD"/f"stream_{tag}_{i}.npz"
        if p.is_file():
            with np.load(p) as z:
                historical.append(z[f"hl|{ck}"])
    with np.load(REF_ROOT/"refs"/f"gbuffer_{tag}.npz") as z:
        gb={k:z[k] for k in z.files}
    view,g3,reg,full,images,kap=view_gate(reference,gb,{"g":g,"l":l},list(reps),pairs)
    hi=[sum(x[k].astype(np.float64) for k in PHYSICAL[2:]) for x in reference]
    native = [s["hl|native"] for s in pairs]
    historic_diff = [float(abs(x-y).sum()/max(abs(y).sum(),1e-30)) for x,y in zip(native,historical)]

    def l1(x,y,m):
        return float(abs(x[m]-y[m]).sum()/max(abs(y[m]).sum(),1e-30))

    mask=reg["near"]
    if not mask.any():
        raise RuntimeError(f"{tag} has no historical near-region target")
    hm=sum(hi)/2
    cm=sum(full)/2
    payload={}
    for a in reps:
        h=sum(x[f"hl|{a}"] for x in pairs)/2
        pic=sum(images[a])/2
        metrics=arm_metrics(images[a],full,g3,kap,images["native"],view["contact_valid"])
        payload[a]={
            "near_HIGH_rel_l1":l1(h,hm,mask),"near_complete_rel_l1":l1(pic,cm,mask),
            "far_HIGH_rel_l1":l1(h,hm,reg["far_unchanged"]) if "far_unchanged" in reg else None,
            "HIGH_full_rel_l1":l1(h,hm,np.ones_like(mask,bool)),
            "complete_full_rel_l1":l1(pic,cm,np.ones_like(mask,bool)),
            "R1_near_bias":metrics["b_near"],"R1L_failing":metrics["R1L"]["failing"],
            "historical_passes":metrics["pass"],"all_pass":metrics["all_pass"],
        }
    np.savez_compressed(root/f"frames_{tag}_{ck}.npz", ref_high=hm.astype(np.float32),ref_complete=cm.astype(np.float32),
                        mask_near=mask, **{f"high_{a}":(sum(x[f"hl|{a}"] for x in pairs)/2).astype(np.float32) for a in reps},
                        **{f"complete_{a}":(sum(images[a])/2).astype(np.float32) for a in reps})
    data={"scene":scene,"checkpoint":ck,"camera":tag,"spp":4096,"seeds":seeds,"seconds_per_seed":spans,
          "paired_low_relative_l1":view["low_pairing_rel_l1"],"historical_native_replay_rel_l1":historic_diff,
          "by_arm":payload,
          "scope":"Same checkpoint. H1 changes the sender only. H2 intermediate only uses a coarse final read. H2 both keeps the native refined final read."}
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=1),encoding="utf-8")
    tmp.replace(target)
    print("PAIRED_CAMERA",tag,ck,spans,flush=True)


def glossy_camera(root, scene, ck):
    """Fixed native WL86 camera. Two split ER references, descriptive 256-spp readout."""
    import pt86 as P
    name = root / f"frame_{scene}_{ck}.json"
    if name.exists():
        return
    g, source = P.config(scene)
    cam = dict(P.S.FX["camera"])
    size = cam["res"]
    ctx = P.Ctx(g)
    light = P.Lights(P.S.FX["light_sets"][source])
    seeds = (13238010, 13238011)
    spp = 256
    bundles = {}
    csv = {}
    with np.load(root / f"tables_{scene}_{ck}.npz") as z:
        tabs = {"native":P.fl(z["coarse"].astype(np.float32)), "h1":P.fl(z["pre_head"].astype(np.float32))}
    for label, table in (("ref",None),*tabs.items()):
        pair=[]
        tm=[]
        for seed in seeds:
            start=time.perf_counter()
            m,t=ctx.render(light,"ER",cam,size,spp,seed,"cam" if table is None else "ecro",B=table,b=16)
            d=P.pack(m,size,spp)
            high=d["h" if table is None else "hl"]
            pair.append((high, d["e1"]+d["e2"]+high))
            tm.append(time.perf_counter()-start)
        bundles[label]=np.mean(np.asarray(pair),axis=0)
        csv[label]=tm
    ref=bundles["ref"]
    report={}
    for label in tabs:
        errors=np.abs(bundles[label]-ref).sum(axis=(1,2,3))/np.maximum(np.abs(ref).sum(axis=(1,2,3)),1e-30)
        report[label]={"HIGH_full_rel_l1":float(errors[0]),"complete_full_rel_l1":float(errors[1])}
    np.savez_compressed(root/f"frames_{scene}_{ck}.npz",
                        **{f"{metric}_{label}":b[k] for label,b in bundles.items() for k,metric in enumerate(("high","complete"))})
    name.write_text(json.dumps({"scene":scene,"checkpoint":ck,"seeds":seeds,"spp":spp,"by_arm":report,
        "seconds_per_arm":csv,"scope":"Descriptive matched WL86 renderer reference at reduced SPP. Estimates do not adjudicate the frozen WL86 region gate."},indent=1),encoding="utf-8")
    print("PAIRED_GLOSSY_CAMERA",scene,ck,report,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("scene")
    p.add_argument("checkpoint")
    a=p.parse_args()
    if a.checkpoint.startswith("CAR"):
        camera(a.root,a.scene,a.checkpoint)
    else:
        glossy_camera(a.root,a.scene,a.checkpoint)
