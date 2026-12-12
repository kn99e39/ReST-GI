"""Independent held-area response for eligible full-training checkpoints.

For each held-out panel (16-19, protocol "render") and camera: an independent physical camera Balance MIS reference
(WL118K camera118k.trace, two independent halves), the matching native MIS oracle table (two independent 512-proposal halves,
pooled), and every eligible learned checkpoint's table (Single Flight + Global from the unchanged model86 apply), all read out
by the unchanged native frame9 with common camera samples. Errors are split into native approximation (oracle vs physical),
generator error (learned vs oracle) and their total (learned vs physical), for HIGH and the full frame, at 1x1 / 4x4 / 16x16.
Single / Global table errors against the oracle halves are reported per panel. LOW is shared by construction (frame9 events
1-2 do not read the table).
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from area127 import T
from dataset127 import encoded
from pilot127 import bank, pool
from qualify127 import rel
from scene127 import HOME, activate_scene_light, digest, lights, save

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ecro_lr3_102"))
sys.path.insert(0,str(HERE.parent/"ecro_mis118k"))
sys.path.insert(0,str(HERE.parent/"ecro_learn118d"))
from camera118k import HIGH, NativeDomain, sums, trace
from eval118d import T as learner, load_model

RES=(640,360)
PANELS=(16,17,18,19)
BMW_VIEWS=(0,2,3)
REF_SPP=512          # per physical half (two halves)
TABLE_SPP=512        # per oracle half (two halves)
FRAME_SPP=512        # native frame9 readout
FINAL_STEP=24000
FULL="full"
SEED_OFFSET=0
CAM_PATH=HOME/"bmw27_scenes/scene_v2_original/export_bmw118b.json"


def physical(lr,sensor,seed,spp):
    """Camera Balance MIS reference -> (4, H, W, 3): directly visible emission, e1, e2, HIGH."""
    width=RES[0]*RES[1]
    acc={}
    batch=min(16,spp)
    for j in range(spp//batch):
        rng=T.rng_for(width*batch,seed,j)
        ray,pix=lr.gen_rays(sensor,RES,batch,rng)
        tiles=sums(trace(NativeDomain(lr.ctx),ray,rng),pix,RES)
        for name,value in tiles.items():
            acc[name]=acc.get(name,0.)+value
    return np.stack([acc["e0"]/spp,acc["e1"]/spp,acc["e2"]/spp,sum(acc[k] for k in HIGH)/spp])


def binned(im, factor):
    return np.add.reduceat(np.add.reduceat(im,np.arange(0,im.shape[0],factor),axis=0),
                           np.arange(0,im.shape[1],factor),axis=1)


def frame(lr,table,sensor,stamp):
    """frame9 -> (3, H, W, 3): e1, e2, HIGH (table readout)."""
    lr.set_table(table)
    return lr.frame9(None,RES,FRAME_SPP,stamp,b=16,sens=sensor).reshape(3,3,RES[1],RES[0]).transpose(0,2,3,1)


def summarize(p,o,t,h0,h1):
    """p learned, o native oracle (frame9 (3,H,W,3)); t physical mean, h0/h1 halves ((4,H,W,3), index 0 = e0)."""
    scales=(1,4,16)
    high=lambda x: x[-1]
    full_p,full_o=p.sum(0),o.sum(0)
    full_t=t[1:].sum(0)                       # e1 + e2 + HIGH; directly visible emission (e0) excluded on both sides
    return dict(high_learned_vs_native={k:rel(binned(high(p),k),binned(high(o),k)) for k in scales},
                high_native_vs_physical={k:rel(binned(high(o),k),binned(high(t),k)) for k in scales},
                high_learned_vs_physical={k:rel(binned(high(p),k),binned(high(t),k)) for k in scales},
                high_physical_half_l1={k:rel(binned(high(h0),k),binned(high(h1),k)) for k in scales},
                full_learned_vs_physical={k:rel(binned(full_p,k),binned(full_t,k)) for k in scales},
                full_native_vs_physical={k:rel(binned(full_o,k),binned(full_t,k)) for k in scales},
                high_learned_over_native=float(high(p).sum()/max(high(o).sum(),1e-30)),
                high_native_over_physical=float(high(o).sum()/max(high(t).sum(),1e-30)),
                high_learned_over_physical=float(high(p).sum()/max(high(t).sum(),1e-30)),
                low_e1_e2_native_vs_physical=rel(o[0]+o[1],t[1]+t[2]))


def eligible(full):
    rows=[]
    for result in sorted((full/"runs").glob("*/result.json")):
        state=json.loads(result.read_text())
        if state["status"]=="completed" and state["last_step"]==FINAL_STEP:
            rows.append((result.parent,state))
    return rows


def run(root, kind):
    home=root/kind
    full=home/FULL
    out=full/"held"
    out.mkdir(exist_ok=True)
    jobs=eligible(full)
    lr=T.L3.LR3(str(home/"scene.xml"))
    emitters=lights(lr)
    gs, rows=learner.geostate(full/"mis")
    geom=learner.input_state(gs)
    if kind=="bmw":
        views=list(json.loads(CAM_PATH.read_text())["cameras"].values())
        cams=[(i,T.L3.sensor(views[i],RES)) for i in BMW_VIEWS]
    else:
        cams=[(0,lr.scene.sensors()[0])]
    models={job.name:load_model(job,rows)[0] for job,_ in jobs}
    shas={j.name:digest(j/"model.pt") for j,_ in jobs}
    summary=dict(scene=kind,jobs=[j.name for j,_ in jobs],panels=list(PANELS),views=[v for v,_ in cams],res=list(RES),
                 ref_spp_per_half=REF_SPP,table_spp_per_half=TABLE_SPP,frame_spp=FRAME_SPP,checkpoints=shas,
                 cameras=str(CAM_PATH) if kind=="bmw" else "scene sensor 0",
                 cameras_sha256=digest(CAM_PATH) if kind=="bmw" else digest(home/"scene.xml"),rows={})
    for index in PANELS:
        activate_scene_light(lr,index)
        directory=out/f"panel_{index}"
        directory.mkdir(exist_ok=True)
        offset=1289900000+SEED_OFFSET+(kind=="lr3")*10000+100*index
        a,b=[bank(directory/f"oracle{r}.npz",lr,emitters[index],TABLE_SPP,offset+r,"mis") for r in range(2)]
        native=pool(a,b)
        shape=(lr.N,T.P.NB,3)
        oracle_table=(native["f2"]+native["fhF"]).reshape(shape)
        src=encoded(home/"sources",index)
        source_tensor=torch.as_tensor(src,device="cuda")[None]
        tables={}
        for name,model in models.items():
            path=directory/f"table_{name}.npz"
            if path.exists():
                with np.load(path) as z:
                    if str(z["checkpoint_sha256"])!=shas[name]:
                        path.unlink()
            if not path.exists():
                torch.cuda.synchronize(); tick=time.perf_counter()
                with torch.no_grad():
                    factors=model.factors(geom)
                    f2=model.apply(factors,gs,source_tensor,use_global=False)[0].cpu().numpy()
                    fh=model.apply(factors,gs,source_tensor,use_single=False)[0].cpu().numpy()
                torch.cuda.synchronize()
                T.save(path,f2=f2,fh=fh,seconds=time.perf_counter()-tick,checkpoint_sha256=shas[name])
                del factors
            with np.load(path) as z:
                tables[name]=dict(f2=z["f2"],fh=z["fh"],seconds=float(z["seconds"]))
        table_rows={}
        for name,t in tables.items():
            h=[(x["f2"].reshape(shape),x["fhF"].reshape(shape)) for x in (a,b)]
            table_rows[name]=dict(
                single_l1_to_oracle=rel(t["f2"],native["f2"].reshape(shape)),
                global_l1_to_oracle=rel(t["fh"],native["fhF"].reshape(shape)),
                whole_l1_to_oracle=rel(t["f2"]+t["fh"],oracle_table),
                oracle_half_l1={c:rel(h[0][i] if c!="whole" else h[0][0]+h[0][1],h[1][i] if c!="whole" else h[1][0]+h[1][1])
                                for i,c in ((0,"single"),(1,"global"),(2,"whole"))},
                single_over_oracle=float(t["f2"].sum()/max(native["f2"].sum(),1e-30)),
                global_over_oracle=float(t["fh"].sum()/max(native["fhF"].sum(),1e-30)),
                factor_apply_seconds=t["seconds"],table_bytes=int(t["f2"].nbytes+t["fh"].nbytes))
        for view,sensor in cams:
            file=directory/f"physical_{view}.npz"
            if not file.exists():
                tick=time.perf_counter()
                refs=[physical(lr,sensor,offset+10+view*4+r,REF_SPP) for r in range(2)]
                T.save(file,ref=np.asarray(refs,np.float32),seconds=time.perf_counter()-tick)
            with np.load(file) as field:
                h0,h1=field["ref"].astype(np.float64)
            truth=.5*(h0+h1)
            stamp=offset+50+view
            frames=directory/f"frames_{view}.npz"
            record=directory/f"metrics{view}.json"
            if record.exists():
                cached=json.loads(record.read_text())
                if set(cached)==set(tables) and all(cached[k]["checkpoint_sha256"]==shas[k] for k in cached):
                    summary["rows"][f"{index}_{view}"]=cached
                    continue
            tick=time.perf_counter()
            oracle=frame(lr,oracle_table,sensor,stamp)
            oracle_seconds=time.perf_counter()-tick
            stats={}
            images=dict(oracle=oracle.astype(np.float32),physical=truth.astype(np.float32),
                        physical_half_high=np.stack([h0[-1],h1[-1]]).astype(np.float32))
            for name,t in tables.items():
                tick=time.perf_counter()
                learned=frame(lr,t["f2"]+t["fh"],sensor,stamp)
                elapsed=time.perf_counter()-tick
                stats[name]=dict(summarize(learned,oracle,truth,h0,h1),**table_rows[name],checkpoint_sha256=shas[name],
                                 native_readout_seconds_learned=elapsed,native_readout_seconds_oracle=oracle_seconds)
                images[f"learned_{name}"]=learned.astype(np.float32)
            T.save(frames,**images)
            save(record,stats)
            summary["rows"][f"{index}_{view}"]=stats
            print("HELD",kind,index,view,{k:round(v["high_learned_vs_native"][16],4) for k,v in stats.items()},flush=True)
    save(out/"summary.json",summary)
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("scene",choices=("bmw","lr3"))
    a=ap.parse_args()
    run(a.root,a.scene)
