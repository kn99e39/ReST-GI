"""Same native LR3 renderer for all module readout tables and physical depth 3."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lr3_assets125b import BASE,R,setup

OLD=BASE/"results"/"fs125b"/"primary"


def save(p,**d):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp.npz")
    np.savez_compressed(t,**d)
    t.replace(p)


@torch.no_grad()
def run(root):
    r=setup()
    assert r.geo_identity["pmat_equal"] and max(r.geo_identity[k] for k in ("pc","pn","pt","parea"))<1e-4
    with np.load(root/"lr3_modular_tables.npz") as z:
        tables={k:r.handoff(torch.as_tensor(z[k],device=R.DEV)) for k in z.files}
    old=np.load(OLD/"lr3_frames.npz")
    for i,seed in enumerate((5001,5002)):
        dst=root/"render"/"lr3"/"1"/f"static_{i}.npz"
        if dst.exists():
            continue
        low=old[f"A_e1_{i}"]+old[f"A_e2_{i}"]
        existing=root/"reference"/"lr3"/f"static_{i}.npz"
        if not existing.exists():
            a,_=r.ctx.render_deep(r.L,128,seed,3,b=4)
            ref=R.P.pack(a,r.W,r.H,128)
            assert set(ref)=={"e1","e2","h"},ref.keys()
            replay=ref["e1"]+ref["e2"]
            err=float(np.abs(low-replay).sum()/max(np.abs(low).sum(),1e-18))
            assert err<5e-6,err
            hi=old[f"ref_high_{i}"]
            save(existing,low=low.astype(np.float32),event3=ref["h"],tail=hi-ref["h"],high=hi,
                 full=old[f"ref_full_{i}"],roi=old["vertical_contact_proxy"],opaque=old["floor"])
        arms={}
        checks={}
        for k,b in tables.items():
            z=r.readout(b,128,seed,b=4)
            d=float(np.abs(z["e1"]+z["e2"]-low).sum()/max(np.abs(low).sum(),1e-18))
            assert d<5e-6,d
            arms[k]=z["hl"]
            checks[k]=d
        old_names={"F0000":"A","F0100":"C","F0110":"D","F1110":"F"}
        diff={k:float(np.abs(arms[k]+arms["tail"]-old[f"{v}_hl_{i}"]).sum()/
                          np.abs(old[f"{v}_hl_{i}"]).sum()) for k,v in old_names.items()}
        assert max(diff.values())<5e-6,diff
        save(dst,low=low,**arms)
        p=root/"checks"/f"lr3_static_1_{i}.json"
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(dict(low=max(checks.values()),historical=diff),indent=1)+"\n",encoding="utf-8",newline="\n")
        print("Ablation LR3",i,len(arms)-1,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
