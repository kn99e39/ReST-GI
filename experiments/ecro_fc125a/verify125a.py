"""Check delivered run coverage, numerical replay, and reproducible output hashes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from block125a import ASSETS,json_write
from backend124 import D115
from render125 import registry


def obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify(root):
    result=obj(root/"manifest.json")
    for f,h in result["sha256"].items():
        assert sha(ASSETS/f)==h,f
    arts=[]
    refs=[]
    for source,views,res in (("sss",registry(),512),("er",("E2_T0","E2_T1"),256)):
        for seed in (1,2):
            for tag in views:
                root_file=root/"render"/source/str(seed)
                for stream in (0,1):
                    p=root_file/f"{tag}_{stream}.npz"
                    with np.load(p) as f:
                        key="hl|B7" if source=="sss" else "B7"
                        a=f[key]
                        assert a.shape==(res,res,3)
                        assert np.isfinite(a).all() and (a>=0).all()
                    arts.append(p)
                if source=="sss":
                    d=obj(root_file/f"{tag}_prep.json")
                    assert max(d["replay"].values())<5e-6
    data=obj(root/"sss_quality.json")
    assert len(data)==20
    assert all(max(row["split"]["closure"]["B7"])<5e-6 for row in data if "split" in row)
    for seed in (1,2):
        assert set(obj(root/f"er_quality_{seed}.json"))=={"E2_T0","E2_T1"}
        assert obj(root/f"runtime_{seed}.json")["repeats"]==5
    for tag,v in registry().items():
        if v["cls"]=="HELD_SEEN":
            from backend124 import D114
            refs.extend(D114/"stageB"/f"stream_{tag}_{i}.npz" for i in (0,1))
            refs.append(D114/"stageB"/f"gbuffer_{tag}.npz")
        else:
            refs.extend(D115/"refs"/f"ref_{tag}_{i}.npz" for i in (0,1))
            refs.append(D115/"refs"/f"gbuffer_{tag}.npz")
    refs.extend(ASSETS/"results"/"fsr124"/"primary"/f"physical_e3_{i}.npz" for i in (0,1))
    arts.extend(root.glob("training/*/*/*.pt"))
    arts.extend(root.glob("physical/*.npz"))
    arts.extend(root.glob("plots/*.npz"))
    with np.load(root/"physical"/"glossy_er.npz") as x:
        m=((x["held0"]+x["held1"])*.5).transpose(0,3,1,2)
    u=np.linalg.svd(m,compute_uv=False)
    bounds={str(i):{str(r):float(np.sqrt(np.sum(u[i,:,r:]**2)/np.sum(u[i]**2)))
                   for r in (8,14,16)} for i in range(len(u))}
    json_write(root/"rank_lower_bound.json",dict(reference="mean of held planar ER matrices",
        metric="Smallest relative Frobenius error at each rank, allowing signed factors",material=bounds))
    phases={p.name[6:]:obj(p)["seconds"] for p in root.glob(".done-*")}
    max_low=max(x["low_pairing_rel_l1"] for x in data)
    assert max_low<5e-6
    json_write(root/"verified_provenance.json",dict(verified_camera_streams=48,stage_duration_s=phases,
        max_camera_LOW_relative_difference=max_low,
        outputs_sha256={str(p.relative_to(root)):sha(p) for p in arts},
        camera_reference_sha256={str(p.relative_to(ASSETS)):sha(p) for p in refs}))
    print("Verified",len(arts),"run artifacts and",len(refs),"camera reference assets",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    verify(p.parse_args().root)
