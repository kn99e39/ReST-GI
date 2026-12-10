"""Reuse authenticated LR3 geometry/source arrays with the shared modular operator."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from source125b import DEV,Source,configure,json_write,npz_write
from fit125a import rel_l1
from gpu125a import Kernel
from model125b import load_trained
from modules125b import HISTORY,Modules,cube


@torch.no_grad()
def run(root):
    configure()
    with np.load(HISTORY/"lr3_state.npz") as z:
        d={k:torch.as_tensor(z[k],device=DEV) for k in z.files if k!="source_error"}
    rec=Source(d["slot"].long(),d["uv"],d["power"],torch.ones_like(d["slot"],dtype=torch.bool))
    f={key:d[key] for key in ("a","c","Q","P")}
    gs=SimpleNamespace(N=len(d["token"]),area=d["area"])
    s=SimpleNamespace(model=None,gs=gs,token=d["token"],f=f,cache={"gidx":d["gidx"].long(),"gw":d["gw"]})
    heads,gain,rx=load_trained(HISTORY,"er",1)
    paths=cube(False)
    pipe=Modules(s,heads,gain,rx,Kernel(),paths,sparse=True)
    pipe.set_light(records=rec,scalar=d["source"])
    a,tail=pipe.coarse_reps(paths)
    with np.load(HISTORY/"lr3_tables.npz") as p:
        overlap={k:rel_l1(a[k]+tail,torch.as_tensor(p[v],device=DEV))
                 for k,v in (("0000","A"),("0100","C"),("0110","D"),("1110","F"))}
    assert max(overlap.values())<5e-6,overlap
    npz_write(root/"lr3_modular_tables.npz",tail=tail.cpu().numpy(),**{"F"+k:v.cpu().numpy() for k,v in a.items()})
    json_write(root/"lr3_table_checks.json",dict(original_patches=gs.N,bins=64,rays_per_bin=8,replay=overlap,
                   sender_cache=len(pipe.cached),receiver_cache=len(pipe.recv),source_atoms=len(d["slot"])))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
