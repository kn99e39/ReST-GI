"""Descriptive cross-scene probe. Sender weights come from frozen ER WL125B runs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from source125b import DEV,Source,configure,encode,json_write,npz_write
from block125a import dictionary
from fit125a import rel_l1
from gpu125a import Kernel
from model125b import apply_atoms,distinct_out,load_trained
from render125b import section
from train125a import native


@torch.no_grad()
def run(root,seed):
    configure()
    with np.load(root/"lr3_state.npz") as z:
        d={k:torch.as_tensor(z[k],device=DEV) for k in z.files if k!="source_error"}
    n=len(d["token"])
    gidx=d["gidx"].long()
    f={k:d[k] for k in ("a","c")}
    net,gain,receiver=load_trained(root,"er",seed)
    sender=net["B7"].compact(d["token"])
    recv=receiver.compact(d["token"])
    kernel=Kernel()
    bits,_=dictionary(DEV)
    u=torch.einsum("nicr,nic->ncr",f["c"],d["source"])
    q=torch.einsum("ncpr,ncr,n->cp",d["Q"],u,d["area"])
    global_=torch.einsum("ncrp,cp->ncr",d["P"],q)
    def render(bq,functional):
        e=(bq.reshape(-1,3)[gidx]*d["gw"]).reshape(n,64,8,3).sum(2)
        if functional:
            return kernel.apply(recv,bits,e)+torch.einsum("nocr,ncr->noc",f["a"],global_)
        y=torch.einsum("nmcr,nmc->ncr",f["c"],e)
        return torch.einsum("nocr,ncr->noc",f["a"],y+global_)
    a=native(f["a"],f["c"],d["source"])
    cs=kernel.apply(sender,bits,d["source"])
    order=torch.argsort(d["slot"])
    slot=d["slot"][order].long()
    boundaries=torch.searchsorted(slot,torch.arange(0,n,96,device=DEV)*64).cpu().tolist()
    boundaries.append(len(slot))
    blocks=[]
    for j,i in enumerate(range(0,n,96)):
        view=slice(i,min(i+96,n))
        lanes=order[boundaries[j]:boundaries[j+1]]
        atoms=Source(d["slot"][lanes].long()-i*64,d["uv"][lanes],d["power"][lanes],
                     torch.ones(len(lanes),device=DEV,dtype=torch.bool))
        b=apply_atoms(gain["B7"],atoms,d["token"][view])
        p=section(sender,view)
        blocks.append(distinct_out([kernel.apply(p,bits,val) for val in b.unbind(1)]))
    enriched=torch.cat(blocks)
    parts=dict(A=render(a,False),C=render(cs,False),D=render(cs,True),F=render(enriched,True))
    npz_write(root/"lr3_tables.npz",**{k:x.cpu().numpy() for k,x in parts.items()})
    json_write(root/"lr3_transfer.json",dict(patches=n,bins=64,rays_per_bin=8,
        scope="Exploratory no-refit transfer of controlled-scene sender/receiver to the LR3 VDEN baseline",
        source_effect_Bq=rel_l1(enriched,cs),source_effect_final_table=rel_l1(parts["F"],parts["D"])))
    print("LR3 functional transport states",n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int,default=1)
    a=p.parse_args()
    run(a.root,a.seed)
