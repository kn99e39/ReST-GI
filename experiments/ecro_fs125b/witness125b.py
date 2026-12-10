"""Held equal-native-source probe on the learned WL125B weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

from source125b import DEV,Source,configure,json_write
from block125a import dictionary
from data125a import anchors,load_glossy,pt86,read
from fit125a import rel_l1
from model125b import apply_atoms,contract_head,load_trained

@torch.no_grad()
def check(root,seed):
    m=load_glossy(seed)
    ctx=pt86.Ctx(pt86.config("E2_T1")[0])
    gs,tok,f=anchors(m,ctx)
    heads,gain,_=load_trained(root,"er",seed)
    _,bank=dictionary(DEV)
    reference=torch.as_tensor(read(root/"plots"/"witness.npz")["reference"].mean(0),device=DEV)
    result={}
    for mat in (0,1,2):
        ix=torch.where(gs.mat==mat)[0][::12][:20]
        if not len(ix):
            continue
        tt=tok[ix]
        ca={k:f[k][ix] for k in ("a","c")}
        n=len(ix)
        x=torch.zeros((n,64,3),device=DEV)
        x[:,35]=1
        score={}
        truth=reference[1,mat]-reference[0,mat]
        for k,h in heads.items():
            scalar=contract_head(h,tt,ca,x,bank)
            values=[]
            for p in (.1,.9):
                data=Source(torch.arange(n,device=DEV)*64+35,
                         torch.tensor((.5,.5,.5,p),device=DEV).expand(n,-1),
                         torch.ones((n,3),device=DEV),torch.ones(n,device=DEV,dtype=torch.bool))
                z=apply_atoms(gain[k],data,tt)
                values.append(contract_head(h,tt,ca,x,bank,z))
            change=(values[1]-values[0]).mean(0)
            angle=float((change*truth).sum()/(change.norm()*truth.norm()).clamp_min(1e-15))
            q=reference[:,mat,None].expand(2,n,64,3)
            score[k]=dict(direction_cosine=angle,response_delta_l1=rel_l1(change,truth),
                          joint_error=rel_l1(torch.stack(values),q),
                          scalar_error=rel_l1(scalar[None].expand_as(q),q),
                          actual_predicted_delta=float(change.abs().sum()))
        result[str(mat)]=dict(patches=n,arms=score)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    configure()
    result={str(i):check(a.root,i) for i in (1,2)}
    json_write(a.root/"learned_witness.json",result)
