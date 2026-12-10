"""Component-only diagnostic using the original qualified WL121 dielectric optics."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from source125b import DEV,HERE,SHAPE,configure,encode,json_write,npz_write,quadrature_xyz
from physics125b import atom,draws
from fit125a import rel_l1

for folder in ("ecro_rc121","ecro_cl122"):
    sys.path.insert(0,str(HERE.parent/folder))
import eval121 as E
import geom121 as G
from layout121 import ObjectLayout

NGRID=20


@torch.no_grad()
def camera_space(body,lay,pid,bn,coords):
    pids=torch.full((len(coords),),pid,device=DEV,dtype=torch.long)
    bins=torch.full_like(pids,bn)
    q=coords.double()
    p,nn,face=lay.patch_point(pids,q[:,0],q[:,1])
    w=lay.bin_dir(pids,bins,q[:,2],q[:,3])
    valid=G.dot(nn,w)>0
    assert valid.all()
    out=torch.zeros((len(q),5*NGRID*NGRID),device=DEV,dtype=torch.float32)
    ray=torch.arange(len(q),device=DEV)
    step=torch.tensor(G.FACE_SIZE,device=DEV)
    for _,origin,direction,tau in G.object_exits(body,p,face,-w):
        f,x,y,_=G.room_hit(origin,direction,None)
        den=step[f.clamp_min(0)]
        a=(x*NGRID/den[:,0]-.5).clamp(0,NGRID-1.000001)
        b=(y*NGRID/den[:,1]-.5).clamp(0,NGRID-1.000001)
        tx=a.floor().long()
        ty=b.floor().long()
        fa=a-tx
        fb=b-ty
        for d,wgt in ((0,(1-fa)*(1-fb)),(1,fa*(1-fb)),(NGRID,(1-fa)*fb),(NGRID+1,fa*fb)):
            k=f.clamp_min(0)*(NGRID**2)+ty*NGRID+tx+d
            out[ray,k]+=(tau*wgt*(f>=0)).float()
    return out


def diagnostic(name):
    shape,center,kind,*_=E.OBJECTS[name]
    body=G.lens_body(center,kind) if shape=="lens" else G.sphere_body(center,kind)
    lay=ObjectLayout(shape,center,"E")
    assert lay.NB==64
    # Choose a patch with its normal closest to the upper vertical and
    # directions well inside the native hemisphere. Same original cell.
    pid=int(lay.PN[:,1].argmax())
    bn=51
    nodes=quadrature_xyz()
    table=camera_space(body,lay,pid,bn,nodes)
    sub=draws(16384,125732)
    scalar=camera_space(body,lay,pid,bn,sub).mean(0)
    data=[]
    for i,center in enumerate(((.22,.38,.26,.25),(.75,.65,.74,.81))):
        ctr=torch.as_tensor(center,device=DEV)
        s=ctr+(draws(2048,125806+i)-.5)*.21
        a=ctr+(draws(6144,125907+i)-.5)*.21
        b=ctr+(draws(6144,125989+i)-.5)*.21
        k=encode(atom(s,bn),1)[0,bn,:,0]/len(s)
        y0=camera_space(body,lay,pid,bn,a).mean(0)
        y1=camera_space(body,lay,pid,bn,b).mean(0)
        exact=camera_space(body,lay,pid,bn,s).mean(0)
        data.append((y0,y1,k@table,exact))
    arr=torch.stack([torch.stack(x) for x in data])
    ref=arr[:,:2].mean(1)
    src_eval=arr[:,2]
    best=ref.mean(0)
    info=dict(native_patch=pid,native_bin=bn,patches=lay.NP,original_bins=lay.NB,
        seed_rule="2048 native-input atom samples, two independent 6144 sample physical halves per case",
        split_l1=[rel_l1(x,y) for x,y,_,_ in arr],
        scalar_uniform_l1=[rel_l1(scalar,v) for v in ref],
        scalar_equal_source_oracle_l1=[rel_l1(best,v) for v in ref],
        functional_oracle_l1=[rel_l1(x,v) for x,v in zip(src_eval,ref)],
        relative_deposited_energy_error=[float((x.sum()-v.sum()).abs()/v.sum()) for x,v in zip(src_eval,ref)],
        native_atom_oracle_l1=[rel_l1(x,v) for x,v in zip(arr[:,3],ref)],
        reference_action_difference=rel_l1(ref[0],ref[1]))
    return info,dict(reference=ref.reshape(2,5,NGRID,NGRID).cpu().numpy(),
                     functional=src_eval.reshape(2,5,NGRID,NGRID).cpu().numpy())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    configure()
    result={}
    for name in ("S","LZ"):
        info,arrays=diagnostic(name)
        result[name]=info
        npz_write(a.root/"plots"/f"dielectric_{name}.npz",**arrays)
    json_write(a.root/"dielectric.json",result)
    print("Component-only WL121 dielectric:",result,flush=True)
