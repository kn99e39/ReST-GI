"""Separate missing sampled support from residual quadrature on Stage B banks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from couple126 import BANK,PRIMARY,NB,KA,configure,make,native,trace_bank,receiver_tensors,moments,tensor,relative
from data125a import read
from ports126 import json_write,npz_write


def pair_codes(ray,patches,receiver_count):
    src=ray["src"]
    slots=len(src)//receiver_count
    pid=np.repeat(np.arange(receiver_count),slots)
    ids=np.searchsorted(patches,src)
    key=(pid*NB+ray["bn"])*len(patches)+ids
    return np.where(src>=0,key,-1)


def one(root,tag):
    stage=read(root/"physical"/f"{tag}.npz")
    comparisons=json.loads((root/f"stageB_{tag}.json").read_text())["stress"]
    reference=read(root/"plots"/f"composition_{tag}_stress.npz")
    ctx,cfg,sss=make(tag)
    hit,_,_=ctx.state_rays()
    group=json.loads(str(stage["meta"]))["groups"]
    patches=np.sort(group["sphere" if sss else "panel"])
    recv=np.array(comparisons["receiver_patches"])
    receiver_rgb=tensor(ctx.mats.states[ctx.G.PMAT[recv]][:,[0,8,16]],torch.float32)
    native_ray=native(ctx,hit,patches,recv,stage)
    have=pair_codes(native_ray,patches,len(recv))
    have=np.unique(have[have>=0])
    _,p,_,w=receiver_tensors(native_ray,len(recv),KA)
    native_action=moments(tensor(native_ray["ref"]).mean(0).reshape(len(recv),-1,3),p,w)*receiver_rgb[:,None,:]/math.pi
    total=0
    observed=0
    for bank in comparisons["dense_geometry_banks"]:
        ray=trace_bank(ctx,recv,patches,cfg,sss,bank["seed"],128)
        mask=tensor(np.isin(pair_codes(ray,patches,len(recv)),have)).reshape(len(recv),-1,1)
        _,p,_,w=receiver_tensors(ray,len(recv),BANK)
        value=tensor(ray["ref"]).mean(0).reshape(len(recv),-1,3)
        scale=receiver_rgb[:,None,:]/(math.pi*len(comparisons["dense_geometry_banks"]))
        total=total+moments(value,p,w)*scale
        observed=observed+moments(value*mask,p,w)*scale
    np.testing.assert_allclose(total.cpu().numpy(),reference["ref"],rtol=3e-6,atol=1e-8)
    np.testing.assert_allclose(native_action.cpu().numpy(),reference["B1"],rtol=3e-6,atol=1e-8)
    missed=total-observed
    residual=native_action-observed
    final=native_action-total
    assert float((residual-missed-final).abs().max())<1e-8
    scale=total.sum().clamp_min(1e-20)
    npz_write(root/"plots"/f"coverage_{tag}.npz",patch=recv,missing=missed.cpu().numpy(),
              quadrature=residual.cpu().numpy(),total_difference=final.cpu().numpy(),
              physical=total.cpu().numpy(),native=native_action.cpu().numpy())
    return dict(missing_action_share=float(missed.sum()/scale),
                observed_key_quadrature_l1_over_total=float(residual.abs().sum()/scale),
                observed_key_quadrature_l1_over_observed=relative(native_action,observed),
                observed_key_quadrature_signed_over_total=float(residual.sum()/scale),
                actual_native_l1=relative(native_action,total),
                actual_native_bias=float(final.sum()/scale),
                reference_replay_l1=relative(total,tensor(reference["ref"])))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    configure()
    cases={}
    for tag in PRIMARY:
        cases[tag]=one(a.root,tag)
        print(tag,cases[tag],flush=True)
    json_write(a.root/"coverage_attribution.json",cases)
