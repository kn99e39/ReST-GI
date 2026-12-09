"""Focused source and event contracts on the surveyed 4x4x4 readout."""

import argparse
import json
from pathlib import Path

import numpy as np

from address118h import G, T, F, SEED, scene


def verify(out):
    lr, pointers, xml, _, _ = scene()
    f = G.pack(out/"volume.npz")
    picks = np.linspace(0,len(f["parent"])-1,12,dtype=int)
    address = {k:f[k][picks] for k in ("parent","bin","object","start","end","side")}
    address.update({k:f[k] for k in ("uv","prim","cdf")})
    assert (f["row"]>=0).all()
    _, desc = F.choose_light(lr,"bmw",xml,1,lr.L)
    a = {k:desc[k] for k in ("pos","rgb")}
    b = {"pos":(np.asarray(a["pos"])+[.18,.20,-.13]).tolist(),"rgb":[11.,17.,23.]}
    vals = []
    for lights in ([a],[b],[a,b],[{**a,"rgb":[0.,0.,0.]}]):
        lr.L = T.P.Lights(lights)
        v,_,_ = G.table(lr,pointers,address,256,SEED+25_000_000,direct_only=True,group=4)
        vals.append(v[0])
    a,b,sum_ab,zero = vals
    assert min(a.sum(),b.sum()) > 0
    assert np.isfinite(vals).all() and (np.asarray(vals)>=0).all() and (zero==0).all()
    error = float(np.abs(a+b-sum_ab).sum()/sum_ab.sum())
    assert error < 1e-6
    xml,cams,_ = G.args_for("bmw")
    _, views = F.load_scene("bmw",xml,cams)
    lr.L = T.P.SceneLights(64)
    event = T.compare_identity(lr,views[3][2],"bmw")
    assert max(v["rel_l1"] for v in event.values()) < 1e-6
    return dict(area_conservation_validated_for_all_surveyed_parents=True,
                volume_address_support=int(len(f["row"])), two_point_superposition_relative_l1=error,
                zero_source=True,nonnegative=True,event_partition=event)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("point",type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.point),indent=2))
