"""Focused geometry, coefficient and event contracts for WL118I."""
import argparse
import json
from pathlib import Path

import numpy as np

from basis118i import estimate,subset,angular,joint
from evaluate118i import coefficients
from retained118i import G,T,F,scene,corpus


def verify(out):
    lr,ptr,xml,_,_ = scene()
    c = corpus(True)
    layout = G.pack(out/"layout.npz")
    sp = layout["query_spatial"]
    an = angular(layout["query_angles"])
    all_phi = joint(sp,an)
    np.testing.assert_allclose(all_phi.sum(1),1.,rtol=1e-7)
    assert (all_phi>=0).all() and (layout["query_row"]>=0).all()
    picks = np.linspace(0,len(layout["row_parent"])-1,8,dtype=int)
    bank = subset(c["bank"],picks,("parent","bin","object","side","start","end"))
    layout = subset(layout,picks,("row_parent",))
    _, source = F.choose_light(lr,"bmw",xml,1,lr.L)
    a = {k:source[k] for k in ("pos","rgb")}
    b = {"pos":(np.asarray(a["pos"])+[.18,.20,-.13]).tolist(),"rgb":[11.,17.,23.]}
    projections = []
    normalizers = []
    for lights in ([a],[b],[a,b],[{**a,"rgb":[0,0,0]}]):
        lr.L = T.P.Lights(lights)
        result = estimate(lr,ptr,bank,layout,256,1769900000)
        projections.append(coefficients(result)["J"])
        normalizers.append(result["mass"])
    a,b,ab,zero = projections
    assert (np.asarray(projections)>=0).all() and (zero==0).all()
    assert min(a.sum(),b.sum())>0
    for m in normalizers[1:]: np.testing.assert_array_equal(normalizers[0],m)
    error = float(np.abs(a+b-ab).sum()/ab.sum())
    assert error<1e-6
    lr.L = T.P.SceneLights(64)
    identity = T.compare_identity(lr,c["meta"]["views"][3][2],"bmw")
    assert max(v["rel_l1"] for v in identity.values())<1e-6
    return dict(positive_partition_of_unity=True,surface_addresses=len(all_phi),unchanged_source_independent_mass=True,
                nonnegative=True,zero_source=True,two_point_superposition_relative_l1=error,event_partition=identity)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    args = ap.parse_args()
    print(json.dumps(verify(args.out),indent=2))
