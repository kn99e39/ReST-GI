"""Replay comparable half-stream agreement from the retained physical HIGH banks."""

import argparse
import json
from pathlib import Path

import numpy as np

HIGH = ("h", "c7_12", "c13_24", "c25_48", "c49_96")


def half(row, folder, group, keys):
    numerator = None
    count = 0
    for replica in group:
        for tier,record in enumerate(row["reference_replica_paths"][replica]):
            with np.load(folder/f"reference_t{tier}_r{replica}.npz",allow_pickle=False) as data:
                assert int(data["seed"])==record["seed"] and int(data["spp"])==record["spp"]
                subtotal=sum(data[k].astype(np.float64) for k in keys)*record["spp"]
            numerator=subtotal if numerator is None else numerator+subtotal
            count+=record["spp"]
    return numerator/count,count


def compare(root,variant):
    directory = root/variant
    cameras={}
    for tag in ("cam00","cam02","cam03"):
        folder=directory/tag
        row=json.loads((folder/"metrics.json").read_text())
        one,n=half(row,folder,(0,1),HIGH)
        two,m=half(row,folder,(2,3),HIGH)
        assert n==m
        old=np.load(folder/"maps.npz",allow_pickle=False)
        try:
            np.testing.assert_allclose((one+two)*.5,old["ref_high"],rtol=6e-8,atol=1e-12)
        finally:
            old.close()
        cameras[tag]=dict(spp_per_half=n,half_relative_l1=float(np.abs(one-two).sum()/np.abs(two).sum()),
                          signed_energy_difference=float((one-two).sum()/two.sum()))
    target=directory/"reference_halves.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(cameras,indent=2)+"\n")
    tmp.replace(target)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("variant",choices=("original","opaque"))
    a=parser.parse_args()
    compare(a.root,a.variant)
