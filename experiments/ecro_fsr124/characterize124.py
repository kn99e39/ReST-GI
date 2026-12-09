"""Use historical WL115 SELECTION split integrals for Stage A characterization.

This does not use the primary fit/evaluation split and never interprets a
cell average as a point sample. Some spatial bins are partially visible,
so quantitative footprint fits use only near-complete valid domains.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from basis124 import cell_design, positive_lsq

LUM = np.array([0.2126,0.7152,0.0722])
FIX = ("F0","F1","F2","F3","SEQ_A_lift_3","SEQ_C_independent_3")


def tile(x):
    """[patch, 1024 fine spatial cells, bin, channel] -> [patch,4x4 domain,bin,8,8,channel]."""
    n,k,nb,c=x.shape
    assert k==1024
    return x.reshape(n,4,8,4,8,nb,c).transpose(0,1,3,5,2,4,6).reshape(n,16,nb,8,8,c)


def analyze(path):
    with np.load(path) as z:
        meta=json.loads(str(z["meta"]))
        n=meta["n"]/2
        counts=[tile(z[f'w{i}'][...,None])[...,0] for i in (0,1)]
        layouts=[]
        for h in (0,1):
            rgb=np.stack([z[f"HF{h}{c}"] for c in range(3)],-1)
            layouts.append(tile(rgb)/(np.maximum(counts[h],1)[...,None]))
    x,y=layouts
    available=((counts[0]>=0.985*n)&(counts[1]>=0.985*n)).all(axis=(-2,-1))
    lum=(x+y)@LUM/2
    valid_signal=available & (lum.mean((-2,-1))>1e-5)
    # Highest-curvature development rows also include bright/dark boundary cases.
    # State this explicitly so it cannot be reported as a population estimate.
    flat=np.flatnonzero(valid_signal)
    score=(lum.max((-2,-1))-lum.min((-2,-1))).ravel()
    flat=flat[np.argsort(score[flat])[-min(len(flat),384):]]
    xx=x.reshape((-1,8,8,3))[flat].astype(np.float64)
    yy=y.reshape((-1,8,8,3))[flat].astype(np.float64)
    signal=(xx+yy)*0.5
    def rms(p,q):
        return float(np.sqrt(np.square(p-q).sum()/max(np.square(q).sum(),1e-30)))
    sx,sy=np.diff(signal,axis=2),np.diff(signal,axis=1)
    aa=np.square(sx).sum(axis=(1,2,3))
    bb=np.square(sy).sum(axis=(1,2,3))
    peak=(signal@LUM).reshape(len(flat),64)
    z=peak.argmax(1)
    result={
        "fixture":meta["key"],"physical_file":path.name,"selected_rows":len(flat),
        "available_complete_rows":int(available.sum()),"range_p50_relative_to_mean":float(np.median(np.ptp(peak,axis=1)/peak.mean(1))),
        "anisotropy_p50":float(np.median((np.maximum(aa,bb)+1e-20)/(np.minimum(aa,bb)+1e-20))),
        "curvature_to_gradient_rms":float(np.sqrt((np.square(np.diff(sx,axis=2)).mean()+np.square(np.diff(sy,axis=1)).mean())/
                                               max(np.square(sx).mean()+np.square(sy).mean(),1e-30))),
        "boundary_peak_fraction":float(np.mean((z%8==0)|(z%8==7)|(z//8==0)|(z//8==7))),
        "split_relative_rms":rms(xx,yy),
    }
    # Fit one independent archived half, evaluate against the other on footprint
    # averages. This measures pilot conditioning and signal, not point fidelity.
    pc=xx.reshape(-1,4,2,4,2,3).mean((2,4)).repeat(2,1).repeat(2,2)
    base=xx.mean((1,2),keepdims=True)
    result["constant_and_PC16_pilot_rms"]=[rms(base,yy),rms(pc,yy)]
    for k in (3,4):
        a=cell_design(8,k)
        coeff, resid=positive_lsq(a,xx.reshape(-1,64,3))
        result[f"degree1_knots_{k}"]={
            "rms":rms((a@coeff).reshape(-1,8,8,3),yy),
            "design_condition":float(np.linalg.cond(a)),"kkt_max":float(resid.max()),
        }
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=[]
    for f in sorted(a.root.glob("cf_*.npz")):
        with np.load(f) as z:
            key=json.loads(str(z["meta"]))["key"]
        if key in FIX:
            row=analyze(f)
            rows.append(row)
            print(key,row["split_relative_rms"],row["constant_and_PC16_pilot_rms"],
                  [row[f"degree1_knots_{k}"]["rms"] for k in (3,4)],flush=True)
    assert len(rows)==len(FIX)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({"scope":"historical selection; uniform-footprint pilot only", "fixtures": rows},indent=2),encoding="utf-8")
