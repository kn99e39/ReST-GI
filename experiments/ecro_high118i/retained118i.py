"""WL118I preserved query support and development-only constant controls."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "ecro_high118h"))
import analyze118h as H
from address118h import G, T, F, scene


def locations(server):
    if server:
        base = Path.home()
        return (base/"rest_high118f/results/bmw",base/"rest_high118g/results/bmw",base/"rest_high118h/results")
    base = ROOT/"results"
    return (base/"ecro_high118f/raw69/bmw",base/"ecro_high118g/raw69/bmw",base/"ecro_high118h/raw69")


def corpus(server):
    f, g, h = locations(server)
    inputs = json.loads((HERE/"protocol/retained_inputs.json").read_text(encoding="utf-8"))
    for directory, name in ((f,"F"), (g,"G"), (h,"H")):
        for relative, digest in inputs[name].items():
            assert T.digest(directory/relative)==digest,(name,relative)
    pinned, ids, q, dev, meta = H.corpus(h,g,f)
    point = G.pack(h/"point_witnesses.npz")
    np.testing.assert_array_equal(point["pixel"],q["pixel"])
    np.testing.assert_array_equal(point["view"],q["view"])
    np.testing.assert_array_equal(point["row_8x8"],ids["historical_projected_row"])
    geometry = G.pack(g/"geometry.npz")
    assert geometry["obs_valid"].all() and (geometry["row"]>=0).all()
    bank = G.pack(h/"point/parent.npz")
    source_refs = np.stack([H.refs(f,pinned,ids["index"],s) for s in range(2)])
    previous = list(H.g_banks(g,pinned,0))
    native = np.stack([b["value"][0] for b in previous])
    native[:,353] = G.pack(h/"native_witnesses.npz")["combined_cell"]
    native = native[:,ids["historical_projected_row"]]*q["throughput"][None]
    return dict(q=q,dev=dev,meta=meta,ids=ids,point=point,geometry=geometry,bank=bank,refs=source_refs,
                previous_native=native)


def layer_keys(lr, q, geometry):
    parent = q["slot"]//64
    geo = lr.ctx.G
    depth = np.empty(len(parent))
    other = np.full(len(parent),-1)
    for p in np.unique(parent):
        begin = geo.P_TOFF[p]; stop = begin+geo.P_TCNT[p]
        start = geo.T_V0[begin:stop]
        points = np.concatenate((start,start+geo.T_E1[begin:stop],start+geo.T_E2[begin:stop]))
        lo,hi = points.min(0),points.max(0)
        remaining = np.argsort(-(hi-lo),kind="stable")[-1]
        chosen = np.flatnonzero(parent==p)
        middle = (lo[remaining]+hi[remaining])/2
        depth[chosen] = q["position"][chosen,remaining]>=middle
        hits = chosen[geometry["alt_prim"][chosen]>=0]
        obj = geo.POBJ[p]
        _,_,v,f,_,_ = lr.ctx.meshes[obj]
        tri = v[f[geometry["alt_prim"][hits]]]
        pos = tri[:,0] + np.einsum("ni,nij->nj",geometry["alt_uv"][hits],tri[:,1:] - tri[:,:1])
        other[hits] = pos[:,remaining]>=middle
    return geometry["row"]*2+depth.astype(int), (other>=0)&(depth!=other)


def fits(raw,throughput,weights,dev,key):
    prediction = np.zeros((4,len(key),3))
    available = np.isin(key,key[dev])
    for i in np.unique(key[dev]):
        selected = dev&(key==i)
        weight = weights[selected,None]*np.square(throughput[selected])
        constant = np.sum(raw[:,selected]*weight[None],axis=1)/np.maximum(weight.sum(0),1e-30)
        hit = key==i
        prediction[:,hit] = constant[:,None]*throughput[None,hit]
    return prediction,available


def diagnose(c, depth, separated):
    q, dev = c["q"],c["dev"]
    base = c["geometry"]["row"]
    tp,w = q["throughput"],q["population_weight"]
    cohort = (~dev)&(q["region"]==0)&(c["geometry"]["alt_prim"]>=0)
    hot = c["refs"][1,:,1].mean(0)*tp
    energy = hot.sum(-1)*w
    report = dict(queries=len(base),dev_queries=int(dev.sum()),evaluation_queries=int((~dev).sum()),
                  depth_split=dict(collision_count=int(cohort.sum()),separated=int((cohort&separated).sum()),
                  separated_energy_fraction=H.ratio(energy[cohort&separated].sum(),energy[cohort].sum()),
                  surveyed_rows=[len(np.unique(base)),len(np.unique(depth))],
                  all_cell_rgb_bytes_upper_bound=2*856320),sources={})
    render = {}
    for s in range(2):
        summary = report["sources"][s] = {}
        history = c["previous_native"] if s==0 else c["point"]["projected"]
        for index, label in enumerate(("Qexact","Qbin")):
            raw_ref = c["refs"][s,:,index]
            target = raw_ref*tp[None]
            energy = target.mean(0).sum(1)*w
            a,asup = fits(raw_ref,tp,w,dev,base)
            b,bsup = fits(raw_ref,tp,w,dev,depth)
            for region,r in ((0,"principal"),(1,"other_headlight")):
                mask = ~dev&(q["region"]==region)
                matched = mask&bsup
                plain = mask&asup
                summary[f"{label}/{r}"] = dict(
                    projected_fit_coverage=H.ratio(energy[plain].sum(),energy[mask].sum()),
                    split_fit_coverage=H.ratio(energy[matched].sum(),energy[mask].sum()),
                    full_oracle=H.score(history[:,mask],target[:,mask],w[mask]),
                    projected_on_own_support=H.score(a[:,plain],target[:,plain],w[plain]),
                    same_support=dict(oracle=H.score(history[:,matched],target[:,matched],w[matched]),
                        projected_fit=H.score(a[:,matched],target[:,matched],w[matched]),
                        split_fit=H.score(b[:,matched],target[:,matched],w[matched])))
            render[f"source{s}_{label}_constant"]=a
            render[f"source{s}_{label}_split"]=b
            render[f"source{s}_{label}_supported"]=bsup
    return report,render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    c = corpus(True)
    lr,_,_,_,_ = scene()
    depth,separated = layer_keys(lr,c["q"],c["geometry"])
    report,arr = diagnose(c,depth,separated)
    T.save(args.out/"stage_a_witnesses.npz",depth=depth,separated=separated,**arr)
    (args.out/"stage_a.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("STAGE_A",report["depth_split"],flush=True)
