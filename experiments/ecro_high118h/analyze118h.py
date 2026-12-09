"""Stage A inference on the original independent WL118G queries."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from address118h import G, T

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ("parent", "projected", "volume")
RECORD = 353


def cross(samples, weights):
    return float(np.mean([np.sum(samples[i]*samples[j]*weights[:,None])
                         for i,j in combinations(range(len(samples)),2)]))


def ratio(num, den):
    return float(num/den) if den > 0 else None


def score(p, ref, w):
    scale = cross(ref, w)
    if scale <= 0:
        return dict(n=len(w), qualified=False)
    residual = cross(p-ref, w)
    mean = lambda a: np.sum(a*w[:,None], dtype=np.float64)
    noise = lambda a: np.sqrt(mean(a.var(0, ddof=1))/len(a)/scale)
    rp, rr = noise(p), noise(ref)
    replica = np.sum((p-ref)*w[None,:,None], axis=(1,2))
    den = mean(ref.mean(0))
    return dict(n=len(w), rms=float(np.sqrt(max(residual,0.)/scale)), residual_squared=residual,
                reference_squared=scale, bias=ratio(replica.mean(),den),
                bias_se=ratio(replica.std(ddof=1)/np.sqrt(len(p)),den),
                prediction_noise=float(rp), reference_noise=float(rr), qualified=bool(max(rp,rr)<=.15))


def load_auth(path, inputs, key):
    assert T.digest(path) == inputs[key], path
    return G.pack(path)


def corpus(folder, g_path, f_path):
    point = folder / "point"
    inputs = json.loads((HERE/"protocol/retained_inputs.json").read_text(encoding="utf-8"))
    keys = G.pack(point/"identities.npz")
    index = keys["index"]
    f = f_path/"queries.npz"
    original = load_auth(f,inputs["F"],f.name)
    q = {k:v[index] for k,v in original.items() if k != "keys"}
    identity = json.loads((g_path/"identity.json").read_text())
    assert T.digest(g_path/"identity.json") == inputs["G"]["identity.json"]
    meta = identity["previous"]
    dev = np.array([v[0] == "development" for v in meta["views"]])[q["view"]]
    return inputs, keys, q, dev, meta


def refs(f_path, inputs, index, source):
    banks = []
    for j in range(4):
        path = f_path/f"tier1_source{source}_replica{j}.npz"
        banks.append(load_auth(path, inputs["F"],path.name)["ref"][:,index])
    return np.asarray(banks,dtype=float)


def g_banks(path, inputs, source):
    records = []
    for j in range(4):
        p = path/f"tier1_source{source}_replica{j}.npz"
        records.append(load_auth(p,inputs["G"],p.name))
    return records


def within_address(ref,w,address):
    """Weighted variation left within each observed key, given the Qbin samples."""
    remaining = ref.copy()
    for a in np.unique(address):
        sel = address == a
        mu = np.average(ref[:,sel],axis=1,weights=w[sel])
        remaining[:,sel] -= mu[:,None]
    energy = cross(ref,w)
    if energy <= 0:
        return None
    return float(np.sqrt(max(cross(remaining,w),0.)/energy))


def point_report(folder, g_path, f_path):
    point = folder/"point"
    preflight = json.loads((point/"preflight.json").read_text())
    inputs, keys, q, dev, meta = corpus(folder,g_path,f_path)
    reference = refs(f_path,inputs,keys["index"],1)
    tp = q["throughput"]
    work = reference * tp[None,None]
    p = q["population_weight"]
    old = g_banks(g_path,inputs,1)
    historical = np.stack([r["value"][0] for r in old])
    row = {arm:G.pack(point/f"{arm}.npz")["row"] for arm in ARMS}
    row["projected"] = keys["historical_projected_row"]
    primary = (~dev)&(q["region"]==0)
    result = dict(preflight=preflight, sampling={}, strata={}, by_view={}, point_deficient=[])
    if not preflight["preflight_eligible"]:
        return dict(result, mechanism_gate=False, reason="preflight_ineligible")
    tables = {}
    for arm, r in row.items():
        assert (r>=0).all()
        if arm == "projected":
            table = historical
            reports = [dict(spp=int(a["spp"]),seed=int(a["seed"]),seconds=float(a["seconds"][0])) for a in old]
            tier = 0
        else:
            tier = int(all((point/f"{arm}_tier1_r{i}.npz").exists() for i in range(4)))
            records = [G.pack(point/f"{arm}_tier{tier}_r{i}.npz") for i in range(4)]
            table = np.stack([r["direct"] for r in records])
            reports = [dict(spp=int(a["spp"]),seed=int(a["seed"]),seconds=float(a["seconds"])) for a in records]
        assert np.isfinite(table).all() and (table>=0).all()
        pred = table[:,r]*tp[None]
        tables[arm] = pred
        result["sampling"][arm] = dict(tier=tier, replicas=reports)
        if arm != "projected" and tier == 0 and not score(pred[:,primary],work[:,1,primary],p[primary])["qualified"]:
            result["point_deficient"].append(arm)
    masks = dict(principal=primary, other_headlight=(~dev)&(q["region"]==1),
                 separated=primary&keys["separated"],
                 unseparated_collision=primary&keys["collision"]&~keys["separated"],
                 no_collision=primary&~keys["collision"])
    for name, select in masks.items():
        target = work[:,1,select]
        result["strata"][name] = {
            arm: dict(Qbin=score(v[:,select],target,p[select]),
                      Qexact=score(v[:,select],work[:,0,select],p[select]),
                      within_address_bin_variation_rms=within_address(target,p[select],row[arm][select]))
            for arm,v in tables.items()}
        result["strata"][name]["angular_bin_vs_live"] = score(target,work[:,0,select],p[select])
        result["strata"][name]["bin_energy"] = float(np.sum(target.mean(0)*p[select,None]))
    for k, (_,label,_) in enumerate(meta["views"]):
        hit = primary&(q["view"]==k)
        if hit.any():
            result["by_view"][label] = {a:score(v[:,hit],work[:,1,hit],p[hit]) for a,v in tables.items()}
    ids = old[0]["pairs"]
    endpoints = np.stack([r["endpoints"] for r in old]).astype(float) * tp[None,None,ids]
    for name, select in (("all",primary[ids]), ("remaining",primary[ids]&~keys["separated"][ids])):
        a,b = endpoints[:,:,select].transpose(1,0,2,3)
        w = p[ids][select]
        signal = (cross(a,w)+cross(b,w))*.5
        result.setdefault("collision_pair_contrast",{})[name]=dict(n=int(select.sum()),
            relative_rms=ratio(np.sqrt(max(cross(a-b,w),0.)),np.sqrt(max(signal,0.))))
    metrics = result["strata"]["principal"]
    old_score,new_score = [metrics[a]["Qbin"] for a in ("projected","volume")]
    qualified = all(metrics[a]["Qbin"]["qualified"] and metrics[a]["Qexact"]["qualified"] for a in ARMS)
    s = result["strata"]["separated"]
    delta = s["projected"]["Qbin"]["residual_squared"]-s["volume"]["Qbin"]["residual_squared"]
    reduction = 1-new_score["rms"]/old_score["rms"]
    result.update(primary_qualified=qualified, separated_squared_reduction=delta, principal_bin_rms_reduction=reduction,
                  mechanism_gate=bool(qualified and reduction>=.25 and delta>0))
    T.save(folder/"point_witnesses.npz", pixel=q["pixel"], view=q["view"], region=q["region"],
           weight=p, row_3d=row["volume"], row_8x8=row["projected"], collision=keys["collision"], separated=keys["separated"],
           qbin=work[:,1], qexact=work[:,0], **tables)
    return result


def native_report(folder, g_path, f_path):
    inputs, keys, q, dev, _ = corpus(folder,g_path,f_path)
    source = folder/"native"
    audit = json.loads((source/"audit.json").read_text())
    old = g_banks(g_path,inputs,0)
    original = np.stack([r["value"][0] for r in old])
    row = keys["historical_projected_row"]
    assert audit["source_checkpoint_sha256"] == inputs["G"]["tier1_source0_replica1.npz"]
    data = [[G.pack(source/f"new_{h}_{i}.npz") for i in range(4)] for h in range(2)]
    fresh = np.stack([[b["rgb"] for b in h] for h in data]).astype(float)
    assert np.isfinite(fresh).all() and (fresh>=0).all()
    new = fresh.mean(2)
    n = int(old[0]["spp"])
    assert fresh.shape[2] == 16384
    kept = original.copy()
    kept[:,RECORD] = (n*original[:,RECORD]+fresh.sum((0,2)))/(n+2*fresh.shape[2])
    target = refs(f_path,inputs,keys["index"],0)
    choose = (~dev)&(q["region"]==0)
    out = dict(replicas=[], archived_cell_rgb=original[:,RECORD].tolist(), combined_cell_rgb=kept[:,RECORD].tolist())
    for h, banks in enumerate(data):
        arm = original.copy()
        arm[:,RECORD] = new[h]
        out["replicas"].append(dict(half=h, banks=[dict(seed=int(b["seed"]),seconds=float(b["seconds"]),
            spp=len(b["rgb"]),rgb_mean=b["rgb"].mean(0,dtype=float).tolist(),
            peak_rgb_sum=float(b["rgb"].sum(1).max())) for b in banks]))
        out[f"half{h}_qbin"] = native_score(arm,row,target,q,choose,1)
    for key, table in (("archived",original),("combined",kept)):
        out[key]=dict(Qbin=native_score(table,row,target,q,choose,1),Qexact=native_score(table,row,target,q,choose,0))
    peak = audit["symbolic_peak"]
    out["peak_event"] = peak
    out["path_weighting_consistent"] = bool(peak["valid"] and peak["shadow_ray_clear"] and
        peak["emitter_pdf"] > 0 and np.isclose(peak["emitter_pdf"],peak["queried_emitter_pdf"],rtol=1e-3,atol=0))
    out["native_precision_gate"] = bool(out["combined"]["Qbin"]["qualified"] and
        all(out[f"half{h}_qbin"]["qualified"] for h in range(2)) and out["path_weighting_consistent"])
    T.save(folder/"native_witnesses.npz", archived_lanes=G.pack(source/"historical_lanes.npz")["rgb"], independent=fresh,
           archived_cell=original[:,RECORD], combined_cell=kept[:,RECORD])
    return out


def native_score(table,row,target,q,mask,method):
    tp = q["throughput"][None,mask]
    return score(table[:,row[mask]]*tp,target[:,method,mask]*tp,q["population_weight"][mask])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("--server",action="store_true")
    ap.add_argument("--point-only",action="store_true")
    a = ap.parse_args()
    g_path = (Path.home()/"rest_high118g/results/bmw" if a.server else ROOT/"results/ecro_high118g/raw69/bmw")
    f_path = (Path.home()/"rest_high118f/results/bmw" if a.server else ROOT/"results/ecro_high118f/raw69/bmw")
    point = point_report(a.raw,g_path,f_path)
    (a.raw/"point_analysis.json").write_text(json.dumps(point,indent=2,allow_nan=False),encoding="utf-8")
    print("POINT gate",point["mechanism_gate"],"precision extensions",point["point_deficient"],flush=True)
    if not a.point_only:
        native = native_report(a.raw,g_path,f_path)
        (a.raw/"native_analysis.json").write_text(json.dumps(native,indent=2,allow_nan=False),encoding="utf-8")
        print("NATIVE gate",native["native_precision_gate"],flush=True)
