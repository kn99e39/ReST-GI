"""WL115 Stage A empirical input-contract audit (descriptive; decides nothing; frozen WL114 checkpoints, development views only).

How does the frozen WL114 M (six realizations) use its nine scene-indexed shape-coverage slots? On the WL113 / WL114
development views (CAR1, 4 spp, 4 replicate cold frames, WL114 T_ECRO references), the same frame is reconstructed with
  orig      the WL114 coverage of the actual shape ids;
  relabel_j three bijective relabelings of the fixture's 9 shape ids (fixed derangements; physical surfaces and radiance
            unchanged): the coverage slots are permuted exactly as a different, equally arbitrary id assignment would;
  collapse  every hit sub-sample counted in slot 0 (validity kept; surface correspondence and identity removed);
  sphere_mv only the sphere's id moved to the floor's slot and vice versa (one transposition: the SSS-object identity).
Reported per realization: debiased primary / sss_interior / silhouette / material_boundary / texture_boundary MSE ratio to
orig (GM over views) and the output change rel. L1 |y - y_orig| / |y_orig|.

python audit_r115.py   -> OUT/stageA/audit_usage.json
"""
import json
import math
import time

import numpy as np
import torch

import common_r115 as C
import common_r114 as C4
import metrics_r114 as MT
import recon_r114 as RP
import surf_r115 as SF
import views_r114 as VW

ROIS = ("primary", "sss_interior", "silhouette", "material_boundary", "texture_boundary")
SPP, REPS = 4, 4


def relabelings():
    rs = np.random.default_rng(C.seed("audit", 0, 0, 0))
    out = {}
    j = 0
    while len(out) < 3:
        p = rs.permutation(9)
        if np.all(p != np.arange(9)):
            j += 1
            out[f"relabel_{j}"] = p.tolist()
    sw = list(range(9))
    sw[0], sw[6] = 6, 0                      # floor (0) <-> sphere (6)
    out["sphere_mv"] = sw
    return out


def main():
    import core113 as K
    import rt_r115 as R
    V = VW.load()
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "dev"]
    nets = {k: RP.load_am(C.MODELS114 / f"M_r{k}.pt") for k in range(6)}
    perms = relabelings()
    cs = R.CarState("CAR1")
    cur = None
    res = {"perms": perms, "views": {}, "spp": SPP, "reps": REPS}
    for vi, tag in enumerate(tags):
        v = V[tag]
        t0 = time.perf_counter()
        if cur != v["state"]:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = R.Ctx115(v["g"])
            cur = v["state"]
        L = K.PT.Lights(v["l"])
        with np.load(C.OUT114 / "refs" / "CAR1" / f"{tag}.npz") as z:
            m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == v["cam"]
        with np.load(C.OUT114 / "refs" / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        hist, _ = C4.regions(aux, v["g"])
        mk = MT.Masks({k: hist[k] for k in ROIS if k in hist})
        T = torch.as_tensor(m[0:3] + m[3:6] + m[6:9], device="cuda")
        Vr = torch.as_tensor(var[12:15], device="cuda")
        rs_ = MT.ref_stats(T, Vr, mk)
        g = ctx.guide_pass_u(v["cam"], 4, material=True, cover=True, scf=False)
        assert torch.equal(SF.cover9(g["keys"]), g["cover"])
        covers = {"orig": g["cover"], "collapse": torch.cat([g["valid_frac"][None], torch.zeros(8, *g["valid_frac"].shape, device="cuda")])}
        for name, p in perms.items():
            pk = torch.as_tensor(p, device="cuda", dtype=torch.int32)
            k2 = torch.where(g["keys"] >= 0, pk[g["keys"].clamp(min=0).long()], g["keys"])
            covers[name] = SF.cover9(k2)
        rec = {a: {k: [] for k in covers} for a in nets}
        chg = {a: {k: [] for k in covers} for a in nets}
        for r in range(REPS):
            comps = torch.as_tensor(ctx.frame9(L, v["cam"], SPP, C.seed("audit", 1, vi, r), tb["rep"]), dtype=torch.float32, device="cuda")
            low, high = comps[0:3] + comps[3:6], comps[6:9]
            for a, net in nets.items():
                y0 = None
                for name, cv in covers.items():
                    gg = dict(g)
                    gg["cover"] = cv
                    lo, hi = RP.run_am(net, "M", low, high, SPP, gg, fused=True)
                    y = lo + hi
                    if name == "orig":
                        y0 = y
                    rm = MT.roi_metrics(y, T, rs_, mk)
                    rec[a][name].append({k: rm[k]["mse"] for k in mk.names})
                    chg[a][name].append(float((y - y0).abs().sum() / y0.abs().sum()))
        out = {"var_ref": {k: float(rs_["var_ref"][i]) for i, k in enumerate(mk.names)},
               "ref2": {k: float(rs_["ref2"][i]) for i, k in enumerate(mk.names)}, "n": {k: int(mk.n[i]) for i, k in enumerate(mk.names)},
               "mse": {a: {name: {k: float(np.mean([x[k] for x in lst])) for k in mk.names} for name, lst in rec[a].items()} for a in nets},
               "change_rel_l1": {a: {name: float(np.mean(x)) for name, x in chg[a].items()} for a in nets}}
        res["views"][tag] = out
        K.dr.flush_malloc_cache()
        print(time.strftime("%H:%M:%S"), "AUDIT", tag, round(time.perf_counter() - t0, 1), flush=True)
    # summary: per realization GM over views of debiased MSE ratio to orig
    summ = {}
    for name in ["collapse"] + list(perms):
        summ[name] = {}
        for roi in ROIS:
            per_real = []
            for a in range(6):
                lr = []
                for tag, o in res["views"].items():
                    if roi not in o["mse"][a]["orig"] or o["n"][roi] < 200:
                        continue
                    b = o["mse"][a]["orig"][roi] - o["var_ref"][roi]
                    x = o["mse"][a][name][roi] - o["var_ref"][roi]
                    if b > 0 and x > 0:
                        lr.append(math.log(x / b))
                if lr:
                    per_real.append(float(np.mean(lr)))
            if per_real:
                gm, lo, hi, n, sd = C.tstat_interval(per_real)
                summ[name][roi] = {"gm_mse_ratio": gm, "lo95": lo, "hi95": hi, "n_real": n, "per_realization": [math.exp(x) for x in per_real]}
        summ[name]["change_rel_l1_mean"] = float(np.mean([o["change_rel_l1"][a][name] for o in res["views"].values() for a in range(6)]))
    res["summary"] = summ
    C.write(C.OUT / "stageA" / "audit_usage.json", res)
    print("AUDIT_COMPLETE", json.dumps({k: {r: round(x["gm_mse_ratio"], 3) for r, x in s.items() if isinstance(x, dict)} for k, s in summ.items()}), flush=True)


if __name__ == "__main__":
    main()
