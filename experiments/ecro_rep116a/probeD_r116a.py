"""WL116A Stage D development probe (development views only, existing checkpoints, no retraining; protocol amendment D1).

Question: is there development evidence that a cheaper descriptor-acquisition contract keeps the information behind WL116's
gain? Two candidate information reductions are probed separately (no combination), each applied to the descriptor fields of G and
T (guides, SCF-9 and material unchanged; the exact lanes of the same pass are the source, so the probe isolates the information
change; the acquisition cost of a real reduced pass is estimated from the Stage A / C per-lane attribution, not measured here):
  sub4      descriptor statistics (mu, sigma, mean RGB, valid) from 4 of the 16 lattice sub-samples, the centred 2 x 2 subset
            (x, y) in {1, 3} of the 4 x 4 lattice (lane indices 5, 7, 13, 15); R1 and edir alike; deterministic
  klight1   (LR3 only; SSS edir has no emitter sampling) edir from ONE emitter sample per sub-sample (the WL116 rule with
            KLIGHT = 1) instead of 4; R1 unchanged; deterministic (fixed lattice), higher per-sub-sample estimator variance
Per dev view at 4 spp, 8 WL116-style replicates (fresh seeds of the devA family), all 6 realizations of T and G (+ U for gain
retention): debiased MSE ratios variant / exact on primary, transport_boundary (+ HIGH), mixed_coverage, silhouette,
texture / material / light boundaries, shadow; descriptor differences (|delta mu|, |delta sigma| over valid pixels, relation
logA at the d = 1 taps).
-> OUT/stageD/probe_<scene>.json
"""
import argparse
import json
import math
import time

import numpy as np
import torch

import acq_r116a as AQ
import common_r116a as C
import recon_r116 as R6
import recon_r116a as RX

SUB4 = (5, 7, 13, 15)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sub4_fields(L, xnames, wR, wE):
    fl = []
    idx = torch.tensor(SUB4, device=L["ok"].device)
    for x in xnames:
        c, w = ((L["e0"], L["e1"], L["e2"]), L[wE]) if x == "edir" else ((L["r0"], L["r1"], L["r2"]), L[wR])
        z = torch.stack([ci.index_select(0, idx) for ci in c], 1)
        fl.append(R6.field(z, w.index_select(0, idx), C.LUMA))
    return R6.stack_fields(fl)


def klight1_edir_lr3(lr3, cam, res, sens):
    """the WL116 LR3 edir statements with KLIGHT = 1 on the same 4 x 4 lattice (lanes e0..e2, ew)."""
    import lr3_r115 as A
    mi, dr, F, U = A.mi, A.dr, A.F, A.U
    W, H = res
    n = W * H
    m = 16
    lane = dr.arange(U, n * m)
    pix = lane % n
    sub = lane // n
    jx = (F(sub % 4) + 0.5) / 4
    jy = (F(sub // 4) + 0.5) / 4
    pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    ray = mi.Ray3f(ray)
    si = lr3.scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    d = ray.d
    ctx = lr3.ctx
    sid = ctx.shape_id(si)
    pid, front = ctx.patch_of(si, sid, -d)
    okp = ok & (pid >= 0)
    si.n = dr.select(front, si.n, -si.n)
    si.sh_frame = mi.Frame3f(dr.select(front, si.sh_frame.n, -si.sh_frame.n))
    si.wi = si.to_local(-d)
    KL = 1
    E = [F(0.), F(0.), F(0.)]
    for j in range(KL):
        vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
        u = mi.Point2f((F(sub) + (j + 0.5) / KL) / m, vv - dr.floor(vv))
        ds, ew = lr3.scene.sample_emitter_direction(si, u, True, okp)
        cosv = dr.maximum(dr.dot(si.n, ds.d), 0.)
        on = okp & (ds.pdf > 0)
        for c, ch in enumerate((ew.x, ew.y, ew.z)):
            E[c] = E[c] + dr.select(on, ch * cosv, 0.) * (1.0 / KL)
    lanes = {"ew": dr.select(okp, F(1.), F(0.)), "e0": E[0], "e1": E[1], "e2": E[2]}
    names = sorted(lanes)
    dr.eval([lanes[k] for k in names])
    dr.sync_thread()
    return {k: lanes[k].torch().view(m, H, W) for k in names}


def desc_diff(a, b):
    out = {}
    for r in range(a["mu"].shape[0]):
        v = (a["valid"][r] > 0) & (b["valid"][r] > 0)
        out[r] = {"mu_absdiff_mean": float((a["mu"][r] - b["mu"][r]).abs()[v].mean()) if v.any() else None,
                  "sig_absdiff_mean": float((a["sig"][r] - b["sig"][r]).abs()[v].mean()) if v.any() else None,
                  "valid_changed_frac": float(((a["valid"][r] > 0) != (b["valid"][r] > 0)).float().mean()),
                  "relation_d1_absdiff_mean": float((R6.relation(a["mu"][None, r:r + 1], a["sig"][None, r:r + 1], a["valid"][None, r:r + 1], 1)
                                                     - R6.relation(b["mu"][None, r:r + 1], b["sig"][None, r:r + 1], b["valid"][None, r:r + 1], 1)).abs().mean())}
    return out


@torch.no_grad()
def probe(scene, reps, diag=False):
    import eval_r116 as EV
    import equiv_r116a as EQ
    import metrics_r114 as MT
    S = EV.SSS("CAR1") if scene == "sss" else EV.LR3S()
    arms = EV.Arms(scene, anchors=False)
    tags = [t for t, v in sorted(S.V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == "dev"]
    cands = ("sub4",) if scene == "sss" else ("sub4", "klight1")
    # amendment D2 (diagnosis): '<cand>_feat' = the candidate's stem features with the exact relation fields (mu / sig / valid),
    # '<cand>_rel' = exact features with the candidate's relation fields
    variants = cands + (tuple(f"{c}_{p}" for c in cands for p in ("feat", "rel")) if diag else ())
    rois = ("primary", "transport_boundary", "tb_high", "mixed_coverage", "silhouette", "texture_boundary", "material_boundary",
            "light_boundary", "fine_geometry", "shadow", "sss_interior")
    res = {"scene": scene, "tags": tags, "variants": variants, "reps": reps, "views": {}}
    tsum = {}
    for vi, tag in enumerate(tags):
        v, cam, g4, xf, mk, T_, rs = EQ.item(S, tag, scene)
        # exact lanes of the WL116 / exact acquisition pass (same camera / state)
        if scene == "sss":
            gT, L = AQ.guide_pass_sss(S.ctx, cam, 4, ("edir", "R1"), S.tb["rep"], S.L, impl="fused", return_lanes=True)
            wR, wE = "rw", "ok"
        else:
            gT, L = AQ.guide_pass_lr3(S.lr3, cam, S.res, 4, ("edir", "R1"), S.tabs["R1"], S.sens, impl="fused", return_lanes=True)
            wR, wE = "rw", "ew"
        F = {"exact": {"edir": AQ.field_fused(L["e0"], L["e1"], L["e2"], L[wE], C.LUMA), "R1": AQ.field_fused(L["r0"], L["r1"], L["r2"], L[wR], C.LUMA)}}
        s4 = sub4_fields(L, ("edir", "R1"), wR, wE)
        F["sub4"] = {"edir": {k: s4[k][0:1].squeeze(0) if k != "feat" else s4[k][0:4] for k in s4},
                     "R1": {k: s4[k][1:2].squeeze(0) if k != "feat" else s4[k][4:8] for k in s4}}
        if scene == "lr3":
            Le = klight1_edir_lr3(S.lr3, cam, S.res, S.sens)
            F["klight1"] = {"edir": AQ.field_fused(Le["e0"], Le["e1"], Le["e2"], Le["ew"], C.LUMA), "R1": F["exact"]["R1"]}
        for c in (cands if diag else ()):
            for x in ("edir", "R1"):
                F.setdefault(f"{c}_feat", {})[x] = {"feat": F[c][x]["feat"], "mu": F["exact"][x]["mu"], "sig": F["exact"][x]["sig"], "valid": F["exact"][x]["valid"]}
                F.setdefault(f"{c}_rel", {})[x] = {"feat": F["exact"][x]["feat"], "mu": F[c][x]["mu"], "sig": F[c][x]["sig"], "valid": F[c][x]["valid"]}
        dd = {}
        for var in cands:
            a = R6.stack_fields([F["exact"]["edir"], F["exact"]["R1"]])
            b = R6.stack_fields([F[var]["edir"], F[var]["R1"]])
            dd[var] = desc_diff(a, b)
        sums = {var: {} for var in ("exact",) + variants}
        sumU = {}
        for r in range(reps):
            s = C.seed("devA", (0 if scene == "sss" else 1), vi, r)
            comps = S.frame(cam, 4, s)
            low, high = comps[0:3] + comps[3:6], comps[6:9]
            for k in range(6):
                u = arms.u[f"U_r{k}"]
                lo, hi = RX.RU.run_u(u, low, high, 4, g4, fused=True)
                m_ = MT.roi_metrics(lo + hi, T_["total"], rs["total"], mk)
                for roi in rois:
                    if roi in m_:
                        sumU.setdefault((k, roi), []).append(m_[roi]["mse"])
            for name, (xn, net) in sorted(arms.t.items()):
                arm = name.split("_r")[0].replace("_LR3", "")
                if arm not in ("T", "G"):
                    continue
                k = int(name.split("_r")[1])
                for var in ("exact",) + variants:
                    xd = R6.stack_fields([F[var][x] for x in xn])
                    lo, hi = RX.run_x(net, low, high, 4, g4, xd)
                    m_ = MT.roi_metrics(lo + hi, T_["total"], rs["total"], mk)
                    mh = MT.roi_metrics(hi, T_["high"], rs["high"], mk)
                    for roi in rois:
                        if roi in m_:
                            sums[var].setdefault((arm, k, roi), []).append(m_[roi]["mse"])
                    if "transport_boundary" in mh:
                        sums[var].setdefault((arm, k, "tb_HIGH"), []).append(mh["transport_boundary"]["mse"])
        vres = {"desc_diff": dd, "rois": {}}
        for roi in rois + ("tb_HIGH",):
            if roi != "tb_HIGH" and roi not in mk.names:
                continue
            i = mk.names.index(roi if roi != "tb_HIGH" else "transport_boundary")
            vr = float(rs["total"]["var_ref"][i]) if roi != "tb_HIGH" else float(rs["high"]["var_ref"][i])
            n = int(mk.n[i])
            row = {"n": n}
            for arm in ("T", "G"):
                for var in variants:
                    rat = []
                    for k in range(6):
                        a_ = sums[var].get((arm, k, roi))
                        b_ = sums["exact"].get((arm, k, roi))
                        if a_ and b_:
                            x, y = np.mean(a_) - vr, np.mean(b_) - vr
                            if x > 0 and y > 0:
                                rat.append(math.log(x / y))
                    row[f"{arm}_{var}/exact"] = rat
                rat = []
                for k in range(6):
                    a_ = sums["exact"].get((arm, k, roi))
                    b_ = sumU.get((k, roi))
                    if a_ and b_:
                        x, y = np.mean(a_) - vr, np.mean(b_) - vr
                        if x > 0 and y > 0:
                            rat.append(math.log(x / y))
                row[f"{arm}_exact/U"] = rat
                for var in variants:
                    rat = []
                    for k in range(6):
                        a_ = sums[var].get((arm, k, roi))
                        b_ = sumU.get((k, roi))
                        if a_ and b_:
                            x, y = np.mean(a_) - vr, np.mean(b_) - vr
                            if x > 0 and y > 0:
                                rat.append(math.log(x / y))
                    row[f"{arm}_{var}/U"] = rat
            vres["rois"][roi] = row
        res["views"][tag] = vres
        S.flush()
        log("VIEW", scene, tag, {var: dd[var] for var in cands})
    # aggregate: per realization GM over views of the log ratios, then t interval over realizations
    agg = {}
    roiset = sorted({r for v in res["views"].values() for r in v["rois"]})
    for roi in roiset:
        for key in sorted({k for v in res["views"].values() if roi in v["rois"] for k in v["rois"][roi] if k != "n"}):
            per = []
            for k in range(6):
                xs = [v["rois"][roi][key][k] for v in res["views"].values() if roi in v["rois"] and len(v["rois"][roi][key]) == 6]
                if xs:
                    per.append(float(np.mean(xs)))
            if len(per) >= 2:
                gm, lo, hi, n, sd = C.C6.tstat_interval(per)
                agg[f"{key}|{roi}"] = {"gm": gm, "lo95": lo, "hi95": hi, "n": n, "views": sum(1 for v in res["views"].values() if roi in v["rois"])}
    res["aggregate_mse_ratio"] = agg
    log("PROBE", scene, {k: round(x["gm"], 3) for k, x in agg.items() if "|primary" in k or "|transport_boundary" in k or "tb_HIGH" in k})
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--diag", action="store_true")
    a = ap.parse_args()
    (C.OUT / "stageD").mkdir(parents=True, exist_ok=True)
    C.write(C.OUT / "stageD" / f"probe_{a.scene}{'_diag' if a.diag else ''}.json", probe(a.scene, a.reps, a.diag))
    log("PROBE_COMPLETE", a.scene)
