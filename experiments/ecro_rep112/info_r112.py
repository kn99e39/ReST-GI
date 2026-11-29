"""WL112 Stage B information analysis (development views Q00-Q07 without the empty Q05; WL111A dev references, 64 x 1024
spp). No training. Per view and ROI (WL105 ROIs):

  R1 vs the reference E2 + HIGH (the quantity B predicts at the primary vertex), vs HIGH alone, vs E2 alone
  Rq (Bq readout) vs the reference E1 (diagnostic: Bq is unsupervised)
  R1p (patch-permuted table) vs E2 + HIGH (control D must lose the correspondence)
  metrics: luminance correlation, least-squares slope, relative RMS error, and the fraction of the reference's spatial
  variance within the ROI explained by R1 (1 - var(ref - slope R1) / var(ref))
  boundary relevance: at silhouette / material-boundary pixels, the correlation between the reference's E2 + HIGH jump
  (pixel minus the mean of its 4-neighbours) and R1's jump

python info_r112.py      -> OUT/stageB/info.json, OUT/stageB/info_<view>.npz (R1, Rq, R1p, references; fp16)
"""
import math

import numpy as np

import common_r112 as K
import engine_r111 as E
import inst_r112 as I
import ladder_r112 as L
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch
C = K.C


def lum(a):
    return I.LUMA[0] * a[0] + I.LUMA[1] * a[1] + I.LUMA[2] * a[2]


def stats(x, y, m):
    """x: descriptor luminance, y: reference luminance, on mask m."""
    x, y = x[m].astype(np.float64), y[m].astype(np.float64)
    if len(x) < 10 or y.var() == 0:
        return None
    c = float(np.corrcoef(x, y)[0, 1]) if x.var() > 0 else 0.0
    sl = float((x * y).sum() / max((x * x).sum(), 1e-30))
    return {"n": int(len(x)), "corr": c, "slope": sl, "rel_rms_err": float(math.sqrt(((x - y) ** 2).mean() / (y * y).mean())),
            "explained": float(1 - (y - sl * x).var() / y.var())}


def jump(a):
    p = np.pad(a, 1, mode="edge")
    return a - 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])


def main():
    out = K.OUT / "stageB"
    out.mkdir(parents=True, exist_ok=True)
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = eng0.state, eng0.revision
    Bq, Bqd = eng.bq_table()
    perm = L.permutation(eng.rt)
    _, Bpd = L.permuted_table(eng, perm)
    cams = SQ.wl105_cameras()
    res = {"views": {}, "table": {"B_mean": float(eng.B.mean()), "Bq_mean": float(Bq.mean()),
                                  "Bq_over_B_mean": float(Bq.mean() / eng.B.mean())}}
    for v in K.A.DEV_USED:
        cam = E.cam_dict(cams[v])
        r1 = eng.readout(cam, 4)["R1"].cpu().numpy().astype(np.float64)
        rq = eng.readout(cam, 4, table=Bqd)["R1"].cpu().numpy().astype(np.float64)
        rp = eng.readout(cam, 4, table=Bpd)["R1"].cpu().numpy().astype(np.float64)
        with np.load(K.A.OUT / "devref" / f"{v}.npz") as z:
            m = z["mean"].astype(np.float64)
            aux = {k[4:]: z[k] for k in z.files if k.startswith("aux_")}
        e1, e2, hl = m[0:3], m[3:6], m[6:9]
        masks = C.rois(aux)
        ind = e2 + hl
        rv = {}
        for roi, mk in masks.items():
            if not mk.any():
                continue
            rv[roi] = {"R1_vs_E2+HIGH": stats(lum(r1), lum(ind), mk), "R1_vs_HIGH": stats(lum(r1), lum(hl), mk),
                       "R1_vs_E2": stats(lum(r1), lum(e2), mk), "Rq_vs_E1": stats(lum(rq), lum(e1), mk),
                       "R1perm_vs_E2+HIGH": stats(lum(rp), lum(ind), mk)}
        for roi in ("silhouette", "material_boundary"):
            mk = masks[roi]
            if mk.sum() > 10:
                jy, jx, jp = jump(lum(ind))[mk], jump(lum(r1))[mk], jump(lum(rp))[mk]
                rv[roi]["jump_corr_R1"] = float(np.corrcoef(jx, jy)[0, 1])
                rv[roi]["jump_corr_R1perm"] = float(np.corrcoef(jp, jy)[0, 1])
        res["views"][v] = rv
        np.savez_compressed(out / f"info_{v}.npz", r1=r1.astype(np.float16), rq=rq.astype(np.float16), r1p=rp.astype(np.float16),
                            ind=ind.astype(np.float16), e1=e1.astype(np.float16), hl=hl.astype(np.float16))
        p = rv["primary"]
        print(v, {k: (round(x["corr"], 3), round(x["slope"], 3), round(x["rel_rms_err"], 3)) for k, x in p.items() if x}, flush=True)
    # summary over views
    summ = {}
    for roi in ("primary", "sss_interior", "silhouette", "material_boundary", "control", "contact"):
        for key in ("R1_vs_E2+HIGH", "R1_vs_HIGH", "Rq_vs_E1", "R1perm_vs_E2+HIGH"):
            xs = [res["views"][v][roi][key] for v in res["views"] if roi in res["views"][v] and res["views"][v][roi][key]]
            if xs:
                summ[f"{roi}:{key}"] = {q: float(np.mean([x[q] for x in xs])) for q in ("corr", "slope", "rel_rms_err", "explained")}
        for key in ("jump_corr_R1", "jump_corr_R1perm"):
            xs = [res["views"][v][roi][key] for v in res["views"] if roi in res["views"][v] and key in res["views"][v][roi]]
            if xs:
                summ[f"{roi}:{key}"] = float(np.mean(xs))
    res["summary"] = summ
    C.write(out / "info.json", res)
    for k, x in summ.items():
        print("SUMMARY", k, x, flush=True)
    print("INFO_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
