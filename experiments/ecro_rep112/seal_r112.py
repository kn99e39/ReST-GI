"""WL112 final evaluation inputs (no reconstruction, no candidate involved):

  sealed   M1-M10: cameras105.random_cameras(400 candidates, seed 1795001112, cfg0 geometry, forbidden = every WL105 camera,
           WL111 K1-K6 and WL111A N1-N6), accepted in order with WL111's geometry-only rule (2 x 2 valid fraction >= 0.9
           and >= 2000 full-sphere pixels at 8 x 8); references 48 x 8192 spp (ref_new family) with LOW / HIGH / TOTAL
           variance of the mean
  edited   states cfg1 (WL100 test-1 boxes), cfg2 (test-2 boxes), l1 (light 1) at cameras M1 and M2: references 48 x 8192
           spp after the renderer's own set_state; plus the cfg0 / light-0 references of M1 / M2 are the sealed ones.
           (V0's cfg1 / cfg2 / l1 states reuse the WL111 references, 32 x 8192 spp.)
  camera identity: every reference stores the camera, the ROI inputs computed at capture, and a geometry fingerprint;
  the quality run recomputes the guides of its own camera and asserts equality with the stored ROI inputs.

python seal_r112.py [--smoke]     -> OUT/final/sealed_views.json, OUT/final/refs/<M>.npz, OUT/final/refs/<state>_<M>.npz
"""
import sys
import time

import numpy as np

import common_r112 as K
import engine_r111 as E
import seq_r111 as SQ
import stageA_r111a as SA

C, A = K.C, K.A
NBLK, SPPB = 48, 8192
NAMES = [f"M{i}" for i in range(1, 11)]
CAM_SEED = 1795001112


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def make_ref(eng, cam, nblk, sppb, seed_fn, path):
    if path.exists():
        return
    t0 = time.perf_counter()
    sums = {k: [0.0, 0.0] for k in ("low", "high", "total")}
    mean = 0.0
    for b in range(nblk):
        comp = eng.blocks(cam, sppb, seed_fn(b), b=32)
        parts = {"low": comp[0:3] + comp[3:6], "high": comp[6:9]}
        parts["total"] = parts["low"] + parts["high"]
        mean = mean + comp
        for k, x in parts.items():
            sums[k][0] = sums[k][0] + x
            sums[k][1] = sums[k][1] + x * x
    mean = mean / nblk
    var = {k: np.maximum(s[1] / nblk - (s[0] / nblk) ** 2, 0.0) * nblk / (nblk - 1) / nblk for k, s in sums.items()}
    aux = eng.roi_aux(cam)
    np.savez(path, mean=mean.astype(np.float32), var_total=var["total"].astype(np.float32),
             **{f"var_{k}": v.astype(np.float32) for k, v in var.items() if k != "total"},
             blocks=nblk, spp_block=sppb, camera=np.array(str(cam)), **{f"aux_{k}": x for k, x in aux.items()})
    log("ref", path.stem, round(time.perf_counter() - t0, 1), "s")


def main(smoke):
    out = K.OUT / ("final_smoke" if smoke else "final")
    (out / "refs").mkdir(parents=True, exist_ok=True)
    nblk, sppb = (2, 64) if smoke else (NBLK, SPPB)
    eng, audit = SA.setup()
    sys.path.insert(0, str(C.EXP / "ecro_denoise105"))
    import cameras105 as CAM
    f = out / "sealed_views.json"
    names = NAMES[:2] if smoke else NAMES
    if not f.exists():
        k111 = C.read(A.WL111_EVID / "data" / "sealed_views.json")["views"]
        n111a = C.read(A.OUT / "final" / "sealed_new.json")["views"]
        forbidden = list(SQ.wl105_cameras().values()) + list(k111.values()) + list(n111a.values())
        cands = CAM.random_cameras(400, CAM_SEED, SQ.rows()[0]["geom"], forbidden)
        acc, rec = [], []
        for i, cam in enumerate(cands):
            c = E.cam_dict(cam)
            vf = float(eng.guides(c, 2)["valid_frac"].mean())
            sph = int((eng.guides(c, 8)["cover"][6] >= 1.0).sum())
            ok = vf >= 0.9 and sph >= 2000
            rec.append({"index": i, "camera": cam, "valid_fraction_2x2": vf, "sphere_full_pixels": sph, "accepted": ok})
            if ok:
                acc.append(cam)
            if len(acc) == len(names):
                break
        assert len(acc) == len(names), "not enough sealed views"
        C.write(f, {"views": dict(zip(names, acc)), "candidates_examined": rec, "camera_seed": CAM_SEED, "admission": audit})
    views = C.read(f)["views"]
    rows = SQ.rows()
    s0 = (rows[0]["geom"], rows[0]["lights"][0])
    eng.set_state(*s0)
    for vi, (name, cam) in enumerate(views.items()):
        c = E.cam_dict(cam)
        make_ref(eng, c, nblk, sppb, lambda b: K.seed("smoke" if smoke else "ref_new", vi, 0, b), out / "refs" / f"{name}.npz")
    states = {"cfg1": (rows[1]["geom"], rows[0]["lights"][0]), "cfg2": (rows[2]["geom"], rows[0]["lights"][0]),
              "l1": (rows[0]["geom"], rows[0]["lights"][1])}
    for si, (st, sv) in enumerate(states.items()):
        eng.set_state(*sv)
        for vi, name in enumerate(list(views)[:2]):
            c = E.cam_dict(views[name])
            make_ref(eng, c, nblk, sppb, lambda b: K.seed("smoke" if smoke else "ref_new", vi, 10 + si, b),
                     out / "refs" / f"{st}_{name}.npz")
    eng.set_state(*s0)
    print("SEAL112_COMPLETE", flush=True)


if __name__ == "__main__":
    main("--smoke" in sys.argv[1:])
