"""WL116 descriptor fields of the training / validation views (the WL114 / WL115 training-data contract is reused unchanged;
only the TCK descriptor fields are added). Deterministic, read-only passes; no random number, no reference.

  --scene sss  (ECRO-CAR env)  WL114 train / val views: CarState('CAR1').regenerate per state, desc_r116.Ctx116.desc_pass
               at 4 x 4 with R1 (native CAR readout), R1D (core113.corrupt_car, C.CORRUPT_SEED) and edir.
  --scene lr3  (TransGI env)   WL115 LR3 train / val views at 640 x 360: stageB_lr3_r116.desc_pass_lr3 with R1 = B (VDEN F_10202),
               R1D = B[derangement within POBJ] and edir (fixed emitter samples).
-> OUT/data/<TAG>_x.npz: for name in (R1, R1D, edir): <name>_feat (4,H,W) fp16, <name>_mu (H,W) fp32, <name>_sig (H,W) fp16,
   <name>_valid (H,W) uint8 (recon_r116.field), plus a manifest with the array hashes.

python data_r116.py --scene sss|lr3 [--only TAG ...]
"""
import argparse
import time

import numpy as np
import torch

import common_r116 as C
import recon_r116 as R6

NAMES = ("R1", "R1D", "edir")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rgbs(dsc, name):
    return torch.stack([dsc[f"{name}{c}"] for c in range(3)], 1)


def fields(dsc):
    """desc pass output -> {name: field} (R1 / R1D on camera-facing hits, edir on hits)."""
    out = {}
    for name in NAMES:
        w = dsc["front"] if name.startswith("R1") else dsc["ok"]
        out[name] = R6.field(rgbs(dsc, name), w, C.LUMA)
    return out


def pack(fd):
    o = {}
    for name, f in fd.items():
        o[f"{name}_feat"] = f["feat"].cpu().numpy().astype(np.float16)
        o[f"{name}_mu"] = f["mu"].cpu().numpy().astype(np.float32)
        o[f"{name}_sig"] = f["sig"].cpu().numpy().astype(np.float16)
        o[f"{name}_valid"] = (f["valid"] > 0).cpu().numpy().astype(np.uint8)
    return o


def save(path, arrs):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.replace(path)


def main(scene, only):
    out = C.OUT / "data"
    out.mkdir(parents=True, exist_ok=True)
    man = C.read(out / f"x_manifest_{scene}.json") if (out / f"x_manifest_{scene}.json").exists() else {}
    if scene == "sss":
        import core113 as K
        import desc_r116 as D
        import rt_r115 as R
        import views_r115 as VW
        V = VW.load("sss")
        tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("train", "val")]
        cs = R.CarState("CAR1")
        cur = None
        for t in tags:
            if (only and t not in only) or (out / f"{t}_x.npz").exists():
                continue
            v = V[t]
            if cur != v["state"]:
                tb, _ = cs.regenerate(v["g"], v["l"])
                ctx = D.Ctx116(v["g"])
                tbD = K.corrupt_car(tb, np.asarray(ctx.G.PSID), C.CORRUPT_SEED)
                cur = v["state"]
            dsc = ctx.desc_pass(v["cam"], 4, {"R1": tb["rep"], "R1D": tbD["rep"]}, K.PT.Lights(v["l"]), addr_rep=tb["rep"])
            arrs = pack(fields(dsc))
            save(out / f"{t}_x.npz", arrs)
            man[t] = {k: C.array_sha(x) for k, x in arrs.items()}
            K.dr.flush_malloc_cache()
            log("X", t)
    else:
        import lr3_r115 as A
        import stageB_lr3_r116 as BL
        import views_r115 as VW
        V = VW.load("lr3")
        tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("train", "val")]
        lr3 = A.LR3(C.C5.LR3_XML)
        with np.load(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz") as z:
            Bt = np.ascontiguousarray(z["B"], np.float32)
        perm = C.shape_permutation(np.asarray(lr3.ctx.G.POBJ), C.CORRUPT_SEED)
        tabs = {"R1": A.P.fl(Bt), "R1D": A.P.fl(np.ascontiguousarray(Bt[perm]))}
        res = C.C5.LR3_RES
        for t in tags:
            if (only and t not in only) or (out / f"{t}_x.npz").exists():
                continue
            cam = V[t]["cam"]
            dsc = BL.desc_pass_lr3(lr3, cam, res, 4, tabs, A.sensor(cam, res))
            arrs = pack(fields(dsc))
            save(out / f"{t}_x.npz", arrs)
            man[t] = {k: C.array_sha(x) for k, x in arrs.items()}
            A.dr.flush_malloc_cache()
            log("X", t)
    C.write(out / f"x_manifest_{scene}.json", man)
    log("DATA_X_COMPLETE", scene, len(man))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(a.scene, a.only)
