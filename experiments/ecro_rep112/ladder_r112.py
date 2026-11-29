"""WL112 training / development inputs. GPU, frozen renderer through the read-only taps only.

For each of the 48 WL105 training / validation views (T00-T39, Q00-Q07), with WL111's own ladder seeds:
  OUT/ladder/<v>_g1.npz   g1 (12 levels, 2 replicates, 2, H, W) fp16: per-pixel sample std of the LOW / HIGH sample
                          luminance at that level (0 at 1 spp), from the same samples as WL111's ladder means
  OUT/ladder/<v>_r1.npz   r1 (3, H, W) fp32: primary-vertex readout of the cfg0 / light-0 table, sub 4; r1p (3, H, W): the
                          same lookup through the patch-permuted table (control D)
  OUT/ladder/<v>.json     equality of the recomputed means with WL111's stored fp16 ladder (bitwise after the same cast)
The radiance means are NOT re-stored: training reads WL111's ladder (identical by the check), so every arm sees the
same radiance observations.

Patch permutation (control D): a fixed permutation of patch indices within each shape id (floor, ceiling, walls, panel,
box A faces, box B faces, sphere), seed 41_990_001; B_perm[p] = B[perm[p]] for every bin. It keeps each shape's set of
indirect values and the patch structure, and destroys which patch holds which value.

python ladder_r112.py [--smoke]
"""
import argparse
import time

import numpy as np

import common_r112 as K
import engine_r111 as E
import inst_r112 as I
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch
C = K.C
LEVELS, REPS = 12, 2
PERM_SEED = 41_990_001


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def permutation(rt):
    """Patch permutation within each shape id (deterministic)."""
    psid = np.asarray(rt.inc.G.PSID)
    rs = np.random.default_rng(PERM_SEED)
    perm = np.arange(len(psid))
    for s in np.unique(psid):
        idx = np.where(psid == s)[0]
        perm[idx] = idx[rs.permutation(len(idx))]
    return perm


def permuted_table(eng, perm):
    Bp = eng.B.view(-1, I.NB, 3)[torch.as_tensor(perm, device=eng.B.device)].contiguous()
    return Bp, I.R.t2d(Bp.view(-1))


def lum(a):
    return I.LUMA[0] * a[0] + I.LUMA[1] * a[1] + I.LUMA[2] * a[2]


def main(smoke):
    out = K.OUT / ("ladder_smoke" if smoke else "ladder")
    out.mkdir(parents=True, exist_ok=True)
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = eng0.state, eng0.revision
    perm = permutation(eng.rt)
    Bp, Bpd = permuted_table(eng, perm)
    C.write(out / "permutation.json", {"seed": PERM_SEED, "perm": perm.tolist(), "fixed_points": int((perm == np.arange(len(perm))).sum()),
                                       "admission": audit})
    cams = SQ.wl105_cameras()
    lad = K.A.WL111_EVID / "data" / "ladder"
    names = sorted(k for k in cams if k.startswith("T")) + sorted(k for k in cams if k.startswith("Q"))
    assert len(names) == 48
    if smoke:
        names = [names[0], names[40]]
    for name in names:
        f = out / f"{name}_g1.npz"
        if f.exists():
            continue
        t0 = time.perf_counter()
        rec = C.read(lad / f"{name}.json")
        cam = E.cam_dict(cams[name])
        assert rec["camera"] == cam, name
        with np.load(lad / f"{name}.npz") as z:
            stored = z["comps"]
        g1 = np.zeros((LEVELS, REPS, 2, C.RES, C.RES), np.float16)
        eq = {}
        for lv in range(LEVELS if not smoke else 3):
            spp = 2 ** lv
            for r in range(REPS):
                sd = rec["seeds"][f"{lv}_{r}"]
                comps, m2 = eng.blocks_inst(cam, spp, sd, b=min(32, spp))
                c16 = comps.astype(np.float16)
                d = np.abs(c16.astype(np.float32) - stored[lv, r].astype(np.float32))
                eq[f"{lv}_{r}"] = bool(np.array_equal(c16, stored[lv, r]))
                eq[f"{lv}_{r}_max_abs_diff_fp16"] = float(d.max())
                eq[f"{lv}_{r}_frac_px_diff"] = float((d > 0).mean())
                if spp > 1:
                    ml, mh = lum(comps[0:3] + comps[3:6]), lum(comps[6:9])
                    var = np.maximum(np.stack([m2[0] - ml * ml, m2[1] - mh * mh]), 0.0) * spp / (spp - 1)
                    g1[lv, r] = np.sqrt(var).astype(np.float16)
        np.savez(f, g1=g1)
        g = eng.readout(cam, 4)
        gp = eng.readout(cam, 4, table=Bpd)
        np.savez(out / f"{name}_r1.npz", r1=g["R1"].cpu().numpy(), r1p=gp["R1"].cpu().numpy())
        gs = C.read(lad / f"{name}.json")
        with np.load(lad / f"{name}_guides.npz") as z:
            guides_equal = all(np.array_equal(z[k], g[k].cpu().numpy()) for k in ("cover", "normal", "depth"))
        C.write(out / f"{name}.json", {"view": name, "camera": cam, "seeds": rec["seeds"], "means_equal_wl111_fp16": eq,
                                       "all_equal": all(v for k, v in eq.items() if isinstance(v, bool)), "guides_equal_wl111": guides_equal,
                                       "g1_sha256": C.sha(f), "r1_sha256": C.sha(out / f"{name}_r1.npz"),
                                       "seconds": time.perf_counter() - t0, "wl111_ladder_sha256": gs["sha256"]})
        log("ladder", name, round(time.perf_counter() - t0, 1), "s equal", all(v for k, v in eq.items() if isinstance(v, bool)),
            "max diff", max(v for k, v in eq.items() if k.endswith("fp16")), "guides", guides_equal)
    print("LADDER112_COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.smoke)
