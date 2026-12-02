"""WL115 controlled-fixture training data: the SCF-9 guide for every WL114 train / val view (CAR1). The radiance observations
(ladder, targets) are WL114's, reused unchanged (same renderer, states, seeds, targets: data_r114, OUT114/data); only the
information the new contract needs is captured here.

Per view: guide_pass_u at the sub-4 lattice -> keys (16, H, W) int8, scf (9, H, W) fp16 (exact: values k / 256, k / 2048).
Identity checks (recorded; a failure stops the batch): the recomputed WL114 guide statements equal WL114's stored g4 guides
bitwise (cover, normal, depth, alb, alb_std), and the mixed-age synthesis mask from SCF-9 (S < 1) equals WL114's
(max coverage < 1) on every pixel, so U_k receives exactly M_k's data stream except the nine surface slots.

python data_r115.py   -> OUT/data/<TAG>_scf.npz + data115_manifest.json
"""
import time

import numpy as np
import torch

import common_r115 as C
import surf_r115 as SF
import views_r114 as VW

D = C.OUT / "data"
D114 = C.OUT114 / "data"


def main():
    import rt_r115 as R
    D.mkdir(parents=True, exist_ok=True)
    V = VW.load()
    tags = [t for t, v in sorted(V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in ("train", "val")]
    cur, ctx = None, None
    checks = {}
    for tag in tags:
        v = V[tag]
        t0 = time.perf_counter()
        if cur != v["state"]:
            ctx = R.Ctx115(v["g"])
            cur = v["state"]
        g = ctx.guide_pass_u(v["cam"], 4, material=True, cover=True, scf=True, fused=True)
        ref = SF.scf_ref(g["keys"])
        with np.load(D114 / f"{tag}_guides.npz") as z:
            old = {k[3:]: z[k] for k in z.files if k.startswith("g4_")}
        eq = {k: bool(np.array_equal(g[k].cpu().numpy(), old[k])) for k in ("cover", "normal", "depth", "alb", "alb_std", "valid_frac")}
        mixed_old = old["cover"].astype(np.float16).astype(np.float32).max(0) < 1.0
        mixed_new = (g["scf"][1] < 1.0).cpu().numpy()
        scf16 = g["scf"].half()
        checks[tag] = {"wl114_guides_bitwise": eq, "mixed_equal": bool(np.array_equal(mixed_old, mixed_new)),
                       "fused_eq_ref": bool(torch.equal(ref, g["scf"])), "fp16_exact": bool(torch.equal(scf16.float(), g["scf"])),
                       "overflow_frac": SF.overflow_fraction(g["keys"])}
        assert all(eq.values()) and checks[tag]["mixed_equal"] and checks[tag]["fused_eq_ref"] and checks[tag]["fp16_exact"], (tag, checks[tag])
        tmp = D / f"{tag}_scf.tmp.npz"
        np.savez(tmp, keys=g["keys"].to(torch.int8).cpu().numpy(), scf=scf16.cpu().numpy())
        tmp.replace(D / f"{tag}_scf.npz")
        R.K.dr.flush_malloc_cache()
        print(time.strftime("%H:%M:%S"), "SCF", tag, round(time.perf_counter() - t0, 2), checks[tag]["overflow_frac"], flush=True)
    man = {p.name: C.sha(p) for p in sorted(D.glob("*_scf.npz"))}
    C.write(D / "data115_manifest.json", {"files": man, "checks": checks, "wl114_data_manifest_sha256": C.sha(D114 / "data_manifest.json")})
    print("DATA115_COMPLETE", len(man), flush=True)


if __name__ == "__main__":
    main()
