"""WL115 view sets (geometry only; written once and committed before any WL115 training or evidence).

Controlled fixture (SSS, CAR1; views/sss115.json): every WL114 view (views114.json, unchanged; its sealed S00-S13 are now
historical comparison workloads) plus
  sealed115  X00-X13: 2 NEW cameras on each of F0, F4, N1, N3, N5, N6, N8 (WL114's sealed construction: common_r114.camera_candidates
             with the WL115 seed 115950001, WL114's sealed acceptance: valid fraction >= 0.9 and >= 2,000 pixels with full sphere
             coverage at 8 x 8; rejected within 0.75 m and 15 deg of ANY WL114 / WL115 camera of the same fixture).
Practical scene (LR3, living-room-3, VDEN F_10202; views/lr3_115.json): candidates of lr3_r115.camera_candidates (seed 115950002)
accepted in order by lr3_r115.accept_camera and the 0.75 m / 15 deg separation from every earlier accepted camera, until 64; then a
fixed seeded permutation assigns 40 train, 6 val (logged only), 6 dev (development), 12 final (sealed decision set); plus V0 = the
scene file's own camera (WL114C's view; continuity, reported separately, never decision).

python views_r115.py sss   (ECRO-CAR env)      -> OUT/views/sss115.json  (refuses to overwrite)
python views_r115.py lr3   (LR3 env)           -> OUT/views/lr3_115.json (refuses to overwrite)
"""
import json
import sys

import numpy as np

import common_r115 as C

SEAL_FIX = ("F0", "F4", "N1", "N3", "N5", "N6", "N8")
PATH_SSS = C.OUT / "views" / "sss115.json"
PATH_LR3 = C.OUT / "views" / "lr3_115.json"
LR3_SPLIT = {"train": 40, "val": 6, "dev": 6, "final": 12}


def build_sss():
    import common_r114 as C4
    import rt_r114 as R
    import torch
    import views_r114 as VW
    old = VW.load()
    out = {k: dict(v) for k, v in old.items()}
    nxt = 1 + max(v["index"] for v in old.values())
    log = {}
    for fi, f in enumerate(SEAL_FIX):
        g, l = C4.fixture(f)
        ctx = R.Ctx114(g)
        forb = [v["cam"] for v in out.values() if v["state"] == f]
        for j in range(2):
            cand = C4.camera_candidates([C.CAMERA_SEEDS["sealed115"], fi, j], g, forb)
            for k, cam in enumerate(cand):
                g2 = ctx.guide_pass(cam, 2, material=False)
                vf = float(g2["valid_frac"].mean())
                nsph = -1
                ok = vf >= 0.9
                if ok:
                    g8 = ctx.guide_pass(cam, 8, material=False)
                    nsph = int((g8["cover"][6] >= 1.0).sum())
                    ok = nsph >= 2000
                log.setdefault(f, []).append({"k": k, "valid_frac": vf, "sphere_full_px": nsph, "accepted": bool(ok)})
                if ok:
                    break
            else:
                raise RuntimeError(f"no camera for {f}")
            forb.append(cam)
            tag = f"X{2 * fi + j:02d}"
            out[tag] = {"state": f, "g": g, "l": l if isinstance(l, list) else [l],
                        "cam": {kk: (float(x) if not isinstance(x, list) else [float(y) for y in x]) for kk, x in cam.items()},
                        "cls": "sealed115", "index": nxt}
            nxt += 1
        torch.cuda.empty_cache()
    return out, log


def build_lr3():
    import lr3_r115 as L3
    lr = L3.LR3(C.LR3_XML)
    acc, log = [], []
    for k, cam in enumerate(L3.camera_candidates(lr, C.CAMERA_SEEDS["lr3"])):
        rec = L3.accept_camera(lr, cam)
        rec["k"] = k
        rec["separated"] = L3.far_enough(cam, acc)
        log.append(rec)
        if rec["accepted"] and rec["separated"]:
            acc.append(cam)
        if len(acc) == sum(LR3_SPLIT.values()):
            break
    assert len(acc) == sum(LR3_SPLIT.values()), len(acc)
    perm = np.random.default_rng(C.CAMERA_SEEDS["lr3"] + 7).permutation(len(acc))
    out, i = {}, 0
    for cls, n in LR3_SPLIT.items():
        for j in range(n):
            cam = acc[int(perm[i])]
            out[f"L{cls[0].upper()}{j:02d}"] = {"cam": cam, "cls": cls, "index": i, "accept_order": int(perm[i])}
            i += 1
    out["V0"] = {"cam": L3.scene_camera(C.LR3_XML), "cls": "hist", "index": i}
    return out, log


def load(which):
    p = PATH_SSS if which == "sss" else PATH_LR3
    return json.loads(p.read_text(encoding="utf-8"))["views"]


def main(which):
    p = PATH_SSS if which == "sss" else PATH_LR3
    if p.exists():
        print(p.name, "exists; refusing to overwrite")
        return
    views, log = build_sss() if which == "sss" else build_lr3()
    counts = {}
    for v in views.values():
        counts[v["cls"]] = counts.get(v["cls"], 0) + 1
    C.write(p, {"views": views, "acceptance_log": log, "rules": __doc__, "counts": counts})
    print("VIEWS", which, counts, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
