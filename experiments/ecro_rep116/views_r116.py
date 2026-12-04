"""WL116 view sets (geometry only; written once and committed before any WL116 final training or evidence).

Controlled fixture (SSS; views/sss116.json): every WL115 view (sss115.json unchanged: WL114 sets, WL115 sealed115 X00-X13 are now
historical continuity workloads; WL114 / WL115 development views stay development) plus
  sealed116  Y00-Y13: 2 NEW cameras on each of F0, F4, N1, N3, N5, N6, N8 (WL115's construction unchanged: common_r114.
             camera_candidates with the WL116 seed 116950001, acceptance valid fraction >= 0.9 and >= 2,000 pixels with full sphere
             coverage at 8 x 8; rejected within 0.75 m and 15 deg of ANY earlier camera of the same fixture).
Practical scene (LR3; views/lr3_116.json): every WL115 LR3 view (its final LF00-LF11 are now historical) plus
  final116   LG00-LG11: the first 12 candidates of lr3_r115.camera_candidates (seed 116950002) accepted by lr3_r115.accept_camera
             and separated by 0.75 m / 15 deg from every WL115 LR3 camera and every earlier accepted one (independent cameras).

python views_r116.py sss   (ECRO-CAR env)      -> OUT/views/sss116.json  (refuses to overwrite)
python views_r116.py lr3   (LR3 env)           -> OUT/views/lr3_116.json (refuses to overwrite)
"""
import json
import sys

import common_r116 as C

SEAL_FIX = ("F0", "F4", "N1", "N3", "N5", "N6", "N8")
PATH_SSS = C.OUT / "views" / "sss116.json"
PATH_LR3 = C.OUT / "views" / "lr3_116.json"
SEEDS = {"sealed116": 116_950_001, "lr3": 116_950_002}
N_LR3 = 12


def load(which):
    p = PATH_SSS if which == "sss" else PATH_LR3
    if not p.exists():
        p = C.HERE / "views" / p.name
    return json.loads(p.read_text(encoding="utf-8"))["views"]


def build_sss():
    import common_r114 as C4
    import rt_r114 as R
    import torch
    import views_r115 as VW
    old = VW.load("sss")
    out = {k: dict(v) for k, v in old.items()}
    nxt = 1 + max(v["index"] for v in old.values())
    log = {}
    for fi, f in enumerate(SEAL_FIX):
        g, l = C4.fixture(f)
        ctx = R.Ctx114(g)
        forb = [v["cam"] for v in out.values() if v["state"] == f]
        for j in range(2):
            cand = C4.camera_candidates([SEEDS["sealed116"], fi, j], g, forb)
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
            tag = f"Y{2 * fi + j:02d}"
            out[tag] = {"state": f, "g": g, "l": l if isinstance(l, list) else [l],
                        "cam": {kk: (float(x) if not isinstance(x, list) else [float(y) for y in x]) for kk, x in cam.items()},
                        "cls": "sealed116", "index": nxt}
            nxt += 1
        torch.cuda.empty_cache()
    return out, log


def build_lr3():
    import lr3_r115 as L3
    import views_r115 as VW
    old = VW.load("lr3")
    lr = L3.LR3(C.C5.LR3_XML)
    prev = [v["cam"] for v in old.values()]
    acc, log = [], []
    for k, cam in enumerate(L3.camera_candidates(lr, SEEDS["lr3"])):
        rec = L3.accept_camera(lr, cam)
        rec["k"] = k
        rec["separated"] = L3.far_enough(cam, prev + acc)
        log.append(rec)
        if rec["accepted"] and rec["separated"]:
            acc.append(cam)
        if len(acc) == N_LR3:
            break
    assert len(acc) == N_LR3, len(acc)
    out = {k: dict(v) for k, v in old.items()}
    nxt = 1 + max(v["index"] for v in old.values())
    for j, cam in enumerate(acc):
        out[f"LG{j:02d}"] = {"cam": cam, "cls": "final116", "index": nxt}
        nxt += 1
    return out, log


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
