"""WL114 view sets (geometry only; written once to OUT/views/views114.json and committed before any training or evidence).

  train   T00-T19  WL105 training cameras T00-T19 on F0 (= WL101 cfg0 + sphere; historical training distribution)
          U00-U19  2 cameras on each of CAR's own training states U00-U09 (sss112 train split; geometry coverage of the family)
  val     Q00-Q07 \\ Q05  WL105 validation cameras on F0 (logged only; selects nothing; Q05 sees no geometry)
  dev     the WL113 Stage C development views (F1 / F2 / F3 W0-W2, SEQ_C_independent_1_W0, _3_W2): Stage B diagnostics only
  hist    F0 V0, H1-H5 (historical Denoising Track workload; continuity, never decision evidence)
  held    F4 W0-W2, N5-N8 W0 / W2: existing fixture views with full-depth physical references (T_PHYSICAL attribution)
  sealed  S00-S13: 2 new cameras on each of F0, F4, N1, N3, N5, N6, N8 (decision set)
  edited  geometry: SEQ_E_fresh 2 / 4 / 5 and SEQ_D_independent 3 (camera W0; bases = state 0 of the same sequence);
          light: F0 V0 with sampled lights L1 / L2, N5 W0 with L3 (bases F0_V0 / N5_W0)

Camera acceptance is geometric only (rendered guides, no radiance): U views the WL105 rule (mean 2 x 2 valid fraction
>= 0.9); sealed views the WL111 rule (valid fraction >= 0.9 and >= 2,000 pixels with full sphere coverage at 8 x 8), in
candidate order, rejecting cameras within 0.75 m and 15 deg of any other camera of the same fixture.

python views_r114.py      -> OUT/views/views114.json (refuses to overwrite)
"""
import copy
import json
import sys

import numpy as np

import common_r114 as C

DEV_TAGS = ("F1_W0", "F1_W1", "F1_W2", "F2_W0", "F2_W1", "F2_W2", "F3_W0", "F3_W1", "F3_W2",
            "SEQ_C_independent_1_W0", "SEQ_C_independent_3_W2")
HIST_TAGS = ("F0_V0", "F0_H1", "F0_H2", "F0_H3", "F0_H4", "F0_H5")
HELD_TAGS = ("F4_W0", "F4_W1", "F4_W2", "N5_W0", "N5_W2", "N6_W0", "N6_W2", "N7_W0", "N7_W2", "N8_W0", "N8_W2")
SEAL_FIX = ("F0", "F4", "N1", "N3", "N5", "N6", "N8")
EDIT_GEO = {"E_geo1": ("SEQ_E_fresh_2_W0", "SEQ_E_fresh_0_W0"), "E_geo2": ("SEQ_E_fresh_4_W0", "SEQ_E_fresh_0_W0"),
            "E_geo3": ("SEQ_E_fresh_5_W0", "SEQ_E_fresh_0_W0"), "E_geo4": ("SEQ_D_independent_3_W0", "SEQ_D_independent_0_W0")}
EDIT_LIGHT = {"E_lgt1": ("F0_V0", 0), "E_lgt2": ("F0_V0", 1), "E_lgt3": ("N5_W0", 2)}
PATH = C.OUT / "views" / "views114.json"


def rec(state, g, l, cam, cls):
    return {"state": state, "g": g, "l": l if isinstance(l, list) else [l], "cam": dict(cam), "cls": cls}


def build():
    import core113 as K
    import rt_r114 as R
    import torch
    V = K.views()
    out = {}
    g0, l0 = C.fixture("F0")
    w105 = C.wl105_cameras()
    for i in range(20):
        out[f"T{i:02d}"] = rec("F0", g0, l0, w105[f"T{i:02d}"], "train")
    for q in range(8):
        if q != 5:
            out[f"Q{q:02d}"] = rec("F0", g0, l0, w105[f"Q{q:02d}"], "val")
    for tag in DEV_TAGS + HIST_TAGS + HELD_TAGS:
        v = V[tag]
        out[tag] = rec(v["key"], v["g"], v["l"], v["cam"], "dev" if tag in DEV_TAGS else "hist" if tag in HIST_TAGS else "held")
    base_tags = sorted({b for _, b in EDIT_GEO.values()})
    for tag in base_tags:
        v = V[tag]
        out[tag] = rec(v["key"], v["g"], v["l"], v["cam"], "edit_base")
    for et, (tag, _) in EDIT_GEO.items():
        v = V[tag]
        out[et] = rec(v["key"], v["g"], v["l"], v["cam"], "edited")
        out[et]["base"] = EDIT_GEO[et][1]
        out[et]["edit"] = "geometry"
    lights = {}
    for et, (tag, li) in EDIT_LIGHT.items():
        v = V[tag]
        key = v["key"]
        if key not in lights:
            lights[key] = C.sampled_lights(3, v["g"], [C.CAMERA_SEEDS["lights"], len(lights)])
        out[et] = rec(f"{key}_L{li + 1}", v["g"], lights[key][li], v["cam"], "edited")
        out[et]["base"] = tag
        out[et]["edit"] = "light"
    log = {}

    def accept(state, g, l, cand, rule):
        ctx = R.Ctx114(g)
        for k, cam in enumerate(cand):
            g2 = ctx.guide_pass(cam, 2, material=False)
            vf = float(g2["valid_frac"].mean())
            ok = vf >= 0.9
            nsph = -1
            if ok and rule == "sealed":
                g8 = ctx.guide_pass(cam, 8, material=False)
                nsph = int((g8["cover"][6] >= 1.0).sum())
                ok = nsph >= 2000
            log.setdefault(state, []).append({"k": k, "valid_frac": vf, "sphere_full_px": nsph, "accepted": bool(ok)})
            if ok:
                return cam
        raise RuntimeError(f"no camera accepted for {state}")

    for i, (name, g, l) in enumerate(C.train_configs(10)):
        forb = []
        for j in range(2):
            cand = C.camera_candidates([C.CAMERA_SEEDS["train_U"], i, j], g, forb)
            cam = accept(name, g, l, cand, "train")
            forb.append(cam)
            out[f"U{2 * i + j:02d}"] = rec(name, g, l, cam, "train")
        torch.cuda.empty_cache()
    for fi, f in enumerate(SEAL_FIX):
        g, l = C.fixture(f)
        forb = [v["cam"] for v in out.values() if v["state"] == f]
        for j in range(2):
            cand = C.camera_candidates([C.CAMERA_SEEDS["sealed"], fi, j], g, forb)
            cam = accept(f, g, l, cand, "sealed")
            forb.append(cam)
            out[f"S{2 * fi + j:02d}"] = rec(f, g, l, cam, "sealed")
        torch.cuda.empty_cache()
    for v in out.values():
        v["cam"] = {k: (float(x) if not isinstance(x, list) else [float(y) for y in x]) for k, x in v["cam"].items()}
    return out, log


def load():
    return json.loads(PATH.read_text(encoding="utf-8"))["views"]


def of(cls):
    return {k: v for k, v in load().items() if v["cls"] == cls}


def main():
    if PATH.exists():
        print("views114.json exists; refusing to overwrite")
        return
    views, log = build()
    order = {"train": 0, "val": 1, "dev": 2, "hist": 3, "held": 4, "sealed": 5, "edit_base": 6, "edited": 7}
    idx = {}
    for i, k in enumerate(sorted(views, key=lambda t: (order[views[t]["cls"]], t))):
        views[k]["index"] = i
        idx[k] = i
    C.write(PATH, {"views": views, "acceptance_log": log,
                   "rules": __doc__, "counts": {c: sum(v["cls"] == c for v in views.values()) for c in order}})
    print("VIEWS", {c: sum(v["cls"] == c for v in views.values()) for c in order})


if __name__ == "__main__":
    main()
    sys.stdout.flush()
