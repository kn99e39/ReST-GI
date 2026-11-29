"""WL111A owner-requested addition (2026-11-30): correction of the WL110 S0 held-out views H1 / H2.

Defect (found in the WL111A review). The frozen WL101 runtime (rt101.RT.frame, rt101.render_hq) and the WL110 adapter
(pt111.PT111.pt_frame, pt111.pt_hq) cache their frozen frame programs per runtime under keys WITHOUT the camera
((res, spp), ('hq', res, b), ('pt', res, spp, kmax, rr), ('pthq', res, b, kmax, rr)). The camera is captured by closure at
the first call. WL110's run111 rendered S0 V0 first on the same runtime, so every S0 H1 / H2 image (REF_FULL, REF_D6, ECRO,
ECRO_CONV, PT, PTDN) is a V0-camera render. Its masks (gbuffer / explicit rays, uncached) are the true H1 / H2 masks.

Correction (harness only; rt101, pt111, run111 and their protocol unchanged): run111's own stage_refs / stage_quality for
state S0 with run111.camera wrapped so that every camera change clears the runtime's frame-program cache (the programs are
rebuilt for the new camera). V0 is re-run too as an environment control against the WL110 Main record (LabServer70
RTX 3080 Ti, Mitsuba 3.8.0 vs WL110: RTX 5080, Mitsuba 3.9.1). Seeds are run111's (seed_of), so V0 here repeats the WL110
V0 draws on another environment.

Checks written to OUT/check.json:
  camera   each corrected ECRO_CONV (4096 spp) image vs the WL105 frozen-ECRO evaluation target of the same camera
           (2 x 4096 spp, independent code path render105 -> rt._frame_prog with the camera passed explicitly): relative RMSE
           and correlation; a V0-camera image fails this at H1 / H2
  distinct corrected H1 / H2 REF_FULL vs V0 REF_FULL (must not correlate like noise-level copies)
  identity frozen sources / checkpoint hashes vs the WL110 manifest; masks equal to WL110's stored masks

python wl110fix_r111a.py OUT WL110_EVIDENCE [--smoke]     (WL110_EVIDENCE: copy holding manifest.json and refs/S0_*_masks.npz)
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
WL101 = Path(os.environ["RECON111_ROOT"]) / "inputs" / "wl101"
os.environ.setdefault("RESTGI_REPO", str(WL101))
sys.path.insert(0, str(EXP / "bench111"))
import numpy as np  # noqa: E402
import run111 as RN  # noqa: E402
import common111 as C1  # noqa: E402


def main(out, wl110, smoke):
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("refs", "quality"):
        (out / sub).mkdir(exist_ok=True)
    RN.ROOT, RN.SMOKE = out, smoke
    RN.P["run_states"] = ["S0"]
    world = RN.World()
    orig = RN.camera
    state = {"cam": None, "clears": 0}

    def camera(view, case="sss"):
        cam = orig(view, case)
        rt = world.rt_
        if rt is not None and state["cam"] != cam:
            rt._frames.clear()                       # the harness fix: programs are camera-bound, rebuild per camera
            state["cam"] = cam
            state["clears"] += 1
        return cam

    RN.camera = camera
    man110 = C1.read_json(wl110 / "manifest.json")
    ident = {"frozen_sources_sha256": {n: C1.sha(WL101 / "experiments" / n) for n in RN.P["frozen_sources"]},
             "checkpoint_sss_sha256": C1.sha(WL101 / "results" / "ecro_material100" / "sss" / "model.pt"),
             "versions": C1.versions(RN.mi, RN.dr, RN.torch), "snapshot": C1.gpu_snapshot(), "protocol110_sha256": C1.sha(RN.PROTOCOL)}
    import hashlib

    def eol_match(path, want):
        """Same content as WL110's hashed file up to line endings (LabServer70's deployed copies are CRLF, WL110 hashed a mix)."""
        b = path.read_bytes()
        lf = b.replace(b"\r\n", b"\n")
        forms = {"raw": b, "lf": lf, "crlf": lf.replace(b"\n", b"\r\n")}
        return next((k for k, x in forms.items() if hashlib.sha256(x).hexdigest() == want), None)

    ident["frozen_sources_eol_form_matching_wl110"] = {n: eol_match(WL101 / "experiments" / n, h)
                                                       for n, h in man110["frozen_sources_sha256"].items()}
    ident["frozen_sources_match_wl110"] = all(ident["frozen_sources_eol_form_matching_wl110"].values())
    ident["checkpoint_match_wl110"] = ident["checkpoint_sss_sha256"] == man110["checkpoints_sha256"]["sss"]
    ident["protocol_match_wl110"] = ident["protocol110_sha256"] == man110["protocol_sha256"]
    C1.write_json(out / "identity.json", ident)
    assert ident["frozen_sources_match_wl110"] and ident["checkpoint_match_wl110"] and ident["protocol_match_wl110"], ident
    RN.stage_refs(world)
    RN.stage_quality(world)
    # ------------------------------------------------------------------ checks
    chk = {"cache_clears": state["clears"]}
    full = {v: RN.load_ref("S0", v, "FULL")["mean"] for v in ("V0", "H1", "H2")}
    for v in ("H1", "H2"):
        a, b = full[v].ravel(), full["V0"].ravel()
        chk[f"{v}_vs_V0_full_corr"] = float(np.corrcoef(a, b)[0, 1])
    d105 = Path(os.environ["RECON111_ROOT"]) / "inputs" / "results" / "ecro_denoise105" / "data" / "eval"
    for v in ("V0", "H1", "H2"):
        comp = sum(np.load(d105 / v / f"target_half{h}.npz")["comp"].astype(np.float64) for h in (0, 1)) / 2
        t = (comp[0:3] + comp[3:6] + comp[6:9]).transpose(1, 2, 0)
        with np.load(out / "quality" / f"S0_{v}_images.npz") as z:
            key = next(k for k in z.files if k.startswith("ECRO_CONV"))
            e = z[key].astype(np.float64)
        chk[f"{v}_ecro_conv_vs_WL105_target"] = {"rel_rmse": float(math.sqrt(((e - t) ** 2).mean() / (t ** 2).mean())),
                                                 "corr": float(np.corrcoef(e.ravel(), t.ravel())[0, 1])}
    masks_equal = {}
    for v in ("V0", "H1", "H2"):
        p110 = wl110 / "refs" / f"S0_{v}_masks.npz"
        if p110.exists():
            with np.load(p110) as z0, np.load(out / "refs" / f"S0_{v}_masks.npz") as z1:
                masks_equal[v] = all(np.array_equal(z0[k], z1[k]) for k in z0.files)
        elif (wl110 / "refs" / f"S0_{v}_masks.json").exists():   # WL110 kept only per-mask pixel counts locally for H1 / H2
            masks_equal[f"{v}_pixel_counts"] = C1.read_json(wl110 / "refs" / f"S0_{v}_masks.json") == C1.read_json(out / "refs" / f"S0_{v}_masks.json")
    chk["masks_equal_wl110"] = masks_equal
    cam_ok = all(chk[f"{v}_ecro_conv_vs_WL105_target"]["corr"] >= 0.99 for v in ("V0", "H1", "H2"))
    chk["camera_check_pass"] = bool(cam_ok and all(chk[f"{v}_vs_V0_full_corr"] < 0.99 for v in ("H1", "H2")))
    C1.write_json(out / "check.json", chk)
    print("CHECK", json.dumps(chk), flush=True)
    print("WL110FIX_COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("wl110", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.out.resolve(), a.wl110.resolve(), a.smoke)
