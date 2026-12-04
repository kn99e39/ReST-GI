"""XRI RAW-only session (protocol ../protocol/xri_validation.json, run 'rawonly'): a FRESH process that only ever renders RAW through
the integrated public API. Any checkpoint load or guide acquisition raises (monkeypatched); the manifest and the store are never
read; 50 RAW frames allocate nothing that persists; RAW repeats bitwise. Reported (owner-accepted, documented residuals of the
qualified adapters): the reconstruction modules / Triton imported by the adapters, LR3 Runtime.perm and the SSS ALBF table.
python v_rawonly_xri.py --scene sss|lr3   -> $XRI_OUT/rawonly_<scene>.json
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_xri as CX  # noqa: E402


def main(scene):
    OUT = CX.out_root()
    res = {"scene": scene, "checks": {}, "info": {}, "protocol_sha256": CX.file_sha(CX.PROTOCOL), "smi_start": CX.smi()}
    CK, INFO = res["checks"], res["info"]
    import torch
    import recon_xri as XR
    calls = {"torch.load": 0, "guides": 0}
    _tl = torch.load

    def no_load(*a, **k):
        calls["torch.load"] += 1
        raise RuntimeError("RAW-only session: checkpoint load attempted")
    rt = XR.open_renderer(scene)                   # the native transport checkpoint loads here (before the guard)
    torch.load = no_load
    _g = rt.guides

    def no_guides(*a, **k):
        calls["guides"] += 1
        raise RuntimeError("RAW-only session: guide acquisition attempted")
    rt.guides = no_guides
    import views_r116 as VW
    V = VW.load(scene)
    if scene == "sss":
        v = V["F0_V0"]
        rt.set_state(v["g"], v["l"])
        cam = v["cam"]
    else:
        cam = V["LD00"]["cam"]
    pl = XR.ReconPipeline(rt)
    CK["default_mode_RAW"] = (pl.mode == "RAW")
    torch.cuda.synchronize()
    a_init = torch.cuda.memory_allocated()
    sd0 = XR.main_launch_state(CX.seed(2, 0 if scene == "sss" else 1, 0))
    f1 = pl.render(cam, 1, sd0)
    f1 = (f1[0].clone(), f1[1].clone())
    torch.cuda.synchronize()
    a1 = torch.cuda.memory_allocated()
    for i in range(1, 50):
        pl.render(cam, 1, XR.main_launch_state(CX.seed(2, 0 if scene == "sss" else 1, i)))
    torch.cuda.synchronize()
    a50 = torch.cuda.memory_allocated()
    f2 = pl.render(cam, 1, sd0)
    CK["no_checkpoint_load"] = calls["torch.load"] == 0
    CK["no_guide_acquisition"] = calls["guides"] == 0
    CK["manifest_and_store_never_read"] = (pl.store._m is None and not pl.store._verified and not pl.store._bound)
    CK["pipeline_holds_nothing"] = pl.resident() == {"nets": [], "graphs": [], "cache_slots": []}
    CK["no_allocation_growth_over_50_frames"] = (a50 == a1)
    CK["raw_repeat_bitwise"] = bool(torch.equal(f1[0], f2[0]) and torch.equal(f1[1], f2[1]))
    INFO["torch_alloc_mb"] = {"after_runtime_and_pipeline": a_init / 2 ** 20, "after_frame_1": a1 / 2 ** 20, "after_frame_50": a50 / 2 ** 20,
                              "reserved": torch.cuda.memory_reserved() / 2 ** 20}
    INFO["smi_after"] = CX.smi()
    INFO["triton_imported"] = "triton" in sys.modules
    INFO["reconstruction_modules_imported"] = sorted(m for m in ("recon_r111", "recon_r111a", "recon_r114", "recon_r115", "recon_r116",
                                                                  "recon_r116a", "surf_r115", "acq_r116a", "kern_r116a", "kern_r111")
                                                     if m in sys.modules)
    resid = {}
    if scene == "lr3":
        p = rt.perm
        resid["lr3_runtime_perm"] = {"dtype": str(p.dtype), "numel": int(p.numel()), "bytes": int(p.numel() * p.element_size()),
                                     "device": str(p.device)}
    else:
        ctx = rt.state.rep.ctx
        dr = sys.modules["rtsss_r117"].dr
        for nm in ("ALB", "ALBF"):
            x = getattr(ctx, nm, None)
            if x is not None:
                try:
                    resid[f"sss_ctx_{nm}"] = {"type": type(x).__name__, "width": int(dr.width(x))}
                except Exception as e:                  # noqa: BLE001
                    resid[f"sss_ctx_{nm}"] = {"type": type(x).__name__, "shape": str(getattr(x, "shape", None)), "error": str(e)}
    INFO["documented_residuals"] = resid
    torch.load = _tl
    rt.guides = _g
    res["provenance"] = CX.provenance()
    res["environment"] = CX.environment()
    res["all_checks_pass"] = all(bool(v) for v in CK.values())
    CX.write_json(OUT / f"rawonly_{scene}.json", res)
    CX.log("RAWONLY_DONE", scene, res["all_checks_pass"], CK, INFO["documented_residuals"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    a = ap.parse_args()
    main(a.scene)
    os._exit(0)
