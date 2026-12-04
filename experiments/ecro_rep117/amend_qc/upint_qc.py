"""WL117 Amendment QC, Task A (C): the integrated RAW execution vs Main's native frame programs, one process, same environment (B tree;
protocol rep117_amendment_qc.json task_A.equivalence_rule.integrated_C).

LR3  native rt117_lr3.LR3.frame (the scene's own sensor) vs rtlr3_r117.Runtime.frame with the scene's sensor OBJECT as the camera input,
     the same PCG launch state (seed * 1000003), spp 1 / 4, seeds 7001 / 7002: bitwise required; the complete pipeline RAW path
     (Pipeline.render, persistent sensor at the scene camera record) vs native: per-component mean rel <= 1e-4.
SSS  native rt117_rep.Rep.frame_b3 (camera baked) vs rtsss_r117 State.frame (camera basis as inputs), F0 / V0 camera, spp 1 / 4,
     seeds 11570001 / 11570002: bitwise; pipeline RAW vs native: per-component mean rel <= 1e-4.
-> OUT/amend_qc/upint_qc.json
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

import common_r117 as C  # noqa: E402


def stat(a, b):
    a = a.detach().double().cpu().numpy() if hasattr(a, "detach") else np.asarray(a, np.float64)
    b = b.detach().double().cpu().numpy() if hasattr(b, "detach") else np.asarray(b, np.float64)
    d = np.abs(a - b)
    comp = [abs(float(a[i].mean() / b[i].mean()) - 1.0) if b[i].mean() != 0 else float(abs(a[i].mean())) for i in range(a.shape[0])]
    return {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(d.max()), "rel_l1": float(d.sum() / max(np.abs(b).sum(), 1e-30)),
            "component_mean_rel_max": float(max(comp))}


def scene_cam_record(L3, lr):
    """the scene sensor's camera as a camera record: origin = translation, target = origin + forward column, up = up column, x_fov."""
    p = L3.mi.traverse(lr.scene.sensors()[0])
    M = np.array(p["to_world"].matrix, dtype=np.float64).reshape(4, 4)
    fov = float(np.asarray(p["x_fov"]).ravel()[0])
    o = M[:3, 3]
    return {"origin": [float(x) for x in o], "target": [float(x) for x in o + M[:3, 2]], "up": [float(x) for x in M[:3, 1]], "fov_deg": fov}, M.tolist()


def lr3(res):
    import torch
    import pipe_r117 as PP
    import rtlr3_r117 as L3
    rt = L3.Runtime((640, 360))
    lr = rt.lr
    W, H = rt.res
    sens0 = lr.scene.sensors()[0]
    cam, M = scene_cam_record(L3, lr)
    res["lr3_scene_camera"] = {"record": cam, "to_world": M}
    pl = PP.Pipeline(rt, "lr3")
    pl.set_mode("RAW")
    for spp in (1, 4):
        for seed in (7001, 7002):
            _, comp = lr.frame(lr.Bd, spp, seed)
            nat = comp.view(9, H, W) * (1.0 / spp)
            integ = rt.frame(None, spp, seed * 1000003, sens=sens0)
            res[f"lr3_program_vs_native_spp{spp}_s{seed}"] = stat(integ, nat)
            lo, hi = pl.render(cam, spp, seed * 1000003)
            res[f"lr3_pipeline_raw_vs_native_spp{spp}_s{seed}"] = stat(torch.cat([lo, hi]), torch.cat([nat[0:3] + nat[3:6], nat[6:9]]))
    res["lr3_raw_resources_empty"] = bool(len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)
    res["lr3_recordings"] = {"native_frame": {str(k): getattr(f, "n_recordings", None) for k, f in lr._frames.items()},
                             "integrated_frame": {str(k): getattr(f, "n_recordings", None) for k, f in rt._frames.items()}}
    del pl, rt
    torch.cuda.empty_cache()


def sss(res):
    import torch
    import pipe_r117 as PP
    import rtsss_r117 as S
    import views_r116 as VW
    V = VW.load("sss")
    v = V["F0_V0"]
    rt = S.Runtime("CAR1")
    rt.set_state(v["g"], v["l"])
    st = rt.state
    cam = v["cam"]
    pl = PP.Pipeline(rt, "sss")
    pl.set_mode("RAW")
    for spp in (1, 4):
        for seed in (11570001, 11570002):
            out = st.rep.frame_b3(st.Td, cam, 512, spp, seed)
            nat = torch.stack([b.torch() for b in out]).view(9, 512, 512) * (1.0 / spp)
            integ = st.frame(cam, spp, seed * 1000003)
            res[f"sss_program_vs_native_spp{spp}_s{seed}"] = stat(integ, nat)
            lo, hi = pl.render(cam, spp, seed * 1000003)
            res[f"sss_pipeline_raw_vs_native_spp{spp}_s{seed}"] = stat(torch.cat([lo, hi]), torch.cat([nat[0:3] + nat[3:6], nat[6:9]]))
    res["sss_raw_resources_empty"] = bool(len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)


if __name__ == "__main__":
    out = {"script_sha256": C.file_sha(__file__)}
    lr3(out)
    sss(out)
    d = C.OUT / "amend_qc"
    d.mkdir(parents=True, exist_ok=True)
    (d / "upint_qc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("UPINT_DONE", {k: (v["bitwise"], round(v["component_mean_rel_max"], 9)) for k, v in out.items() if isinstance(v, dict) and "bitwise" in v}, flush=True)
    os._exit(0)
