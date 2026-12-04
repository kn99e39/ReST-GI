"""WL117 Amendment QC, Task B: the single isolated LR3 640 x 360 1 spp RAW-overhead campaign (protocol rep117_amendment_qc.json task_B).

One exclusive GPU process: rtlr3_r117.Runtime((640, 360)) (persistent sensor), Main's native LR3 frame program (Runtime.lr), one
pipe_r117.Pipeline in RAW mode; no reconstruction checkpoint / graph / guide; the fresh-sensor variant is never used.
  A0, A1  Runtime.lr.frame(Runtime.lr.Bd, 1, s_b)                         (native, scene sensor; identical work)
  B       Pipeline.render(cam_scene, 1, s_b * 1000003) in RAW mode         (integrated RAW path, same PCG launch state)
10 warm-up + 120 measured blocks; each block runs A0, A1, B once in one of the 6 orders (every order 20 times among the measured blocks,
shuffled with a fixed generator); synchronized complete-frame wall time. Untimed checks before warm-up and after the measured blocks.
python rawqc_qc.py [--dev]   -> OUT/amend_qc/rawqc_lr3.json  (--dev: 2 + 6 blocks, 'dev' seeds -> OUT/amend_qc_dev/, never evidence)
"""
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

import common_r117 as C  # noqa: E402


def comp_stat(a, b):
    a, b = a.detach().double().cpu().numpy(), b.detach().double().cpu().numpy()
    comp = [abs(float(a[i].mean() / b[i].mean()) - 1.0) if b[i].mean() != 0 else float(abs(a[i].mean())) for i in range(a.shape[0])]
    return {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(np.abs(a - b).max()), "component_mean_rel_max": float(max(comp))}


def main(dev):
    import torch
    import pipe_r117 as PP
    import rtlr3_r117 as L3
    import timing_r114 as T4
    import timing_r117 as TM
    import upint_qc as UI
    import views_r116 as VW
    out = {"dev": dev, "protocol_sha256": C.file_sha(C.HERE / "protocol" / "rep117_amendment_qc.json"), "script_sha256": C.file_sha(__file__)}
    out["gate"] = TM.wait_exclusive(6 * 3600)
    t_start = time.perf_counter()
    V = VW.load("lr3")
    rt = L3.Runtime((640, 360))
    lr = rt.lr
    W, H = rt.res
    sens0 = lr.scene.sensors()[0]
    cam_scene, M = UI.scene_cam_record(L3, lr)
    pl = PP.Pipeline(rt, "lr3")
    pl.set_mode("RAW")
    out["versions"] = L3.RL.E.versions()
    out["camera"] = {"scene_record": cam_scene, "to_world": M, "LD00": V["LD00"]["cam"], "LD01": V["LD01"]["cam"]}

    def native(s):
        return lr.frame(lr.Bd, 1, s)

    def integrated(s):
        return pl.render(cam_scene, 1, s * 1000003)

    def nat_planes(s):
        _, comp = native(s)
        return comp.view(9, H, W).clone()

    def checks(tag, s):
        ck = {}
        nat = nat_planes(s)
        ck["program_scene_sensor_vs_native"] = comp_stat(rt.frame(None, 1, s * 1000003, sens=sens0), nat)
        lo, hi = integrated(s)
        ref = torch.cat([nat[0:3] + nat[3:6], nat[6:9]])
        ck["pipeline_raw_scene_camera_vs_native"] = comp_stat(torch.cat([lo, hi]), ref)
        ck["raw_resources_empty"] = bool(len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)
        if tag == "before":
            fr = {}
            for name, cam in (("LD00", V["LD00"]["cam"]), ("LD01", V["LD01"]["cam"]), ("LD00b", V["LD00"]["cam"]), ("scene", cam_scene)):
                lo_, hi_ = pl.render(cam, 1, s * 1000003)
                fr[name] = torch.cat([lo_, hi_]).clone()
            ck["camera_LD00_differs_LD01"] = bool(not torch.equal(fr["LD00"], fr["LD01"]))
            ck["camera_LD00_repeat_bitwise"] = bool(torch.equal(fr["LD00"], fr["LD00b"]))
            ck["camera_return_to_scene_bitwise"] = bool(torch.equal(fr["scene"], torch.cat([lo, hi])))
        ck["ok"] = bool(ck["program_scene_sensor_vs_native"]["bitwise"] and ck["pipeline_raw_scene_camera_vs_native"]["component_mean_rel_max"] <= 1e-4
                        and ck["raw_resources_empty"] and all(ck.get(k, True) for k in ("camera_LD00_differs_LD01", "camera_LD00_repeat_bitwise",
                                                                                        "camera_return_to_scene_bitwise")))
        return ck

    def recordings():
        return {"native_frame": {str(k): getattr(f, "n_recordings", None) for k, f in lr._frames.items()},
                "integrated_frame": {str(k): getattr(f, "n_recordings", None) for k, f in rt._frames.items()}}

    fam, i0 = ("dev", 9) if dev else ("timing", 8)
    nw, nm = (2, 6) if dev else (10, 120)
    out["checks_before"] = checks("before", C.seed(fam, i0, 3, 0))
    out["recordings_after_checks"] = recordings()
    rng = random.Random(C.seed(fam, i0, 1, 0))
    perms = list(itertools.permutations(("A0", "A1", "B")))
    warm = [perms[i % 6] for i in range(nw)]
    rng.shuffle(warm)
    measured = [perms[i % 6] for i in range(nm)]
    rng.shuffle(measured)
    order = warm + measured
    fns = {"A0": native, "A1": native, "B": integrated}

    def timed(fn, s):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(s)
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0)
    torch.cuda.synchronize()
    out["torch_before"] = {"allocated_mb": torch.cuda.memory_allocated() / 2 ** 20, "reserved_mb": torch.cuda.memory_reserved() / 2 ** 20}
    out["excl_before"] = T4.exclusive()
    out["smi_before"] = TM.smi()
    blocks = []
    for b, perm in enumerate(order):
        s = C.seed(fam, i0, 0, b)
        rec = {"block": b, "phase": "warm" if b < nw else "measured", "order": list(perm), "seed": s}
        for lab in perm:
            rec[lab] = timed(fns[lab], s)
        blocks.append(rec)
        if b == nw - 1:
            out["recordings_after_warm_up"] = recordings()
    out["recordings_after_measured"] = recordings()
    out["smi_after"] = TM.smi()
    out["excl_after"] = T4.exclusive()
    torch.cuda.synchronize()
    out["torch_after"] = {"allocated_mb": torch.cuda.memory_allocated() / 2 ** 20, "reserved_mb": torch.cuda.memory_reserved() / 2 ** 20}
    out["checks_after"] = checks("after", C.seed(fam, i0, 3, 1))
    out["blocks"] = blocks
    out["seconds"] = time.perf_counter() - t_start
    rec_w, rec_m = out["recordings_after_warm_up"], out["recordings_after_measured"]
    out["validity"] = {"exclusive_before": out["excl_before"]["ok"], "exclusive_after": out["excl_after"]["ok"],
                       "checks_before_ok": out["checks_before"]["ok"], "checks_after_ok": out["checks_after"]["ok"],
                       "no_recording_during_measured": rec_w == rec_m}
    out["valid"] = all(out["validity"].values())
    d = C.OUT / ("amend_qc_dev" if dev else "amend_qc")
    d.mkdir(parents=True, exist_ok=True)
    (d / ("rawqc_lr3_dev.json" if dev else "rawqc_lr3.json")).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    med = {lab: float(np.median([r[lab] for r in blocks if r["phase"] == "measured"])) for lab in ("A0", "A1", "B")}
    print("RAWQC_DONE", "dev" if dev else "decision", "valid", out["valid"], out["validity"], {k: round(v, 4) for k, v in med.items()}, flush=True)


if __name__ == "__main__":
    main("--dev" in sys.argv)
    os._exit(0)
