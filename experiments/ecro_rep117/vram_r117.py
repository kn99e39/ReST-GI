"""WL117 per-candidate VRAM (post hoc measurement for the frozen eligibility rule 'fits the VRAM budget at every measured resolution'):
the timing harness holds every mode's graph, two pipelines' caches and fixed breakdown inputs at once (14.8 GB at LR3 1280 x 720), which
is not any candidate's own footprint. Here ONE process per (scene, resolution, mode) runs the integrated session of that single mode:
the current runtime + one Pipeline in that mode, 30 camera-changing frames at 8 spp (the largest measured spp), then a static frame.
Recorded: nvidia-smi memory.used before the runtime (baseline: desktop and other clients), after the runtime, at the end of the session
(Dr.Jit and torch caches keep their peaks), torch max allocated / reserved.
python vram_r117.py --scene sss|lr3 --res WxH --mode RAW|U|G|T  -> OUT/vram/<scene>_<WxH>_<mode>.json
"""
import argparse
import json
import os
import subprocess
import time

import common_r117 as C


def smi_mb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    return int(r.stdout.strip().split()[0])


def main(scene, res, mode):
    out = {"scene": scene, "res": list(res), "mode": mode, "smi_baseline_mb": smi_mb()}
    import torch
    import pipe_r117 as PP
    import views_r116 as VW
    V = VW.load(scene)
    if scene == "sss":
        import rtsss_r117 as S
        rt = S.Runtime("CAR1")
        v = V["F0_V0"]
        rt.set_state(v["g"], v["l"])
        cams = [V["F0_V0"]["cam"], V["F0_H1"]["cam"]]
    else:
        import rtlr3_r117 as L3
        rt = L3.Runtime(tuple(res))
        cams = [V["LD00"]["cam"], V["LD01"]["cam"]]
    torch.cuda.synchronize()
    out["smi_after_runtime_mb"] = smi_mb()
    pl = PP.Pipeline(rt, scene)
    pl.set_mode(mode)
    t0 = time.perf_counter()
    for i in range(30):
        pl.render(cams[i % 2], 8, C.launch_seed_splitmix(C.seed("dev", 8, 0, 0), i))
    pl.render(cams[0], 8, C.launch_seed_splitmix(C.seed("dev", 8, 0, 0), 99))
    torch.cuda.synchronize()
    out["session_s"] = time.perf_counter() - t0
    out["smi_end_mb"] = smi_mb()
    out["torch_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    out["torch_max_reserved_mb"] = torch.cuda.max_memory_reserved() / 2 ** 20
    out["process_footprint_mb"] = out["smi_end_mb"] - out["smi_baseline_mb"]
    (C.OUT / "vram").mkdir(parents=True, exist_ok=True)
    (C.OUT / "vram" / f"{scene}_{res[0]}x{res[1]}_{mode}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("VRAM117", scene, res, mode, out["process_footprint_mb"], round(out["torch_max_reserved_mb"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--res", required=True)
    ap.add_argument("--mode", required=True, choices=("RAW", "U", "G", "T"))
    a = ap.parse_args()
    main(a.scene, tuple(int(x) for x in a.res.split("x")), a.mode)
    os._exit(0)
