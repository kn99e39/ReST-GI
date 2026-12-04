"""WL117 Amendment 1 development check (not evidence): the LR3 camera input.

The pre-amendment adapter passed one lr3_r115.sensor object per camera into the frozen frame / guide programs; the final replay logs
show Dr.Jit re-recording those programs for every new camera ("recorded 12 times"). The amended adapter keeps ONE sensor per runtime
and sets its to_world / x_fov through mi.traverse. This check, for 10 distinct cameras (LD00, LD01, LG00-LG07) in order:
  * frozen frame / guides (persistent sensor) bitwise vs the EAGER statements with a fresh lr3_r115.sensor (= the pre-amendment
    values: frozen == eager was established by test_r117);
  * wall time of the first frozen call per new camera (a re-recording costs >> a replay) and the frozen functions' recording counts.
python devcam_r117.py -> OUT/devcam/devcam_lr3.json
"""
import json
import os
import time

import common_r117 as C


def flat(g, out=None):
    out = [] if out is None else out
    for k in sorted(g):
        v = g[k]
        if isinstance(v, dict):
            flat(v, out)
        else:
            out.append(v)
    return out


def run():
    import torch
    import rtlr3_r117 as L3
    import lr3_r115 as A
    import views_r116 as VW
    V = VW.load("lr3")
    tags = ["LD00", "LD01"] + [f"LG{j:02d}" for j in range(8)]
    res = (640, 360)
    out = {}
    for mode in ("persistent", "fresh"):
        rt = L3.Runtime(res)
        rt.sensor_mode = mode
        sd = C.launch_seed_splitmix(C.seed("dev", 7, 0, 0), 0)
        recs = []
        for t in tags:
            cam = V[t]["cam"]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            f = rt.frame(cam, 4, sd).clone()
            torch.cuda.synchronize()
            tf = 1e3 * (time.perf_counter() - t0)
            t0 = time.perf_counter()
            g = rt.guides(cam, ("edir", "R1"))
            torch.cuda.synchronize()
            tg = 1e3 * (time.perf_counter() - t0)
            fs = A.sensor(cam, res)
            fe = rt.frame(None, 4, sd, frozen=False, sens=fs)
            ge = rt.guides(None, ("edir", "R1"), frozen=False, sens=fs)
            rec = {"tag": t, "frame_first_call_ms": tf, "guides_first_call_ms": tg,
                   "frame_bitwise_vs_fresh_sensor_eager": bool(torch.equal(f, fe)),
                   "guides_bitwise_vs_fresh_sensor_eager": all(bool(torch.equal(a, b)) for a, b in zip(flat(g), flat(ge)))}
            recs.append(rec)
            print(mode, rec, flush=True)
        nrec = {}
        for name, d in (("frame", rt._frames), ("guides", rt._guides)):
            for k, fn in d.items():
                nrec[f"{name}{k}"] = getattr(fn, "n_recordings", None)
        out[mode] = {"cameras": recs, "n_recordings": nrec}
        del rt
        torch.cuda.empty_cache()
    (C.OUT / "devcam").mkdir(parents=True, exist_ok=True)
    (C.OUT / "devcam" / "devcam_lr3.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("DEVCAM_DONE", flush=True)


if __name__ == "__main__":
    run()
    os._exit(0)
