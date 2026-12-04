"""XRI RAW-overhead sanity campaign, ONE exclusive process per scene (protocol ../protocol/xri_validation.json, runs 'T1' / 'T2').

Labels per block (one synchronized complete call each, same launch state):
  A0, A1  Main's own native frame (identical work): LR3 rt117_lr3.LR3.frame(Bd, 1, s) on the scene sensor (the amendment's A);
          SSS rt117_rep.Rep.frame_b3(Td, cam, 512, 1, s) on a state built by Main's own Rep (pristine Main: WL117's SSS label used
          the adapter-built state instead)
  Q       the qualified source class: pipe_r117.Pipeline(rt).render(cam, 1, s * 1000003) in RAW (the amendment's B callable)
  B       the integrated public RAW path: recon_xri.ReconPipeline(rt).render(cam, 1, main_launch_state(s)), default mode RAW
cam = the LR3 scene camera record (as the amendment) / the SSS F0_V0 view camera. 12 warm-up + 120 measured blocks; every one of the
24 label orders exactly 5 times among the measured blocks (shuffled with a fixed generator). Untimed checks before and after
(B == Q bitwise; program / public vs native; RAW holds nothing and never read the manifest); exclusivity gate before, exclusivity
and recording counts after. Decisions are applied by analyze_xri.py (frozen rules, rules_xri.py).
python v_rawqc_xri.py --scene lr3|sss [--dev]   -> $XRI_OUT/rawqc_<scene>.json (--dev: 4 + 24 blocks, never evidence)
"""
import argparse
import itertools
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_xri as CX  # noqa: E402
import rules_xri as RL  # noqa: E402

LABELS = ("A0", "A1", "Q", "B")


def main(scene, dev):
    OUT = CX.out_root()
    si = 0 if scene == "sss" else 1
    out = {"scene": scene, "dev": dev, "protocol_sha256": CX.file_sha(CX.PROTOCOL), "labels": LABELS}
    import torch
    import recon_xri as XR
    import pipe_r117 as PP
    import timing_r117 as TM
    import timing_r114 as T4
    out["gate"] = {"skipped": "dev smoke"} if dev else TM.wait_exclusive(6 * 3600)
    t_start = time.perf_counter()
    rt = XR.open_renderer(scene)
    import views_r116 as VW
    V = VW.load(scene)
    if scene == "lr3":
        Lm = sys.modules["rtlr3_r117"]
        lr = rt.lr
        W, H = rt.res
        sens0 = lr.scene.sensors()[0]
        p = Lm.mi.traverse(sens0)
        import numpy as np
        M = np.array(p["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        o = M[:3, 3]
        cam = {"origin": [float(x) for x in o], "target": [float(x) for x in o + M[:3, 2]], "up": [float(x) for x in M[:3, 1]],
               "fov_deg": float(np.asarray(p["x_fov"]).ravel()[0])}

        def native(s):
            return lr.frame(lr.Bd, 1, s)

        def native9(s):
            return lr.frame(lr.Bd, 1, s)[1].view(9, H, W)

        def recordings():
            return {"native": {str(k): getattr(f, "n_recordings", None) for k, f in lr._frames.items()},
                    "adapter": {str(k): getattr(f, "n_recordings", None) for k, f in rt._frames.items()}}
    else:
        v = V["F0_V0"]
        rt.set_state(v["g"], v["l"])
        cam = v["cam"]
        H = W = 512
        RP = sys.modules["rtsss_r117"].RP
        G = sys.modules["gen117"]
        model_m, kind_m = RP.load_model("CAR1")
        gen_m = G.Gen117(model_m, kind_m, compile=True)
        rpm = RP.Rep(v["g"], model_m, kind_m, RP.PT.Lights(v["l"]), {})
        Td_m = RP.R101.t2d(rpm.table_b3(rpm.generate_b3(gen_m), rpm.table_meta_b3()))

        def native(s):
            return rpm.frame_b3(Td_m, cam, RP.C.RES, 1, s)

        def native9(s):
            return torch.stack([b.torch() for b in native(s)]).view(9, H, W)

        def recordings():
            return {"native": {str(k): getattr(f, "n_recordings", None) for k, f in rpm._frames.items()},
                    "adapter": {str(k): getattr(f, "n_recordings", None) for k, f in rt.state._frames.items()}}
    pl = XR.ReconPipeline(rt)
    q = PP.Pipeline(rt, scene)

    def B(s):
        return pl.render(cam, 1, XR.main_launch_state(s))

    def Q(s):
        return q.render(cam, 1, s * 1000003)
    fns = {"A0": native, "A1": native, "Q": Q, "B": B}

    def checks(s):
        b, qq = B(s), Q(s)
        nat = native9(s)
        ck = {"B_eq_Q_bitwise": bool(torch.equal(b[0], qq[0]) and torch.equal(b[1], qq[1])),
              "public_vs_native": CX.stat(torch.cat([b[0], b[1]]), torch.cat([nat[0:3] + nat[3:6], nat[6:9]]))}
        if scene == "lr3":
            ck["program_vs_native_bitwise"] = bool(torch.equal(rt.frame(None, 1, s * 1000003, sens=sens0), nat))
        ck["public_vs_native_frame_rule"] = RL.frame_ok(ck["public_vs_native"])
        ck["raw_holds_nothing"] = bool(pl.resident() == {"nets": [], "graphs": [], "cache_slots": []} and pl.store._m is None
                                       and len(q.nets) == 0 and len(q.graphs) == 0 and len(q.cache) == 0)
        ck["ok"] = bool(ck["B_eq_Q_bitwise"] and ck["public_vs_native_frame_rule"] and ck["raw_holds_nothing"]
                        and ck.get("program_vs_native_bitwise", True))
        return ck

    nw, nm = (4, 24) if dev else (12, 120)
    out["checks_before"] = checks(CX.seed(3, si, 990))
    out["recordings_after_checks"] = recordings()
    perms = list(itertools.permutations(LABELS))
    rng = random.Random(CX.seed(3, si, 991))
    warm = [perms[i % len(perms)] for i in range(nw)]
    rng.shuffle(warm)
    measured = [perms[i % len(perms)] for i in range(nm)]
    rng.shuffle(measured)
    order = warm + measured

    def timed(fn, s):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(s)
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0)
    torch.cuda.synchronize()
    out["excl_before"] = T4.exclusive()
    out["smi_before"] = TM.smi()
    blocks = []
    for b, perm in enumerate(order):
        s = CX.seed(3, si, b)
        rec = {"block": b, "phase": "warm" if b < nw else "measured", "order": list(perm), "seed": s}
        for lab in perm:
            rec[lab] = timed(fns[lab], s)
        blocks.append(rec)
        if b == nw - 1:
            out["recordings_after_warm_up"] = recordings()
    out["recordings_after_measured"] = recordings()
    out["smi_after"] = TM.smi()
    out["excl_after"] = T4.exclusive()
    out["checks_after"] = checks(CX.seed(3, si, 992))
    out["blocks"] = blocks
    out["seconds"] = time.perf_counter() - t_start
    out["validity"] = {"exclusive_before": out["excl_before"]["ok"], "exclusive_after": out["excl_after"]["ok"],
                       "checks_before_ok": out["checks_before"]["ok"], "checks_after_ok": out["checks_after"]["ok"],
                       "no_recording_during_measured": out["recordings_after_warm_up"] == out["recordings_after_measured"]}
    out["valid"] = all(out["validity"].values())
    out["provenance"] = CX.provenance()
    out["environment"] = CX.environment()
    CX.write_json(OUT / (f"rawqc_{scene}_dev.json" if dev else f"rawqc_{scene}.json"), out)
    import numpy as np
    med = {lab: float(np.median([r[lab] for r in blocks if r["phase"] == "measured"])) for lab in LABELS}
    CX.log("RAWQC_DONE", scene, "dev" if dev else "decision", "valid", out["valid"], out["validity"], {k: round(v, 4) for k, v in med.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    main(a.scene, a.dev)
    os._exit(0)
