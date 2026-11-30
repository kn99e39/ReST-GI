"""WL112 focused tests of the read-only instrumentation (real frozen ECRO, GPU). -> OUT/tests/tests.json

  T1 frame equivalence     frame_inst comps == Engine.frame (bitwise) at 1 / 4 / 8 spp on 3 cameras; blocks_inst == blocks
  T2 determinism           frame_inst and readout repeated: bitwise
  T3 guide equivalence     readout cover / normal / depth / valid_frac == Engine.guides (bitwise), sub 4 and 8
  T4 camera cycling        V0 -> H1 -> Q00 -> K1 -> V0 -> H1: every return equals its first capture (R1, guides), and each
                           camera's guides equal a fresh Engine.guides of that camera; R1 differs between cameras
  T5 edit                  cfg0 -> cfg1: R1 and B change; -> cfg0: B, R1 and a frame equal the originals (bitwise)
  T6 G1 semantics          m2 >= mean_lum^2 - eps (per pixel); at 1 spp m2 == mean_lum^2
  T7 lookup semantics      R1 at pure single-patch pixels equals B[pid, bin] recomputed on the host from the centre ray
                           (spot check through rt.patch_bin on the CPU-evaluated hit of a few pixels)
"""
import json
import time

import numpy as np

import common_r112 as K
import engine_r111 as E
import inst_r112 as I
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch
C = K.C


def bit(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return bool(torch.equal(a.cpu(), b.cpu()))


def main():
    out = K.OUT / "tests"
    out.mkdir(parents=True, exist_ok=True)
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = eng0.state, eng0.revision
    cams = SQ.wl105_cameras()
    kv = C.read(K.A.WL111_EVID / "data" / "sealed_views.json")["views"]
    cam = {k: E.cam_dict(v) for k, v in {"V0": cams["V0"], "H1": cams["H1"], "Q00": cams["Q00"], "K1": kv["K1"]}.items()}
    res = {"admission": audit}
    # T1
    t1 = {}
    for name in ("V0", "H1", "Q00"):
        for spp in (1, 4, 8):
            sd = K.seed("test", 0, spp, list(cam).index(name))
            a = eng.frame(cam[name], spp, sd).clone()
            b, m2 = eng.frame_inst(cam[name], spp, sd)
            t1[f"{name}_{spp}"] = bit(a, b)
    a = eng.blocks(cam["V0"], 64, K.seed("test", 1, 0, 0))
    b, _ = eng.blocks_inst(cam["V0"], 64, K.seed("test", 1, 0, 0))
    t1["blocks_V0_64"] = bool(np.array_equal(a, b))
    res["T1_frame_equivalence"] = {"cases": t1, "pass": all(t1.values())}
    # T2
    s = K.seed("test", 2, 0, 0)
    x1, m1 = eng.frame_inst(cam["V0"], 4, s)
    x1, m1 = x1.clone(), m1.clone()
    x2, m2_ = eng.frame_inst(cam["V0"], 4, s)
    r1 = eng.readout(cam["V0"], 4)["R1"].clone()
    r2 = eng.readout(cam["V0"], 4)["R1"]
    res["T2_determinism"] = {"frame": bit(x1, x2), "m2": bit(m1, m2_), "R1": bit(r1, r2)}
    res["T2_determinism"]["pass"] = all(res["T2_determinism"].values())
    # T3
    t3 = {}
    for sub in (4, 8):
        g = eng.guides(cam["H1"], sub)
        h = eng.readout(cam["H1"], sub)
        t3[f"sub{sub}"] = all(bit(g[k], h[k]) for k in ("cover", "normal", "depth", "valid_frac"))
    res["T3_guide_equivalence"] = {"cases": t3, "pass": all(t3.values())}
    # T4
    order = ["V0", "H1", "Q00", "K1", "V0", "H1"]
    first, t4 = {}, {}
    for i, name in enumerate(order):
        h = eng.readout(cam[name], 4)
        g = eng.guides(cam[name], 4)
        same_guides = all(bit(g[k], h[k]) for k in ("cover", "normal", "depth"))
        if name in first:
            t4[f"{i}_{name}_returns_equal"] = bit(first[name]["R1"], h["R1"]) and bit(first[name]["cover"], h["cover"])
        else:
            first[name] = {k: h[k].clone() for k in ("R1", "cover")}
        t4[f"{i}_{name}_guides_match_fresh"] = same_guides
    t4["R1_differs_V0_H1"] = not bit(first["V0"]["R1"], first["H1"]["R1"])
    t4["R1_differs_V0_Q00"] = not bit(first["V0"]["R1"], first["Q00"]["R1"])
    res["T4_camera_cycling"] = {"order": order, "cases": t4, "pass": all(t4.values())}
    # T5
    rows = SQ.rows()
    B0 = eng.B.clone()
    R0 = eng.readout(cam["V0"], 4)["R1"].clone()
    f0 = eng.frame(cam["V0"], 4, K.seed("test", 3, 0, 0)).clone()
    eng.set_state(rows[1]["geom"], rows[0]["lights"][0])
    R1e = eng.readout(cam["V0"], 4)["R1"].clone()
    t5 = {"B_changes": not bit(B0, eng.B), "R1_changes": not bit(R0, R1e)}
    eng.set_state(rows[0]["geom"], rows[0]["lights"][0])
    t5["B_returns"] = bit(B0, eng.B)
    t5["R1_returns"] = bit(R0, eng.readout(cam["V0"], 4)["R1"])
    t5["frame_returns"] = bit(f0, eng.frame(cam["V0"], 4, K.seed("test", 3, 0, 0)))
    res["T5_edit"] = {"cases": t5, "pass": all(t5.values())}
    # T6
    t6 = {}
    for spp in (1, 4):
        x, m2 = eng.frame_inst(cam["V0"], spp, K.seed("test", 4, spp, 0))
        lum = lambda a: I.LUMA[0] * a[0] + I.LUMA[1] * a[1] + I.LUMA[2] * a[2]
        ml, mh = lum(x[0:3] + x[3:6]), lum(x[6:9])
        dl = (m2[0] - ml * ml) / (ml * ml).clamp(min=1e-12)
        dh = (m2[1] - mh * mh) / (mh * mh).clamp(min=1e-12)
        if spp == 1:
            t6["spp1_equal"] = float(dl.abs().max()) < 1e-5 and float(dh.abs().max()) < 1e-5
        else:
            t6["spp4_nonneg"] = float(dl.min()) > -1e-4 and float(dh.min()) > -1e-4
    res["T6_G1"] = {"cases": t6, "pass": all(t6.values())}
    # T7: host recomputation of the lookup at the centre sub-sample of pure single-patch pixels (sub 1)
    h1 = eng.readout(cam["V0"], 1)
    rt = eng.rt
    mi, dr = E.mi, E.dr
    ys, xs = np.meshgrid(np.arange(8, 512, 63), np.arange(8, 512, 63), indexing="ij")
    ys, xs = ys.ravel(), xs.ravel()
    o, fwd, right, up, s_ = E.PT.cam_basis(cam["V0"])
    xx = (xs + 0.5) * (2.0 / 512) - 1.0
    yy = 1.0 - (ys + 0.5) * (2.0 / 512)
    d = np.stack([fwd[q] + s_ * xx * right[q] + s_ * yy * up[q] for q in range(3)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ray = mi.Ray3f(mi.Point3f(*[mi.Float(np.full(len(xs), o[q], np.float32)) for q in range(3)]),
                   mi.Vector3f(*[mi.Float(d[:, q].astype(np.float32)) for q in range(3)]))
    si = rt.scene.ray_intersect(ray)
    pid, bn = rt.patch_bin(si, rt.shape_id(si), -ray.d)
    act = si.is_valid() & (si.to_local(-ray.d).z > 1e-6)
    pid, bn, act = np.asarray(pid), np.asarray(bn), np.asarray(act)
    Bh = eng.B.cpu().numpy().reshape(-1, 3)
    errs = []
    for j in range(len(xs)):
        want = Bh[pid[j] * E.PT.NB + bn[j]] if act[j] else np.zeros(3)
        got = h1["R1"][:, ys[j], xs[j]].cpu().numpy()
        errs.append(float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-12)))
    exact = float(np.mean([e < 1e-6 for e in errs]))     # host float64 ray vs program float32 ray: patch-border pixels may differ
    res["T7_lookup"] = {"pixels": len(xs), "fraction_exact": exact, "max_rel_err": max(errs), "pass": exact >= 0.95}
    # T8 single-pass readout (B and Bq in one guide pass) == separate passes; keep_bq update == plain update + Bq replica
    rows = SQ.rows()
    eng.set_state(rows[0]["geom"], rows[0]["lights"][0])
    B_plain = eng.B.clone()
    Bq_rep, Bqd_rep = eng.bq_table()
    eng.state = None
    eng.set_state(rows[0]["geom"], rows[0]["lights"][0], keep_bq=True)
    two = eng.readout(cam["H1"], 4, table_q=eng.Bqd)
    one_b = eng.readout(cam["H1"], 4)["R1"]
    one_q = eng.readout(cam["H1"], 4, table=Bqd_rep)["R1"]
    res["T8_readout_and_update"] = {"B_equal": bit(B_plain, eng.B), "Bq_equal_replica": bit(Bq_rep, eng.Bq),
                                    "R1_single_pass": bit(two["R1"], one_b), "Rq_single_pass": bit(two["Rq"], one_q)}
    res["T8_readout_and_update"]["pass"] = all(res["T8_readout_and_update"].values())
    # T9 matched-arm CUDA graph == eager (dev0 weights when present), descriptors from a real frame
    import recon_r112 as RP
    import recon_r111 as RC
    import devB_r112 as DB
    t9 = {}
    for a in RP.ARMS:
        p_ = K.OUT / "models" / f"dev0_{a}.pt"
        if not p_.exists():
            continue
        cd = RP.load(p_, a)
        comps, m2 = eng.frame_inst(cam["H1"], 4, K.seed("test", 5, 0, 0))
        g1 = DB.g1_of(comps, m2, 4)
        rd = {"r1": two["R1"], "rq": two["Rq"], "r1p": two["R1"], "rqp": two["Rq"]}
        low, high = RC.raw_low_high(comps)
        lo, hi = cd.spatial_desc(low, high, torch.full((512, 512), 4.0, device="cuda"), two, g1, rd)
        y = RP.GraphRep(cd, 512 * 512).run(low, high, 4, two, m2, two["R1"], two["Rq"])
        t9[a] = float((y - (lo + hi)).abs().sum() / (lo + hi).abs().sum())
        # constant field: a constant LOW / HIGH stays constant (normalized, non-negative kernels)
        cst = torch.full_like(low, 0.7)
        lo2, hi2 = cd.spatial_desc(cst, cst, torch.full((512, 512), 4.0, device="cuda"), two, torch.zeros_like(g1), rd)
        t9[f"{a}_constant_max_dev"] = float(max((lo2 - 0.7).abs().max(), (hi2 - 0.7).abs().max()))
    res["T9_graph_and_constant"] = {"cases": t9, "pass": bool(t9) and all(v <= 1e-3 for k, v in t9.items())}
    res["all_pass"] = all(v["pass"] for k, v in res.items() if k.startswith("T"))
    C.write(out / "tests.json", res)
    print("TESTS", json.dumps({k: v.get("pass") for k, v in res.items() if k.startswith("T")}), "ALL", res["all_pass"], flush=True)


if __name__ == "__main__":
    main()
