"""WL117 native-transport qualification and integrated-execution tests on the CURRENT runtime (reads hist_r117 dumps).

--scene sss | lr3 -> OUT/tests/test_<scene>.json

Native (current runtime vs the historical runtime of the same checkpoint / state / camera / seed; frozen tolerances in rep117.json):
  table, frame (same launch seed), guides and descriptor fields, reconstruction outputs (U_r0, T_r0) on each runtime's own inputs;
  native repeatability (same seed twice, both runtimes).
Execution (current runtime only):
  frozen vs eager frame (bitwise), frozen guide program vs the WL116A function itself (bitwise), camera cycling A -> B -> A (no stale
  camera), RNG independence (frame before / after an acquisition pass), SSS light update vs full regeneration and geometry edit + revisit,
  pipeline: RAW bypass (bitwise native, nothing allocated), mode switching, dependency-keyed cache (hit / miss on camera, light and
  geometry revisions), release. LR3 additionally: native transport updates through Main's lifecycle components (source update, full
  recompute: transport revision, U hit / T miss, D table rebuilt) and a resolution change through the same pipeline (1280 x 720 and
  back: graph per resolution, graph = eager bitwise).
"""
import argparse
import json
import os
import time

import numpy as np

import common_r117 as C

RESULTS = {}


def stat(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    d = np.abs(a - b)
    return {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(d.max()) if d.size else 0.0,
            "mean_rel": float(d.sum() / max(np.abs(b).sum(), 1e-30))}


def gdict(g, pre="", out=None):
    out = {} if out is None else out
    for k, v in g.items():
        if isinstance(v, dict):
            gdict(v, pre + "x_", out)
        else:
            out[pre + k] = v.detach().cpu().numpy()
    return out


def cmp_guides(gc, hz, pre):
    """per guide plane; descriptor fields also per relation (stack order of the descriptor set: T = (edir, R1))."""
    out = {}
    for k, v in gdict(gc).items():
        hk = pre + k
        if hk in hz.files:
            out[k] = stat(v, hz[hk])
            if k.startswith("x_") and pre.startswith("gT"):
                per = 4 if k == "x_feat" else 1
                for i, rel in enumerate(("edir", "R1")):
                    out[f"{k}|{rel}"] = stat(v[per * i:per * (i + 1)], hz[hk][per * i:per * (i + 1)])
    return out


def sss():
    import torch
    import rtsss_r117 as S
    import pipe_r117 as PP
    import recon_r115 as RU
    import recon_r116 as R6
    import recon_r116a as RX
    import views_r116 as VW
    import hist_r117 as HI
    V = VW.load("sss")
    rt = S.Runtime("CAR1")
    res = {"native": {}, "execution": {}}
    cur_state = None
    u0 = RU.load_am(C.C6A.MODELS115 / "U_r0.pt")
    t0n = R6.load_t(C.C6A.MODELS116 / "T_r0.pt")
    for i, (case, tag) in enumerate(HI.SSS_CASES):
        v = V[tag]
        hz = np.load(C.OUT / "native" / f"hist_sss_{case}_{tag}.npz")
        if cur_state != v["state"]:
            rt.set_state(v["g"], v["l"])
            cur_state = v["state"]
        st = rt.state
        r = {"table": stat(st.flat.cpu().numpy(), hz["T"]), "Kp_equal": bool(np.array_equal(np.asarray(st.meta["Kp"]), hz["Kp"])),
             "off_equal": bool(np.array_equal(np.asarray(st.meta["off"]), hz["off"]))}
        s = int(hz["seed"])
        sd = C.launch_seed_splitmix(s, 0)
        f1 = st.frame(v["cam"], 4, sd)
        f2 = st.frame(v["cam"], 4, sd)
        fe = st.frame(v["cam"], 4, sd, frozen=False)
        r["frame_vs_hist"] = stat(f1.cpu().numpy(), hz["frame"])
        r["frame_repeat_current"] = stat(f2.cpu().numpy(), f1.cpu().numpy())
        r["frame_repeat_hist"] = stat(hz["frame2"], hz["frame"])
        r["frame_frozen_vs_eager"] = stat(f1.cpu().numpy(), fe.cpu().numpy())
        gT = st.guides(v["cam"], ("edir", "R1"))
        gTe = st.guides_eager_wl116a(v["cam"], ("edir", "R1"))
        gU = st.guides(v["cam"], ())
        gTe_d = gdict(gTe)
        r["guidesT_frozen_vs_wl116a_fn"] = {k: bool(np.array_equal(a, gTe_d[k])) for k, a in gdict(gT).items()}
        r["guidesT_vs_hist"] = cmp_guides(gT, hz, "gT_")
        r["guidesU_vs_hist"] = cmp_guides(gU, hz, "gU_")
        low, high = f1[0:3] + f1[3:6], f1[6:9]
        hf = torch.as_tensor(hz["frame"], device="cuda")
        hl, hh = hf[0:3] + hf[3:6], hf[6:9]
        hgT = {k: torch.as_tensor(hz[f"gT_{k}"], device="cuda") for k in ("scf", "normal", "depth", "alb", "alb_std")}
        hgT["x"] = {k: torch.as_tensor(hz[f"gT_x_{k}"], device="cuda") for k in ("feat", "mu", "sig", "valid")}
        oc = RX.run_x(t0n, low, high, 4, gT, gT["x"])
        oh = RX.run_x(t0n, hl, hh, 4, hgT, hgT["x"])
        r["recon_T_r0_cur_vs_hist"] = stat((oc[0] + oc[1]).cpu().numpy(), (oh[0] + oh[1]).cpu().numpy())
        uc = RU.run_u(u0, low, high, 4, gU, fused=True)
        hgU = {k: torch.as_tensor(hz[f"gU_{k}"], device="cuda") for k in ("scf", "normal", "depth", "alb", "alb_std")}
        uh = RU.run_u(u0, hl, hh, 4, hgU, fused=True)
        r["recon_U_r0_cur_vs_hist"] = stat((uc[0] + uc[1]).cpu().numpy(), (uh[0] + uh[1]).cpu().numpy())
        r["native_total_cur_vs_hist"] = stat((low + high).cpu().numpy(), (hl + hh).cpu().numpy())
        res["native"][f"{case}_{tag}"] = r
        print("NATIVE", case, tag, {k: (x if not isinstance(x, dict) or "max_abs" not in x else (round(x["max_abs"], 9), x["mean_rel"])) for k, x in r.items() if not k.startswith("guides")}, flush=True)
    # ---------------- execution tests on F0
    vA, vB = V["F0_V0"], V["F0_H1"]
    rt.set_state(vA["g"], vA["l"])
    st = rt.state
    sd = C.launch_seed_splitmix(C.seed("test", 0, 50, 0), 0)
    fA = st.frame(vA["cam"], 4, sd).clone()
    fB = st.frame(vB["cam"], 4, sd).clone()
    fA2 = st.frame(vA["cam"], 4, sd).clone()
    fBe = st.frame(vB["cam"], 4, sd, frozen=False)
    ex = {"camera_cycle_frame_A_vs_A2": stat(fA2.cpu().numpy(), fA.cpu().numpy()), "camera_cycle_frame_B_vs_eagerB": stat(fB.cpu().numpy(), fBe.cpu().numpy()),
          "camera_cycle_frame_A_differs_B": bool(not torch.equal(fA, fB))}
    gA = gdict(st.guides(vA["cam"], ("edir", "R1")))
    gB = gdict(st.guides(vB["cam"], ("edir", "R1")))
    gA2 = gdict(st.guides(vA["cam"], ("edir", "R1")))
    gBe = gdict(st.guides_eager_wl116a(vB["cam"], ("edir", "R1")))
    ex["camera_cycle_guides_A_vs_A2_bitwise"] = all(np.array_equal(gA[k], gA2[k]) for k in gA)
    ex["camera_cycle_guides_B_vs_eagerB_bitwise"] = all(np.array_equal(gB[k], gBe[k]) for k in gB)
    f0 = st.frame(vA["cam"], 4, sd).clone()
    st.guides(vA["cam"], ("edir", "R1"))
    f1 = st.frame(vA["cam"], 4, sd).clone()
    ex["rng_frame_before_after_acquisition"] = stat(f1.cpu().numpy(), f0.cpu().numpy())
    # light update vs full regeneration (E_lgt1: F0 geometry, light L1)
    vL = V["E_lgt1"]
    ex["E_lgt1_geometry_equals_F0"] = (json.dumps(vL["g"], sort_keys=True) == json.dumps(vA["g"], sort_keys=True))
    t_light = rt.set_light(vL["l"])
    flat_upd = rt.state.flat.clone()
    rt.set_state(vL["g"], vL["l"])
    ex["light_update_vs_full_regeneration_table"] = stat(flat_upd.cpu().numpy(), rt.state.flat.cpu().numpy())
    ex["light_update_ms_first"] = t_light
    # geometry edit and revisit
    rt.set_state(vA["g"], vA["l"])
    flat_a = rt.state.flat.clone()
    fa = rt.state.frame(vA["cam"], 4, sd).clone()
    vG = V["E_geo1"]
    rt.set_state(vG["g"], vG["l"])
    ex["geometry_edit_table_changes"] = bool(rt.state.flat.numel() != flat_a.numel() or not torch.equal(rt.state.flat, flat_a))
    rt.set_state(vA["g"], vA["l"])
    ex["revisit_table"] = stat(rt.state.flat.cpu().numpy(), flat_a.cpu().numpy())
    ex["revisit_frame"] = stat(rt.state.frame(vA["cam"], 4, sd).cpu().numpy(), fa.cpu().numpy())
    # pipeline
    pl = PP.Pipeline(rt, "sss")
    mem0 = torch.cuda.memory_allocated()
    lo, hi = pl.render(vA["cam"], 4, sd)
    fr = rt.state.frame(vA["cam"], 4, sd)
    ex["raw_bypass_bitwise_vs_native_frame"] = bool(torch.equal(lo, fr[0:3] + fr[3:6]) and torch.equal(hi, fr[6:9])) or stat((lo + hi).cpu().numpy(), (fr[0:3] + fr[3:6] + fr[6:9]).cpu().numpy())
    ex["raw_no_reconstruction_resources"] = (len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)
    del lo, hi, fr
    torch.cuda.synchronize()
    ex["raw_torch_alloc_delta_mb"] = (torch.cuda.memory_allocated() - mem0) / 2 ** 20
    comps = rt.state.frame(vA["cam"], 4, sd).clone()
    seq = []
    for mode in ("U", "T", "G", "D", "RAW", "T", "U"):
        pl.set_mode(mode, 0)
        a = pl.reconstruct(comps, 4, vA["cam"], mode, 0)
        g = rt.state.guides(vA["cam"], () if mode in ("U", "RAW") else (("edir",) if mode == "G" else ("edir", "R1")), corrupt=(mode == "D"))
        if mode == "RAW":
            ref = (comps[0:3] + comps[3:6], comps[6:9])
        elif mode == "U":
            ref = RU.run_u(pl.nets["U_r0"], comps[0:3] + comps[3:6], comps[6:9], 4, g, fused=True)
        else:
            ref = RX.run_x(pl.nets[f"{mode}_r0"], comps[0:3] + comps[3:6], comps[6:9], 4, g, g["x"])
        seq.append({"mode": mode, "graph_vs_eager_direct_bitwise": bool(torch.equal(a[0], ref[0]) and torch.equal(a[1], ref[1])),
                    "nonneg": bool((a[0] + a[1] >= 0).all()), "finite": bool(torch.isfinite(a[0] + a[1]).all())})
    ex["mode_switch_sequence"] = seq
    h0, m0 = pl.stats["guide_hits"], pl.stats["guide_misses"]
    pl.guides(vA["cam"], "T")
    ex["cache_same_camera_same_revision_hit"] = pl.stats["guide_hits"] == h0 + 1
    pl.guides(vB["cam"], "T")
    ex["cache_camera_change_miss"] = pl.stats["guide_misses"] == m0 + 1
    gB_cached = gdict(pl.guides(vB["cam"], "T"))
    gBe_now = gdict(rt.state.guides_eager_wl116a(vB["cam"], ("edir", "R1")))      # eager WL116A guides on the CURRENT state object
    ex["cache_cameraB_equals_eager"] = all(np.array_equal(gB_cached[k], gBe_now[k]) for k in gB_cached)
    pl.guides(vB["cam"], "U")
    rt.set_light(vL["l"])
    h1, m1 = pl.stats["guide_hits"], pl.stats["guide_misses"]
    pl.guides(vB["cam"], "U")
    pl.guides(vB["cam"], "T")
    ex["cache_light_change_U_hit_T_miss"] = (pl.stats["guide_hits"] == h1 + 1 and pl.stats["guide_misses"] == m1 + 1)
    rt.set_state(vA["g"], vA["l"])
    h2, m2 = pl.stats["guide_hits"], pl.stats["guide_misses"]
    pl.guides(vB["cam"], "U")
    ex["cache_geometry_change_miss"] = pl.stats["guide_misses"] == m2 + 1
    pl.release()
    ex["release_empties"] = (len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)
    res["execution"] = ex
    print("EXECUTION", ex, flush=True)
    return res


def lr3():
    import torch
    import rtlr3_r117 as L3
    import pipe_r117 as PP
    import recon_r115 as RU
    import recon_r116 as R6
    import recon_r116a as RX
    import views_r116 as VW
    import hist_r117 as HI
    V = VW.load("lr3")
    res = {"native": {}, "execution": {}}
    rts = {}
    u0 = RU.load_am(C.C6A.MODELS115 / "U_LR3_r0.pt")
    t0n = R6.load_t(C.C6A.MODELS116 / "T_LR3_r0.pt")
    for i, (W, H, tag) in enumerate(HI.LR3_CASES):
        if (W, H) not in rts:
            for k_ in list(rts):
                del rts[k_]
            torch.cuda.empty_cache()
            rts[(W, H)] = L3.Runtime((W, H))
        rt = rts[(W, H)]
        hz = np.load(C.OUT / "native" / f"hist_lr3_{W}x{H}_{tag}.npz")
        cam = V[tag]["cam"]
        rp = L3.mi.PCG32(size=8, initstate=L3.mi.UInt64(1234567), initseq=L3.mi.UInt64(0))
        r = {"table_vs_wl115": stat(rt.lr.B.reshape(-1).cpu().numpy(), hz["B"].reshape(-1)),
             "rng_probe_equal_hist": bool(np.array_equal(np.asarray(rp.next_float32()), hz["rng_probe"])), "rng_probe_hist_drjit": str(hz["drjit_version"])}
        s = int(hz["seed"])
        sd = C.launch_seed_splitmix(s, 0)
        f1 = rt.frame(cam, 4, sd)
        f2 = rt.frame(cam, 4, sd)
        fe = rt.frame(cam, 4, sd, frozen=False)
        r["frame_vs_hist"] = stat(f1.cpu().numpy(), hz["frame"])
        r["frame_repeat_current"] = stat(f2.cpu().numpy(), f1.cpu().numpy())
        r["frame_repeat_hist"] = stat(hz["frame2"], hz["frame"])
        r["frame_frozen_vs_eager"] = stat(f1.cpu().numpy(), fe.cpu().numpy())
        gT = rt.guides(cam, ("edir", "R1"))
        gTe = rt.guides(cam, ("edir", "R1"), frozen=False)
        gU = rt.guides(cam, ())
        r["guidesT_frozen_vs_eager_bitwise"] = {k: bool(np.array_equal(a, gdict(gTe)[k])) for k, a in gdict(gT).items()}
        r["guidesT_vs_hist"] = cmp_guides(gT, hz, "gT_")
        r["guidesU_vs_hist"] = cmp_guides(gU, hz, "gU_")
        low, high = f1[0:3] + f1[3:6], f1[6:9]
        hf = torch.as_tensor(hz["frame"], device="cuda")
        hl, hh = hf[0:3] + hf[3:6], hf[6:9]
        hgT = {k: torch.as_tensor(hz[f"gT_{k}"], device="cuda") for k in ("scf", "normal", "depth", "alb", "alb_std")}
        hgT["x"] = {k: torch.as_tensor(hz[f"gT_x_{k}"], device="cuda") for k in ("feat", "mu", "sig", "valid")}
        oc = RX.run_x(t0n, low, high, 4, gT, gT["x"])
        oh = RX.run_x(t0n, hl, hh, 4, hgT, hgT["x"])
        r["recon_T_r0_cur_vs_hist"] = stat((oc[0] + oc[1]).cpu().numpy(), (oh[0] + oh[1]).cpu().numpy())
        uc = RU.run_u(u0, low, high, 4, gU, fused=True)
        hgU = {k: torch.as_tensor(hz[f"gU_{k}"], device="cuda") for k in ("scf", "normal", "depth", "alb", "alb_std")}
        uh = RU.run_u(u0, hl, hh, 4, hgU, fused=True)
        r["recon_U_r0_cur_vs_hist"] = stat((uc[0] + uc[1]).cpu().numpy(), (uh[0] + uh[1]).cpu().numpy())
        r["native_total_cur_vs_hist"] = stat((low + high).cpu().numpy(), (hl + hh).cpu().numpy())
        res["native"][f"{W}x{H}_{tag}"] = r
        print("NATIVE", W, H, tag, {k: (x if not isinstance(x, dict) or "max_abs" not in x else (round(x["max_abs"], 9), x["mean_rel"])) for k, x in r.items() if not k.startswith("guides")}, flush=True)
    # execution tests at 640 x 360
    for k_ in list(rts):
        del rts[k_]
    torch.cuda.empty_cache()
    rt = L3.Runtime((640, 360))
    cA, cB = V["LD00"]["cam"], V["LD01"]["cam"]
    sd = C.launch_seed_splitmix(C.seed("test", 1, 50, 0), 0)
    fA = rt.frame(cA, 4, sd).clone()
    fB = rt.frame(cB, 4, sd).clone()
    fA2 = rt.frame(cA, 4, sd).clone()
    fBe = rt.frame(cB, 4, sd, frozen=False)
    ex = {"camera_cycle_frame_A_vs_A2": stat(fA2.cpu().numpy(), fA.cpu().numpy()), "camera_cycle_frame_B_vs_eagerB": stat(fB.cpu().numpy(), fBe.cpu().numpy()),
          "camera_cycle_frame_A_differs_B": bool(not torch.equal(fA, fB))}
    gA = gdict(rt.guides(cA, ("edir", "R1")))
    gB = gdict(rt.guides(cB, ("edir", "R1")))
    gA2 = gdict(rt.guides(cA, ("edir", "R1")))
    gBe = gdict(rt.guides(cB, ("edir", "R1"), frozen=False))
    ex["camera_cycle_guides_A_vs_A2_bitwise"] = all(np.array_equal(gA[k], gA2[k]) for k in gA)
    ex["camera_cycle_guides_B_vs_eagerB_bitwise"] = all(np.array_equal(gB[k], gBe[k]) for k in gB)
    f0 = rt.frame(cA, 4, sd).clone()
    rt.guides(cA, ("edir", "R1"))
    f1 = rt.frame(cA, 4, sd).clone()
    ex["rng_frame_before_after_acquisition"] = stat(f1.cpu().numpy(), f0.cpu().numpy())
    pl = PP.Pipeline(rt, "lr3")
    lo, hi = pl.render(cA, 4, sd)
    fr = rt.frame(cA, 4, sd)
    ex["raw_bypass_bitwise_vs_native_frame"] = bool(torch.equal(lo, fr[0:3] + fr[3:6]) and torch.equal(hi, fr[6:9])) or stat((lo + hi).cpu().numpy(), (fr[0:3] + fr[3:6] + fr[6:9]).cpu().numpy())
    ex["raw_no_reconstruction_resources"] = (len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)
    comps = rt.frame(cA, 4, sd).clone()
    seq = []
    for mode in ("U", "T", "G", "D", "RAW", "T"):
        a = pl.reconstruct(comps, 4, cA, mode, 0)
        g = rt.guides(cA, () if mode in ("U", "RAW") else (("edir",) if mode == "G" else ("edir", "R1")), corrupt=(mode == "D"))
        if mode == "RAW":
            ref = (comps[0:3] + comps[3:6], comps[6:9])
        elif mode == "U":
            ref = RU.run_u(pl.nets["U_LR3_r0"], comps[0:3] + comps[3:6], comps[6:9], 4, g, fused=True)
        else:
            ref = RX.run_x(pl.nets[f"{mode}_LR3_r0"], comps[0:3] + comps[3:6], comps[6:9], 4, g, g["x"])
        seq.append({"mode": mode, "graph_vs_eager_direct_bitwise": bool(torch.equal(a[0], ref[0]) and torch.equal(a[1], ref[1])),
                    "nonneg": bool((a[0] + a[1] >= 0).all()), "finite": bool(torch.isfinite(a[0] + a[1]).all())})
    ex["mode_switch_sequence"] = seq
    h0, m0 = pl.stats["guide_hits"], pl.stats["guide_misses"]
    pl.guides(cA, "T")
    ex["cache_same_camera_hit"] = pl.stats["guide_hits"] == h0 + 1
    pl.guides(cB, "T")
    ex["cache_camera_change_miss"] = pl.stats["guide_misses"] == m0 + 1
    gB_cached = gdict(pl.guides(cB, "T"))
    ex["cache_cameraB_equals_eager"] = all(np.array_equal(gB_cached[k], gBe[k]) for k in gB_cached)
    # native transport updates (Main lifecycle components): source update (same lights) and full recompute (relation rays)
    B0 = rt.lr.B.clone()
    pl.guides(cB, "U")
    h1, m1 = pl.stats["guide_hits"], pl.stats["guide_misses"]
    tu = rt.update("source")
    ex["source_update_ms_first"] = tu
    ex["source_update_table_vs_before"] = stat(rt.lr.B.cpu().numpy(), B0.cpu().numpy())
    pl.guides(cB, "U")
    gT_upd = gdict(pl.guides(cB, "T"))
    ex["cache_transport_update_U_hit_T_miss"] = (pl.stats["guide_hits"] == h1 + 1 and pl.stats["guide_misses"] == m1 + 1)
    ex["after_source_update_T_guides_equal_eager"] = all(np.array_equal(gT_upd[k], v) for k, v in gdict(rt.guides(cB, ("edir", "R1"), frozen=False)).items())
    tf = rt.update("full")
    ex["full_recompute_ms_first"] = tf
    ex["full_recompute_table_vs_stored_relation_table"] = stat(rt.lr.B.cpu().numpy(), B0.cpu().numpy())
    gD_full = gdict(pl.guides(cB, "D"))
    ex["after_full_recompute_D_guides_equal_eager"] = all(np.array_equal(gD_full[k], v) for k, v in gdict(rt.guides(cB, ("edir", "R1"), corrupt=True, frozen=False)).items())
    fF = rt.frame(cA, 4, sd)
    ex["after_full_recompute_frame_vs_before"] = stat(fF.cpu().numpy(), fA.cpu().numpy())
    # resolution change: another renderer through the same pipeline (graphs keyed by resolution; guide cache dropped)
    rt2 = L3.Runtime((1280, 720))
    nb = pl.stats["graph_builds"]
    pl.set_renderer(rt2)
    c2 = rt2.frame(cA, 4, sd).clone()
    a2 = pl.reconstruct(c2, 4, cA, "T", 0)
    g2 = rt2.guides(cA, ("edir", "R1"))
    r2 = RX.run_x(pl.nets["T_LR3_r0"], c2[0:3] + c2[3:6], c2[6:9], 4, g2, g2["x"])
    ex["resolution_change_1280x720_graph_built"] = pl.stats["graph_builds"] == nb + 1
    ex["resolution_change_1280x720_graph_vs_eager_bitwise"] = bool(torch.equal(a2[0], r2[0]) and torch.equal(a2[1], r2[1]))
    pl.set_renderer(rt)
    c1 = rt.frame(cA, 4, sd).clone()
    a1 = pl.reconstruct(c1, 4, cA, "T", 0)
    g1 = rt.guides(cA, ("edir", "R1"))
    r1 = RX.run_x(pl.nets["T_LR3_r0"], c1[0:3] + c1[3:6], c1[6:9], 4, g1, g1["x"])
    ex["resolution_return_640x360_no_new_graph"] = pl.stats["graph_builds"] == nb + 1
    ex["resolution_return_640x360_graph_vs_eager_bitwise"] = bool(torch.equal(a1[0], r1[0]) and torch.equal(a1[1], r1[1]))
    del rt2, c2, a2, g2, r2
    pl.release()
    ex["release_empties"] = (len(pl.nets) == 0 and len(pl.graphs) == 0 and len(pl.cache) == 0)
    res["execution"] = ex
    print("EXECUTION", ex, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    a = ap.parse_args()
    t0 = time.time()
    out = sss() if a.scene == "sss" else lr3()
    out["seconds"] = time.time() - t0
    (C.OUT / "tests").mkdir(parents=True, exist_ok=True)
    (C.OUT / "tests" / f"test_{a.scene}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("TEST_DONE", a.scene, flush=True)
    os._exit(0)
