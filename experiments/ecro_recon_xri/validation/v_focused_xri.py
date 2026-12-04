"""XRI focused integration regression, ONE process per scene (protocol ../protocol/xri_validation.json, run 'focused').

Everything goes through the integrated public API (ecro_recon_xri/recon_xri.py) on the integrated tree, except the native
references (Main's own frame programs / tables) and the eager references (the qualified WL115 / WL116A statements).
  N3   RAW equivalence: integrated frame program vs Main native (bitwise), public RAW vs native (frozen frame rule), TOTAL
       composition; SSS: adapter state vs a state built by Main's own rt117_rep.Rep (table / frame rules)
  N4   native RNG / table / revision preservation across all reconstruction activity (bitwise RAW frame before / after)
  R9   activation, mode switching with eviction, lazy loading, graph = eager, output ownership, release, leak (3 cycles), research D
  R10  checkpoint loading for every realization through the manifest; negative cases (corrupted file, missing store, unknown
       realization, transport binding, scene mismatch, D refused by the ordinary pipeline)
  R11  scene independence: per-scene routing, scene guard, SCF-9 invariance under a bijective relabelling of the surface ids
  R8   camera cycling A -> B -> A in RAW / U / G / T (bitwise; B vs eager guides and frame)
  R6   descriptor statistics: fused vs the WL116 torch statements
  R5b  WL116 run_t vs WL116A run_x on real frames (G, T; r0, r1)
  R7   invalidation (state changes): SSS light / geometry / revisit; LR3 source / full update, resolution change, renderer
       replacement; cached guides == eager guides after each change; research D after a change
python v_focused_xri.py --scene sss|lr3   -> $XRI_OUT/focused_<scene>.json
"""
import argparse
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_xri as CX  # noqa: E402
import rules_xri as RL  # noqa: E402

import numpy as np  # noqa: E402

XN = {"U": (), "G": ("edir",), "T": ("edir", "R1"), "D": ("edir", "R1")}


def main(scene):
    import torch
    import recon_xri as XR
    import pipe_r117 as PP
    import recon_r115 as RU
    import recon_r116 as R6
    import recon_r116a as RX
    OUT = CX.out_root()
    t_start = time.perf_counter()
    res = {"scene": scene, "checks": {}, "info": {}, "protocol_sha256": CX.file_sha(CX.PROTOCOL)}
    CK, INFO = res["checks"], res["info"]
    rt = XR.open_renderer(scene)                      # adapter import selects Main's Mitsuba 3.9.1 build
    import surf_r115 as SF
    import views_r116 as VW
    loads = []
    _torch_load = torch.load

    def counting_load(*a, **k):
        loads.append(str(a[0]) if a else str(k.get("f")))
        return _torch_load(*a, **k)
    torch.load = counting_load
    V = VW.load(scene)
    si = 0 if scene == "sss" else 1
    sd = XR.main_launch_state(CX.seed(si, 1, 0))
    sd2 = XR.main_launch_state(CX.seed(si, 1, 1))
    NM = lambda arm, k=0: XR.ckpt_name(scene, arm, k)  # noqa: E731
    if scene == "sss":
        S = sys.modules["rtsss_r117"]
        RP = S.RP
        vA, vB = V["F0_V0"], V["F0_H1"]
        rt.set_state(vA["g"], vA["l"])
        camA, camB = vA["cam"], vB["cam"]
        H = W = 512

        def eager(cam, xn, corrupt=False):
            return rt.state.guides_eager_wl116a(cam, xn, corrupt=corrupt)

        def eager_frame(cam, spp, s):
            return rt.state.frame(cam, spp, s, frozen=False)

        def table_bytes():
            return rt.state.flat.detach().cpu().numpy().tobytes()

        def n_adapter_guides():
            return len(rt.state._guides)

        def adapter_d_none():
            return rt.state.repD is None
    else:
        Lm = sys.modules["rtlr3_r117"]
        camA, camB = V["LD00"]["cam"], V["LD01"]["cam"]
        W, H = rt.res

        def eager(cam, xn, corrupt=False):
            return rt.guides(cam, xn, corrupt=corrupt, frozen=False)

        def eager_frame(cam, spp, s):
            return rt.frame(cam, spp, s, frozen=False)

        def table_bytes():
            return rt.lr.B.detach().cpu().numpy().tobytes()

        def n_adapter_guides():
            return len(rt._guides)

        def adapter_d_none():
            return rt.BD is None and rt.BdD is None

    def lohi(c):
        return c[0:3] + c[3:6], c[6:9]

    def eager_ref(net, arm, comps, g, spp=4):
        low, high = lohi(comps)
        if arm == "RAW":
            return low, high
        if arm == "U":
            return RU.run_u(net, low, high, spp, g, fused=True)
        return RX.run_x(net, low, high, spp, g, g["x"])

    def same(a, b):
        return bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def cl(o):
        return o[0].clone(), o[1].clone()

    # ================================================================ N3 RAW equivalence
    n3 = {}
    pl0 = XR.ReconPipeline(rt)
    if scene == "lr3":
        lr = rt.lr
        sens0 = lr.scene.sensors()[0]
        p = Lm.mi.traverse(sens0)
        M = np.array(p["to_world"].matrix, dtype=np.float64).reshape(4, 4)
        fov = float(np.asarray(p["x_fov"]).ravel()[0])
        o = M[:3, 3]
        cam_scene = {"origin": [float(x) for x in o], "target": [float(x) for x in o + M[:3, 2]], "up": [float(x) for x in M[:3, 1]],
                     "fov_deg": fov}
        INFO["lr3_scene_camera_record"] = cam_scene
        for spp in (1, 4):
            for s in (7001, 7002):
                img, comp = lr.frame(lr.Bd, spp, s)
                nat = comp.view(9, H, W) * (1.0 / spp)
                img3 = img.permute(2, 0, 1)
                prog = rt.frame(None, spp, s * 1000003, sens=sens0)
                lo, hi = pl0.render(cam_scene, spp, XR.main_launch_state(s))
                tp = ((prog[0:3] + prog[3:6]) + prog[6:9]) * float(spp)
                n3[f"spp{spp}_s{s}"] = {"program_vs_native": CX.stat(prog, nat),
                                        "public_vs_native": CX.stat(torch.cat([lo, hi]), torch.cat(lohi(nat))),
                                        "total_program_x_spp_vs_native_img": CX.stat(tp, img3),
                                        "total_public_x_spp_vs_native_img": CX.stat((lo + hi) * float(spp), img3)}
        CK["N3_program_vs_native_bitwise"] = all(v["program_vs_native"]["bitwise"] for v in n3.values())
        CK["N3_public_vs_native_frame_rule"] = all(RL.frame_ok(v["public_vs_native"]) for v in n3.values())
        CK["N3_total_program_bitwise"] = all(v["total_program_x_spp_vs_native_img"]["bitwise"] for v in n3.values())
        CK["N3_total_public_frame_rule"] = all(RL.frame_ok(v["total_public_x_spp_vs_native_img"]) for v in n3.values())
    else:
        st = rt.state
        for spp in (1, 4):
            for s in (11570001, 11570002):
                out = st.rep.frame_b3(st.Td, camA, 512, spp, s)
                raw9 = torch.stack([b.torch() for b in out]).view(9, H, W).clone()
                nat = raw9 * (1.0 / spp)
                prog = st.frame(camA, spp, s * 1000003)
                lo, hi = pl0.render(camA, spp, XR.main_launch_state(s))
                n3[f"spp{spp}_s{s}"] = {"program_vs_native_adapter_state": CX.stat(prog, nat),
                                        "public_vs_native_adapter_state": CX.stat(torch.cat([lo, hi]), torch.cat(lohi(nat))),
                                        "total_public_x_spp_vs_native_sum": CX.stat((lo + hi) * float(spp), (raw9[0:3] + raw9[3:6]) + raw9[6:9])}
        CK["N3_program_vs_native_bitwise"] = all(v["program_vs_native_adapter_state"]["bitwise"] for v in n3.values())
        CK["N3_public_vs_native_bitwise"] = all(v["public_vs_native_adapter_state"]["bitwise"] for v in n3.values())
        CK["N3_total_public_bitwise"] = all(v["total_public_x_spp_vs_native_sum"]["bitwise"] for v in n3.values())
        # pristine Main: a state built by Main's own rt117_rep.Rep (+ gen117 + table_b3), compared with the adapter state
        G = sys.modules["gen117"]
        model_m, kind_m = RP.load_model("CAR1")
        gen_m = G.Gen117(model_m, kind_m, compile=True)
        rpm = RP.Rep(vA["g"], model_m, kind_m, RP.PT.Lights(vA["l"]), {})
        outs3 = rpm.generate_b3(gen_m)
        flat3 = rpm.table_b3(outs3, rpm.table_meta_b3())
        Td_m = RP.R101.t2d(flat3)
        fp = {"table_adapter_vs_main_rep": RL.metrics(st.flat.detach().cpu().numpy(), flat3.detach().cpu().numpy(), "S_flat3")}
        # Main's frames first (its frozen programs record while the shared material table R101._CL holds Main's own arrays;
        # interleaving with adapter calls before a recording would hand Main's tracer the adapter's arrays)
        mframes = {}
        for spp in (1, 4):
            for s in (11570001, 11570002):
                om = rpm.frame_b3(Td_m, camA, RP.C.RES, spp, s)
                mframes[(spp, s)] = (torch.stack([b.torch() for b in om]).view(9, H, W) * (1.0 / spp)).clone()
        for (spp, s), mm in mframes.items():
            fp[f"frame_spp{spp}_s{s}"] = RL.metrics(st.frame(camA, spp, s * 1000003).cpu().numpy(), mm.cpu().numpy(), "S_frame_x")
        n3["sss_full_path_vs_main_rep"] = fp
        tb = fp["table_adapter_vs_main_rep"]
        CK["N3_sss_full_path_table_rule"] = bool(tb["bitwise"] or (tb["rel_l1"] <= RL.TOL["table_rel_l1"] and tb["max_rel_floor"] <= RL.TOL["table_max_rel"]))
        CK["N3_sss_full_path_frame_rule"] = all(v["bitwise"] or v["component_mean_rel_max"] <= RL.TOL["frame_mean_rel"]
                                                for k, v in fp.items() if k.startswith("frame_"))
        del rpm, gen_m, model_m, Td_m, flat3, outs3
        torch.cuda.empty_cache()
    CK["N3_raw_pipeline_holds_nothing"] = (pl0.resident() == {"nets": [], "graphs": [], "cache_slots": []} and pl0.store._m is None)
    res["N3"] = n3
    del pl0
    CX.log("N3", {k: v for k, v in CK.items() if k.startswith("N3")})

    # ================================================================ N4 start (no state change until N4 end)
    pl = XR.ReconPipeline(rt)
    rp = XR.ResearchPipeline(rt)
    f_before = cl(pl.render(camA, 4, sd))
    tb_before = hashlib.sha256(table_bytes()).hexdigest()
    rev_before = tuple(rt.revision)

    # ================================================================ R9 activation / switching / eviction / ownership / release
    r9 = {"steps": []}
    comps = rt.frame(camA, 4, sd).clone()
    first = {}
    for m in ("RAW", "U", "G", "T", "RAW", "T", "U"):
        n0, nb0 = len(loads), pl.stats["graph_builds"]
        pl.set_mode(m, 0)
        n_set = len(loads) - n0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        o = cl(pl.render(camA, 4, sd))
        step = {"mode": m, "loads_at_set_mode": n_set, "loads_at_render": len(loads) - n0 - n_set,
                "graph_builds": pl.stats["graph_builds"] - nb0, "resident": pl.resident(),
                "peak_alloc_mb": torch.cuda.max_memory_allocated() / 2 ** 20, "reserved_mb": torch.cuda.memory_reserved() / 2 ** 20,
                "smi": CX.smi()}
        if m == "RAW":
            ref = lohi(comps)
        else:
            g = pl.cache[("U",) if m == "U" else PP.XN[m]][1]
            ref = eager_ref(pl.nets[NM(m)], m, comps, g)
        step["graph_vs_eager_bitwise"] = same(o, ref)
        if m in first:
            step["revisit_bitwise_vs_first"] = same(o, first[m])
        else:
            first[m] = o
        rs = step["resident"]
        step["ok"] = bool(n_set == 0 and step["graph_vs_eager_bitwise"] and step.get("revisit_bitwise_vs_first", True)
                          and ((m == "RAW" and rs == {"nets": [], "graphs": [], "cache_slots": []} and step["loads_at_render"] == 0)
                               or (m != "RAW" and rs["nets"] == [NM(m)] and len(rs["graphs"]) == 1 and len(rs["cache_slots"]) == 1
                                   and step["loads_at_render"] == 1 and step["graph_builds"] == 1)))
        r9["steps"].append(step)
    CK["R9_switch_sequence_lazy_evicting_graph_eq_eager"] = all(s["ok"] for s in r9["steps"])
    pl.set_mode("T", 1)
    o1 = cl(pl.render(camA, 4, sd))
    r9["realization_switch_resident"] = pl.resident()
    CK["R9_realization_switch_evicts"] = (pl.resident()["nets"] == [NM("T", 1)] and len(pl.resident()["graphs"]) == 1)
    CK["R9_realization_switch_graph_eq_eager"] = same(o1, eager_ref(pl.nets[NM("T", 1)], "T", comps, pl.cache[PP.XN["T"]][1]))
    pl.set_mode("T", 0)
    a = pl.render(camA, 4, sd)
    held, snap = a[0], a[0].clone()
    b = pl.render(camB, 4, sd2)
    INFO["R9_output_ownership"] = {"contract": "non-RAW outputs are the graph's static buffers, valid until the next render() in that mode",
                                   "held_is_next_output_buffer": bool(held.data_ptr() == b[0].data_ptr()),
                                   "held_changed_by_next_render": bool(not torch.equal(held, snap))}
    del a, held, b
    # research pipeline: D control and paired reconstruct (research tooling only)
    try:
        pl.set_mode("D", 0)
        CK["R9_ordinary_refuses_D"] = False
    except ValueError:
        CK["R9_ordinary_refuses_D"] = True
    try:
        pl.reconstruct(comps, 4, camA, "T", 0)
        CK["R9_ordinary_has_no_paired_reconstruct"] = False
    except NotImplementedError:
        CK["R9_ordinary_has_no_paired_reconstruct"] = True
    rp.set_mode("D", 0)
    od = cl(rp.render(camA, 4, sd))
    gD = rp.cache[PP.XN["D"]][1]
    CK["R9_research_D_graph_eq_eager"] = same(od, eager_ref(rp.nets[NM("D")], "D", comps, gD))
    CK["R9_research_D_cached_guides_eq_eager"] = CX.g_equal(gD, eager(camA, XN["D"], corrupt=True))
    at = rp.reconstruct(comps, 4, camA, "T", 0)
    CK["R9_research_reconstruct_T_eq_eager"] = same(at, eager_ref(rp.nets[NM("T")], "T", comps, rp.cache[PP.XN["T"]][1]))
    rp.release()
    # release and leak test (3 cycles U -> G -> T -> release)
    pl.set_mode("RAW")
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()
    cyc = []
    for _ in range(3):
        for m in ("U", "G", "T"):
            pl.set_mode(m, 0)
            pl.render(camA, 4, sd)
        pl.release()
        torch.cuda.synchronize()
        cyc.append({"alloc": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved(), "resident": pl.resident(),
                    "mode": pl.mode, "adapter_guide_programs": n_adapter_guides(), "adapter_D_tables_none": adapter_d_none(), "smi": CX.smi()})
    r9["release_cycles"] = cyc
    r9["raw_baseline_alloc"] = base_alloc
    CK["R9_release_empties_pipeline_and_returns_RAW"] = all(c["resident"] == {"nets": [], "graphs": [], "cache_slots": []} and c["mode"] == "RAW" for c in cyc)
    CK["R9_release_empties_adapter_reconstruction_state"] = all(c["adapter_guide_programs"] == 0 and c["adapter_D_tables_none"] for c in cyc)
    CK["R9_no_allocation_growth_across_release_cycles"] = (cyc[0]["alloc"] == cyc[1]["alloc"] == cyc[2]["alloc"])
    INFO["R9_alloc_after_release_minus_raw_baseline_mb"] = (cyc[0]["alloc"] - base_alloc) / 2 ** 20
    res["R9"] = r9
    CX.log("R9", {k: v for k, v in CK.items() if k.startswith("R9")})

    # ================================================================ R10 checkpoint loading (every realization) + negative cases
    r10 = {}
    for arm in ("U", "G", "T"):
        for k in range(6):
            n0 = len(loads)
            pl.set_mode(arm, k)
            o = pl.render(camA, 1, sd)
            name = NM(arm, k)
            sp = str(pl.store.path(name))
            r10[name] = {"loads": loads[n0:], "store_path": sp, "resident": pl.resident(), "finite": bool(torch.isfinite(o[0] + o[1]).all())}
            r10[name]["ok"] = bool(loads[n0:] == [sp] and pl.resident()["nets"] == [name] and r10[name]["finite"])
    for k in range(6):
        n0 = len(loads)
        rp.set_mode("D", k)
        o = rp.render(camA, 1, sd)
        name = NM("D", k)
        sp = str(rp.store.path(name))
        r10[name] = {"loads": loads[n0:], "store_path": sp, "finite": bool(torch.isfinite(o[0] + o[1]).all())}
        r10[name]["ok"] = bool(loads[n0:] == [sp] and r10[name]["finite"])
    rp.release()
    pl.set_mode("RAW")
    CK["R10_all_realizations_load_verified"] = all(v["ok"] for v in r10.values()) and len(r10) == 24
    neg = {}
    tmp = Path(tempfile.mkdtemp(prefix="neg_", dir=str(OUT)))
    e = pl.store.entry(NM("U", 0))
    dst = tmp / e["store_relpath"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    bb = bytearray(pl.store.path(NM("U", 0)).read_bytes())
    bb[-1] ^= 1
    dst.write_bytes(bytes(bb))
    for label, root_, mode_, k_, exc in (("corrupted_checkpoint_refused", tmp, "U", 0, ValueError),
                                         ("missing_store_refused", tmp / "absent", "G", 0, FileNotFoundError)):
        plx = XR.ReconPipeline(rt, store=XR.CheckpointStore(root=root_))
        n0 = len(loads)
        try:
            plx.set_mode(mode_, k_)
            neg[label] = False
        except exc:
            neg[label] = bool(len(loads) == n0 and plx.mode == "RAW")
        del plx
    try:
        pl.set_mode("T", 9)
        neg["unknown_realization_refused"] = False
    except KeyError:
        neg["unknown_realization_refused"] = True
    try:
        XR.ReconPipeline(rt, scene="lr3" if scene == "sss" else "sss")
        neg["scene_mismatch_at_construction_refused"] = False
    except ValueError:
        neg["scene_mismatch_at_construction_refused"] = True
    Fake = type("Runtime", (), {"__module__": "rtlr3_r117" if scene == "sss" else "rtsss_r117"})
    try:
        pl.set_renderer(Fake())
        neg["scene_mismatch_at_set_renderer_refused"] = False
    except ValueError:
        neg["scene_mismatch_at_set_renderer_refused"] = True
    try:
        XR.scene_of(object())
        neg["non_adapter_refused"] = False
    except TypeError:
        neg["non_adapter_refused"] = True
    if scene == "sss":
        fake = S.Runtime.__new__(S.Runtime)
        fake.arm = "CAR2"
        try:
            pl.store.check_binding("sss", fake)
            neg["unqualified_transport_binding_refused"] = False
        except ValueError:
            neg["unqualified_transport_binding_refused"] = True
    r10["negative"] = neg
    CK["R10_negative_cases_refused"] = all(neg.values())
    res["R10"] = r10
    CX.log("R10", {k: v for k, v in CK.items() if k.startswith("R10")}, neg)

    # ================================================================ R11 scene independence
    pl.set_mode("U", 0)
    pl.render(camA, 4, sd)
    g = pl.cache[("U",)][1]
    keys = g["keys"]
    kk = keys.cpu().numpy()
    ids = np.unique(kk[kk >= 0])
    rng = np.random.default_rng(CX.seed(9, si, 0))
    new = rng.choice(2 ** 30, size=len(ids), replace=False).astype(np.int64)
    kk2 = np.where(kk >= 0, new[np.clip(np.searchsorted(ids, kk), 0, len(ids) - 1)], -1).astype(np.int32)
    keys2 = torch.as_tensor(kk2, device=keys.device).contiguous()
    s1, s2 = SF.scf(keys, fused=True), SF.scf(keys2, fused=True)
    r1_, r2_ = SF.scf_ref(keys), SF.scf_ref(keys2)
    res["R11"] = {"n_ids": int(len(ids)), "routing": pl.resident()}
    CK["R11_scf9_relabel_invariant_fused"] = bool(torch.equal(s1, s2))
    CK["R11_scf9_relabel_invariant_reference"] = bool(torch.equal(r1_, r2_))
    CK["R11_scf9_fused_eq_reference"] = bool(torch.equal(s1, r1_))
    CK["R11_cached_scf_eq_fused_of_keys"] = bool(torch.equal(g["scf"], s1))
    CK["R11_per_scene_routing"] = (pl.resident()["nets"] == [("U_r0" if scene == "sss" else "U_LR3_r0")])

    # ================================================================ R8 camera cycling through the public API
    r8 = {}
    compsB = rt.frame(camB, 4, sd).clone()
    r8["frame_B_frozen_vs_eager"] = CX.stat(compsB, eager_frame(camB, 4, sd))
    for m in ("RAW", "U", "G", "T"):
        pl.set_mode(m, 0)
        a1 = cl(pl.render(camA, 4, sd))
        bm = cl(pl.render(camB, 4, sd))
        a2 = cl(pl.render(camA, 4, sd))
        refB = lohi(compsB) if m == "RAW" else eager_ref(pl.nets[NM(m)], m, compsB, eager(camB, XN[m]))
        r8[m] = {"A2_vs_A1_bitwise": same(a2, a1), "B_vs_eager_bitwise": same(bm, refB), "A_differs_B": not same(a1, bm)}
    pl.set_mode("RAW")
    res["R8"] = r8
    CK["R8_camera_cycling"] = bool(r8["frame_B_frozen_vs_eager"]["bitwise"] and all(r8[m]["A2_vs_A1_bitwise"] and r8[m]["B_vs_eager_bitwise"] and r8[m]["A_differs_B"]
                                                                                for m in ("RAW", "U", "G", "T")))

    # ================================================================ R6 descriptor statistics (fused vs WL116 torch)
    r6 = {}
    for xn in (("edir",), ("edir", "R1")):
        a_, b_ = CX.gflat(rt.guides(camA, xn, impl="fused")["x"]), CX.gflat(rt.guides(camA, xn, impl="torch")["x"])
        q = {}
        for k in sorted(a_):
            s_ = CX.stat(a_[k], b_[k])
            if k == "valid":
                okk = s_["bitwise"]
            elif k == "feat":
                okk = s_["bitwise"] or s_["rel_l1"] <= 1e-6
            else:
                okk = s_["bitwise"] or s_["max_abs"] <= 1e-6
            q[k] = dict(s_, ok=bool(okk))
        r6["+".join(xn)] = q
    res["R6"] = r6
    CK["R6_fused_descriptor_statistics_exact_or_stage_c"] = all(v["ok"] for q in r6.values() for v in q.values())
    INFO["R6_all_bitwise"] = all(v["bitwise"] for q in r6.values() for v in q.values())

    # ================================================================ R5b WL116 run_t vs WL116A run_x (real frames)
    r5 = {}
    low, high = lohi(comps)
    for arm in ("G", "T"):
        g_ = rt.guides(camA, XN[arm])
        for k in (0, 1):
            name = NM(arm, k)
            net = R6.load_t(pl.store.path(name))
            a_ = R6.run_t(net, low, high, 4, g_, g_["x"], fused=True)
            b_ = RX.run_x(net, low, high, 4, g_, g_["x"])
            r5[name] = {"bitwise": same(a_, b_), "lo": CX.stat(a_[0], b_[0]), "hi": CX.stat(a_[1], b_[1]),
                        "stage_b": bool(RL.stage_b_ok(a_[0].cpu().numpy(), b_[0].cpu().numpy()) and RL.stage_b_ok(a_[1].cpu().numpy(), b_[1].cpu().numpy()))}
            del net
    res["R5b"] = r5
    CK["R5b_run_t_eq_run_x_bitwise_or_stage_b"] = all(v["bitwise"] or v["stage_b"] for v in r5.values())
    INFO["R5b_all_bitwise"] = all(v["bitwise"] for v in r5.values())
    torch.cuda.empty_cache()

    # ================================================================ N4 end
    pl.set_mode("RAW")
    f_after = pl.render(camA, 4, sd)
    CK["N4_raw_frame_bitwise_after_all_reconstruction_activity"] = same(f_before, f_after)
    CK["N4_native_table_unchanged"] = (hashlib.sha256(table_bytes()).hexdigest() == tb_before)
    CK["N4_revision_unchanged"] = (tuple(rt.revision) == rev_before)
    CX.log("N4", {k: v for k, v in CK.items() if k.startswith("N4")})

    # ================================================================ R7 invalidation (state changes)
    r7 = {}

    def hm(p_):
        return p_.stats["guide_hits"], p_.stats["guide_misses"]

    def slot_of(m):
        return ("U",) if m == "U" else PP.XN[m]
    if scene == "sss":
        vL, vG = V["E_lgt1"], V["E_geo1"]
        pl.set_mode("U", 0)
        pl.render(camA, 4, sd)
        h0, m0 = hm(pl)
        rt.set_light(vL["l"])
        pl.render(camA, 4, sd)
        r7["light_change_U_hit"] = hm(pl) == (h0 + 1, m0)
        pl.set_mode("T", 0)
        pl.render(camA, 4, sd)
        h1, m1 = hm(pl)
        pl.render(camA, 4, sd)
        r7["same_state_T_hit"] = hm(pl) == (h1 + 1, m1)
        rt.set_light(vA["l"])
        pl.render(camA, 4, sd)
        r7["light_change_T_miss"] = hm(pl) == (h1 + 1, m1 + 1)
        r7["after_light_T_cached_eq_eager"] = CX.g_equal(pl.cache[slot_of("T")][1], eager(camA, XN["T"]))
        rp.set_mode("D", 0)
        rp.render(camA, 4, sd)
        rt.set_light(vL["l"])
        rp.render(camA, 4, sd)
        r7["after_light_D_cached_eq_eager"] = CX.g_equal(rp.cache[slot_of("D")][1], eager(camA, XN["D"], corrupt=True))
        rp.release()
        out_f0 = cl(pl.render(camA, 4, sd))           # T on F0 geometry with light L1
        rt.set_state(vG["g"], vG["l"])
        h2, m2 = hm(pl)
        pl.render(camA, 4, sd)
        r7["geometry_change_T_miss"] = hm(pl) == (h2, m2 + 1)
        r7["after_geometry_T_cached_eq_eager"] = CX.g_equal(pl.cache[slot_of("T")][1], eager(camA, XN["T"]))
        pl.set_mode("U", 0)
        pl.render(camA, 4, sd)
        rt.set_state(vA["g"], vL["l"])
        h3, m3 = hm(pl)
        pl.render(camA, 4, sd)
        r7["geometry_change_U_miss"] = hm(pl) == (h3, m3 + 1)
        r7["after_revisit_U_cached_eq_eager"] = CX.g_equal(pl.cache[slot_of("U")][1], eager(camA, XN["U"]))
        pl.set_mode("T", 0)
        out_rev = cl(pl.render(camA, 4, sd))
        r7["revisit_T_output_vs_before"] = CX.stat(torch.cat(out_rev), torch.cat(out_f0))
        r7["revisit_T_recon_rule"] = RL.recon_ok(r7["revisit_T_output_vs_before"])
    else:
        pl.set_mode("U", 0)
        pl.render(camA, 4, sd)
        h0, m0 = hm(pl)
        rt.update("source")
        pl.render(camA, 4, sd)
        r7["source_update_U_hit"] = hm(pl) == (h0 + 1, m0)
        pl.set_mode("T", 0)
        pl.render(camA, 4, sd)
        h1, m1 = hm(pl)
        pl.render(camA, 4, sd)
        r7["same_state_T_hit"] = hm(pl) == (h1 + 1, m1)
        rt.update("source")
        pl.render(camA, 4, sd)
        r7["source_update_T_miss"] = hm(pl) == (h1 + 1, m1 + 1)
        r7["after_source_T_cached_eq_eager"] = CX.g_equal(pl.cache[slot_of("T")][1], eager(camA, XN["T"]))
        h2, m2 = hm(pl)
        rt.update("full")
        pl.render(camA, 4, sd)
        r7["full_recompute_T_miss"] = hm(pl) == (h2, m2 + 1)
        r7["after_full_T_cached_eq_eager"] = CX.g_equal(pl.cache[slot_of("T")][1], eager(camA, XN["T"]))
        rp.set_mode("D", 0)
        rp.render(camA, 4, sd)
        rt.update("source")
        rp.render(camA, 4, sd)
        r7["after_source_D_cached_eq_eager"] = CX.g_equal(rp.cache[slot_of("D")][1], eager(camA, XN["D"], corrupt=True))
        rp.release()
        pl.set_mode("T", 0)
        pl.render(camA, 4, sd)
        rt2 = XR.open_renderer("lr3", res=(1280, 720))
        nb = pl.stats["graph_builds"]
        pl.set_renderer(rt2)
        o2 = cl(pl.render(camA, 4, sd))
        c2 = rt2.frame(camA, 4, sd).clone()
        r7["resolution_change_graph_built"] = pl.stats["graph_builds"] == nb + 1
        r7["resolution_change_graph_eq_eager"] = same(o2, eager_ref(pl.nets[NM("T")], "T", c2, rt2.guides(camA, XN["T"], frozen=False)))
        pl.set_renderer(rt)
        o1_ = cl(pl.render(camA, 4, sd))
        c1 = rt.frame(camA, 4, sd).clone()
        r7["resolution_return_no_new_graph"] = pl.stats["graph_builds"] == nb + 1
        r7["resolution_return_graph_eq_eager"] = same(o1_, eager_ref(pl.nets[NM("T")], "T", c1, eager(camA, XN["T"])))
        h4, m4 = hm(pl)
        pl.r = rt2                                     # unsupported direct replacement: the token guard must drop the cache
        pl.render(camA, 4, sd)
        r7["direct_renderer_replacement_cache_dropped"] = hm(pl) == (h4, m4 + 1)
        pl.set_renderer(rt)
        del rt2, c2, o2
    res["R7"] = r7
    CK["R7_invalidation"] = all(v for k, v in r7.items() if isinstance(v, bool))
    pl.release()
    CX.log("R7", r7 if scene == "sss" else {k: v for k, v in r7.items()})

    res["loads"] = loads
    res["provenance"] = CX.provenance()
    res["environment"] = CX.environment()
    res["seconds"] = time.perf_counter() - t_start
    res["all_checks_pass"] = all(bool(v) for v in CK.values())
    CX.write_json(OUT / f"focused_{scene}.json", res)
    CX.log("FOCUSED_DONE", scene, res["all_checks_pass"], [k for k, v in CK.items() if not v])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    a = ap.parse_args()
    main(a.scene)
    os._exit(0)
