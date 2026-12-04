"""WL117 integrated online cost on the CURRENT runtime (Main RTX 5080; one exclusive process per scene; frozen definitions:
protocol/rep117.json 'cost').

The principal measurement is the COMPLETE integrated frame, Pipeline.render(cam, spp, seed) in mode RAW / U / G / T: native frozen frame
+ guides through the dependency-keyed cache + CUDA-graph reconstruction, synchronized wall clock (perf_counter between
torch.cuda.synchronize), interleaved shuffled rounds, median and tails. Checkpoints *_r0 (cost does not depend on the realization; D runs
T's statements on another table).
  static     one camera, unchanged state (guides are cache hits after the first frame: steady state)
  camera     the camera alternates so that EVERY call misses its guide-cache slot (camera-changing frames; misses are counted)
  motion     (Amendment 1) a NEW camera every call (camera A orbited 0.25 deg per frame about the up axis): camera motion as rendered,
             including any per-camera program recording; motion_sub = the subsystem on the same path. LR3: the pre-amendment camera
             input ('fresh' sensor object per camera) is sized in its own process, --fresh-only (Amendment 2)
  sub        camera-changing reconstruction subsystem on a fixed native 4 spp frame (guides + reconstruction): the 1.15 criterion
  native     Main's own native frame program (rt117_rep.Rep.frame_b3 at a baked camera / rt117_lr3.LR3.frame at the scene sensor), twice
             (A / A repeatability), against the integrated RAW frame at the same camera (RAW-mode overhead)
  breakdown  components of a camera-changing frame: native frame; guide program = frozen Dr.Jit lanes (+ sync) and torch post (SCF-9,
             material / normal / depth, descriptor fields); reconstruction graph (wall and device span)
  edits      SSS: geometry edit (SEQ_E_fresh_0_W0 <-> E_geo1 geometry, E_geo1 camera; every call = native state rebuild + frozen-program
             recording + first frame + guides + reconstruction) and light edit (F0_V0 <-> E_lgt1 lights on F0, E_lgt1 camera: native
             source update + first frame (+ guides + reconstruction)); LR3 (640 x 360): native transport updates 'source' / 'full'
             (Main's lifecycle components) + first frame (+ guides + reconstruction). Every call is a first frame after invalidation.
  cold       process cold start: runtime construction and first state, first frame per spp, first guide program per descriptor set
             (freeze recording), graph construction per arm (CUDA-graph capture), first integrated frame per mode
VRAM: torch allocated / reserved / peak reserved and nvidia-smi memory per group; GPU clocks, temperature, power and throttle reasons
before / after every group; exclusivity (GPU utilisation, other python processes) before and after.
-> OUT/timing/timing_<scene><tag>.json
python timing_r117.py --scene sss|lr3 [--res WxH ...] [--rounds 40] [--warm 5] [--edit-rounds 12]
"""
import argparse
import random
import subprocess
import time

import numpy as np

import common_r117 as C

T_MODULE = time.perf_counter()
SPPS = (1, 2, 4, 6, 8)
MODES = ("RAW", "U", "G", "T")
XN = {"U": (), "G": ("edir",), "T": ("edir", "R1")}
RAW_SPPS = (1, 4, 8)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def smi():
    out = {}
    for q in ("clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,power.limit,pstate,utilization.gpu,memory.used",
              "clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        try:
            r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
            if r.returncode == 0:
                out.update(dict(zip(q.split(","), [x.strip() for x in r.stdout.strip().split(",")])))
                if q.startswith("clocks_"):
                    break
        except Exception as e:                      # noqa: BLE001
            out[q] = f"error {e}"
    return out


def boot_ratio(a, b, rng, n=2000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = []
    for _ in range(n):
        r.append(np.median(a[rng.integers(0, len(a), len(a))]) / np.median(b[rng.integers(0, len(b), len(b))]))
    return {"ratio": float(np.median(a) / np.median(b)), "lo95": float(np.percentile(r, 2.5)), "hi95": float(np.percentile(r, 97.5))}


def summ(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "mean": float(v.mean()), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99)), "max": float(v.max()), "n": int(v.size)}


class Ctx:
    """scene runtime + two pipelines sharing checkpoints and graphs (static: camera A only; camera: alternating, its own cache)."""

    def __init__(self, scene, res, cold):
        import torch
        import pipe_r117 as PP
        import views_r116 as VW
        self.torch = torch
        self.scene, self.res = scene, tuple(res)
        self.V = VW.load(scene)
        t = time.perf_counter()
        if scene == "sss":
            import rtsss_r117 as S
            self.M, self.dr = S, S.dr
            self.rt = S.Runtime("CAR1")
            cold["runtime_construction_ms"] = 1e3 * (time.perf_counter() - t)
            v = self.V["F0_V0"]
            t = time.perf_counter()
            self.rt.set_state(v["g"], v["l"])
            torch.cuda.synchronize()
            cold["first_state_ms"] = 1e3 * (time.perf_counter() - t)
            cold["first_state_components_ms"] = dict(self.rt.state.T)
            self.cams = [self.V["F0_V0"]["cam"], self.V["F0_H1"]["cam"]]
        else:
            import rtlr3_r117 as L3
            self.M, self.dr = L3, L3.dr
            self.rt = L3.Runtime(self.res)
            torch.cuda.synchronize()
            cold["runtime_construction_and_first_state_ms"] = 1e3 * (time.perf_counter() - t)
            cold["first_state_components_ms"] = dict(self.rt.T)
            self.cams = [self.V["LD00"]["cam"], self.V["LD01"]["cam"]]
        self.pl_s = PP.Pipeline(self.rt, scene)
        self.pl_c = PP.Pipeline(self.rt, scene)
        self.pl_c.nets, self.pl_c.graphs = self.pl_s.nets, self.pl_s.graphs
        self.k = 0
        self.flip = 0
        self.misses_expected = 0
        self.mk = 0                                    # motion path frame index (Amendment 1)
        self.up_axis = np.array([0.0, 0.0, 1.0]) if scene == "sss" else np.array([0.0, 1.0, 0.0])

    def motion_cam(self):
        """Amendment 1: a NEW camera every call - camera A orbited about the scene up axis through its target by 0.25 deg per frame
        (never repeated within a run); every other camera field unchanged."""
        self.mk += 1
        c = self.cams[0]
        th = np.deg2rad(0.25 * self.mk)
        o, t, a = np.asarray(c["origin"], float), np.asarray(c["target"], float), self.up_axis
        v = o - t
        v = v * np.cos(th) + np.cross(a, v) * np.sin(th) + a * np.dot(a, v) * (1 - np.cos(th))
        cam = dict(c)
        cam["origin"] = [float(x) for x in (t + v)]
        return cam

    def seed(self):
        self.k += 1
        return C.launch_seed_splitmix(C.seed("timing", 0 if self.scene == "sss" else 1, 0, self.res[0] % 1000), self.k)

    def other_cam(self, mode):
        """the camera that is NOT in this mode's guide-cache slot of the camera pipeline (RAW: alternate)."""
        import pipe_r117 as PP
        if mode == "RAW":
            self.flip ^= 1
            return self.cams[self.flip]
        slot = ("U",) if mode == "U" else XN[mode]
        cur = self.pl_c.cache.get(slot)
        self.misses_expected += 1
        return self.cams[1] if (cur is not None and cur[0][0] == PP.cam_key(self.cams[0])) else self.cams[0]


def timed(fn):
    import torch

    def run():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return 1000.0 * (time.perf_counter() - t0)
    return run


def interleaved(fns, rounds, warm, rng):
    for _ in range(warm):
        for f in fns.values():
            f()
    out = {k: [] for k in fns}
    for _ in range(rounds):
        order = list(fns)
        rng.shuffle(order)
        for k in order:
            out[k].append(fns[k]())
    return out


def vram(tag):
    import torch
    torch.cuda.synchronize()
    return {"tag": tag, "torch_allocated_mb": torch.cuda.memory_allocated() / 2 ** 20, "torch_reserved_mb": torch.cuda.memory_reserved() / 2 ** 20,
            "torch_max_reserved_mb": torch.cuda.max_memory_reserved() / 2 ** 20, "smi": smi()}


def release(X):
    X.torch.cuda.synchronize()
    X.torch.cuda.empty_cache()
    X.dr.flush_malloc_cache()


# ------------------------------------------------------------------------------------------------ guide program split (breakdown)
def guide_split(X, cam, xn):
    """(frozen Dr.Jit lanes incl. sync) and (torch post) of Runtime.guides, same statements."""
    rt = X.rt
    if X.scene == "sss":
        st = rt.state
        key = (tuple(xn), True)
        if key not in st._guides:
            st.guides(cam, xn)
        rep = st.rep_dict(False)

        def drj():
            out = st._guides[key](st.rep.ctx.scene, st.tabs(), X.M.light_inputs(st.light), rep["Kp"], rep["off"], rep["T"], st.cv(cam))
            X.dr.eval(out)
            X.dr.sync_thread()
            return out

        def post(out):
            names = sorted(X.M._lane_names(xn))
            L = {k: out[i].torch().view(16, 512, 512) for i, k in enumerate(names)}
            return X.M.guide_post(L, out[-1].torch().view(16, 512, 512), 16, xn, "fused")
        return drj, post
    key = (tuple(xn), True)
    if key not in rt._guides:
        rt.guides(cam, xn)
    W, H = X.res

    def drj():
        out = rt._guides[key](rt.lr.scene, rt.lr.tabs(), rt.lr.Bd, rt.sensor(cam))
        X.dr.eval(out)
        X.dr.sync_thread()
        return out

    def post(out):
        names = sorted(X.M._lane_names(xn))
        L = {k: out[i].torch().view(16, H, W) for i, k in enumerate(names)}
        keys = out[-1].torch().view(16, H, W).to(X.torch.int32).contiguous()
        return X.M.guide_post(L, keys, X.res, 16, xn, "fused")
    return drj, post


# ------------------------------------------------------------------------------------------------ one resolution group
def group(X, rounds, warm, cold, sidx):
    import torch
    import acq_r116a as AQ
    import surf_r115 as SF
    W, H = X.res
    rec = {"res": [W, H], "smi_before": smi()}
    # ---- cold: first frame per spp, first guide program per descriptor set, graph builds, first integrated frame per mode
    cf = {}
    for spp in SPPS:
        t = time.perf_counter()
        X.rt.frame(X.cams[0], spp, X.seed())
        torch.cuda.synchronize()
        cf[f"first_frame_spp{spp}_ms"] = 1e3 * (time.perf_counter() - t)
    for m, xn in XN.items():
        t = time.perf_counter()
        X.rt.guides(X.cams[0], xn)
        torch.cuda.synchronize()
        cf[f"first_guides_{m}_ms"] = 1e3 * (time.perf_counter() - t)
    pools = {}
    for m in ("U", "G", "T"):
        torch.cuda.synchronize()
        r0 = torch.cuda.memory_reserved()
        t = time.perf_counter()
        X.pl_s._graph(m, 0, H, W)
        torch.cuda.synchronize()
        cf[f"graph_build_{m}_ms"] = 1e3 * (time.perf_counter() - t)
        pools[m] = (torch.cuda.memory_reserved() - r0) / 2 ** 20
    for m in MODES:
        X.pl_s.set_mode(m)
        t = time.perf_counter()
        X.pl_s.render(X.cams[0], 4, X.seed())
        torch.cuda.synchronize()
        cf[f"first_integrated_{m}_spp4_ms"] = 1e3 * (time.perf_counter() - t)
    rec["cold"] = cf
    rec["graph_pools_mb"] = pools
    rec["vram_after_cold"] = vram("after_cold")
    # ---- native Main frame program at a fixed camera (RAW overhead)
    if X.scene == "sss":
        st = X.rt.state
        camN = X.cams[0]

        def native_main(spp):
            return lambda: st.rep.frame_b3(st.Td, camN, 512, spp, X.k + 1)

        def raw_same(spp):
            def f():
                c = X.rt.frame(camN, spp, X.seed())
                return c[0:3] + c[3:6], c[6:9]
            return f
    else:
        lr = X.rt.lr
        sens0 = lr.scene.sensors()[0]

        def native_main(spp):
            return lambda: lr.frame(lr.Bd, spp, X.k + 1)

        def raw_same(spp):
            def f():
                c = X.rt.frame(None, spp, X.seed(), sens=sens0)
                return c[0:3] + c[3:6], c[6:9]
            return f
    for spp in RAW_SPPS:                               # recording of Main's own frame programs (cold, not timed)
        native_main(spp)()
        raw_same(spp)()
    # ---- fixed inputs for the subsystem / breakdown
    comps = X.rt.frame(X.cams[0], 4, X.seed()).clone()
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    split = {m: guide_split(X, X.cams[0], xn) for m, xn in XN.items()}
    lanes = {m: split[m][0]() for m in XN}
    gfix = {m: split[m][1](lanes[m]) for m in XN}
    Lt = {}
    names_T = sorted(X.M._lane_names(XN["T"]))
    for i, k in enumerate(names_T):
        Lt[k] = lanes["T"][i].torch().view(16, H, W)
    keys_fix = gfix["U"]["keys"]
    wE = "ok" if X.scene == "sss" else "ew"
    gr = {m: X.pl_s._graph(m, 0, H, W) for m in ("U", "G", "T")}

    def recon(m, g):
        return gr[m].run(low, high, 4, g) if m == "U" else gr[m].run(low, high, 4, g, g["x"])

    fns = {}
    for m in MODES:
        for spp in SPPS:
            def fs(m=m, spp=spp):
                X.pl_s.set_mode(m)
                X.pl_s.render(X.cams[0], spp, X.seed())

            def fc(m=m, spp=spp):
                X.pl_c.set_mode(m)
                X.pl_c.render(X.other_cam(m), spp, X.seed())
            fns[f"static_{m}_spp{spp}"] = timed(fs)
            fns[f"camera_{m}_spp{spp}"] = timed(fc)
    for m in ("U", "G", "T"):
        def fsub(m=m):
            g = X.pl_c.guides(X.other_cam(m), m)
            recon(m, g)
        fns[f"sub_{m}"] = timed(fsub)

        def fmsub(m=m):
            g = X.pl_c.guides(X.motion_cam(), m)
            recon(m, g)
        fns[f"motion_sub_{m}"] = timed(fmsub)
    for m in MODES:
        for spp in SPPS:
            def fmo(m=m, spp=spp):
                X.pl_c.set_mode(m)
                X.pl_c.render(X.motion_cam(), spp, X.seed())
            fns[f"motion_{m}_spp{spp}"] = timed(fmo)

    for spp in RAW_SPPS:
        fns[f"native_main_spp{spp}"] = timed(native_main(spp))
        fns[f"native_main_AA_spp{spp}"] = timed(native_main(spp))
        fns[f"raw_integrated_same_camera_spp{spp}"] = timed(raw_same(spp))
    rng = random.Random(C.seed("timing", sidx, 1, W % 1000))
    m0 = X.misses_expected
    s0 = dict(X.pl_c.stats)
    ts = interleaved(fns, rounds, warm, rng)
    rec["camera_cache_misses"] = {"expected": X.misses_expected - m0, "observed": X.pl_c.stats["guide_misses"] - s0["guide_misses"],
                                  "hits": X.pl_c.stats["guide_hits"] - s0["guide_hits"]}
    rec["static_cache"] = dict(X.pl_s.stats)
    rec["wall"] = {k: summ(v) for k, v in ts.items()}
    rec["wall_raw_ms"] = ts
    br = np.random.default_rng(C.seed("timing", sidx, 2, W % 1000))
    R = {}
    R["sub_T_over_U"] = boot_ratio(ts["sub_T"], ts["sub_U"], br)
    R["sub_G_over_U"] = boot_ratio(ts["sub_G"], ts["sub_U"], br)
    R["motion_sub_T_over_U"] = boot_ratio(ts["motion_sub_T"], ts["motion_sub_U"], br)
    R["motion_sub_G_over_U"] = boot_ratio(ts["motion_sub_G"], ts["motion_sub_U"], br)
    for spp in SPPS:
        for m in ("U", "G", "T"):
            R[f"motion_{m}_over_camera_{m}_spp{spp}"] = boot_ratio(ts[f"motion_{m}_spp{spp}"], ts[f"camera_{m}_spp{spp}"], br)
        R[f"motion_RAW_over_camera_RAW_spp{spp}"] = boot_ratio(ts[f"motion_RAW_spp{spp}"], ts[f"camera_RAW_spp{spp}"], br)
    for spp in SPPS:
        for kind in ("camera", "static"):
            for m in ("U", "G", "T"):
                R[f"{kind}_{m}_over_RAW_spp{spp}"] = boot_ratio(ts[f"{kind}_{m}_spp{spp}"], ts[f"{kind}_RAW_spp{spp}"], br)
            R[f"{kind}_T_over_U_spp{spp}"] = boot_ratio(ts[f"{kind}_T_spp{spp}"], ts[f"{kind}_U_spp{spp}"], br)
            R[f"{kind}_G_over_U_spp{spp}"] = boot_ratio(ts[f"{kind}_G_spp{spp}"], ts[f"{kind}_U_spp{spp}"], br)
    for spp in RAW_SPPS:
        R[f"raw_overhead_spp{spp}"] = boot_ratio(ts[f"raw_integrated_same_camera_spp{spp}"], ts[f"native_main_spp{spp}"], br)
        R[f"native_AA_spp{spp}"] = boot_ratio(ts[f"native_main_AA_spp{spp}"], ts[f"native_main_spp{spp}"], br)
        R[f"raw_overhead_ms_spp{spp}"] = {"diff_median_ms": float(np.median(ts[f"raw_integrated_same_camera_spp{spp}"]) - np.median(ts[f"native_main_spp{spp}"]))}
    rec["ratios"] = R
    rec["vram_after_frames"] = vram("after_frames")
    # ---- breakdown of a camera-changing frame (components measured separately; reported next to, never instead of, the E2E frame)
    def alt():
        X.flip ^= 1
        return X.cams[X.flip]
    bd = {"frame_spp4": timed(lambda: X.rt.frame(alt(), 4, X.seed()))}
    for m in ("U", "G", "T"):
        bd[f"guides_{m}"] = timed(lambda m=m: X.rt.guides(alt(), XN[m]))
        bd[f"guides_drjit_{m}"] = timed(lambda m=m: split[m][0]())
        bd[f"guides_post_{m}"] = timed(lambda m=m: split[m][1](lanes[m]))
        bd[f"recon_{m}"] = timed(lambda m=m: recon(m, gfix[m]))
    bd["post_scf9"] = timed(lambda: SF.scf(keys_fix, fused=True))
    bd["post_fields_G"] = timed(lambda: AQ._fields(Lt, ("edir",), "rw", wE, "fused"))
    bd["post_fields_T"] = timed(lambda: AQ._fields(Lt, ("edir", "R1"), "rw", wE, "fused"))
    tb = interleaved(bd, rounds, warm, random.Random(C.seed("timing", sidx, 3, W % 1000)))
    rec["breakdown_wall"] = {k: summ(v) for k, v in tb.items()}
    dev = {}
    for m in ("U", "G", "T"):
        out = []
        for _ in range(30):
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            recon(m, gfix[m])
            e1.record()
            torch.cuda.synchronize()
            out.append(e0.elapsed_time(e1))
        dev[f"recon_{m}"] = summ(out)
    rec["graph_device_ms"] = dev
    rec["vram_after_breakdown"] = vram("after_breakdown")
    # Amendment 2: the LR3 pre-amendment camera-input sizing runs in its OWN process (--fresh-only), never beside these measurements
    nrec = {}
    progs = (X.rt.state._frames, X.rt.state._guides) if X.scene == "sss" else (X.rt._frames, X.rt._guides)
    for name, d in zip(("frame", "guides"), progs):
        for k, fn in d.items():
            nrec[f"{name}{k}"] = getattr(fn, "n_recordings", None)
    rec["frozen_recordings"] = nrec
    rec["motion_frames"] = X.mk
    rec["smi_after"] = smi()
    del gr, gfix, lanes, Lt, comps, low, high
    return rec


# ------------------------------------------------------------------------------------------------ edits / transport updates
def edits_sss(X, rounds, warm, sidx):
    import torch
    out = {}
    for name, a, b, camv in (("geometry", "SEQ_E_fresh_0_W0", "E_geo1", "E_geo1"), ("light", "F0_V0", "E_lgt1", "E_lgt1")):
        sts = [X.V[a], X.V[b]]
        cam = X.V[camv]["cam"]
        X.rt.set_state(sts[0]["g"], sts[0]["l"])
        st = {"c": 0, "comp": []}

        def change():
            st["c"] ^= 1
            v = sts[st["c"]]
            if name == "geometry":
                X.rt.set_state(v["g"], v["l"])
                st["comp"].append(dict(X.rt.state.T))
            else:
                ms = X.rt.set_light(v["l"])
                st["comp"].append({"source_update_ms": ms, "outputs_table_ms": X.rt.state.T.get("outputs_table_ms")})
        fns = {"update_only": timed(change)}
        for m in MODES:
            def f(m=m):
                change()
                X.pl_c.set_mode(m)
                X.pl_c.render(cam, 4, X.seed())
            fns[f"edit_{m}"] = timed(f)
        h0 = dict(X.pl_c.stats)
        ts = interleaved(fns, rounds, warm, random.Random(C.seed("timing", sidx, 5, len(name))))
        br = np.random.default_rng(C.seed("timing", sidx, 6, len(name)))
        comp = {}
        for d in st["comp"]:
            for k, v in d.items():
                if isinstance(v, (int, float)):
                    comp.setdefault(k, []).append(v)
        out[name] = {"wall": {k: summ(v) for k, v in ts.items()}, "wall_raw_ms": ts, "states": [a, b], "camera": camv,
                     "update_components_ms": {k: summ(v) for k, v in comp.items()},
                     "ratios": {f"edit_{m}_over_RAW": boot_ratio(ts[f"edit_{m}"], ts["edit_RAW"], br) for m in ("U", "G", "T")},
                     "cache": {k: X.pl_c.stats[k] - h0[k] for k in h0}, "vram": vram(f"edit_{name}")}
        out[name]["ratios"]["edit_T_over_U"] = boot_ratio(ts["edit_T"], ts["edit_U"], br)
        release(X)
    return out


def updates_lr3(X, rounds, warm, sidx):
    out = {}
    for kind in ("source", "full"):
        comp = []

        def upd(kind=kind):
            comp.append(X.rt.update(kind))
        fns = {"update_only": timed(upd)}
        for m in MODES:
            def f(m=m, kind=kind):
                upd(kind)
                X.pl_c.set_mode(m)
                X.pl_c.render(X.cams[0], 4, X.seed())
            fns[f"update_{m}"] = timed(f)
        h0 = dict(X.pl_c.stats)
        ts = interleaved(fns, rounds, warm, random.Random(C.seed("timing", sidx, 7, len(kind))))
        br = np.random.default_rng(C.seed("timing", sidx, 8, len(kind)))
        cs = {}
        for d in comp:
            for k, v in d.items():
                cs.setdefault(k, []).append(v)
        out[kind] = {"wall": {k: summ(v) for k, v in ts.items()}, "wall_raw_ms": ts, "update_components_ms": {k: summ(v) for k, v in cs.items()},
                     "ratios": {f"update_{m}_over_RAW": boot_ratio(ts[f"update_{m}"], ts["update_RAW"], br) for m in ("U", "G", "T")},
                     "cache": {k: X.pl_c.stats[k] - h0[k] for k in h0}, "vram": vram(f"update_{kind}")}
        out[kind]["ratios"]["update_T_over_U"] = boot_ratio(ts["update_T"], ts["update_U"], br)
    return out


def fresh_only(rounds, warm):
    """Amendment 2: the pre-amendment LR3 camera input (a NEW sensor object per camera: the frozen programs re-record every call),
    sized in its own process at 640 x 360 (interleaved with anything else it slows every other LR3 frame of the process)."""
    import torch
    import timing_r114 as T4
    cold = {}
    X = Ctx("lr3", (640, 360), cold)
    X.rt.frame(X.cams[0], 4, X.seed())
    X.rt.guides(X.cams[0], XN["T"])
    X.pl_c._graph("T", 0, 360, 640)
    fb = {}
    for m in ("RAW", "T"):
        def fmf(m=m, mode="fresh"):
            X.rt.sensor_mode = mode
            try:
                X.pl_c.set_mode(m)
                X.pl_c.render(X.motion_cam(), 4, X.seed())
            finally:
                X.rt.sensor_mode = "persistent"
        fb[f"motion_fresh_sensor_{m}_spp4"] = timed(fmf)
    out = {"excl_before": T4.exclusive(), "smi_start": smi()}
    tf = interleaved(fb, rounds, warm, random.Random(C.seed("timing", 1, 4, 640)))
    out["wall"] = {k: summ(v) for k, v in tf.items()}
    out["wall_raw_ms"] = tf
    nrec = {}
    for name, d in zip(("frame", "guides"), (X.rt._frames, X.rt._guides)):
        for k, fn in d.items():
            nrec[f"{name}{k}"] = getattr(fn, "n_recordings", None)
    out["frozen_recordings"] = nrec
    out["motion_frames"] = X.mk
    out["excl_after"] = T4.exclusive()
    out["clean"] = bool(out["excl_before"]["ok"] and out["excl_after"]["ok"])
    return out


def main(scene, resl, rounds, warm, edit_rounds):
    import torch
    import timing_r114 as T4
    sidx = 0 if scene == "sss" else 1
    out = {"scene": scene, "excl_before": T4.exclusive(), "smi_start": smi(), "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "checkpoints": {k: f"{k}{'' if scene == 'sss' else '_LR3'}_r0" for k in ("U", "G", "T")}, "rounds": rounds, "warm": warm}
    for i, res in enumerate(resl):
        cold = {}
        X = Ctx(scene, res, cold)
        if i == 0:
            cold["module_start_to_first_state_s"] = time.perf_counter() - T_MODULE
        r = group(X, rounds, warm, cold, sidx)
        r["cold_runtime"] = cold
        r["versions"] = {"mitsuba": X.M.mi.__version__, "drjit": X.dr.__version__}
        if scene == "sss":
            r["edits"] = edits_sss(X, edit_rounds, 2, sidx)
        elif i == 0:
            r["updates"] = updates_lr3(X, edit_rounds, 2, sidx)
        out[f"{res[0]}x{res[1]}"] = r
        log(scene, res, {k: (round(v["ratio"], 3), round(v["lo95"], 3), round(v["hi95"], 3)) for k, v in r["ratios"].items()
                         if k.startswith("sub_") or k.startswith("raw_overhead_spp")},
            {k: round(v["median"], 2) for k, v in r["wall"].items() if k.startswith("camera_") and k.endswith("spp4")})
        X.pl_s.release()
        X.pl_c.cache.clear()
        del X
        import gc
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    out["excl_after"] = T4.exclusive()
    out["smi_end"] = smi()
    out["clean"] = bool(out["excl_before"]["ok"] and out["excl_after"]["ok"])
    out["peak_torch_reserved_mb"] = torch.cuda.max_memory_reserved() / 2 ** 20
    return out


def wait_exclusive(max_wait_s, poll_s=30):
    """exclusivity gate: GPU utilisation <= 10 % and no other python process (timing_r114.exclusive), polled every poll_s."""
    import timing_r114 as T4
    t0 = time.time()
    while True:
        e = T4.exclusive()
        if e["ok"]:
            return {"waited_s": time.time() - t0, "state": e}
        if time.time() - t0 > max_wait_s:
            return {"waited_s": time.time() - t0, "state": e, "timeout": True}
        log("WAIT_EXCLUSIVE", e)
        time.sleep(poll_s)


if __name__ == "__main__":
    import json
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--res", nargs="*", default=None)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--edit-rounds", type=int, default=12)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gate", action="store_true", help="exclusivity gate before each attempt; up to 3 attempts")
    ap.add_argument("--max-wait-h", type=float, default=24.0)
    ap.add_argument("--fresh-only", action="store_true", help="Amendment 2: LR3 pre-amendment camera-input sizing, own process")
    a = ap.parse_args()
    if a.fresh_only:
        (C.OUT / "timing").mkdir(parents=True, exist_ok=True)
        g = wait_exclusive(a.max_wait_h * 3600) if a.gate else None
        o = fresh_only(max(a.rounds // 2, 10), 2)
        o["gate"] = g
        (C.OUT / "timing" / "timing_lr3_fresh_sensor.json").write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
        log("TIMING117_COMPLETE", "lr3 fresh-only", o["clean"])
        os._exit(0)
    resl = [tuple(int(x) for x in r.split("x")) for r in (a.res or (["512x512"] if a.scene == "sss" else ["640x360", "512x512", "1280x720"]))]
    d = C.OUT / "timing"
    d.mkdir(parents=True, exist_ok=True)
    for attempt in range(3 if a.gate else 1):
        g = wait_exclusive(a.max_wait_h * 3600) if a.gate else None
        o = main(a.scene, resl, a.rounds, a.warm, a.edit_rounds)
        o["gate"], o["attempt"] = g, attempt
        (d / f"timing_{a.scene}{a.tag}_attempt{attempt}.json").write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
        log("ATTEMPT", attempt, "clean", o["clean"])
        if o["clean"] or not a.gate:
            break
    (d / f"timing_{a.scene}{a.tag}.json").write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
    log("TIMING117_COMPLETE", a.scene, o["clean"])
    os._exit(0)
