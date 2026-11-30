"""WL112 final quality evidence (protocol/rep112.json). Cold current frames, no history in any arm, every arm on the
identical current-frame observations of each seed (paired). Radiance and G1 come from the read-only frame tap (radiance
bitwise equal to the frozen frame); R1 / Rq from one guide pass with the transport state's own B / Bq (Bq kept from
the state update); D reads the patch-permuted tables.

Arms: R0, R3 (frozen), S111 r0 / r1, S111A r0 / r1 (frozen; historical continuity) and the matched final arms
<tag>_<arm> for every declared triplet tag.

Items: (key, spp), 8 replicates each; key = historical view, sealed view or edited state.
Per replicate: TOTAL frame_metrics vs T_ECRO (and T_PHYSICAL where it exists, descriptive), LOW / HIGH component errors.
Per item: bias / variance decomposition per arm, component and ROI; replicate 0 runs the CUDA-graph executions and
records rel. L1(graph, eager); camera identity: the stored reference's ROI inputs must equal this run's guides.

python evalF_r112.py [--smoke] [--only KEY ...]     -> OUT/final/quality/<key>_spp<k>.json, OUT/final/maps/*.npz
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import common_r112 as K
import devB_r112 as DB
import engine_r111 as E
import evalF_r111a as EF
import inst_r112 as I
import ladder_r112 as L
import r3_r111
import recon_r111 as RC
import recon_r111a as RA
import recon_r112 as RP
import arms_r111 as AR
import seq_r111 as SQ
import stageA_r111a as SA

torch = E.torch
C, A = K.C, K.A
W = C.RES
P = C.read(K.HERE / "protocol" / "rep112.json")
MAP_KEYS = ("V0", "H1", "M1", "M4", "M7", "cfg1_M1", "l1_M2", "cfg2_V0")
MAP_SPP = (1, 4)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# Execution change (2026-11-30, owner request; no metric statement changed): the per-arm metric records are pure numpy
# functions of host copies, computed by a thread pool (REP112_METRIC_THREADS, default 1 = the original sequential loop).
# The first replicate of each process is also computed sequentially and must be identical (asserted).
NTH = int(os.environ.get("REP112_METRIC_THREADS", "1"))
POOL = ThreadPoolExecutor(NTH) if NTH > 1 else None
_CHECKED = [False]


def arm_metrics(y, lo, hi, ref, var, masks, phys):
    m_ = {"total": C.frame_metrics(y, ref["total"], var["total"], masks),
          "low": EF.comp_metrics(lo, ref["low"], var.get("low"), masks),
          "high": EF.comp_metrics(hi, ref["high"], var.get("high"), masks)}
    if phys is not None:
        m_["physical"] = C.frame_metrics(y, phys[0], phys[1], masks)
    return m_


def all_arm_metrics(host, ref, var, masks, phys):
    """host: {arm: (y, lo, hi)} numpy -> {arm: metric record} in arm order."""
    if POOL is None:
        return {a: arm_metrics(*h, ref, var, masks, phys) for a, h in host.items()}
    futs = {a: POOL.submit(arm_metrics, *h, ref, var, masks, phys) for a, h in host.items()}
    res = {a: f.result() for a, f in futs.items()}
    if not _CHECKED[0]:
        seq = {a: arm_metrics(*h, ref, var, masks, phys) for a, h in host.items()}
        assert json.dumps(seq, sort_keys=True) == json.dumps(res, sort_keys=True), "threaded metrics differ from sequential"
        _CHECKED[0] = True
        log("metric threads", NTH, "identical to the sequential computation")
    return res


def states():
    rows = SQ.rows()
    l0 = rows[0]["lights"][0]
    return {"cfg0": (rows[0]["geom"], l0), "cfg1": (rows[1]["geom"], l0), "cfg2": (rows[2]["geom"], l0),
            "l1": (rows[0]["geom"], rows[0]["lights"][1])}


def keys(smoke):
    V = P["views"]
    out = [("hist", 0, i, k, "cfg0", k) for i, k in enumerate(V["historical"])]
    out += [("k111", 1, i, k, "cfg0", k) for i, k in enumerate(V["historical_K"])]
    out += [("n111a", 2, i, k, "cfg0", k) for i, k in enumerate(V["historical_N"])]
    out += [("sealed", 3, i, k, "cfg0", k) for i, k in enumerate(V["sealed"])]
    out += [("edit", 4, i, f"{st}_{cam}", st, cam) for i, (st, cam) in enumerate(V["edited_states"])]
    if smoke:
        out = [k for k in out if k[3] in ("V0", "M1", "cfg1_M1")]
    return out


def camera_of(cam_name, sealed):
    hist = SQ.wl105_cameras()
    k111 = C.read(A.WL111_EVID / "data" / "sealed_views.json")["views"]
    n111a = C.read(A.OUT / "final" / "sealed_new.json")["views"]
    allc = {**hist, **k111, **n111a, **sealed}
    return E.cam_dict(allc[cam_name])


def ref_path(kind, key, st, cam_name, root):
    import eval_r111 as EV
    if kind == "hist":
        return None
    if kind == "k111":
        return A.WL111_EVID / "refs" / f"{key}.npz"
    if kind == "n111a":
        return A.OUT / "final" / "refs" / f"{key}.npz"
    if kind == "sealed":
        return root / "refs" / f"{key}.npz"
    if cam_name == "V0":
        return A.WL111_EVID / "refs" / (({"cfg1": "Q3_cfg1_l0", "cfg2": "Q3_cfg2_l0", "l1": "Q5_cfg0_l1"}[st]) + ".npz")
    return root / "refs" / f"{st}_{cam_name}.npz"


def load_ref(kind, key, st, cam_name, root):
    import eval_r111 as EV
    p = ref_path(kind, key, st, cam_name, root)
    if p is None:
        mean, var, aux = EV._ref_for(key)
        cv = {}
    else:
        mean, var, aux = EV.load_ref(p)
        with np.load(p) as z:
            cv = {c: z[f"var_{c}"].astype(np.float64) for c in ("low", "high") if f"var_{c}" in z.files}
    ref = {"low": mean[0:3] + mean[3:6], "high": mean[6:9]}
    ref["total"] = ref["low"] + ref["high"]
    return ref, {"total": var, **cv}, aux, str(p) if p else "WL107 historical reference"


def load_phys(key):
    """T_PHYSICAL (descriptive): WL110 REF_FULL halves for V0 / cfg1_V0 (S1) / l1_V0 (SL); for H1 / H2 the WL111A-corrected
    re-renders (the original WL110 S0_H1 / S0_H2 files are V0-camera renders: camera-cache defect)."""
    src = {"V0": C.ROOT / "inputs" / "phys110" / "S0_V0", "cfg1_V0": C.ROOT / "inputs" / "phys110" / "S1_V0",
           "l1_V0": C.ROOT / "inputs" / "phys110" / "SL_V0", "H1": A.OUT / "wl110fix" / "refs" / "S0_H1",
           "H2": A.OUT / "wl110fix" / "refs" / "S0_H2"}.get(key)
    if src is None:
        return None
    hs = []
    for h in (0, 1):
        with np.load(f"{src}_FULL_h{h}.npz") as z:
            hs.append((z["e1"] + z["e2"] + z["h"]).astype(np.float64).transpose(2, 0, 1))
    return (hs[0] + hs[1]) / 2, (hs[0] - hs[1]) ** 2 / 4, str(src)


class Arms:
    def __init__(self, tags):
        dsg = C.read(A.WL111_EVID / "design.json")
        self.r3 = r3_r111.load_r3()
        self.hist = {f"S111_r{ri}": AR.load_candidate(A.wl111_weights(ri), dsg["m"]) for ri in (0, 1)}
        for ri in (0, 1):
            self.hist[f"S111A_r{ri}"] = RA.load_candidate(A.OUT / "models" / f"S111A_r{ri}.pt", "fullres")
        self.rep = {f"{t}_{a}": RP.load(K.OUT / "models" / f"{t}_{a}.pt", a) for t in tags for a in P["arms"]["matched"]}
        self.r3g = AR.R3Graph(self.r3)
        self.graph_names = [f"{tags[0]}_{a}" for a in P["arms"]["matched"]]
        self.graphs = {k: RP.GraphRep(self.rep[k], W * W) for k in self.graph_names}

    @torch.no_grad()
    def eager(self, comps, spp, g4, g8, g1, rd):
        low, high = RC.raw_low_high(comps)
        out = {"R0": (low, high)}
        _, parts = self.r3(comps[None], r3_r111.aux14(g8, spp))
        out["R3"] = (parts["low"][0], parts["high"][0])
        ess = torch.full((W, W), float(spp), device="cuda")
        for k, c in self.hist.items():
            out[k] = c.spatial(low, high, ess, g4)
        for k, c in self.rep.items():
            out[k] = c.spatial_desc(low, high, ess, g4, g1, rd)
        return out

    @torch.no_grad()
    def graph_check(self, comps, spp, g4, g8, m2, rd, eager):
        low, high = RC.raw_low_high(comps)
        res = {"R3": EF.rel_l1(self.r3g(comps[None], r3_r111.aux14(g8, spp))[0], eager["R3"][0] + eager["R3"][1])}
        for k in self.graph_names:
            perm = k.endswith("_D")
            y = self.graphs[k].run(low, high, spp, g4, m2, rd["r1p"] if perm else rd["r1"], rd["rqp"] if perm else rd["rq"])
            res[k] = EF.rel_l1(y, eager[k][0] + eager[k][1])
        return res


def state_stats(root, sealed):
    """Edited-state change statistics (references only): each state vs the cfg0 / light-0 reference of the same camera on
    stationary receivers (WL111 eval_r111.change_stats), plus the state reference's precision."""
    import eval_r111 as EV
    res = {}
    for st, cam_name in P["views"]["edited_states"]:
        key = f"{st}_{cam_name}"
        base = EV._ref_for("Q3_cfg0_l0") if cam_name == "V0" else EV.load_ref(root / "refs" / f"{cam_name}.npz")
        p = ref_path("edit", key, st, cam_name, root)
        cur = EV.load_ref(p)
        s = EV.change_stats(base, cur)
        s["reference"] = str(p)
        s["ref_precision"] = EF.ref_precision(cur[0][0:3] + cur[0][3:6] + cur[0][6:9], cur[1], C.rois(cur[2]))
        res[key] = s
    C.write(root / "states.json", res)


def main(smoke, only):
    root = K.OUT / ("final_smoke" if smoke else "final")
    for d in ("quality", "maps"):
        (root / d).mkdir(parents=True, exist_ok=True)
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = None, eng0.revision
    perm = torch.as_tensor(L.permutation(eng.rt), device="cuda")
    C.write(root / "admission_quality.json", audit)
    tags = P["training"]["tags"][:1] if smoke else P["training"]["tags"]
    arms = Arms(tags)
    sealed = C.read(root / "sealed_views.json")["views"]
    if not smoke and not (root / "states.json").exists():
        state_stats(root, sealed)
    grid = [1, 4] if smoke else P["quality"]["spp_grid"]
    nrep = 2 if smoke else P["quality"]["replicates"]
    st_all = states()
    cur = None
    for kind, g, vi, key, st, cam_name in keys(smoke):
        if only and key not in only:
            continue
        work = [(si, spp, root / "quality" / f"{key}_spp{spp:02d}.json") for si, spp in enumerate(grid)]
        work = [w for w in work if not w[2].exists()]
        if not work:
            continue
        if cur != st:
            eng.set_state(*st_all[st], keep_bq=True)
            cur = st
        Bpd = I.R.t2d(eng.B.view(-1, I.NB, 3)[perm].contiguous().view(-1))
        Bqpd = I.R.t2d(eng.Bq.view(-1, I.NB, 3)[perm].contiguous().view(-1))
        cam = camera_of(cam_name, sealed)
        ref, var, aux, src = load_ref(kind, key, st, cam_name, root)
        masks = C.rois(aux)
        rdA = eng.readout(cam, 4, table_q=eng.Bqd)
        rdP = eng.readout(cam, 4, table=Bpd, table_q=Bqpd)
        g4 = rdA
        rd = {"r1": rdA["R1"], "rq": rdA["Rq"], "r1p": rdP["R1"], "rqp": rdP["Rq"]}
        g8 = eng.guides(cam, 8)
        ident = {"valid_equal": bool(np.array_equal(aux["valid_frac"] > 0, g8["valid_frac"].cpu().numpy() > 0)),
                 "cover_equal": bool(np.array_equal(aux["cover"], g8["cover"].cpu().numpy()))}
        assert ident["valid_equal"], (key, "camera / reference ROI identity")
        phys = load_phys(key)
        for si, spp, f in work:
            t0 = time.perf_counter()
            pi = P["quality"]["spp_grid"].index(spp) if not smoke else si
            rec = {"key": key, "kind": kind, "state": st, "camera_name": cam_name, "camera": cam, "spp": spp, "reference": src,
                   "camera_identity": ident, "ref_precision": EF.ref_precision(ref["total"], var["total"], masks),
                   "component_var_available": "low" in var, "device": torch.cuda.get_device_name(0), "reps": [],
                   "execution": {"metric_threads": NTH, "worker": os.environ.get("REP112_WORKER", "single")}}
            mom, keep = {}, {}
            for rep in range(nrep):
                fam = "smoke" if smoke else ("eval_edit" if kind == "edit" else "eval_static")
                sd = K.seed(fam, g, vi * 10 + pi, rep)
                comps, m2 = eng.frame_inst(cam, spp, sd)
                g1 = DB.g1_of(comps, m2, spp)
                outs = arms.eager(comps, spp, g4, g8, g1, rd)
                r = {"seed": sd}
                host = {arm: (EF.np3(lo + hi), EF.np3(lo), EF.np3(hi)) for arm, (lo, hi) in outs.items()}
                met = all_arm_metrics(host, ref, var, masks, phys)
                for arm, (lo, hi) in outs.items():
                    tot = lo + hi
                    y = host[arm][0]
                    r[arm] = met[arm]
                    for c, t in (("low", lo), ("high", hi), ("total", tot)):
                        if (arm, c) not in mom:
                            mom[(arm, c)] = A.Moments((3, W, W), torch)
                        mom[(arm, c)].add(t)
                    if rep == 0 and key in MAP_KEYS and spp in MAP_SPP:
                        keep[f"{arm}_rep0"] = y.astype(np.float16)
                if rep == 0:
                    r["graph_vs_eager_rel_l1"] = arms.graph_check(comps, spp, g4, g8, m2, rd, outs)
                rec["reps"].append(r)
            dec = {}
            for (arm, c), mo in mom.items():
                m, s2 = mo.mean_var()
                vr = var.get(c)
                d = dec.setdefault(arm, {}).setdefault(c, {})
                for roi, mk in masks.items():
                    if mk.any() and float((ref[c][:, mk] ** 2).mean()) > 0:
                        d[roi] = A.decompose(m, s2, nrep, ref[c], vr if vr is not None else np.zeros_like(m), mk)
                        if c == "total":
                            d[roi]["signed_bias_of_mean"] = C.signed_bias(m, ref["total"], mk)
                if c == "total" and key in MAP_KEYS and spp in MAP_SPP:
                    keep[f"{arm}_mean"] = m.astype(np.float16)
                    keep[f"{arm}_var"] = s2.astype(np.float16)
            rec["decomposition"] = dec
            C.write(f, rec)
            if keep:
                keep["ref"] = ref["total"].astype(np.float16)
                keep["r1"] = rd["r1"].cpu().numpy().astype(np.float16)
                keep["rq"] = rd["rq"].cpu().numpy().astype(np.float16)
                for roi in ("primary", "silhouette", "material_boundary", "sss_interior", "contact"):
                    keep[f"mask_{roi}"] = masks[roi]
                np.savez_compressed(root / "maps" / f"{key}_spp{spp:02d}.npz", **keep)
            log("quality", key, spp, round(time.perf_counter() - t0, 1), "s",
                {a: round(rec["reps"][0][a]["total"]["primary"]["rel_rmse"], 4) for a in ("R3", "S111A_r0") + tuple(arms.graph_names)},
                "graph", max(rec["reps"][0]["graph_vs_eager_rel_l1"].values()))
    eng.set_state(*st_all["cfg0"])
    print("EVALF112_COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(a.smoke, a.only)
