"""WL114 quality evidence (protocol rep114.json, frozen before this runs on final models).

Cold current frames; no history; every arm reconstructs the identical frame of each seed (paired). Items (car, view, spp),
8 replicates each. Arms: R0 (no reconstruction), R3C_r0..5, A_r0..5, M_r0..5 (final weights), R3H (historical WL105 R3
checkpoint, transfer, descriptive only).
Per replicate and arm: TOTAL metrics vs T_ECRO per historical ROI (debiased relative RMSE inputs, signed luminance bias,
gradient ratio / error on silhouette, material_boundary, texture_boundary), LOW / HIGH MSE per ROI, squared-error sums per
disjoint class for TOTAL / LOW / HIGH, and TOTAL vs T_PHYSICAL where a physical reference exists (descriptive).
Per item and arm: bias / variance decomposition (TOTAL, LOW, HIGH) per ROI and class. Item-level: the CAR1 primary-vertex
GI readout P_gi against T_E2 + T_HIGH on the 'shadow' ROI (direct <= 5 % of TOTAL) and on all pixels (coupling witness).
Camera identity: this run's 8 x 8 guide ids must equal the reference-time record.

python eval_r114.py [--car CAR1|CAR2] [--sets sealed hist ...] [--only TAG ...] [--shard I N] [--smoke]
  -> OUT/eval/<car>/<tag>_spp<k>.json, OUT/eval/maps/*.npz
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import common_r114 as C
import metrics_r114 as MT
import recon_r114 as RP
import refs_r114 as RF
import views_r114 as VW

SPP_FULL = (1, 2, 3, 4, 6, 8, 12)
SPP_SHORT = (1, 2, 4, 8)
REPS = 8
GRAD_ROIS = ("silhouette", "material_boundary", "texture_boundary")
MAP_ITEMS = {("CAR1", "S00", 4), ("CAR1", "S04", 4), ("CAR1", "S08", 4), ("CAR1", "S12", 4), ("CAR1", "F0_V0", 4),
             ("CAR1", "S00", 1), ("CAR1", "E_geo1", 4), ("CAR1", "E_lgt1", 4)}
MAP_ARMS = ("R0", "R3C_r0", "A_r0", "M_r0")
EDGE_TAU = 0.5
SHADOW_FRAC = 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def spp_grid(cls):
    return SPP_FULL if cls == "sealed" else SPP_SHORT


def eval_seed(idx, spp, rep, car):
    return C.seed("eval", idx // 10, (idx % 10) * 10 + SPP_FULL.index(spp), rep + (500 if car == "CAR2" else 0))


class Arms:
    def __init__(self, n_real=6, smoke=False):
        md = C.MODELS
        self.am, self.r3 = {}, {}
        for k in range(n_real):
            for a in ("A", "M"):
                p = md / f"{a}_r{k}.pt"
                if p.exists():
                    self.am[f"{a}_r{k}"] = (a, RP.load_am(p))
            p = md / f"R3C_r{k}.pt"
            if p.exists():
                self.r3[f"R3C_r{k}"] = RP.load_r3(p)
        if C.R3_HIST.exists():
            assert C.sha(C.R3_HIST).startswith("d51b6919"), "historical R3 identity"
            self.r3["R3H"] = RP.load_r3(C.R3_HIST)
        self.names = ["R0"] + sorted(self.r3) + sorted(self.am)
        self.graph = {}

    def run(self, comps, spp, g4, g8):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        out = {"R0": (low, high)}
        for k, m in self.r3.items():
            out[k] = RP.run_r3(m, comps, spp, g8)
        for k, (a, net) in self.am.items():
            out[k] = RP.run_am(net, a, low, high, spp, g4, fused=True)
        return out

    def graph_check(self, comps, spp, g4, eager):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        res = {}
        for k in [n for n in ("A_r0", "M_r0") if n in self.am]:
            if k not in self.graph:
                self.graph[k] = RP.GraphAM(self.am[k][1], self.am[k][0])
            lo, hi = self.graph[k].run(low, high, spp, g4)
            y, e = lo + hi, eager[k][0] + eager[k][1]
            res[k] = float((y - e).abs().sum() / e.abs().sum())
            lo2, hi2 = RP.run_am(self.am[k][1], self.am[k][0], low, high, spp, g4, fused=False)
            res[k + "_ref_vs_fused"] = float(((lo2 + hi2) - e).abs().sum() / e.abs().sum())
        return res


PHYS_DIR = C.OUT / "inputs_phys"


def load_phys(tag):
    """Full-depth physical reference (WL114 stage B streams / WL115 refs, two independent 4,096-spp passes): TOTAL mean and
    variance of the mean (from the two passes), or None."""
    ps = [PHYS_DIR / f"phys_{tag}_{j}.npz" for j in range(2)]
    if not all(p.exists() for p in ps):
        return None
    tot = []
    for p in ps:
        with np.load(p) as z:
            t = sum(z[k].astype(np.float64) for k in ("phys_e1", "phys_e2", "phys_h", "phys_c7_12", "phys_c13_24"))
            tot.append(t.transpose(2, 0, 1))
    m = 0.5 * (tot[0] + tot[1])
    v = 0.25 * (tot[0] - tot[1]) ** 2
    return m, v


def main(car, sets, only, shard, smoke):
    import core113 as K
    import rt_r114 as R
    V = VW.load()
    arms = Arms(smoke=smoke)
    log("ARMS", arms.names)
    items = []
    for tag, v in sorted(V.items(), key=lambda kv: kv[1]["index"]):
        if v["cls"] not in sets or (only and tag not in only):
            continue
        if car == "CAR2" and tag not in RF.CAR2_SET:
            continue
        for spp in spp_grid(v["cls"]):
            items.append((tag, spp))
    if shard:
        items = items[shard[0]::shard[1]]
    d = C.OUT / "eval" / car
    d.mkdir(parents=True, exist_ok=True)
    (C.OUT / "eval" / "maps").mkdir(parents=True, exist_ok=True)
    cs = R.CarState(car)
    cur, ctx, tb = None, None, None
    for tag, spp in items:
        p = d / f"{tag}_spp{spp}.json"
        if p.exists():
            continue
        v = V[tag]
        t0 = time.perf_counter()
        if cur != v["state"]:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = R.Ctx114(v["g"])
            cur = v["state"]
        L = K.PT.Lights(v["l"])
        cam = v["cam"]
        with np.load(C.OUT / "refs" / car / f"{tag}.npz") as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and meta["state"] == v["state"], "reference camera / state identity"
        with np.load(C.OUT / "refs" / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        ax_now = R.to_np(ctx.guide_pass(cam, 8, material=True, ids=True, rep=tb["rep"])) if car == "CAR1" else None
        ident = None
        if ax_now is not None:
            ident = bool(np.array_equal(ax_now["sid"], aux["sid"]) and np.array_equal(ax_now["valid_frac"], aux["valid_frac"]))
            assert ident, "camera identity (guide ids differ from the reference-time record)"
        refs = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9],
                "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9], "gi": ref_mean[3:6] + ref_mean[6:9]}
        rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15], "gi": ref_var[3:6] + ref_var[6:9]}
        hist, cls = C.regions(aux, v["g"], refs["low"], EDGE_TAU)
        lum_e1, lum_t = np.tensordot(C.LUMA, refs["e1"], 1), np.tensordot(C.LUMA, refs["total"], 1)
        masks = dict(hist)
        masks["all"] = aux["valid_frac"] > 0
        masks["shadow"] = masks["all"] & (lum_e1 <= SHADOW_FRAC * lum_t)
        for k, m in cls.items():
            masks["cls_" + k] = m
        mk = MT.Masks(masks)
        dev = "cuda"
        T_ = {k: torch.as_tensor(x, device=dev) for k, x in refs.items()}
        Vr = {k: torch.as_tensor(x, device=dev) for k, x in rvar.items()}
        rs = {k: MT.ref_stats(T_[k], Vr[k], mk) for k in ("total", "low", "high")}
        phys = load_phys(tag) if car == "CAR1" else None
        if phys is not None:
            Tp, Vp = torch.as_tensor(phys[0], device=dev), torch.as_tensor(phys[1], device=dev)
            rsp = MT.ref_stats(Tp, Vp, mk)
        g4 = {k: x for k, x in ctx.guide_pass(cam, 4, material=True).items()}
        g8 = {k: x for k, x in ctx.guide_pass(cam, 8, material=False).items()}
        moms = {a: {q: MT.Moments((3, C.RES, C.RES)) for q in ("total", "low", "high")} for a in arms.names}
        reps = []
        graph = None
        cls_names = [n for n in mk.names if n.startswith("cls_")]
        for r in range(2 if smoke else REPS):
            s = eval_seed(v["index"], spp, r, car)
            comps = torch.as_tensor(ctx.frame9(L, cam, spp, s, tb["rep"]), dtype=torch.float32, device=dev)
            outs = arms.run(comps, spp, g4, g8)
            if r == 0:
                graph = arms.graph_check(comps, spp, g4, outs)
            rec = {"seed": s}
            for a, (lo, hi) in outs.items():
                y = lo + hi
                ra = {"total": MT.roi_metrics(y, T_["total"], rs["total"], mk, GRAD_ROIS),
                      "low": {k: x["mse"] for k, x in MT.roi_metrics(lo, T_["low"], rs["low"], mk).items()},
                      "high": {k: x["mse"] for k, x in MT.roi_metrics(hi, T_["high"], rs["high"], mk).items()},
                      "nonneg": bool((y >= 0).all())}
                if phys is not None:
                    ra["total_phys"] = {k: x["mse"] for k, x in MT.roi_metrics(y, Tp, rsp, mk).items()}
                rec[a] = ra
                moms[a]["total"].add(y)
                moms[a]["low"].add(lo)
                moms[a]["high"].add(hi)
            reps.append(rec)
        dec = {a: {q: MT.decompose(moms[a][q], T_[q], Vr[q], mk) for q in ("total", "low", "high")} for a in arms.names}
        # coupling witness inputs: the deterministic CAR1 primary-vertex GI readout against T_E2 + T_HIGH
        P = torch.as_tensor(aux["P_gi"].astype(np.float64), device=dev)
        rsg = MT.ref_stats(T_["gi"], Vr["gi"], mk)
        pm = MT.roi_metrics(P, T_["gi"], rsg, mk)
        prior = {k: {"mse_debiased": pm[k]["mse"] - float(rsg["var_ref"][i]), "gi_ref2": float(rsg["ref2"][i]),
                     "total_ref2": float(rs["total"]["ref2"][i])} for i, k in enumerate(mk.names)}
        res = {"car": car, "tag": tag, "cls": v["cls"], "state": v["state"], "spp": spp, "camera_identity": ident,
               "rois": {k: {"n": int(mk.n[i]), "ref2_total": float(rs["total"]["ref2"][i]),
                            "var_ref_total": float(rs["total"]["var_ref"][i]), "ref2_low": float(rs["low"]["ref2"][i]),
                            "var_ref_low": float(rs["low"]["var_ref"][i]), "ref2_high": float(rs["high"]["ref2"][i]),
                            "var_ref_high": float(rs["high"]["var_ref"][i]),
                            "ref2_phys": float(rsp["ref2"][i]) if phys is not None else None,
                            "var_ref_phys": float(rsp["var_ref"][i]) if phys is not None else None}
                        for i, k in enumerate(mk.names)},
               "ref_meta": {k: meta[k] for k in ("blocks", "block_spp")}, "replicates": reps, "decomposition": dec,
               "prior_witness": prior, "graph_check": graph, "arms": arms.names, "seconds": time.perf_counter() - t0}
        C.write(p, res)
        if (car, tag, spp) in MAP_ITEMS:
            mp = {}
            for a in MAP_ARMS:
                if a in moms:
                    for q in ("total", "low", "high"):
                        m_, v_ = moms[a][q].mean_var()
                        mp[f"{a}|{q}|mean"] = m_.float().cpu().numpy().astype(np.float16)
                        mp[f"{a}|{q}|var"] = v_.float().cpu().numpy().astype(np.float16)
            mp["last_input"] = comps.cpu().numpy().astype(np.float16)
            for a in MAP_ARMS:
                if a in outs:
                    mp[f"{a}|last"] = (outs[a][0] + outs[a][1]).cpu().numpy().astype(np.float16)
            np.savez_compressed(C.OUT / "eval" / "maps" / f"{car}_{tag}_spp{spp}.npz", **mp)
        K.dr.flush_malloc_cache()
        log("ITEM", car, tag, spp, round(time.perf_counter() - t0, 1))
    log("EVAL_COMPLETE", car, len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--car", default="CAR1", choices=("CAR1", "CAR2"))
    ap.add_argument("--sets", nargs="*", default=["sealed", "hist", "held", "edited", "edit_base", "dev"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--shard", nargs=2, type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.car, a.sets, a.only, a.shard, a.smoke)
