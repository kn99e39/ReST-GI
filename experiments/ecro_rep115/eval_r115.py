"""WL115 controlled-fixture quality evidence (protocol rep115.json, frozen before this runs on final models).

Cold frames, no history, no C1; every arm reconstructs the identical frame of each seed (paired). Items (car, view, spp),
8 replicates. Arms: R0, R3C_r0..5 (WL114), M_r0..5 (WL114 M = M-fixed: 9 scene-indexed coverage slots), U_r0..5 (WL115 SCF-9).
M and U receive identical normal / depth / material / radiance inputs from one guide pass (rt_r115.guide_pass_u with both the
WL114 coverage and SCF-9 of the same key buffer).
Sets (spp): sealed115 X00-X13 (decision; 1, 2, 3, 4, 6, 8, 12), sealed S00-S13 (WL114 historical workload; 1, 2, 4, 6, 8),
edited + edit_base (1, 2, 4, 8), hist (1, 4), dev (4); CAR2: WL114's CAR2 subset (1, 4).
References: sealed115 from OUT/refs (refs_r115); every other view WL114's (OUT114/refs, read-only).
ROIs: WL114's historical ROIs and disjoint classes (common_r114.regions) + 'shadow' + WL115's
  mixed_coverage      pixels whose 8 x 8 footprint holds more than one surface or a partial miss (0 < v and S < 1)
  key_only_boundary   pixels at a surface-key change (centre-key 4-neighbour change or a mixed footprint) where the neighbouring
                      geometry is continuous (relative depth change < 3 % and normal dot >= 0.95): boundaries only the surface
                      key reveals (the correspondence-sensitive set)
Camera identity: this run's 8 x 8 ids equal the reference-time record.

python eval_r115.py [--car CAR1|CAR2] [--sets ...] [--only TAG ...] [--shard I N] [--smoke]
"""
import argparse
import os
import json
import time

import numpy as np
import torch

import common_r115 as C
import common_r114 as C4
import metrics_r114 as MT
import recon_r114 as RP
import recon_r115 as RU
import views_r115 as VW

SPP = {"sealed115": (1, 2, 3, 4, 6, 8, 12), "sealed": (1, 2, 4, 6, 8), "edited": (1, 2, 4, 8), "edit_base": (1, 2, 4, 8),
       "hist": (1, 4), "dev": (4,)}
SPP_ALL = (1, 2, 3, 4, 6, 8, 12)
CAR2_SET = ("S00", "S02", "S04", "S06", "S08", "S10", "S12")
REPS = 8
GRAD_ROIS = ("silhouette", "material_boundary", "texture_boundary", "key_only_boundary")
MAP_ITEMS = {("CAR1", t, 4) for t in ("X00", "X03", "X06", "X09", "X12", "S00", "E_geo1")} | {("CAR1", "X00", 1)}
MAP_ARMS = ("R0", "R3C_r0", "M_r0", "U_r0")
EDGE_TAU, SHADOW_FRAC = 0.5, 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eval_seed(idx, spp, rep, car):
    return C.seed("eval", idx // 100, idx % 100, SPP_ALL.index(spp) * 100 + rep + (50 if car == "CAR2" else 0))


def wl115_rois(aux):
    """mixed_coverage and key_only_boundary from the 8 x 8 evaluation record (ids / geometry; never a network input)."""
    vf, sid = aux["valid_frac"], aux["sid"]
    ok = vf > 0
    cov = aux.get("cover")
    mixed = ok & ((vf < 1) | (cov.max(0) < 1 if cov is not None else aux["sid_mixed"]))
    dep, nrm = aux["depth"], aux["normal"]
    kob = np.zeros(sid.shape, bool)
    for ax in (0, 1):
        a = (slice(None, -1), slice(None)) if ax == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if ax == 0 else (slice(None), slice(1, None))
        diff = (sid[a] != sid[b]) & ok[a] & ok[b]
        cont = (np.abs(dep[a] - dep[b]) < 0.03 * np.minimum(dep[a], dep[b])) & ((nrm[(slice(None),) + a] * nrm[(slice(None),) + b]).sum(0) >= 0.95)
        e = diff & cont
        kob[a] |= e
        kob[b] |= e
    return {"mixed_coverage": mixed, "key_only_boundary": kob}


class Arms:
    def __init__(self):
        self.am, self.r3 = {}, {}
        for k in range(6):
            p = C.MODELS114 / f"M_r{k}.pt"
            if p.exists():
                self.am[f"M_r{k}"] = ("M", RP.load_am(p))
            p = C.MODELS / f"U_r{k}.pt"
            if p.exists():
                self.am[f"U_r{k}"] = ("U", RU.load_am(p))
            p = C.MODELS114 / f"R3C_r{k}.pt"
            if p.exists():
                self.r3[f"R3C_r{k}"] = RP.load_r3(p)
        self.names = ["R0"] + sorted(self.r3) + sorted(self.am)
        self.graph = {}

    def run(self, comps, spp, g4, g8):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        out = {"R0": (low, high)}
        for k, m in self.r3.items():
            out[k] = RP.run_r3(m, comps, spp, g8)
        for k, (a, net) in self.am.items():
            out[k] = RP.run_am(net, "M", low, high, spp, g4, fused=True) if a == "M" else RU.run_u(net, low, high, spp, g4, fused=True)
        return out

    def graph_check(self, comps, spp, g4, eager):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        res = {}
        for k in [n for n in ("U_r0",) if n in self.am]:
            if k not in self.graph:
                self.graph[k] = RU.GraphU(self.am[k][1])
            lo, hi = self.graph[k].run(low, high, spp, g4)
            y, e = lo + hi, eager[k][0] + eager[k][1]
            res[k] = float((y - e).abs().sum() / e.abs().sum())
            lo2, hi2 = RU.run_u(self.am[k][1], low, high, spp, g4, fused=False)
            res[k + "_ref_vs_fused"] = float(((lo2 + hi2) - e).abs().sum() / e.abs().sum())
        return res


def ref_paths(tag, car, cls):
    base = C.OUT if (cls == "sealed115") else C.OUT114
    return base / "refs" / car / f"{tag}.npz", base / "refs" / f"aux_{tag}.npz"


def main(car, sets, only, shard, smoke):
    import core113 as K
    import rt_r115 as R
    V = VW.load("sss")
    arms = Arms()
    log("ARMS", arms.names)
    items = []
    for tag, v in sorted(V.items(), key=lambda kv: kv[1]["index"]):
        if v["cls"] not in sets or (only and tag not in only):
            continue
        if car == "CAR2" and tag not in CAR2_SET:
            continue
        for spp in ((1, 4) if car == "CAR2" else SPP[v["cls"]]):
            items.append((tag, spp))
    if shard:
        items = items[shard[0]::shard[1]]
    d = C.OUT / os.environ.get("REP115_EVAL", "eval") / car
    d.mkdir(parents=True, exist_ok=True)
    (C.OUT / os.environ.get("REP115_EVAL", "eval") / "maps").mkdir(parents=True, exist_ok=True)
    cs = R.CarState(car)
    cur = None
    for tag, spp in items:
        p = d / f"{tag}_spp{spp}.json"
        if p.exists():
            continue
        v = V[tag]
        t0 = time.perf_counter()
        if cur != v["state"]:
            tb, _ = cs.regenerate(v["g"], v["l"])
            ctx = R.Ctx115(v["g"])
            cur = v["state"]
        L = K.PT.Lights(v["l"])
        cam = v["cam"]
        rp, ap = ref_paths(tag, car, v["cls"])
        with np.load(rp) as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and meta["state"] == v["state"], "reference camera / state identity"
        with np.load(ap) as z:
            aux = {k: z[k] for k in z.files}
        ident = None
        if car == "CAR1":
            ax_now = R.to_np(ctx.guide_pass(cam, 8, material=True, ids=True, rep=tb["rep"]))
            ident = bool(np.array_equal(ax_now["sid"], aux["sid"]) and np.array_equal(ax_now["valid_frac"], aux["valid_frac"]))
            assert ident, "camera identity"
        refs = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9],
                "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]}
        rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15]}
        hist, cls = C4.regions(aux, v["g"], refs["low"], EDGE_TAU)
        masks = dict(hist)
        masks.update(wl115_rois(aux))
        masks["all"] = aux["valid_frac"] > 0
        lum_e1, lum_t = np.tensordot(C.LUMA, refs["e1"], 1), np.tensordot(C.LUMA, refs["total"], 1)
        masks["shadow"] = masks["all"] & (lum_e1 <= SHADOW_FRAC * lum_t)
        for k, m in cls.items():
            masks["cls_" + k] = m
        mk = MT.Masks(masks)
        dev = "cuda"
        T_ = {k: torch.as_tensor(x, device=dev) for k, x in refs.items()}
        Vr = {k: torch.as_tensor(x, device=dev) for k, x in rvar.items()}
        rs = {k: MT.ref_stats(T_[k], Vr[k], mk) for k in ("total", "low", "high")}
        g4 = ctx.guide_pass_u(cam, 4, material=True, cover=True, scf=True, fused=True)
        g8 = ctx.guide_pass(cam, 8, material=False)
        moms = {a: {q: MT.Moments((3, C.RES, C.RES)) for q in ("total", "low", "high")} for a in arms.names}
        reps, graph = [], None
        for r in range(2 if smoke else REPS):
            s = eval_seed(v["index"], spp, r, car)
            comps = torch.as_tensor(ctx.frame9(L, cam, spp, s, tb["rep"]), dtype=torch.float32, device=dev)
            outs = arms.run(comps, spp, g4, g8)
            if r == 0:
                graph = arms.graph_check(comps, spp, g4, outs)
            rec = {"seed": s}
            for a, (lo, hi) in outs.items():
                y = lo + hi
                rec[a] = {"total": MT.roi_metrics(y, T_["total"], rs["total"], mk, GRAD_ROIS),
                          "low": {k: x["mse"] for k, x in MT.roi_metrics(lo, T_["low"], rs["low"], mk).items()},
                          "high": {k: x["mse"] for k, x in MT.roi_metrics(hi, T_["high"], rs["high"], mk).items()},
                          "nonneg": bool((y >= 0).all()), "finite": bool(torch.isfinite(y).all())}
                moms[a]["total"].add(y)
                moms[a]["low"].add(lo)
                moms[a]["high"].add(hi)
            reps.append(rec)
        dec = {a: {q: MT.decompose(moms[a][q], T_[q], Vr[q], mk) for q in ("total", "low", "high")} for a in arms.names}
        res = {"car": car, "tag": tag, "cls": v["cls"], "state": v["state"], "spp": spp, "camera_identity": ident,
               "rois": {k: {"n": int(mk.n[i]), "ref2_total": float(rs["total"]["ref2"][i]),
                            "var_ref_total": float(rs["total"]["var_ref"][i]), "ref2_low": float(rs["low"]["ref2"][i]),
                            "var_ref_low": float(rs["low"]["var_ref"][i]), "ref2_high": float(rs["high"]["ref2"][i]),
                            "var_ref_high": float(rs["high"]["var_ref"][i])} for i, k in enumerate(mk.names)},
               "ref_meta": {k: meta[k] for k in ("blocks", "block_spp")}, "replicates": reps, "decomposition": dec,
               "graph_check": graph, "arms": arms.names, "seconds": time.perf_counter() - t0,
               "overflow_frac_g4": float(__import__("surf_r115").overflow_fraction(g4["keys"]))}
        C.write(p, res)
        if (car, tag, spp) in MAP_ITEMS:
            mp = {}
            for a in MAP_ARMS:
                if a in moms:
                    for q in ("total",):
                        m_, v_ = moms[a][q].mean_var()
                        mp[f"{a}|{q}|mean"] = m_.float().cpu().numpy().astype(np.float16)
                        mp[f"{a}|{q}|var"] = v_.float().cpu().numpy().astype(np.float16)
            mp["last_input"] = comps.cpu().numpy().astype(np.float16)
            for a in MAP_ARMS:
                if a in outs:
                    mp[f"{a}|last"] = (outs[a][0] + outs[a][1]).cpu().numpy().astype(np.float16)
            mp["scf"] = g4["scf"].cpu().numpy().astype(np.float16)
            mp["cover"] = g4["cover"].cpu().numpy().astype(np.float16)
            np.savez_compressed(C.OUT / os.environ.get("REP115_EVAL", "eval") / "maps" / f"{car}_{tag}_spp{spp}.npz", **mp)
        K.dr.flush_malloc_cache()
        log("ITEM", car, tag, spp, round(time.perf_counter() - t0, 1))
    log("EVAL_COMPLETE", car, len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--car", default="CAR1", choices=("CAR1", "CAR2"))
    ap.add_argument("--sets", nargs="*", default=["sealed115", "sealed", "edited", "edit_base", "hist", "dev"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--shard", nargs=2, type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.car, a.sets, a.only, a.shard, a.smoke)
