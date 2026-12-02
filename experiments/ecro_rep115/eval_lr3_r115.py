"""WL115 LR3 practical-scene quality evidence (LR3 env; protocol rep115.json, frozen before this runs on final models).

Cold frames of the frozen native LR3 estimator (VDEN F_10202, scene area light, glass removed, static); every arm reconstructs
the identical frame (paired). Arms:
  R0          the raw frame (also at higher spp 16 / 32 / 64 / 128: the independent higher-spp expectation of the estimator)
  ZS_r0..5    zero-shot: the controlled-fixture U checkpoints (U_r0..5) unchanged (architecture, interface, normalization,
              weights, operator); every checkpoint evaluated (no selection)
  UL_r0..5    U trained on LR3 reconstruction data (U_LR3_r0..5)
  R3U_r0..5   the R3-equivalent conventional control trained on LR3 with the same scene-independent surface interface
Items: final views LF00-LF11 (decision) and dev / hist (reported) at the primary resolution 640 x 360, spp 1, 2, 4, 8 for every
arm and 16, 32, 64, 128 for R0; 8 replicates. Secondary resolutions (descriptive, final views, spp 4): 512 x 512 (shared with the
controlled fixture) and 1280 x 720.
ROIs (evaluation only, from the 8 x 8 record and the reference): primary; silhouette (surface-key change: mixed 8 x 8 footprint or
4-neighbour centre-key change); fine_geometry (1-pixel structures: centre key differs from both horizontal or both vertical
neighbours, dilated 1); texture_boundary (single-key pixels with sub-pixel albedo variation or a 4-neighbour albedo change > 2 %);
shadow (E1 <= 5 % of TOTAL); light_boundary (|grad log LOW_ref| > 0.5 outside silhouettes / textures: shadow and indirect-light
edges); mixed_coverage; key_only_boundary; disjoint classes fine_geometry > silhouette > texture_boundary > light_boundary > smooth.

python eval_lr3_r115.py [--sets final dev hist] [--res W H] [--only ...] [--shard I N] [--smoke]
"""
import argparse
import os
import json
import time

import numpy as np
import torch

import common_r115 as C
import common_r114 as C4
import data_lr3_r115 as DL
import eval_r115 as E5
import lr3_r115 as L3
import metrics_r114 as MT
import recon_r115 as RU
import views_r115 as VW

SPP_ARMS = (1, 2, 4, 8)
SPP_RAW = (16, 32, 64, 128)
SPP_ALL = SPP_ARMS + SPP_RAW
REPS = 8
GRAD_ROIS = ("silhouette", "texture_boundary", "fine_geometry", "key_only_boundary")
MAP_TAGS = ("LF00", "LF03", "LF06", "LF09", "V0")
MAP_ARMS = ("R0", "ZS_r0", "UL_r0", "R3U_r0")
EDGE_TAU, SHADOW_FRAC = 0.5, 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eval_seed(i, spp, rep, res):
    off = 0 if tuple(res) == tuple(C.LR3_RES) else (40 if res[0] < 1000 else 80)
    return C.seed("eval", 5 + i // 100, i % 100, SPP_ALL.index(spp) * 100 + rep + off)


def lr3_regions(aux, ref_low):
    ok = aux["valid_frac"] > 0
    sid = aux["sid"]
    sil = ok & (aux["sid_mixed"] | C4.neighbour_differs(sid, ok))
    thin = np.zeros(sid.shape, bool)
    thin[:, 1:-1] |= (sid[:, 1:-1] != sid[:, :-2]) & (sid[:, 1:-1] != sid[:, 2:])
    thin[1:-1, :] |= (sid[1:-1, :] != sid[:-2, :]) & (sid[1:-1, :] != sid[2:, :])
    fine = C4.dilate(thin & ok, 1) & ok
    lum_c = np.tensordot(C.LUMA, aux["alb_c"], 1)
    single = ok & ~aux["sid_mixed"] & (aux["valid_frac"] >= 1)
    nb = np.zeros(sid.shape, bool)
    for ax in (0, 1):
        a = (slice(None, -1), slice(None)) if ax == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if ax == 0 else (slice(None), slice(1, None))
        e = (sid[a] == sid[b]) & single[a] & single[b] & (np.abs(lum_c[a] - lum_c[b]) > 0.02 * np.maximum(np.maximum(lum_c[a], lum_c[b]), 1e-3))
        nb[a] |= e
        nb[b] |= e
    tex = single & ((aux["alb_std"] > 0.01) | nb) & ~sil
    lum = np.tensordot(C.LUMA, np.asarray(ref_low, np.float64), 1)
    eps = 0.01 * float(lum[ok].mean())
    lg = np.log(np.maximum(lum, 0) + eps)
    e = np.zeros(lum.shape, bool)
    for ax in (0, 1):
        d = np.abs(np.diff(lg, axis=ax)) > EDGE_TAU
        if ax == 0:
            e[:-1, :] |= d
            e[1:, :] |= d
        else:
            e[:, :-1] |= d
            e[:, 1:] |= d
    light = e & ok & ~sil & ~tex
    hist = {"primary": ok, "silhouette": sil, "fine_geometry": fine, "texture_boundary": tex, "light_boundary": light}
    hist.update(E5.wl115_rois(aux))
    cls, taken = {}, ~ok
    for name, m in (("fine_geometry", fine), ("silhouette", sil), ("texture_boundary", tex), ("light_boundary", light)):
        cls[name] = m & ~taken
        taken |= m
    cls["smooth"] = ok & ~taken
    return hist, cls


class Arms:
    def __init__(self):
        import model105  # noqa: F401
        self.u, self.r3 = {}, {}
        for k in range(6):
            for tag, p in ((f"ZS_r{k}", C.MODELS / f"U_r{k}.pt"), (f"UL_r{k}", C.MODELS / f"U_LR3_r{k}.pt")):
                if p.exists():
                    self.u[tag] = RU.load_am(p)
            p = C.MODELS / f"R3U_LR3_r{k}.pt"
            if p.exists():
                self.r3[f"R3U_r{k}"] = RU.load_r3(p)
        self.names = ["R0"] + sorted(self.u) + sorted(self.r3)
        self.graph = {}

    def run(self, comps, spp, g4, g8):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        out = {"R0": (low, high)}
        if spp not in SPP_ARMS:
            return out
        for k, net in self.u.items():
            out[k] = RU.run_u(net, low, high, spp, g4, fused=True)
        for k, m in self.r3.items():
            out[k] = RU.run_r3u(m, comps, spp, g8)
        return out

    def graph_check(self, comps, spp, g4, eager, res):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        res_ = {}
        for k in [n for n in ("UL_r0", "ZS_r0") if n in self.u]:
            if k not in self.graph:
                self.graph[k] = RU.GraphU(self.u[k], H=res[1], W=res[0])
            lo, hi = self.graph[k].run(low, high, spp, g4)
            y, e = lo + hi, eager[k][0] + eager[k][1]
            res_[k] = float((y - e).abs().sum() / e.abs().sum())
        return res_


def main(sets, res, only, shard, smoke):
    V = VW.load("lr3")
    prim = tuple(res) == tuple(C.LR3_RES)
    lr = DL.lr3_runtime()
    arms = Arms()
    log("ARMS", arms.names, "res", res)
    items = []
    for tag, v in sorted(V.items(), key=lambda kv: kv[1]["index"]):
        if v["cls"] not in sets or (only and tag not in only):
            continue
        if not prim and v["cls"] != "final":
            continue
        for spp in (SPP_ALL if prim else (4,)):
            items.append((tag, spp))
    if shard:
        items = items[shard[0]::shard[1]]
    d = C.OUT / os.environ.get("REP115_EVAL", "eval") / ("LR3" if prim else f"LR3_{res[0]}x{res[1]}")
    d.mkdir(parents=True, exist_ok=True)
    (C.OUT / os.environ.get("REP115_EVAL", "eval") / "maps").mkdir(parents=True, exist_ok=True)
    rd = DL.refdir(res)
    cache = {}
    for tag, spp in items:
        p = d / f"{tag}_spp{spp}.json"
        if p.exists():
            continue
        v = V[tag]
        cam = v["cam"]
        t0 = time.perf_counter()
        with np.load(rd / f"{tag}.npz") as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and list(meta["res"]) == list(res), "reference camera / resolution identity"
        with np.load(rd / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        sens = L3.sensor(cam, res)
        if tag not in cache:
            cache.clear()
            g4 = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
            g8 = lr.guide_pass(cam, res, 8, material=False, scf=True, sens=sens)
            ax_now = lr.guide_pass(cam, res, 8, material=True, scf=False, ids=True, sens=sens)
            ident = bool(np.array_equal(ax_now["sid"].cpu().numpy(), aux["sid"]) and np.array_equal(ax_now["valid_frac"].cpu().numpy(), aux["valid_frac"]))
            assert ident, "camera identity"
            cache[tag] = (g4, g8, ident)
        g4, g8, ident = cache[tag]
        refs = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9],
                "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]}
        rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15]}
        hist, cls = lr3_regions(aux, refs["low"])
        masks = dict(hist)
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
        names = ["R0"] if spp not in SPP_ARMS else arms.names
        moms = {a: {q: MT.Moments((3, res[1], res[0])) for q in ("total", "low", "high")} for a in names}
        reps, graph = [], None
        for r in range(2 if smoke else REPS):
            s = eval_seed(v["index"], spp, r, res)
            comps = torch.as_tensor(lr.frame9(cam, res, spp, s, b=64 if res[0] * res[1] <= 330000 else 16, sens=sens),
                                    dtype=torch.float32, device=dev)
            outs = arms.run(comps, spp, g4, g8)
            if r == 0 and spp in SPP_ARMS:
                graph = arms.graph_check(comps, spp, g4, outs, res)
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
        dec = {a: {q: MT.decompose(moms[a][q], T_[q], Vr[q], mk) for q in ("total", "low", "high")} for a in names}
        out = {"scene": "LR3", "res": list(res), "tag": tag, "cls": v["cls"], "spp": spp, "camera_identity": ident,
               "rois": {k: {"n": int(mk.n[i]), "ref2_total": float(rs["total"]["ref2"][i]),
                            "var_ref_total": float(rs["total"]["var_ref"][i]), "ref2_low": float(rs["low"]["ref2"][i]),
                            "var_ref_low": float(rs["low"]["var_ref"][i]), "ref2_high": float(rs["high"]["ref2"][i]),
                            "var_ref_high": float(rs["high"]["var_ref"][i])} for i, k in enumerate(mk.names)},
               "ref_meta": {k: meta[k] for k in ("blocks", "block_spp")}, "replicates": reps, "decomposition": dec,
               "graph_check": graph, "arms": names, "seconds": time.perf_counter() - t0,
               "overflow_frac_g4": float(aux.get("overflow_frac_g4", np.nan))}
        C.write(p, out)
        if prim and tag in MAP_TAGS and spp == 4:
            mp = {}
            for a in MAP_ARMS:
                if a in moms:
                    m_, v_ = moms[a]["total"].mean_var()
                    mp[f"{a}|total|mean"] = m_.float().cpu().numpy().astype(np.float16)
                    mp[f"{a}|total|var"] = v_.float().cpu().numpy().astype(np.float16)
            mp["last_input"] = comps.cpu().numpy().astype(np.float16)
            for a in MAP_ARMS:
                if a in outs:
                    mp[f"{a}|last"] = (outs[a][0] + outs[a][1]).cpu().numpy().astype(np.float16)
            mp["scf"] = g4["scf"].cpu().numpy().astype(np.float16)
            mp["alb"] = g4["alb"].cpu().numpy().astype(np.float16)
            np.savez_compressed(C.OUT / os.environ.get("REP115_EVAL", "eval") / "maps" / f"LR3_{tag}_spp{spp}.npz", **mp)
        L3.dr.flush_malloc_cache()
        log("ITEM", "LR3", res, tag, spp, round(time.perf_counter() - t0, 1))
    log("EVAL_COMPLETE", "LR3", res, len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["final", "dev", "hist"])
    ap.add_argument("--res", nargs=2, type=int, default=list(C.LR3_RES))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--shard", nargs=2, type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    main(a.sets, tuple(a.res), a.only, a.shard, a.smoke)
