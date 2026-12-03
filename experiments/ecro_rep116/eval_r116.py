"""WL116 quality evaluation of the TCK arms against WL115 U (cold frames; no history, no C1). Every arm reconstructs the
identical noisy frame of each seed (paired). One script for both scenes (run in the scene's environment).

  --scene sss   ECRO-CAR env; CarState('CAR1') (or --car CAR2) per state, desc_r116.Ctx116 (guides, descriptor pass), frame9
  --scene lr3   TransGI env; the WL115 LR3 adapter (frame9, guide_pass) + stageB_lr3_r116.desc_pass_lr3, table F_10202
Arms: U_r<k> (WL115: SSS U_r<k>, LR3 U_LR3_r<k>) and every TNet in the models directory (REP116_MODELS; T / G / D, LR3 suffix
_LR3), each with its own descriptor field (R1 / edir / R1D) computed by the scene adapter from the same pass.
ROIs: WL114 historical ROIs and disjoint classes (SSS: common_r114.regions; LR3: eval_lr3_r115.lr3_regions) + WL115's
mixed_coverage / key_only_boundary + shadow + roi_r116 transport_boundary / tb_high / tb_low (reference-defined).
Per item (view, spp): per replicate ROI metrics (TOTAL MSE, relative RMSE, signed bias, gradient ratio; LOW / HIGH MSE),
moments-based bias^2 / variance decomposition, mean beta per (pass, component) on 'all' / transport_boundary / smooth.

python eval_r116.py --scene sss|lr3 --set dev|<cls> [--spp 4 ...] [--reps 8] [--only TAG ...] [--car CAR1|CAR2] [--out NAME]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import common_r116 as C
import common_r114 as C4
import metrics_r114 as MT
import recon_r115 as RU
import recon_r116 as R6
import roi_r116 as RO

GRAD_ROIS = ("silhouette", "material_boundary", "texture_boundary", "key_only_boundary", "transport_boundary")
EDGE_TAU, SHADOW_FRAC = 0.5, 0.05
SPP_ALL = (1, 2, 3, 4, 6, 8, 12, 16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eval_seed(scene, idx, spp, rep, car):
    return C.seed("eval", (idx // 100) + (5 if scene == "lr3" else 0) + (2 if car == "CAR2" else 0), idx % 100,
                  SPP_ALL.index(spp) * 50 + rep)


class Arms:
    """U_r<k> (WL115), every TNet of the models directory, and with anchors=True the historical anchors: SSS M_r<k> (WL114 M =
    M-fixed: 9 scene-indexed coverage slots) and R3C_r<k> (WL114); LR3 R3U_r<k> (WL115 R3U_LR3)."""

    def __init__(self, scene, anchors=False):
        import recon_r114 as RP
        self.RP = RP
        self.u, self.t, self.m, self.r3, self.r3u = {}, {}, {}, {}, {}
        ub = "U" if scene == "sss" else "U_LR3"
        for k in range(6):
            p = C.MODELS115 / f"{ub}_r{k}.pt"
            if p.exists():
                self.u[f"U_r{k}"] = RU.load_am(p)
            if anchors and scene == "sss":
                if (C.MODELS114 / f"M_r{k}.pt").exists():
                    self.m[f"M_r{k}"] = RP.load_am(C.MODELS114 / f"M_r{k}.pt")
                if (C.MODELS114 / f"R3C_r{k}.pt").exists():
                    self.r3[f"R3C_r{k}"] = RP.load_r3(C.MODELS114 / f"R3C_r{k}.pt")
            if anchors and scene == "lr3" and (C.MODELS115 / f"R3U_LR3_r{k}.pt").exists():
                m_ = RU.r3_model().cuda()
                m_.load_state_dict(torch.load(C.MODELS115 / f"R3U_LR3_r{k}.pt", map_location="cuda"))
                self.r3u[f"R3U_r{k}"] = m_.eval()
        for p in sorted(C.MODELS.glob("*.pt")):
            name = p.stem
            arm = name.split("_r")[0]
            if (scene == "lr3") != arm.endswith("_LR3"):
                continue
            self.t[name] = (R6.descs_of(name), R6.load_t(p))
        self.names = ["R0"] + sorted(self.r3) + sorted(self.r3u) + sorted(self.m) + sorted(self.u) + sorted(self.t)

    def run(self, comps, spp, g4, g8, xf):
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        out = {"R0": (low, high)}
        beta = {}
        for k, m_ in self.r3.items():
            out[k] = self.RP.run_r3(m_, comps, spp, g8)
        for k, m_ in self.r3u.items():
            out[k] = RU.run_r3u(m_, comps, spp, g8)
        for k, net in self.m.items():
            out[k] = self.RP.run_am(net, "M", low, high, spp, g4, fused=True)
        for k, net in self.u.items():
            out[k] = RU.run_u(net, low, high, spp, g4, fused=True)
        for k, (xn, net) in self.t.items():
            lo, hi, b, _ = R6.run_t(net, low, high, spp, g4, R6.stack_fields([xf[x] for x in xn]), fused=True, return_beta=True)
            out[k] = (lo, hi)
            beta[k] = b
        return out, beta


def rgbs(d, name):
    return torch.stack([d[f"{name}{c}"] for c in range(3)], 1)


def xfields(dsc):
    return {n: R6.field(rgbs(dsc, n), dsc["front"] if n.startswith("R1") else dsc["ok"], C.LUMA) for n in ("R1", "R1D", "edir")}


# ------------------------------------------------------------------------------------------------ scene adapters
class SSS:
    def __init__(self, car):
        import rt_r115 as R
        import views_r116 as VW
        self.V = VW.load("sss")
        self.cs = R.CarState(car)
        self.car = car
        self.cur = None

    def prepare(self, tag):
        import core113 as K
        import desc_r116 as D
        v = self.V[tag]
        if self.cur != v["state"]:
            self.tb, _ = self.cs.regenerate(v["g"], v["l"])
            self.ctx = D.Ctx116(v["g"])
            self.tbD = K.corrupt_car(self.tb, np.asarray(self.ctx.G.PSID), C.CORRUPT_SEED)
            self.cur = v["state"]
        self.L = K.PT.Lights(v["l"])
        cam = v["cam"]
        base = C.OUT115 if v["cls"] == "sealed115" else C.OUT114
        if (C.OUT / "refs" / self.car / f"{tag}.npz").exists():
            base = C.OUT
        with np.load(base / "refs" / self.car / f"{tag}.npz") as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and meta["state"] == v["state"], "reference camera / state identity"
        with np.load(base / "refs" / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        if self.car == "CAR1":
            ax_now = self.ctx.guide_pass(cam, 8, material=True, ids=True, rep=self.tb["rep"])
            ident = bool(np.array_equal(ax_now["sid"].cpu().numpy(), aux["sid"]) and np.array_equal(ax_now["valid_frac"].cpu().numpy(), aux["valid_frac"]))
            assert ident, "camera identity"
        g4 = self.ctx.guide_pass_u(cam, 4, material=True, cover=True, scf=True, fused=True)
        self.g8 = self.ctx.guide_pass(cam, 8, material=False)
        dsc = self.ctx.desc_pass(cam, 4, {"R1": self.tb["rep"], "R1D": self.tbD["rep"]}, self.L, addr_rep=self.tb["rep"])
        hist, cls = C4.regions(aux, v["g"], ref_mean[0:3] + ref_mean[3:6], EDGE_TAU)
        return v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls

    def frame(self, cam, spp, s):
        return torch.as_tensor(self.ctx.frame9(self.L, cam, spp, s, self.tb["rep"]), dtype=torch.float32, device="cuda")

    def flush(self):
        import core113 as K
        K.dr.flush_malloc_cache()


class LR3S:
    def __init__(self):
        import lr3_r115 as A
        import stageB_lr3_r116 as BL
        import views_r116 as VW
        self.A, self.BL = A, BL
        self.V = VW.load("lr3")
        self.lr3 = A.LR3(C.C5.LR3_XML)
        with np.load(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz") as z:
            Bt = np.ascontiguousarray(z["B"], np.float32)
        self.lr3.set_table(Bt)
        perm = C.shape_permutation(np.asarray(self.lr3.ctx.G.POBJ), C.CORRUPT_SEED)
        self.tabs = {"R1": A.P.fl(Bt), "R1D": A.P.fl(np.ascontiguousarray(Bt[perm]))}
        self.res = C.C5.LR3_RES

    def prepare(self, tag):
        import data_lr3_r115 as DL
        import eval_lr3_r115 as EL
        v = self.V[tag]
        cam = v["cam"]
        self.sens = self.A.sensor(cam, self.res)
        rd = DL.refdir(self.res)
        if (C.OUT / "lr3" / "refs" / f"{tag}.npz").exists():
            rd = C.OUT / "lr3" / "refs"
        with np.load(rd / f"{tag}.npz") as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and list(meta["res"]) == list(self.res), "reference camera / resolution identity"
        with np.load(rd / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        g4 = self.lr3.guide_pass(cam, self.res, 4, material=True, scf=True, sens=self.sens)
        gi = self.lr3.guide_pass(cam, self.res, 8, material=True, scf=False, ids=True, sens=self.sens)
        assert bool(np.array_equal(gi["sid"].cpu().numpy(), aux["sid"]) and np.array_equal(gi["valid_frac"].cpu().numpy(), aux["valid_frac"])), "camera identity"
        self.g8 = self.lr3.guide_pass(cam, self.res, 8, material=False, scf=True, sens=self.sens)
        dsc = self.BL.desc_pass_lr3(self.lr3, cam, self.res, 4, self.tabs, self.sens)
        hist, cls = EL.lr3_regions(aux, ref_mean[0:3] + ref_mean[3:6])
        return v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls

    def frame(self, cam, spp, s):
        return torch.as_tensor(self.lr3.frame9(cam, self.res, spp, s, sens=self.sens), dtype=torch.float32, device="cuda")

    def flush(self):
        self.A.dr.flush_malloc_cache()


def main(scene, sets, spps, reps, only, car, outname, anchors):
    import eval_r115 as E5
    S = SSS(car) if scene == "sss" else LR3S()
    arms = Arms(scene, anchors)
    log("ARMS", arms.names)
    items = []
    for tag, v in sorted(S.V.items(), key=lambda kv: kv[1]["index"]):
        if v["cls"] not in sets or (only and tag not in only):
            continue
        for spp in spps:
            items.append((tag, spp))
    d = C.OUT / outname / (scene if scene == "lr3" else car)
    d.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    for tag, spp in items:
        p = d / f"{tag}_spp{spp}.json"
        if p.exists():
            continue
        t0 = time.perf_counter()
        v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls = S.prepare(tag)
        refs = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9],
                "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]}
        rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15]}
        xf = xfields(dsc)
        gp = RO.guide_planes(dsc["key"], rgbs(dsc, "rho"), dsc["ok"], g4["normal"], g4["depth"], C.LUMA)
        Td = {k: torch.as_tensor(x, dtype=torch.float32, device=dev) for k, x in refs.items()}
        tb = RO.tb_masks(torch.as_tensor(ref_mean[3:6] + ref_mean[6:9], dtype=torch.float32, device=dev), Td["high"], Td["low"], gp, C.LUMA)
        masks = dict(hist)
        masks.update(E5.wl115_rois(aux))
        masks["all"] = aux["valid_frac"] > 0
        lum_e1, lum_t = np.tensordot(C.LUMA, refs["e1"], 1), np.tensordot(C.LUMA, refs["total"], 1)
        masks["shadow"] = masks["all"] & (lum_e1 <= SHADOW_FRAC * lum_t)
        for k, m in cls.items():
            masks["cls_" + k] = m
        for k, m in tb.items():
            masks[k] = m.cpu().numpy() & masks["all"]
        mk = MT.Masks(masks)
        T_ = {k: torch.as_tensor(x, device=dev) for k, x in refs.items()}
        Vr = {k: torch.as_tensor(x, device=dev) for k, x in rvar.items()}
        rs = {k: MT.ref_stats(T_[k], Vr[k], mk) for k in ("total", "low", "high")}
        moms = {a: {q: MT.Moments((3,) + tuple(T_["total"].shape[-2:])) for q in ("total", "low", "high")} for a in arms.names}
        recs = []
        bsum = {}
        for r in range(reps):
            s = eval_seed(scene, v["index"], spp, r, car)
            comps = S.frame(cam, spp, s)
            outs, beta = arms.run(comps, spp, g4, S.g8, xf)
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
            for a, b in beta.items():
                acc = bsum.setdefault(a, {})
                for roi in ("all", "transport_boundary", "cls_smooth" if "cls_smooth" in mk.bool else "all"):
                    if roi in mk.bool:
                        mb = mk.bool[roi]
                        acc.setdefault(roi, []).append([float(b[i][mb].mean()) for i in range(b.shape[0])])
            recs.append(rec)
        dec = {a: {q: MT.decompose(moms[a][q], T_[q], Vr[q], mk) for q in ("total", "low", "high")} for a in arms.names}
        res = {"scene": scene, "car": car, "tag": tag, "cls": v["cls"], "state": v.get("state"), "spp": spp,
               "rois": {k: {"n": int(mk.n[i]), "ref2_total": float(rs["total"]["ref2"][i]), "var_ref_total": float(rs["total"]["var_ref"][i]),
                            "ref2_low": float(rs["low"]["ref2"][i]), "var_ref_low": float(rs["low"]["var_ref"][i]),
                            "ref2_high": float(rs["high"]["ref2"][i]), "var_ref_high": float(rs["high"]["var_ref"][i])}
                        for i, k in enumerate(mk.names)},
               "ref_meta": {k: meta[k] for k in ("blocks", "block_spp")}, "replicates": recs, "decomposition": dec,
               "beta": {a: {roi: np.mean(np.asarray(x), 0).tolist() for roi, x in acc.items()} for a, acc in bsum.items()},
               "arms": arms.names, "seconds": time.perf_counter() - t0}
        C.write(p, res)
        S.flush()
        log("ITEM", scene, tag, spp, round(time.perf_counter() - t0, 1))
    log("EVAL_COMPLETE", scene, len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--set", nargs="+", default=["dev"])
    ap.add_argument("--spp", nargs="+", type=int, default=[4])
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--car", default="CAR1", choices=("CAR1", "CAR2"))
    ap.add_argument("--out", default=os.environ.get("REP116_EVAL", "eval"))
    ap.add_argument("--anchors", action="store_true")
    a = ap.parse_args()
    main(a.scene, a.set, a.spp, a.reps, a.only, a.car, a.out, a.anchors)
