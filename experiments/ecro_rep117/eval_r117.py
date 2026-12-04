"""WL117 quality evaluation on the CURRENT runtime (cold frames; no history, no C1). Item format = WL116's eval items (eval_r116), so the
WL115 / WL116 analysis functions apply unchanged.

Observations, guides and descriptor fields come from the integrated pipeline's current-runtime adapters (rtsss_r117 / rtlr3_r117):
native frozen frame (one launch, the WL116 launch-seed rule), frozen guide / descriptor program (camera as input), WL116A fused fields.
Arms (all on the same frame per replicate): R0 (native), U_r<k> (WL115), G / T / D_r<k> (WL116 checkpoints, WL116A fused operator,
eager run_x = GraphX bitwise), anchors R3C_r<k> (SSS, WL114) / R3U_r<k> (LR3, WL115) with 8 x 8 guides of the current runtime.
  --mode replay   WL116's eval seeds (paired with WL116's stored items: equality / difference per replicate)
  --mode fresh    WL117 'eval' seeds (independent observations for the current-runtime utility claims)
  --mode dev      WL117 'dev' seeds (smoke runs before the protocol freeze; never evidence)
References (--refs; defaults below follow protocol rep117.json 'references'):
  SSS  hist     WL116 / WL115 / WL114 T_ECRO references, reused under the frozen reuse rule (same checkpoint / depth / state / camera;
                same-seed native frames agree to float tolerance; independent-block identity check refs_r117 --scene sss)
       current  refs_r117 --scene sss --regen (frozen fallback when the reuse rule fails)
  LR3  current  current-runtime T_ECRO_current of refs_r117 (fresh mode)
       hist     WL116's LR3 references (replay mode: metrics comparable with WL116's stored items)
python eval_r117.py --scene sss|lr3 --mode replay|fresh --set sealed116 [edited] --spp 4 ... [--reps 8] [--refs hist|current]
"""
import argparse
import json
import os
import time

import numpy as np

import common_r117 as C

GRAD_ROIS = ("silhouette", "material_boundary", "texture_boundary", "key_only_boundary", "transport_boundary")
EDGE_TAU, SHADOW_FRAC = 0.5, 0.05
SPP_ALL = (1, 2, 3, 4, 6, 8, 12, 16)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fresh_seed(scene, idx, spp, rep, family="eval"):
    return C.seed(family, (idx // 100) + (5 if scene == "lr3" else 0), idx % 100, SPP_ALL.index(spp) * 50 + rep)


def rgbs(d, name):
    import torch
    return torch.stack([d[f"{name}{c}"] for c in range(3)], 1)


def bijective(a, b):
    """equal up to a relabeling of the ids (the LR3 shape registry ids differ between Mitsuba versions)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    m = {}
    for x, y in zip(*np.unique(np.stack([a, b], 1), axis=0).T):
        if m.setdefault(x, y) != y:
            return False
    return len(set(m.values())) == len(m)


class SSSCur:
    def __init__(self, refs="hist"):
        self.refs = refs
        import rtsss_r117 as S
        import views_r116 as VW
        self.S = S
        self.V = VW.load("sss")
        self.rt = S.Runtime("CAR1")
        self.cur = None

    def prepare(self, tag):
        import common_r114 as C4
        v = self.V[tag]
        if self.cur != v["state"]:
            self.rt.set_state(v["g"], v["l"])
            self.cur = v["state"]
        st = self.rt.state
        cam = v["cam"]
        base = C.C6A.OUT115 if v["cls"] == "sealed115" else C.C6A.C6.OUT114
        if (C.C6A.OUT116 / "refs" / "CAR1" / f"{tag}.npz").exists():
            base = C.C6A.OUT116
        rbase = C.OUT if self.refs == "current" else base          # 'current' = refs_r117 --regen (frozen fallback)
        with np.load(rbase / "refs" / "CAR1" / f"{tag}.npz") as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and meta["state"] == v["state"], "reference camera / state identity"
        with np.load(base / "refs" / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        rep = st.rep_dict()
        ax = st.rep.ctx.guide_pass(cam, 8, material=True, ids=True, rep=rep)
        assert bool(np.array_equal(ax["sid"].cpu().numpy(), aux["sid"]) and np.array_equal(ax["valid_frac"].cpu().numpy(), aux["valid_frac"])), "camera identity"
        gU = self.rt.guides(cam, ())
        gG = self.rt.guides(cam, ("edir",))
        gT = self.rt.guides(cam, ("edir", "R1"))
        gD = self.rt.guides(cam, ("edir", "R1"), corrupt=True)
        self.g8 = st.rep.ctx.guide_pass(cam, 8, material=False)
        dsc = st.rep.ctx.desc_pass(cam, 4, {"R1": rep}, st.light, addr_rep=rep)
        hist, cls = C4.regions(aux, v["g"], ref_mean[0:3] + ref_mean[3:6], EDGE_TAU)
        return v, cam, ref_mean, ref_var, meta, aux, (gU, gG, gT, gD), dsc, hist, cls

    def frame(self, cam, spp, s):
        return self.rt.frame(cam, spp, C.launch_seed_splitmix(s, 0))

    def flush(self):
        self.S.dr.flush_malloc_cache()


class LR3Cur:
    def __init__(self, refs="current"):
        import rtlr3_r117 as L3
        import views_r116 as VW
        import lr3_r115 as A
        import types
        self.L3, self.A = L3, A
        self.V = VW.load("lr3")
        self.res = (640, 360)
        self.rt = L3.Runtime(self.res)
        self.refs = refs
        self.shim = types.SimpleNamespace(scene=self.rt.lr.scene, ctx=self.rt.lr.ctx, shape_key=lambda si: A.LR3.shape_key(None, si))

    def prepare(self, tag):
        import eval_lr3_r115 as EL
        import stageB_lr3_r116 as BL
        v = self.V[tag]
        cam = v["cam"]
        sens = self.rt.sensor(cam)
        rd_h = C.C6A.OUT116 / "lr3" / "refs"
        rd = (C.OUT / "lr3" / "refs") if self.refs == "current" else rd_h
        with np.load(rd / f"{tag}.npz") as z:
            ref_mean, ref_var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        assert meta["cam"] == cam and list(meta["res"]) == list(self.res), "reference camera / resolution identity"
        with np.load(rd_h / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        gi = self.A.LR3.guide_pass(self.shim, cam, self.res, 8, material=True, scf=False, ids=True, sens=sens)
        assert np.array_equal(gi["valid_frac"].cpu().numpy(), aux["valid_frac"]) and bijective(gi["sid"].cpu().numpy(), aux["sid"]), "camera identity"
        gU = self.rt.guides(cam, ())
        gG = self.rt.guides(cam, ("edir",))
        gT = self.rt.guides(cam, ("edir", "R1"))
        gD = self.rt.guides(cam, ("edir", "R1"), corrupt=True)
        self.g8 = self.A.LR3.guide_pass(self.shim, cam, self.res, 8, material=False, scf=True, sens=sens)
        dsc = BL.desc_pass_lr3(self.shim, cam, self.res, 4, {"R1": self.rt.lr.Bd}, sens)
        hist, cls = EL.lr3_regions(aux, ref_mean[0:3] + ref_mean[3:6])
        return v, cam, ref_mean, ref_var, meta, aux, (gU, gG, gT, gD), dsc, hist, cls

    def frame(self, cam, spp, s):
        return self.rt.frame(cam, spp, C.launch_seed_splitmix(s, 0))

    def flush(self):
        self.L3.dr.flush_malloc_cache()


class Arms:
    def __init__(self, scene):
        import torch
        import recon_r114 as RP
        import recon_r115 as RU
        import recon_r116 as R6
        self.RP, self.RU, self.R6 = RP, RU, R6
        self.u, self.t, self.anc = {}, {}, {}
        sfx = "" if scene == "sss" else "_LR3"
        for k in range(6):
            self.u[f"U_r{k}"] = RU.load_am(C.C6A.MODELS115 / f"U{sfx}_r{k}.pt")
            for a in ("G", "T", "D"):
                self.t[f"{a}{sfx}_r{k}"] = (a, R6.load_t(C.C6A.MODELS116 / f"{a}{sfx}_r{k}.pt"))
            if scene == "sss":
                self.anc[f"R3C_r{k}"] = RP.load_r3(C.C6A.C6.MODELS114 / f"R3C_r{k}.pt")
            else:
                m_ = RU.r3_model().cuda()
                m_.load_state_dict(torch.load(C.C6A.MODELS115 / f"R3U_LR3_r{k}.pt", map_location="cuda"))
                self.anc[f"R3U_r{k}"] = m_.eval()
        self.scene = scene
        self.names = ["R0"] + sorted(self.anc) + sorted(self.u) + sorted(self.t)

    def run(self, comps, spp, gs, g8):
        import recon_r116a as RX
        gU, gG, gT, gD = gs
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        out = {"R0": (low, high)}
        beta = {}
        for k, m_ in self.anc.items():
            out[k] = self.RP.run_r3(m_, comps, spp, g8) if self.scene == "sss" else self.RU.run_r3u(m_, comps, spp, g8)
        for k, net in self.u.items():
            out[k] = self.RU.run_u(net, low, high, spp, gU, fused=True)
        for k, (a, net) in self.t.items():
            g = {"G": gG, "T": gT, "D": gD}[a]                   # the pipeline's guide sets (pipe_r117.XN)
            lo, hi, b, _ = RX.run_x(net, low, high, spp, g, g["x"], return_beta=True)
            out[k] = (lo, hi)
            beta[k] = b
        return out, beta


def main(scene, mode, sets, spps, reps, only, refs, outname):
    import torch
    import eval_r115 as E5
    import eval_r116 as EV
    import metrics_r114 as MT
    import roi_r116 as RO
    S = SSSCur(refs) if scene == "sss" else LR3Cur(refs)
    arms = Arms(scene)
    log("ARMS", arms.names)
    items = [(t, s) for t, v in sorted(S.V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] in sets and (not only or t in only) for s in spps]
    d = C.OUT / outname / ("CAR1" if scene == "sss" else "lr3")
    d.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    for tag, spp in items:
        p = d / f"{tag}_spp{spp}.json"
        if p.exists():
            continue
        t0 = time.perf_counter()
        v, cam, ref_mean, ref_var, meta, aux, gs, dsc, hist, cls = S.prepare(tag)
        refs_ = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9], "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]}
        rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15]}
        gp = RO.guide_planes(dsc["key"], rgbs(dsc, "rho"), dsc["ok"], gs[0]["normal"], gs[0]["depth"], C.C6A.LUMA)
        Td = {k: torch.as_tensor(x, dtype=torch.float32, device=dev) for k, x in refs_.items()}
        tb = RO.tb_masks(torch.as_tensor(ref_mean[3:6] + ref_mean[6:9], dtype=torch.float32, device=dev), Td["high"], Td["low"], gp, C.C6A.LUMA)
        masks = dict(hist)
        masks.update(E5.wl115_rois(aux))
        masks["all"] = aux["valid_frac"] > 0
        lum_e1, lum_t = np.tensordot(C.C6A.LUMA, refs_["e1"], 1), np.tensordot(C.C6A.LUMA, refs_["total"], 1)
        masks["shadow"] = masks["all"] & (lum_e1 <= SHADOW_FRAC * lum_t)
        for k, m in cls.items():
            masks["cls_" + k] = m
        for k, m in tb.items():
            masks[k] = m.cpu().numpy() & masks["all"]
        mk = MT.Masks(masks)
        T_ = {k: torch.as_tensor(x, device=dev) for k, x in refs_.items()}
        Vr = {k: torch.as_tensor(x, device=dev) for k, x in rvar.items()}
        rs = {k: MT.ref_stats(T_[k], Vr[k], mk) for k in ("total", "low", "high")}
        moms = {a: {q: MT.Moments((3,) + tuple(T_["total"].shape[-2:])) for q in ("total", "low", "high")} for a in arms.names}
        recs = []
        bsum = {}
        for r in range(reps):
            s = EV.eval_seed(scene, v["index"], spp, r, "CAR1") if mode == "replay" else fresh_seed(scene, v["index"], spp, r, "dev" if mode == "dev" else "eval")
            comps = S.frame(cam, spp, s).clone()
            outs, beta = arms.run(comps, spp, gs, S.g8)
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
                for roi in ("all", "transport_boundary"):
                    if roi in mk.bool:
                        mb = mk.bool[roi]
                        acc.setdefault(roi, []).append([float(b[i][mb].mean()) for i in range(b.shape[0])])
            recs.append(rec)
        dec = {a: {q: MT.decompose(moms[a][q], T_[q], Vr[q], mk) for q in ("total", "low", "high")} for a in arms.names}
        res = {"scene": scene, "car": "CAR1", "tag": tag, "cls": v["cls"], "state": v.get("state"), "spp": spp, "mode": mode,
               "runtime": "current", "refs": refs,
               "rois": {k: {"n": int(mk.n[i]), "ref2_total": float(rs["total"]["ref2"][i]), "var_ref_total": float(rs["total"]["var_ref"][i]),
                            "ref2_low": float(rs["low"]["ref2"][i]), "var_ref_low": float(rs["low"]["var_ref"][i]),
                            "ref2_high": float(rs["high"]["ref2"][i]), "var_ref_high": float(rs["high"]["var_ref"][i])}
                        for i, k in enumerate(mk.names)},
               "ref_meta": {k: meta.get(k) for k in ("blocks", "block_spp")}, "replicates": recs, "decomposition": dec,
               "beta": {a: {roi: np.mean(np.asarray(x), 0).tolist() for roi, x in acc.items()} for a, acc in bsum.items()},
               "arms": arms.names, "seconds": time.perf_counter() - t0}
        C.C6A.write(p, res)
        S.flush()
        log("ITEM", scene, mode, tag, spp, round(time.perf_counter() - t0, 1))
    log("EVAL117_COMPLETE", scene, mode, len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--mode", required=True, choices=("replay", "fresh", "dev"))
    ap.add_argument("--set", nargs="+", default=["sealed116"])
    ap.add_argument("--spp", nargs="+", type=int, default=[4])
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--refs", default=None, choices=("current", "hist"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    refs = a.refs or ("hist" if a.mode == "replay" else ("hist" if a.scene == "sss" else "current"))
    main(a.scene, a.mode, a.set, a.spp, a.reps, a.only, refs, a.out or f"eval_{a.mode}")
    os._exit(0)
