"""WL114 Stage B: material information and error diagnostics on the development views only (WL113's dev set).

Per dev view (T_ECRO reference 16 x 8,192 spp; 8 independent 4-spp frames from the dev seed family):
  (1) native error structure (R0 is unbiased): per disjoint class, the 4-spp variance of E1, E2 and HIGH from the
      references' per-sample variance (= block variance of the mean x blocks x 8,192 / 4), and its share of the image SSE;
  (2) fixed-operator information witness (normalized non-negative a-trous, 5 x 5 B-spline taps at steps 1 / 2 / 4 =
      29 x 29 support, applied separately to LOW and HIGH; weights depend on guides only):
        K_iso     no edge stopping;
        K_geo     shape id, normal^128, exp(-plane distance / 2 cm) (WL113's K_geo);
        K_geoalb  K_geo x [same centre reflectance] (the WL114 material descriptor's information, fixed use);
      per class: bias^2 and variance of LOW / TOTAL (bias / variance decomposition over the 8 frames, reference-debiased);
  (3) texture-edge visibility: on texture-boundary pixel pairs (same shape, different reflectance), the reference E1 step
      against the 4-spp noise standard deviation of the pair difference (SNR);
  (4) representation error: T_ECRO vs T_PHYSICAL (two 4,096-spp full-depth passes) per class (debiased by both variances).
No learned model, no reference ever enters an operator, no decision is taken here (descriptive input to the protocol).

python stageB_r114.py       -> OUT/stageB/<tag>.json, OUT/stageB/summary.json
"""
import json
import math
import time

import numpy as np
import torch

import common_r114 as C
import eval_r114 as EV
import metrics_r114 as MT
import views_r114 as VW

D = C.OUT / "stageB"
H5 = (1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)
REPS = 8
SPP = 4


def shift(x, dy, dx):
    """y[..., i, j] = x[..., i + dy, j + dx] (zero outside)."""
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    out[..., yd, xd] = x[..., ys, xs]
    return out


class Fixed:
    def __init__(self, aux, mode, dev="cuda"):
        sid = torch.as_tensor(aux["sid"], device=dev).float()
        n = torch.as_tensor(aux["normal"], device=dev).float()
        n = n / n.norm(dim=0, keepdim=True).clamp(min=1e-6)
        p = torch.as_tensor(aux["p"], device=dev).float().permute(2, 0, 1)
        alb = torch.as_tensor(aux["alb_c"], device=dev).float()
        H, W = sid.shape
        one = torch.ones(1, H, W, device=dev)
        self.W = []
        for lv in range(3):
            st = 2 ** lv
            ws = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    w = torch.full((H, W), H5[dy + 2] * H5[dx + 2], device=dev) * shift(one, dy * st, dx * st)[0]
                    if mode != "iso" and (dx or dy):
                        w = w * (shift(sid[None], dy * st, dx * st)[0] == sid).float()
                        nq, pq = shift(n, dy * st, dx * st), shift(p, dy * st, dx * st)
                        w = w * (n * nq).sum(0).clamp(min=0) ** 128
                        w = w * torch.exp(-((n * (pq - p)).sum(0).abs() / 0.02))
                        if mode == "geoalb":
                            w = w * ((shift(alb, dy * st, dx * st) - alb).abs().amax(0) < 1e-3).float()
                    ws.append(w)
            Wl = torch.stack(ws)
            self.W.append(Wl / Wl.sum(0, keepdim=True).clamp(min=1e-30))
        self.offs = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]

    def __call__(self, x):
        for lv, Wl in enumerate(self.W):
            st = 2 ** lv
            y = torch.zeros_like(x)
            for k, (dy, dx) in enumerate(self.offs):
                y += Wl[k] * shift(x, dy * st, dx * st)
            x = y
        return x


def main():
    import core113 as K
    import rt_r114 as R
    D.mkdir(parents=True, exist_ok=True)
    V = VW.load()
    cs = R.CarState("CAR1")
    summ = {}
    for tag, v in sorted(V.items(), key=lambda kv: kv[1]["index"]):
        if v["cls"] != "dev":
            continue
        t0 = time.perf_counter()
        tb, _ = cs.regenerate(v["g"], v["l"])
        ctx = R.Ctx114(v["g"])
        L = K.PT.Lights(v["l"])
        with np.load(C.OUT / "refs" / "CAR1" / f"{tag}.npz") as z:
            m, var, meta = z["mean"].astype(np.float64), z["var"].astype(np.float64), json.loads(str(z["meta"]))
        with np.load(C.OUT / "refs" / f"aux_{tag}.npz") as z:
            aux = {k: z[k] for k in z.files}
        nb = meta["blocks"]
        per_sample = var * nb * meta["block_spp"]          # per-sample variance of each quantity
        low_ref, tot_ref = m[0:3] + m[3:6], m[0:3] + m[3:6] + m[6:9]
        hist, cls = C.regions(aux, v["g"], low_ref, EV.EDGE_TAU)
        cmask = {"cls_" + k: x for k, x in cls.items()}
        cmask.update({k: hist[k] for k in ("primary", "texture_boundary", "silhouette", "material_boundary", "sss_interior")})
        cmask["all"] = aux["valid_frac"] > 0
        mk = MT.Masks(cmask)
        res = {"tag": tag, "ref_blocks": nb, "n_pix": {k: int(mk.n[i]) for i, k in enumerate(mk.names)}}
        # (1) native variance structure at 4 spp
        v4 = per_sample / SPP
        q = {"e1": v4[0:3], "e2": v4[3:6], "high": v4[6:9], "low": v4[9:12], "total": v4[12:15]}
        tot_sse = float(v4[12:15][:, cmask["all"]].sum())
        res["r0_variance_sse_share"] = {k: {c: float(q[c][:, msk].sum()) / tot_sse for c in q} for k, msk in cmask.items()}
        res["r0_rel_rmse_4spp"] = float(np.sqrt(v4[12:15][:, cmask["all"]].mean() / (tot_ref[:, cmask["all"]] ** 2).mean()))
        # (2) fixed-operator witness
        T = {"low": torch.as_tensor(low_ref, device="cuda"), "high": torch.as_tensor(m[6:9], device="cuda"),
             "total": torch.as_tensor(tot_ref, device="cuda")}
        Vr = {"low": torch.as_tensor(var[9:12], device="cuda"), "high": torch.as_tensor(var[6:9], device="cuda"),
              "total": torch.as_tensor(var[12:15], device="cuda")}
        ops = {k: Fixed(aux, k) for k in ("iso", "geo", "geoalb")}
        moms = {o: {qq: MT.Moments((3, C.RES, C.RES)) for qq in ("low", "high", "total")} for o in ["R0"] + list(ops)}
        for r in range(REPS):
            comps = torch.as_tensor(ctx.frame9(L, v["cam"], SPP, C.seed("dev", v["index"] // 10, (v["index"] % 10) * 10, r),
                                               tb["rep"]), dtype=torch.float32, device="cuda")
            lo, hi = comps[0:3] + comps[3:6], comps[6:9]
            for o in moms:
                a, b = (lo, hi) if o == "R0" else (ops[o](lo), ops[o](hi))
                moms[o]["low"].add(a)
                moms[o]["high"].add(b)
                moms[o]["total"].add(a + b)
        res["fixed"] = {o: {qq: MT.decompose(moms[o][qq], T[qq], Vr[qq], mk) for qq in ("low", "high", "total")} for o in moms}
        # (3) texture-edge visibility (E1 step vs 4-spp noise of the pair difference)
        alb, sid = aux["alb_c"], aux["sid"]
        pure = aux["cover"].max(0) >= 1.0
        e1, ve1 = np.tensordot(C.LUMA, m[0:3], 1), np.tensordot(C.LUMA ** 2, v4[0:3], 1)
        snr = []
        for ax in (0, 1):
            a_ = (slice(None, -1), slice(None)) if ax == 0 else (slice(None), slice(None, -1))
            b_ = (slice(1, None), slice(None)) if ax == 0 else (slice(None), slice(1, None))
            ok = pure[a_] & pure[b_] & (sid[a_] == sid[b_]) & (sid[a_] != 6) & (np.abs(alb[0][a_] - alb[0][b_]) > 1e-3)
            step = np.abs(e1[a_] - e1[b_])[ok]
            sd = np.sqrt(ve1[a_][ok] + ve1[b_][ok])
            snr.append(step / np.maximum(sd, 1e-30))
        snr = np.concatenate(snr) if snr else np.zeros(0)
        res["texture_edge_pairs"] = int(snr.size)
        res["texture_edge_snr_4spp"] = {"median": float(np.median(snr)) if snr.size else None,
                                        "p10": float(np.percentile(snr, 10)) if snr.size else None,
                                        "frac_below_1": float((snr < 1).mean()) if snr.size else None}
        # (4) representation error vs T_PHYSICAL
        ph = EV.load_phys(tag)
        if ph is not None:
            pm, pv = ph
            d2 = ((tot_ref - pm) ** 2)
            res["repr_error_vs_phys"] = {k: {"mse_debiased": float(d2[:, msk].mean() - var[12:15][:, msk].mean() - pv[:, msk].mean()),
                                              "ref2": float((pm[:, msk] ** 2).mean()),
                                              "rel_signed_lum_bias": float((np.tensordot(C.LUMA, tot_ref - pm, 1)[msk]).mean() /
                                                                           np.tensordot(C.LUMA, pm, 1)[msk].mean()),
                                              "sse_share": float(d2[:, msk].sum() / d2[:, cmask["all"]].sum())}
                                         for k, msk in cmask.items() if msk.any()}
        C.write(D / f"{tag}.json", res)
        summ[tag] = {"seconds": time.perf_counter() - t0}
        print("STAGEB", tag, round(time.perf_counter() - t0, 1), flush=True)
        K.dr.flush_malloc_cache()
    C.write(D / "summary.json", summ)
    digest()


def digest():
    """Medians over the dev views of the descriptive Stage B quantities (input to the Worklog; decides nothing)."""
    rows = [C.read(p) for p in sorted(D.glob("*.json")) if p.stem not in ("summary", "digest")]
    out = {"views": [r["tag"] for r in rows]}
    med = lambda xs: float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None
    cls = [k for k in rows[0]["r0_variance_sse_share"] if k.startswith("cls_")] if rows else []
    out["r0_rel_rmse_4spp"] = med([r["r0_rel_rmse_4spp"] for r in rows])
    out["r0_variance_share_by_component_all"] = {c: med([r["r0_variance_sse_share"]["all"][c] for r in rows]) for c in ("e1", "e2", "high")}
    out["r0_variance_share_by_class"] = {k: med([r["r0_variance_sse_share"][k]["total"] for r in rows if k in r["r0_variance_sse_share"]]) for k in cls}
    out["texture_edge_snr_median"] = med([r["texture_edge_snr_4spp"]["median"] for r in rows])
    out["texture_edge_pairs"] = [r["texture_edge_pairs"] for r in rows]
    fx = {}
    for o in ("R0", "iso", "geo", "geoalb"):
        fx[o] = {}
        for roi in ("all", "texture_boundary", "cls_texture_boundary", "cls_smooth", "cls_geom_silhouette", "cls_sss_interior"):
            b2 = [r["fixed"][o]["low"].get(roi, {}).get("bias2") for r in rows]
            vv = [r["fixed"][o]["low"].get(roi, {}).get("var") for r in rows]
            r2 = [r["fixed"][o]["low"].get(roi, {}).get("ref2") for r in rows]
            fx[o][roi] = {"low_rel_bias2_median": med([b / q if (b is not None and q) else None for b, q in zip(b2, r2)]),
                          "low_rel_var_median": med([v / q if (v is not None and q) else None for v, q in zip(vv, r2)])}
    out["fixed_operator_low"] = fx
    ph = [r["repr_error_vs_phys"] for r in rows if "repr_error_vs_phys" in r]
    if ph:
        out["repr_error_vs_phys"] = {k: {"rel_rmse_median": med([math.sqrt(max(p[k]["mse_debiased"], 0) / p[k]["ref2"]) for p in ph if k in p]),
                                         "signed_lum_bias_median": med([p[k]["rel_signed_lum_bias"] for p in ph if k in p]),
                                         "sse_share_median": med([p[k]["sse_share"] for p in ph if k in p])}
                                     for k in ph[0]}
    C.write(D / "digest.json", out)
    print("STAGEB_DIGEST", json.dumps(out)[:2000], flush=True)


if __name__ == "__main__":
    main()
