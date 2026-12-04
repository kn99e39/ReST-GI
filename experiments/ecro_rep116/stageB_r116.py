"""WL116 Stage B (development only): boundary-discrimination diagnostics of candidate transport information on the controlled
fixture (CAR1, the 11 WL114 / WL115 development views; never a decision view).

For every pixel p and every tap q of the actual CT-AK support (dilations 1 / 2 / 4, 5 x 5 taps each, reflect map), the
reference-defined incompatibility of the expected radiance, Delta_c(p, q) = |log((T_c(p) + eps_c) / (T_c(q) + eps_c))| on
luminance, c in {total, low, high, e2h = E2 + HIGH, e1}, is compared with the relation each descriptor X implies,
|mu_X(p) - mu_X(q)| (mu, sigma: mean / std over the pixel's hit sub-samples of log(lum X + eps_X)). Descriptors (desc_r116):
  R1     ECRO-CAR readout at the primary vertex toward the camera (learned events >= 2) - ECRO-native candidate
  R1rho  R1 / lam_0 of the patch material (learned incident-transport response, material removed) - ECRO-native candidate
  R1D    R1 through within-shape patch-deranged tables (core113.corrupt_car) - semantic control
  edir   BSDF-free direct irradiance with shadow rays (generic renderer information) - generic candidate
  rho    material reflectance (already a U input) - reference relation
Strata: 'all' pairs with both pixels hit; 'S0' = pairs the existing guides call compatible (SCF pair affinity >= 0.95,
|Delta log rho| < 0.05, normal dot >= 0.98, relative depth change < 0.03); WL114 disjoint classes of p (within S0);
'seam_cell' / 'seam_bin' / 'same_cell' (within S0): CAR cell / direction-bin address changes between p and q.
Outputs (OUT/stageB/sss_<tag>.npz): score histograms per (descriptor, component, threshold, stratum) for exact AUCs, sampled
pair features for the incremental (held-out view) logistic analysis, U_r0 first-pass kernel leakage onto truly incompatible
taps and the share of it each descriptor would flag, U_r0 error per class, and maps for figures.
References: WL114 T_ECRO of the development views (OUT114/refs, read-only). Noisy frames: 'stageB' seed family.

python stageB_r116.py [--only TAG ...]          then   python stageB_r116.py --aggregate
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as Fn

import common_r116 as C
import common_r114 as C4

DESCS = ("R1", "R1rho", "R1D", "edir", "rho")
COMPS = ("total", "low", "high", "e2h", "e1")
TAUS = (0.05, 0.1, 0.2)
NBIN, SMAX = 800, 4.0
DIL = (1, 2, 4)
REPS = 8
SPP = 4
NSAMP = 4000                     # sampled pairs per (view, offset) for the logistic analysis
FLAG = (0.05, 0.1, 0.2)          # descriptor flag thresholds for the leakage analysis
CLASSES = C4.DISJOINT


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lum(x):                       # (..., 3, H, W) -> (..., H, W)
    w = torch.as_tensor(C.LUMA, dtype=x.dtype, device=x.device).view(*([1] * (x.dim() - 3)), 3, 1, 1)
    return (x * w).sum(-3)


def taps():
    out = []
    for d in DIL:
        for i in range(-2, 3):
            for j in range(-2, 3):
                if i or j:
                    out.append((d, i * d, j * d))
    return out


def shift(x, dy, dx, r=8):
    """value at q = reflect(p + (dy, dx)) for (..., H, W)."""
    sh = x.shape
    y = Fn.pad(x.reshape(-1, 1, *sh[-2:]).float(), (r, r, r, r), mode="reflect")
    H, W = sh[-2:]
    return y[:, :, r + dy:r + dy + H, r + dx:r + dx + W].reshape(sh)


def stats_log(z, w, eps):
    """z (m,H,W) >= 0, w (m,H,W) weights -> mu, sigma of log(z + eps) over weighted sub-samples."""
    lz = torch.log(z + eps)
    n = w.sum(0)
    mu = (lz * w).sum(0) / n.clamp(min=1)
    var = (((lz - mu) ** 2) * w).sum(0) / n.clamp(min=1)
    return mu, var.clamp(min=0).sqrt(), n


class Hist:
    """Binned positive / negative score histograms, accumulated on the device (one host transfer per view)."""

    def __init__(self):
        self.h = {}

    def add(self, key, score, label):
        b = (score.clamp(0, SMAX - 1e-6) * (NBIN / SMAX)).long() + NBIN * label.long()
        c = torch.bincount(b, minlength=2 * NBIN).double()
        if key in self.h:
            self.h[key] += c
        else:
            self.h[key] = c

    def host(self):
        return {k: (v[NBIN:].cpu().numpy(), v[:NBIN].cpu().numpy()) for k, v in self.h.items()}


def auc(pos, neg):
    """AUC of score (higher = incompatible) from binned positives / negatives (ties within a bin count 1/2)."""
    P, N = pos.sum(), neg.sum()
    if P < 1 or N < 1:
        return None
    cn = np.cumsum(neg) - neg
    return float(((pos * (cn + 0.5 * neg)).sum()) / (P * N))


def prep_sss(tag, V, cs):
    """Controlled-fixture inputs of the shared diagnostic (diag)."""
    import core113 as K
    import desc_r116 as D
    v = V[tag]
    t0 = time.perf_counter()
    tb, _ = cs.regenerate(v["g"], v["l"])
    ctx = D.Ctx116(v["g"])
    tbD = K.corrupt_car(tb, np.asarray(ctx.G.PSID), C.CORRUPT_SEED)
    L = K.PT.Lights(v["l"])
    cam = v["cam"]
    with np.load(C.OUT114 / "refs" / "CAR1" / f"{tag}.npz") as z:
        ref_mean, meta = z["mean"].astype(np.float64), json.loads(str(z["meta"]))
    assert meta["cam"] == cam and meta["state"] == v["state"], "reference camera / state identity"
    with np.load(C.OUT114 / "refs" / f"aux_{tag}.npz") as z:
        aux = {k: z[k] for k in z.files}
    dev = "cuda"
    Tm = torch.as_tensor(ref_mean, dtype=torch.float32, device=dev)
    Tc = {"e1": Tm[0:3], "low": Tm[0:3] + Tm[3:6], "high": Tm[6:9], "e2h": Tm[3:6] + Tm[6:9], "total": Tm[0:3] + Tm[3:6] + Tm[6:9]}
    Tl = {c: lum(x) for c, x in Tc.items()}
    eps_c = {c: 1e-2 * float(Tl["total"][Tl["total"] > 0].mean()) for c in COMPS}
    LT = {c: torch.log(Tl[c].clamp(min=0) + eps_c[c]) for c in COMPS}
    hist, cls = C4.regions(aux, v["g"], (Tc["low"]).cpu().numpy(), 0.5)
    clsm = {k: torch.as_tensor(m_, device=dev) for k, m_ in cls.items()}
    # ---------------------------------------------------------------- guides and descriptors
    g4 = ctx.guide_pass_u(cam, 4, material=True, scf=True, fused=True)
    dsc = ctx.desc_pass(cam, 4, {"R1": tb["rep"], "R1D": tbD["rep"]}, L, addr_rep=tb["rep"])
    front = dsc["front"]
    okw = dsc["ok"]
    m = front.shape[0]
    rho_l = lum(D.rgb(dsc, "rho"))
    X = {"R1": (lum(D.rgb(dsc, "R1")), front), "R1D": (lum(D.rgb(dsc, "R1D")), front),
         "R1rho": (lum(D.rgb(dsc, "R1")) / rho_l.clamp(min=1e-4), front), "edir": (lum(D.rgb(dsc, "edir")), okw),
         "rho": (rho_l, okw)}
    S = {}
    for k, (z, w) in X.items():
        pos = z[w > 0]
        eps = 1e-3 * float(pos[pos > 0].median()) if (pos > 0).any() else 1e-6
        S[k] = stats_log(z, w, eps)
    vfr = okw.mean(0)
    keys = dsc["key"]
    ukeys = [int(k) for k in torch.unique(keys) if int(k) >= 0]
    cov = torch.stack([(keys == k).float().mean(0) for k in ukeys])           # (K, H, W) c_p(k)
    nrm = g4["normal"]
    dep = g4["depth"]
    c0 = 2 * 4 + 2                                                            # centre sub-sample of the 4 x 4 lattice
    cell_c = dsc["cell"][c0]                                                  # the pixel's representative storage addresses
    bin_c = dsc["bin"][c0]
    # ---------------------------------------------------------------- noisy frames and U
    lowh = []
    for r in range(REPS):
        s = C.seed("stageB", v["index"] // 100, v["index"] % 100, r)
        comps = torch.as_tensor(ctx.frame9(L, cam, SPP, s, tb["rep"]), dtype=torch.float32, device=dev)
        lowh.append((comps[0:3] + comps[3:6], comps[6:9]))
    return {"tag": tag, "state": v["state"], "index": v["index"], "Tc": Tc, "clsm": clsm, "S": S, "vfr": vfr, "cov": cov,
            "nrm": nrm, "dep": dep, "cell_c": cell_c, "bin_c": bin_c, "lowh": lowh, "g4": g4,
            "valid": torch.as_tensor(aux["valid_frac"] > 0, device=dev), "t0": t0}


def diag(scene, inp, models, out_dir):
    """Shared pair diagnostic (SSS and LR3). inp: prep_sss / stageB_lr3_r116.prep_lr3 output; models: {name: U net}."""
    import recon_r111 as RC
    import recon_r115 as RU
    dev = "cuda"
    tag, Tc, clsm, S, vfr, cov = inp["tag"], inp["Tc"], inp["clsm"], inp["S"], inp["vfr"], inp["cov"]
    nrm, dep, cell_c, bin_c, lowh, g4, t0 = inp["nrm"], inp["dep"], inp["cell_c"], inp["bin_c"], inp["lowh"], inp["g4"], inp["t0"]
    Tl = {c: lum(x) for c, x in Tc.items()}
    eps_c = {c: 1e-2 * float(Tl["total"][Tl["total"] > 0].mean()) for c in COMPS}
    LT = {c: torch.log(Tl[c].clamp(min=0) + eps_c[c]) for c in COMPS}
    outs = {k: [RU.run_u(net, lo, hi, SPP, g4, fused=True) for lo, hi in lowh] for k, net in models.items()}
    # U_r0 kernels of replicate 0 (the actual adaptive kernels)
    net0 = models[sorted(models)[0]]
    lo0, hi0 = lowh[0]
    H, W = lo0.shape[-2:]
    ess = torch.full((1, 1, H, W), float(SPP), device=dev)
    dd = RU.desc_m(g4["alb"][None], g4["alb_std"][None, None])
    xin = RU.features_u(lo0[None], hi0[None], g4["scf"][None], g4["normal"][None], g4["depth"][None, None], ess, dd)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = net0(xin.contiguous(memory_format=torch.channels_last))
    Lg = RC.split_logits(logits.float())
    kern = {(p, c): torch.softmax(Lg[p][c][0], 0) for p in range(3) for c in range(2)}      # (25, H, W)
    # ---------------------------------------------------------------- pair diagnostics
    hs = Hist()
    samp = []
    leak = {}
    nlo = torch.log(lum(lo0).clamp(min=0) + eps_c["low"])
    nhi = torch.log(lum(hi0).clamp(min=0) + eps_c["high"])
    lrho = S["rho"][0]
    gen = torch.Generator(device=dev).manual_seed(C.seed("stageB", 5 + inp["index"] // 100 + (2 if scene == "lr3" else 0), inp["index"] % 100, 0))
    for ti, (d, dy, dx) in enumerate(taps()):
        tap_index = (dy // d + 2) * 5 + (dx // d + 2)
        pidx = DIL.index(d)
        hitq = shift(vfr, dy, dx) > 0
        both = (vfr > 0) & hitq
        A_S = (cov * shift(cov, dy, dx)).sum(0)
        drho = (lrho - shift(lrho, dy, dx)).abs()
        ndot = (nrm * shift(nrm, dy, dx)).sum(0)
        rdep = (dep - shift(dep, dy, dx)).abs() / dep.clamp(min=1e-3)
        s0 = both & (A_S >= 0.95) & (drho < 0.05) & (ndot >= 0.98) & (rdep < 0.03)
        dtrue = {c: (LT[c] - shift(LT[c], dy, dx)).abs() for c in COMPS}
        dX = {k: (S[k][0] - shift(S[k][0], dy, dx)).abs() for k in DESCS}
        sigX = {k: S[k][1] + shift(S[k][1], dy, dx) for k in DESCS}
        seam_cell = s0 & (cell_c != shift(cell_c.float(), dy, dx).long()) if cell_c is not None else s0 & False
        seam_bin = s0 & (bin_c != shift(bin_c.float(), dy, dx).long())
        same_cell = s0 & ~seam_cell
        strata = {"all": both, "S0": s0, "seam_cell": seam_cell, "seam_bin": seam_bin, "same_cell": same_cell}
        for k_, mk in clsm.items():
            strata[f"S0|{k_}"] = s0 & mk
        for st, mk in strata.items():
            if not bool(mk.any()):
                continue
            for c in COMPS:
                for tau in TAUS:
                    lab = dtrue[c][mk] > tau
                    for k in DESCS:
                        hs.add((k, c, tau, st, d), dX[k][mk], lab)
        # sampled pair features (held-out logistic analysis)
        idx = torch.nonzero(both.flatten()).flatten()
        if idx.numel():
            sel = idx[torch.randint(0, idx.numel(), (min(NSAMP, idx.numel()),), generator=gen, device=dev)]
            f = {"d": torch.full_like(sel, d).float(), "A_S": A_S.flatten()[sel], "drho": drho.flatten()[sel],
                 "ndot": ndot.flatten()[sel], "rdep": rdep.flatten()[sel], "s0": s0.flatten()[sel].float(),
                 "dnlo": (nlo - shift(nlo, dy, dx)).abs().flatten()[sel], "dnhi": (nhi - shift(nhi, dy, dx)).abs().flatten()[sel],
                 "v": (vfr * shift(vfr, dy, dx)).flatten()[sel]}
            for k in DESCS:
                f[f"d_{k}"] = dX[k].flatten()[sel]
                f[f"s_{k}"] = sigX[k].flatten()[sel]
            for c in COMPS:
                f[f"t_{c}"] = dtrue[c].flatten()[sel]
            for k_, mk in clsm.items():
                f[f"c_{k_}"] = mk.flatten()[sel].float()
            samp.append({k: x.cpu().numpy().astype(np.float32) for k, x in f.items()})
        # U_r0 kernel leakage (pass of this dilation; LOW kernel against Delta_low, HIGH kernel against Delta_high)
        for ci, c in enumerate(("low", "high")):
            w = kern[(pidx, ci)][tap_index]
            bad = (dtrue[c] > 0.1) & both
            good = (dtrue[c] < 0.02) & both
            for st in ("all",) + tuple(f"cls|{k_}" for k_ in clsm):
                mk = both if st == "all" else (both & clsm[st[4:]])
                key = (d, c, st)
                acc = leak.setdefault(key, {"w": 0.0, "wbad": 0.0, **{f"flag|{k}|{th}": 0.0 for k in DESCS for th in FLAG},
                                            **{f"false|{k}|{th}": 0.0 for k in DESCS for th in FLAG}, "wgood": 0.0})
                acc["w"] += float((w * mk).sum())
                acc["wbad"] += float((w * (bad & mk)).sum())
                acc["wgood"] += float((w * (good & mk)).sum())
                for k in DESCS:
                    for th in FLAG:
                        fl = dX[k] > th
                        acc[f"flag|{k}|{th}"] += float((w * (bad & mk & fl)).sum())
                        acc[f"false|{k}|{th}"] += float((w * (good & mk & fl)).sum())
    # ---------------------------------------------------------------- U error per class (TOTAL / LOW / HIGH; realization mean)
    err = {}
    for kname, lst in outs.items():
        for q, idx_ in (("total", None), ("low", 0), ("high", 1)):
            ys = torch.stack([(a + b) if idx_ is None else (a if idx_ == 0 else b) for a, b in lst])     # (R,3,H,W)
            T_ = Tc["total"] if q == "total" else Tc[q]
            mean = ys.mean(0)
            var = ys.var(0, unbiased=True) / REPS
            b2 = (lum(mean) - lum(T_)) ** 2 - lum(var.clamp(min=0)) * 0          # luminance bias^2 (replicate-mean, uncorrected)
            mse = ((lum(ys) - lum(T_)[None]) ** 2).mean(0)
            for k_, mk in list(clsm.items()) + [("all", inp["valid"])]:
                if bool(mk.any()):
                    e = err.setdefault(kname, {}).setdefault(q, {})
                    e[k_] = {"mse_sum": float(mse[mk].sum()), "bias2_sum": float(b2[mk].sum()), "n": int(mk.sum())}
    # ---------------------------------------------------------------- maps for figures
    mp = {"mu_R1": S["R1"][0], "mu_R1rho": S["R1rho"][0], "mu_R1D": S["R1D"][0], "mu_edir": S["edir"][0], "mu_rho": S["rho"][0],
          "sig_R1": S["R1"][1], "logT_e2h": LT["e2h"], "logT_total": LT["total"], "logT_e1": LT["e1"],
          "bin": bin_c.float(), "vfr": vfr}
    if cell_c is not None:
        mp["cell"] = cell_c.float()
    np.savez_compressed(out_dir / f"{scene}_{tag}_maps.npz", **{k: x.cpu().numpy().astype(np.float32) for k, x in mp.items()})
    hh = hs.host()
    hk = list(hh.keys())
    np.savez_compressed(out_dir / f"{scene}_{tag}.npz", hist_keys=np.array([json.dumps(k) for k in hk]),
                        hist_pos=np.stack([hh[k][0] for k in hk]), hist_neg=np.stack([hh[k][1] for k in hk]),
                        **{f"samp_{k}": np.concatenate([s_[k] for s_ in samp]) for k in samp[0]})
    C.write(out_dir / f"{scene}_{tag}.json", {"tag": tag, "state": inp["state"], "eps": eps_c, "leak": {json.dumps(k): x for k, x in leak.items()},
                                         "err": err, "seconds": time.perf_counter() - t0})
    log("VIEW", scene, tag, round(time.perf_counter() - t0, 1))


# ------------------------------------------------------------------------------------------------ aggregation
def fit_logit(Xtr, ytr, Xte, yte, iters=200):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-6)
    a, b = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.zeros(a.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=iters, line_search_fn="strong_wolfe")
    A = torch.cat([a, torch.ones(len(a), 1, dtype=a.dtype)], 1)
    B = torch.cat([b, torch.ones(len(b), 1, dtype=b.dtype)], 1)

    def closure():
        opt.zero_grad()
        l = Fn.binary_cross_entropy_with_logits(A @ w, ytr) + 1e-4 * (w[:-1] ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    with torch.no_grad():
        zt = B @ w
        ll = float(Fn.binary_cross_entropy_with_logits(zt, yte))
        o = torch.argsort(zt)
        r = torch.empty_like(o, dtype=torch.float64)
        r[o] = torch.arange(1, len(o) + 1, dtype=torch.float64)
        npos = float(yte.sum())
        nneg = len(yte) - npos
        au = float((r[yte > 0.5].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))
    return ll, au


def aggregate(out_dir, scene="sss"):
    tags = [t for t in (C.DEV_SSS if scene == "sss" else C.DEV_LR3) if (out_dir / f"{scene}_{t}.npz").exists()]
    H = {}
    samp = {}
    leak, err = {}, {}
    for t in tags:
        with np.load(out_dir / f"{scene}_{t}.npz") as z:
            for k, p, n in zip(z["hist_keys"], z["hist_pos"], z["hist_neg"]):
                k = tuple(json.loads(str(k)))
                if k in H:
                    H[k][0] += p
                    H[k][1] += n
                else:
                    H[k] = [p.copy(), n.copy()]
            samp[t] = {k[5:]: z[k] for k in z.files if k.startswith("samp_")}
        j = C.read(out_dir / f"{scene}_{t}.json")
        for k, x in j["leak"].items():
            a = leak.setdefault(k, {})
            for kk, vv in x.items():
                a[kk] = a.get(kk, 0.0) + vv
        for arm, qd in j["err"].items():
            for q, cd in qd.items():
                for c, x in cd.items():
                    e = err.setdefault(arm, {}).setdefault(q, {}).setdefault(c, {"mse_sum": 0.0, "bias2_sum": 0.0, "n": 0})
                    for kk in e:
                        e[kk] += x[kk]
    res = {"views": tags}
    # AUC per (descriptor, component, tau, stratum), pooled over dilations, and per dilation for S0
    au = {}
    for (k, c, tau, st, d), (p, n) in H.items():
        key = f"{k}|{c}|{tau}|{st}"
        a = au.setdefault(key, [np.zeros(NBIN), np.zeros(NBIN)])
        a[0] += p
        a[1] += n
    res["auc"] = {key: {"auc": auc(p, n), "pos": int(p.sum()), "neg": int(n.sum())} for key, (p, n) in au.items()}
    # per dilation (distance-controlled): the pair distance confounds address changes and true radiance changes
    res["auc_by_d"] = {f"{k}|{c}|{tau}|{st}|d{d}": {"auc": auc(p, n), "pos": int(p.sum()), "neg": int(n.sum())}
                       for (k, c, tau, st, d), (p, n) in H.items() if not st.startswith("S0|") or tau == 0.1}
    # incremental held-out logistic (train on the first 6 views, test on the rest)
    base = ["A_S", "drho", "ndot", "rdep", "dnlo", "dnhi", "v", "d"]
    tr, te = (tags[:6], tags[6:]) if scene == "sss" else (tags[:3], tags[3:])
    inc = {}
    for c in ("total", "low", "high", "e2h"):
        for tau in (0.1,):
            for stv in ("all", "S0"):
                def mat(ts, cols):
                    rows = []
                    ys = []
                    for t in ts:
                        s_ = samp[t]
                        m_ = np.ones(len(s_["d"]), bool) if stv == "all" else s_["s0"] > 0.5
                        rows.append(np.stack([s_[k][m_] for k in cols], 1))
                        ys.append((s_[f"t_{c}"][m_] > tau).astype(np.float64))
                    return torch.as_tensor(np.concatenate(rows), dtype=torch.float64), torch.as_tensor(np.concatenate(ys))
                out = {}
                for name, extra in (("base", []), ("base+R1", ["d_R1", "s_R1"]), ("base+R1rho", ["d_R1rho", "s_R1rho"]),
                                    ("base+R1D", ["d_R1D", "s_R1D"]), ("base+edir", ["d_edir", "s_edir"]),
                                    ("base+edir+R1", ["d_edir", "s_edir", "d_R1", "s_R1"]),
                                    ("base+edir+R1D", ["d_edir", "s_edir", "d_R1D", "s_R1D"])):
                    Xa, ya = mat(tr, base + extra)
                    Xb, yb = mat(te, base + extra)
                    if ya.sum() < 10 or yb.sum() < 10:
                        continue
                    ll, a_ = fit_logit(Xa, ya, Xb, yb)
                    out[name] = {"logloss": ll, "auc": a_, "pos_rate_test": float(yb.mean()), "n_test": int(len(yb))}
                inc[f"{c}|{tau}|{stv}"] = out
    res["incremental"] = inc
    # leakage summary
    lk = {}
    for k, x in leak.items():
        d, c, st = json.loads(k)
        if x["w"] <= 0:
            continue
        r = {"w_bad_frac": x["wbad"] / x["w"], "w_good_frac": x["wgood"] / x["w"]}
        for kk in x:
            if kk.startswith("flag|") and x["wbad"] > 0:
                r[kk] = x[kk] / x["wbad"]
            if kk.startswith("false|") and x["wgood"] > 0:
                r[kk] = x[kk] / x["wgood"]
        lk[f"{d}|{c}|{st}"] = r
    res["leak"] = lk
    res["err"] = {arm: {q: {c: {"mse": e["mse_sum"] / max(e["n"], 1), "share": e["mse_sum"] / max(qd["all"]["mse_sum"], 1e-30),
                                "pix_frac": e["n"] / max(qd["all"]["n"], 1), "bias2_share": e["bias2_sum"] / max(e["mse_sum"], 1e-30)}
                            for c, e in qd.items()} for q, qd in ad.items()} for arm, ad in err.items()}
    C.write(out_dir / f"stageB_{scene}_summary.json", res)
    log("AGGREGATED", len(tags))


def main(only, agg, scene):
    out_dir = C.OUT / "stageB"
    out_dir.mkdir(parents=True, exist_ok=True)
    if agg:
        aggregate(out_dir, scene)
        return
    import rt_r115 as R
    import recon_r115 as RU
    import views_r115 as VW
    V = VW.load("sss")
    models = {f"U_r{k}": RU.load_am(C.MODELS115 / f"U_r{k}.pt") for k in range(6)}
    cs = R.CarState("CAR1")
    for tag in C.DEV_SSS:
        if only and tag not in only:
            continue
        if (out_dir / f"sss_{tag}.json").exists():
            continue
        diag("sss", prep_sss(tag, V, cs), models, out_dir)
        import core113 as K
        K.dr.flush_malloc_cache()
    log("STAGEB_SSS_COMPLETE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--scene", default="sss", choices=("sss", "lr3"))
    a = ap.parse_args()
    main(a.only, a.aggregate, a.scene)
