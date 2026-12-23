"""WL139D analysis and reviewer package: every pass / stage-local test against its reference, per readout and ROI,
with renders, residuals on one scale per figure family, boundary-step excess, field-space metrics and the verdicts
of the frozen reading rules.

  python experiments/coflo139d/analyze139d.py RUN_DIR OUT_DIR [view=sss:0]
"""
import hashlib
import os
import html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/ecro_d01b")]
import stats_b as SB                                                    # noqa: E402

G = ROOT / "results/coflo139/phase_d"
CLASSES = ["patch", "ring", "sector"]
READ = ["K", "L", "A", "A2"]
lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722])
MED = {0: "C0 WL139 medium", 1: "C1 v2 kernel", 2: "C2 physical medium", 3: "C3 fix B: M0 + continuous exit reconstruction",
       4: "C4 fix C: v2 medium + consistent entry density"}


def tests():
    """(key, canonical, reference, stage, description, kind); kind 'q' reads x1 / x2m, 'h' reads x1 / x2; a list
    of (sign, name) builds a combination."""
    T = []
    for m in (0, 1, 2, 3, 4):
        T += [(f"arm{m}_q", f"C{m}|q", "P|b1", f"chain {MED[m]}", "q = R(s): order-1 outgoing (LOW, n = 1)", "q"),
              (f"arm{m}_single", f"C{m}|single", "P|b2", f"chain {MED[m]}", "Single flight = R(C q) (n = 2)", "h"),
              (f"arm{m}_explicit", f"C{m}|explicit", "P|b3", f"chain {MED[m]}", "explicit = R(C single) (b3)", "h"),
              (f"arm{m}_learned", f"C{m}|learned", "P|b45", f"chain {MED[m]}", "learned = R(C R(E)) (b4 + b5)", "h"),
              (f"arm{m}_SE", f"C{m}|SE", "Gref", f"chain {MED[m]}", "R(E) against R2(e3 + e4)", "h")]
    for m in (0, 1, 2, 3):
        T += [(f"R1m{m}", f"C{m}|q", "P|b1", "local response k=1", f"R_{m}(e1) vs b1: surface operators + {MED[m]}", "q"),
              (f"R2m{m}", f"R2m{m}", "P|b2", "local response k=2", f"R_{m}(e2) vs b2: surface operators + {MED[m]}", "h"),
              (f"R3m{m}", f"R3m{m}", "P|b3", "local response k=3", f"R_{m}(e3) vs b3: surface operators + {MED[m]}", "h")]
    T += [("C1t", "Ct1", "R2m2", "local coupling", "R2(C b1) vs R2(e2): coupling order 1 -> 2", "h"),
          ("C2t", "Ct2", "R3m2", "local coupling", "R2(C b2) vs R2(e3): coupling order 2 -> 3", "h")]
    for x, d in (("actual", "generator output E"), ("P", "floor F_P: common Global latent g free"),
                 ("a", "floor F_a: receiver latent z_p free"), ("B", "floor F_B: node-mode coefficients free")):
        T.append((f"G_{x}", f"G{x}", "Gref", "generator", f"R2(E_{x}) vs R2(e3 + e4): {d}", "h"))
    T += [("ENC", "ENC", "ENCref", "source encoding", "R2(s from its 5 bin moments) vs R2(s)", "q"),
          ("PATH_b12", "PATH|b12", "P|b12s", "path class", "surface-only b1 + b2: canonical (no medium) vs physical", "h"),
          ("PATH_b3", "PATH|b3", "P|b3s", "path class", "surface-only b3: canonical (no medium) vs physical", "h")]
    # chain against chain: the same node of C1 / C3 against the physical-medium chain C2 (same couplings, surface operators,
    # generator and seeds; only the medium operator differs)
    for m in (0, 1, 3, 4):
        for n, kd in (("q", "q"), ("single", "h"), ("explicit", "h"), ("SE", "h"), ("learned", "h")):
            T.append((f"D{m}_{n}", f"C{m}|{n}", f"C2|{n}", "chain vs physical-medium chain", f"C{m} {n} vs C2 {n}", kd))
    for m in (0, 1, 3, 4):
        T.append((f"D{m}_sum", [(1, f"C{m}|{n}") for n in ("q", "single", "explicit", "learned")],
                  [(1, f"C2|{n}") for n in ("q", "single", "explicit", "learned")], "chain vs physical-medium chain",
                  f"C{m} b1..b5 sum vs C2 b1..b5 sum", "h"))
    T.append(("REPR", "REPR", "REPRtruth", "representation + readout", "smooth analytic field on the lattice vs the analytic field", "h"))
    # MSPLIT (Amendment 3): medium-operator-only outputs at order 2 (input = physical e2)
    T += [("MS_M0", [(1, "MS|M0s"), (1, "MS|M0b")], "MS|M2", "medium split", "M0 (scattered + ballistic) vs physical M2", "h"),
          ("MS_M1", [(1, "MS|M1s"), (1, "MS|M1b")], "MS|M2", "medium split", "M1 (scattered + ballistic) vs physical M2", "h"),
          ("MS_M0s", "MS|M0s", "MS|M2s", "medium split", "M0 scattered term vs physical scattered", "h"),
          ("MS_M1s", "MS|M1s", "MS|M2s", "medium split", "M1 scattered term vs physical scattered", "h"),
          ("MS_M3s", "MS|M3s", "MS|M2s", "medium split", "fix B scattered term (M0 totals, continuous exit) vs physical scattered", "h"),
          ("MS_M0b", "MS|M0b", "MS|M1b", "medium split", "M0 sampled ballistic vs M1 sampled ballistic", "h"),
          ("MS_T0J2", "MS|H_T0_J2", "MS|M2s", "medium split", "M0 address totals x physical joint shape", "h"),
          ("MS_T2J0", "MS|H_T2_J0", "MS|M2s", "medium split", "physical totals x M0 joint shape", "h"),
          ("MS_T2S2A2", "MS|H_T2_S2_A2", "MS|M2s", "medium split", "physical totals x physical marginals (product control)", "h"),
          ("MS_T2S2A0", "MS|H_T2_S2_A0", "MS|M2s", "medium split", "physical totals, spatial; M0 angular marginal", "h"),
          ("MS_T2S0A2", "MS|H_T2_S0_A2", "MS|M2s", "medium split", "physical totals, angular; M0 spatial marginal", "h"),
          ("MS_T0S2A2", "MS|H_T0_S2_A2", "MS|M2s", "medium split", "M0 totals x physical marginals", "h")]
    for m in (0, 1, 2):
        T.append((f"MEDPATH{m}", [(1, f"C{m}|q"), (1, f"C{m}|single"), (-1, "PATH|b12")],
                  [(1, "P|b1"), (1, "P|b2"), (-1, "P|b12s")], "path class",
                  f"medium-involved b1 + b2 (total minus surface-only), chain {MED[m]}", "h"))
    return T


def main(run, out, view="sss:0", boot=200):
    tag = view.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    Z = [dict(np.load(run / f"reads_{tag}_h{h}.npz")) for h in range(2)]
    MP = [np.load(run / f"maps_{tag}_h{h}.npz") for h in range(2)]
    F = [dict(np.load(run / f"fields_{tag}_h{h}.npz")) for h in range(2)]
    rec = [json.loads((run / f"record_{tag}_h{h}.json").read_text()) for h in range(2)]
    # supplementary P reads (half resumed with the saved physical fields, Amendment 2)
    for h in range(2):
        for fz in sorted(run.glob(f"reads_{tag}_h{h}_*.npz")):           # supplementary runs (Amendments 2-4)
            zs, fs = np.load(fz), np.load(str(fz).replace("reads_", "fields_"))
            Z[h].update({k: zs[k] for k in zs.files if k not in Z[h]})
            F[h].update({k: fs[k] for k in fs.files if k not in F[h]})
    R0 = np.load(G / f"reference/{tag}_R0.npz")["R0"].astype(np.float64)
    Rt = [R0[h].sum(0) for h in range(2)]
    med = Z[0]["roi|medium"] & Z[1]["roi|medium"]
    surf = Z[0]["roi|surface"] & Z[1]["roi|surface"]
    H, W = med.shape

    def get(z, name, r, w):
        k = f"{name}|{r}|{w}"
        return z[k].astype(np.float64) if k in z else None

    def comb(z, spec, r, w):
        if isinstance(spec, str):
            return get(z, spec, r, w)
        parts = [get(z, n, r, w) for _, n in spec]
        if any(p is None for p in parts):
            return None
        return sum(s * p for (s, _), p in zip(spec, parts))

    def role_images(z, spec, r, kind):
        """medium-ROI image (x1 reads: what the camera sees on the sphere) and surface-ROI image (x2m for q-type
        states, x2 otherwise)."""
        a = comb(z, spec, r, "x1")
        b = comb(z, spec, r, "x2m" if kind == "q" else "x2")
        return a, b

    # ---------------- address classes at medium pixels (WL139C)
    mode = {c: MP[0][f"mode_{c}"].reshape(H, W) for c in CLASSES}
    inner = med.copy()
    inner[1:, :] &= med[:-1, :]; inner[:-1, :] &= med[1:, :]; inner[:, 1:] &= med[:, :-1]; inner[:, :-1] &= med[:, 1:]
    pairs = []
    for dy, dx in ((0, 1), (1, 0)):
        a_ = inner[:H - dy, :W - dx] & inner[dy:, dx:]
        ys, xs = np.nonzero(a_)
        pairs.append((ys, xs, ys + dy, xs + dx))
    py = np.concatenate([p[0] for p in pairs]); px = np.concatenate([p[1] for p in pairs])
    qy = np.concatenate([p[2] for p in pairs]); qx = np.concatenate([p[3] for p in pairs])
    differ = {c: mode[c][py, px] != mode[c][qy, qx] for c in CLASSES}
    same = ~(differ["patch"] | differ["ring"] | differ["sector"])
    uc, cidx = np.unique(mode["patch"][py, px], return_inverse=True)
    rng = np.random.default_rng(1394)
    W_ = [np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc)).astype(float) for _ in range(boot)]

    def excess(r0, r1, ref):
        d = (r0[py, px] - r0[qy, qx]) * (r1[py, px] - r1[qy, qx])
        ss, ns = np.bincount(cidx, d * same, minlength=len(uc)), np.bincount(cidx, same.astype(float), minlength=len(uc))
        o = {}
        for c in CLASSES:
            sel = differ[c]
            sm, n = np.bincount(cidx, d * sel, minlength=len(uc)), np.bincount(cidx, sel.astype(float), minlength=len(uc))
            est = sm.sum() / max(n.sum(), 1) - ss.sum() / max(ns.sum(), 1)
            bs = [(w * sm).sum() / max((w * n).sum(), 1) - (w * ss).sum() / max((w * ns).sum(), 1) for w in W_]
            o[c] = dict(excess=float(est / ref ** 2), se=float(np.std(bs) / ref ** 2), step_rms=float(np.sqrt(max(est, 0)) / ref))
        return o

    def stats(c, rf, mask, boundary):
        if any(x is None for x in (*c, *rf)) or mask.sum() < 20:
            return None
        lc, lr = [lum(c[h]) for h in range(2)], [lum(rf[h]) for h in range(2)]
        ref = float(((lr[0] + lr[1]) / 2)[mask].mean())
        if not np.isfinite(ref) or abs(ref) < 1e-12:
            return None
        st = SB.debiased(c[0], rf[0], c[1], rf[1], mask)
        r0, r1 = lc[0] - lr[0], lc[1] - lr[1]
        o = dict(eps=st["eps"], se=st.get("se"), energy=float((lc[0] + lc[1])[mask].sum() / (lr[0] + lr[1])[mask].sum()),
                 systematic=float(np.sqrt(max(np.mean(r0[mask] * r1[mask]), 0)) / abs(ref)),
                 half_corr=float(np.corrcoef(r0[mask], r1[mask])[0, 1]), ref_mean=ref)
        if boundary:
            o["boundary"] = excess(r0, r1, ref)
        return o

    rows, imgs = [], {}
    for key, cs, rs, stage, desc, kind in tests():
        for r in READ:
            cm, cs_ = zip(*[role_images(Z[h], cs, r, kind) for h in range(2)])
            rm, rs_ = zip(*[role_images(Z[h], rs, "K" if isinstance(rs, str) and rs.startswith("P|") and r == "K" else r, kind) for h in range(2)])
            row = dict(key=key, stage=stage, desc=desc, readout=r, medium=stats(cm, rm, med, True), surface=stats(cs_, rs_, surf, False))
            rows.append(row)
            if r == "K" and row["medium"] is not None:
                imgs[key] = (cm, rm)
    # ---------------- totals against R0 (representation, truncation and every chain)
    def total(z, names, r, b6=True):
        base = z["base|L1"].astype(np.float64) + z["base|L2"].astype(np.float64)
        q, rest = names[0], names[1:]
        im = base + get(z, q, r, "x1") + get(z, q, r, "x2m") + sum(get(z, n, r, "x1") + get(z, n, r, "x2") for n in rest)
        if b6 and os.environ.get("TOTAL_B6", "1") == "1" and f"P|b6|{r}|x1" in z:
            im = im + get(z, "P|b6", r, "x1")
        return im
    chains = {f"C{m}": [f"C{m}|q", f"C{m}|single", f"C{m}|explicit", f"C{m}|learned"] for m in (0, 1, 2, 3, 4)}
    chains["P"] = ["P|b1", "P|b2", "P|b3", "P|b45"]
    for nm, names in chains.items():
        for r in READ:
            if any(f"{n}|{r}|x1" not in Z[h] for n in names for h in range(2)):
                continue
            ims = [total(Z[h], names, r) for h in range(2)]
            rows.append(dict(key=f"TOTAL_{nm}", stage="total vs R0", desc=f"{nm} total b1..b6 (b6 physical) vs R0",
                             readout=r, medium=stats(ims, Rt, med, True), surface=stats(ims, Rt, surf, False)))
            if r == "K":
                imgs[f"TOTAL_{nm}"] = (ims, Rt)

    # ---------------- field-space metrics (address totals; medium-boundary marginals)
    frows = []

    def ftot(h, spec):
        if isinstance(spec, str):
            spec = [(1, spec)]
        try:
            return sum(s * F[h][f"{n}|total"].astype(np.float64) for s, n in spec)
        except KeyError:
            return None
    mpatch = MP[0]["medium_patches"]
    fpairs = [(f"C{m}|E1", "P|e2", f"E1 = C q, chain {MED[m]}") for m in (0, 1, 2)]
    fpairs += [(f"C{m}|E5", "P|e3", f"E5 = C single, chain {MED[m]}") for m in (0, 1, 2)]
    fpairs += [("C|E", [(1, "P|e3"), (1, "P|e4")], "generator E vs e3 + e4"),
               ("Ct1|inc", "P|e2", "C b1 vs e2 (local coupling)"), ("Ct2|inc", "P|e3", "C b2 vs e3 (local coupling)")]
    fpairs += [(f"G{x}|inc", [(1, "P|e3"), (1, "P|e4")], f"floor {x} vs e3 + e4") for x in ("actual", "P", "a", "B")]
    fpairs += [(f"C{m}|q", "P|b1", f"q, chain {MED[m]}") for m in (0, 1, 2)]
    for cn, rn, desc in fpairs:
        c = [ftot(h, cn) for h in range(2)]
        rf = [ftot(h, rn) for h in range(2)]
        if any(x is None for x in (*c, *rf)):
            continue
        row = dict(canonical=cn, reference=str(rn), desc=desc)
        for nm, sel in (("all", slice(None)), ("medium", mpatch)):
            a0, a1, b0, b1 = c[0][sel], c[1][sel], rf[0][sel], rf[1][sel]
            num = np.sum((a0 - b0) * (a1 - b1))                      # cross-half: noise-free in expectation
            den = np.sum(b0 * b1)
            row[f"total_rel_{nm}"] = float(np.sqrt(max(num, 0) / max(den, 1e-300)))
            bm = (b0 + b1) / 2
            se = np.abs(b0 - b1) / 2
            zero = (b0.sum(-1) == 0) & (b1.sum(-1) == 0)
            low = bm.sum(-1) < 3 * se.sum(-1)
            am = (a0 + a1) / 2
            row[f"contam_zero_{nm}"] = float(am[zero].sum() / max(am.sum(), 1e-300))
            row[f"contam_below_noise_{nm}"] = float(am[low].sum() / max(am.sum(), 1e-300))
            row[f"energy_{nm}"] = float(am.sum() / max(bm.sum(), 1e-300))
        for marg in ("spatial", "angular"):
            try:
                ca = [F[h][f"{cn}|{marg}"].astype(np.float64) for h in range(2)]
                if isinstance(rn, str):
                    ra = [F[h][f"{rn}|{marg}"].astype(np.float64) for h in range(2)]
                else:
                    ra = [sum(s * F[h][f"{n}|{marg}"].astype(np.float64) for s, n in rn) for h in range(2)]
            except KeyError:
                continue
            # shape only: each address's marginal divided by its own total
            norm = lambda x: x / np.maximum(x.sum(2, keepdims=True), 1e-30)
            w = (ra[0].sum(2) + ra[1].sum(2)) / 2                          # weight by reference flux
            d = np.sum(w[:, :, None, :] * (norm(ca[0]) - norm(ra[0])) * (norm(ca[1]) - norm(ra[1])))
            den = np.sum(w[:, :, None, :] * norm(ra[0]) * norm(ra[1]))
            row[f"{marg}_shape_rel_medium"] = float(np.sqrt(max(d, 0) / max(den, 1e-300)))
        frows.append(row)

    # ---------------- verdicts (frozen reading rules)
    def flag(row):
        m = row["medium"]
        if m is None:
            return dict(error=None, artifact=None)
        err = m["eps"] is not None and m["se"] is not None and m["eps"] > 0.05 and m["eps"] > 2 * m["se"]
        art = any(m["boundary"][c]["excess"] > 2 * m["boundary"][c]["se"] for c in CLASSES) if "boundary" in m else None
        return dict(error=bool(err), artifact=art)
    for row in rows:
        row["verdict"] = flag(row)
    gaps = {}
    gk = {x: next((r for r in rows if r["key"] == f"G_{x}" and r["readout"] == "K"), None) for x in ("actual", "P", "a", "B")}
    for hi, lo, name in (("actual", "P", "sender side (encoding, c, Q)"), ("P", "a", "common latent and P_p"),
                         ("a", "B", "receiver decoders a"), ("B", None, "node modes B")):
        if gk[hi] is None or gk[hi]["medium"] is None:
            continue
        e_hi, s_hi = gk[hi]["medium"]["eps"], gk[hi]["medium"]["se"] or 0
        e_lo, s_lo = (gk[lo]["medium"]["eps"], gk[lo]["medium"]["se"] or 0) if lo else (0.0, 0.0)
        gap = e_hi - e_lo
        gaps[name] = dict(gap=gap, se=float(np.hypot(s_hi, s_lo)), named=bool(gap > 0.05 and gap > 2 * np.hypot(s_hi, s_lo)))
    readout = []
    for key in sorted({r["key"] for r in rows}):
        k = next((r for r in rows if r["key"] == key and r["readout"] == "K"), None)
        l = next((r for r in rows if r["key"] == key and r["readout"] == "L"), None)
        if k and l and k["medium"] and l["medium"]:
            d = l["medium"]["eps"] - k["medium"]["eps"]
            se = np.hypot(l["medium"]["se"] or 0, k["medium"]["se"] or 0)
            readout.append(dict(key=key, L_minus_K=float(d), se=float(se), named=bool(d > 0.02 and d > 2 * se)))

    # ---------------- figures
    ys, xs = np.nonzero(med)
    y0, y1, x0, x1 = max(ys.min() - 6, 0), min(ys.max() + 7, H), max(xs.min() - 6, 0), min(xs.max() + 7, W)
    crop = lambda a: a[y0:y1, x0:x1]
    tm = lambda x, e: (lambda y: np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055))(np.clip(x * e, 0, 1))
    figs = []

    def sheet(keys, title, name, caption, relative=True):
        keys = [k for k in keys if k in imgs]
        if not keys:
            return
        fig, ax = plt.subplots(len(keys), 3, figsize=(11, 3.3 * len(keys)))
        ax = np.atleast_2d(ax)
        scale = []
        for k in keys:
            c, rf = imgs[k]
            cm, rm = (c[0] + c[1]) / 2, (rf[0] + rf[1]) / 2
            ref = float(lum(rm)[med].mean())
            scale.append(np.percentile(np.abs(lum(cm - rm)[med] / (ref if relative else 1)), 99))
        S = float(np.max(scale)) if scale else 1.0
        for i, k in enumerate(keys):
            c, rf = imgs[k]
            cm, rm = (c[0] + c[1]) / 2, (rf[0] + rf[1]) / 2
            ref = float(lum(rm)[med].mean())
            e = 1.0 / max(np.percentile(lum(crop(rm))[crop(med)], 99.5), 1e-12)
            row = next(r for r in rows if r["key"] == k and r["readout"] == "K")
            m = row["medium"] or {}
            ax[i, 0].imshow(tm(crop(np.where(med[..., None], cm, 0)), e))
            ax[i, 0].set_title(f"{k}: canonical (K readout)", fontsize=8)
            ax[i, 1].imshow(tm(crop(np.where(med[..., None], rm, 0)), e))
            ax[i, 1].set_title("reference, same exposure", fontsize=8)
            im = ax[i, 2].imshow(crop(np.where(med, lum(cm - rm) / (ref if relative else 1), np.nan)), cmap="RdBu_r",
                                 vmin=-S, vmax=S, interpolation="nearest")
            b = m.get("boundary", {})
            ax[i, 2].set_title(f"residual / ref mean;  eps {m.get('eps', float('nan')):.3f}  sys {m.get('systematic', float('nan')):.3f}\n"
                               + "  ".join(f"{c} {b[c]['step_rms']:.3f}" for c in CLASSES if c in b), fontsize=7)
            for a_ in ax[i]:
                a_.axis("off")
        fig.subplots_adjust(right=0.9)
        cb = fig.colorbar(im, cax=fig.add_axes([0.92, 0.3, 0.012, 0.4]))
        cb.set_label("luminance residual / reference mean (one scale for this sheet)", fontsize=7)
        fig.suptitle(title + f"  (one residual scale ±{S:.3f})", fontsize=9)
        fig.savefig(out / name, dpi=105, bbox_inches="tight"); plt.close(fig)
        figs.append((name, caption))

    sheet(["TOTAL_P", "TOTAL_C0", "TOTAL_C1", "TOTAL_C2", "TOTAL_C3", "TOTAL_C4"], f"{view}: totals vs R0 at the sphere (medium-first pixels)",
          f"{tag}_01_totals_vs_R0.png", "Total images b1..b6 (b6 from the physical pass for every chain) against R0. P: the "
          "physical per-order fields on the production lattices read by the camera = representation + truncation floor.")
    for m in (0, 1, 2, 3, 4):
        sheet([f"arm{m}_q", f"arm{m}_single", f"arm{m}_explicit", f"arm{m}_SE", f"arm{m}_learned"],
              f"{view}: chain {MED[m]}, every node against its physical counterpart", f"{tag}_02_chain_C{m}_nodes.png",
              f"Each canonical node of chain {MED[m]} against its physical per-order field (SE against R2(e3 + e4)).")
    sheet([f"R1m{m}" for m in (0, 1, 2, 3)] + [f"R2m{m}" for m in (0, 1, 2, 3)] + [f"R3m{m}" for m in (0, 1, 2, 3)],
          f"{view}: stage-local responses R_k^m(e_k) vs b_k", f"{tag}_03_local_responses.png",
          "Response stage alone: the physical incident order k through the surface operators and medium operator m, "
          "against the physical outgoing order k. m = 2 leaves surface operators and incident-lattice projection.")
    sheet(["C1t", "C2t"], f"{view}: stage-local couplings", f"{tag}_04_local_couplings.png",
          "Coupling stage alone: the physical outgoing order k coupled by the production coupling, then the same response "
          "R2 as the reference R2(e_(k+1)).")
    sheet(["G_actual", "G_P", "G_a", "G_B", "ENC"], f"{view}: generator bottlenecks and source encoding",
          f"{tag}_05_generator_floors_and_encoding.png",
          "Generator: R2 of the generator's E and of the least-squares floors (frozen factors) against R2(e3 + e4). "
          "ENC: R2 of the source rebuilt from its 5 bin moments against R2 of the source.")
    sheet(["PATH_b12", "PATH_b3", "MEDPATH0", "MEDPATH1", "MEDPATH2"], f"{view}: path classes",
          f"{tag}_06_path_classes.png", "Surface-only paths (medium boundary absorbing) and medium-involved paths "
          "(total minus surface-only), canonical against physical.")

    sheet(["MS_M0", "MS_M1", "MS_M0s", "MS_M1s", "MS_M3s", "MS_M0b"], f"{view}: medium operator alone at order 2 (input physical e2)",
          f"{tag}_08_medium_split_terms.png", "Medium-operator outputs only (no surface response): M0 and M1 against the "
          "physical medium walk M2, then each scattered term against the physical scattered term (M2 minus the same "
          "sampled ballistic draw), and the ballistic terms of M0 and M1.")
    sheet(["MS_T2S2A2", "MS_T0J2", "MS_T0S2A2", "MS_T2J0", "MS_T2S2A0", "MS_T2S0A2"],
          f"{view}: M0 scattered term, factor substitution", f"{tag}_09_medium_split_factors.png",
          "Hybrids built from the M0 and physical scattered terms of the same input: address totals (T) x within-address "
          "shape (J joint, or S spatial x A angular marginals). 0 = M0, 2 = physical. T2S2A2 is the product control.")

    # boundary excess chart for local tests
    loc = [r for r in rows if r["readout"] == "K" and r["medium"] and "boundary" in r["medium"]]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for k, c in enumerate(CLASSES):
        ax[k].bar(range(len(loc)), [r["medium"]["boundary"][c]["excess"] for r in loc],
                  yerr=[2 * r["medium"]["boundary"][c]["se"] for r in loc], color="#4a6fa5")
        ax[k].set_xticks(range(len(loc))); ax[k].set_xticklabels([r["key"] for r in loc], rotation=80, fontsize=6)
        ax[k].axhline(0, color="#555", lw=.8); ax[k].set_title(f"{c} boundary-step excess / ref² (± 2 SE), K readout", fontsize=8)
    name = f"{tag}_07_boundary_excess_by_test.png"
    fig.savefig(out / name, dpi=115, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Debiased squared residual step across address boundaries minus same-address pairs, per test, "
                       "relative to the reference mean squared (WL139C metric)."))

    # ---------------- reviewer renders (render139d.py, run before this script) go first
    for nm, cap in reversed(((f"{tag}_10_renders.png", "Full-frame canonical renders against R0, CoFLO orders only (b6 absent "
                              "from every chain): production C0 (lumped readout), fix A (C1 = v2 atom medium, consistent readout), "
                              "fix B (C3), and the fixes under the lumped readout. One exposure, one residual scale."),
                             (f"{tag}_10_renders_with_b6.png", "The same with the physical b6 band added to every row (b6 is a "
                              "physical estimate with its own Monte Carlo texture; not a CoFLO term)."),
                             (f"{tag}_11_highpass.png", "High-pass view of the sphere (render minus its 3-pixel Gaussian blur, "
                              "/ R0 mean, ±6 %): makes steps of 1–2 % visible that are invisible at normal exposure."))):
        if (out / nm).exists():
            figs.insert(0, (nm, cap))
    summary = (out / "summary_fragment.html").read_text(encoding="utf8") if (out / "summary_fragment.html").exists() else ""

    # ---------------- page
    f3 = lambda v: "—" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))

    def cells(m):
        if m is None:
            return "<td colspan=5>—</td>"
        b = m.get("boundary")
        bs = "<br>".join(f"{c} {b[c]['step_rms']:.3f} ({b[c]['excess']:+.1e}±{b[c]['se']:.0e})" for c in CLASSES) if b else "—"
        return (f"<td>{f3(m['eps'])} ± {f3(m['se'])}</td><td>{m['energy']:.3f}</td><td>{m['systematic']:.3f}</td>"
                f"<td>{m['half_corr']:.2f}</td><td><small>{bs}</small></td>")
    trs = "".join(f"<tr><td>{html.escape(r['key'])}</td><td>{html.escape(r['stage'])}</td><td><small>{html.escape(r['desc'])}</small></td>"
                  f"<td>{r['readout']}</td>{cells(r['medium'])}<td>{'' if r['surface'] is None else f3(r['surface']['eps'])}</td>"
                  f"<td>{'ERR' if r['verdict']['error'] else ''} {'ART' if r['verdict']['artifact'] else ''}</td></tr>" for r in rows)
    ftr = "".join("<tr>" + "".join(f"<td>{html.escape(f3(r.get(k)))}</td>" for k in
                  ("desc", "total_rel_all", "total_rel_medium", "energy_medium", "spatial_shape_rel_medium",
                   "angular_shape_rel_medium", "contam_zero_medium", "contam_below_noise_medium")) + "</tr>" for r in frows)
    gtr = "".join(f"<tr><td>{html.escape(k)}</td><td>{v['gap']:.3f} ± {v['se']:.3f}</td><td>{'named' if v['named'] else ''}</td></tr>"
                  for k, v in gaps.items())
    body = "".join(f'<figure><h3>{html.escape(n.replace("_", " ").replace(".png", ""))}</h3><img src="{n}">'
                   f"<figcaption>{html.escape(c)}</figcaption></figure>" for n, c in figs)
    fl = rec[0].get("info", {}).get("floors", {})
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL139D — SSS transport pass decomposition</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1300px;margin:24px auto;color:#222}}
table{{border-collapse:collapse;font-size:11px;margin-bottom:14px}}td,th{{border:1px solid #bbb;padding:2px 6px;vertical-align:top}}
img{{max-width:100%}}figure{{margin:0 0 28px 0}}figcaption{{font-size:13px;color:#444}}
@media print{{figure{{break-before:page;break-inside:avoid}}img{{max-height:6.2in;max-width:100%;object-fit:contain;display:block;margin:auto}}}}
@page{{size:A4 landscape;margin:10mm}}</style></head><body>
<h1>WL139D — SSS transport pass decomposition ({html.escape(view)})</h1>
{summary}
<p>Canonical chains and stage tests at {rec[0]['launches']} launches × {rec[0]['packets']:,} packets; physical per-order fields at
{rec[0]['p_launches']} launches × {rec[0]['p_packets']:,}; {rec[0]['spp']} spp per half, two halves. Medium ROI: the camera's first hits
on the sphere (x1 reads); surface ROI: other surfaces (x2 reads). eps: stats_b debiased relative L2 against the reference ± SE;
E: energy ratio; sys: cross-half systematic residual / reference mean; boundary: step rms per class (excess ± SE).
Flags (frozen rules): ERR eps &gt; 0.05 and &gt; 2 SE; ART boundary-step excess &gt; 2 SE in a class.</p>
<table><tr><th>test</th><th>stage</th><th>what</th><th>read</th><th>eps (medium)</th><th>E</th><th>sys</th><th>half corr</th>
<th>boundary steps</th><th>eps (surface)</th><th>flags</th></tr>{trs}</table>
<h2>Generator bottleneck gaps (K readout, medium ROI)</h2><table><tr><th>bottleneck</th><th>eps gap</th><th></th></tr>{gtr}</table>
<p>Floor field residuals (incident lattice, half 0): {html.escape(json.dumps({k: v for k, v in fl.items() if isinstance(v, dict)}, default=float))}</p>
<h2>Field-space metrics (address totals: cross-half relative error; marginal shapes on the medium boundary)</h2>
<table><tr><th>pair</th><th>total rel (all)</th><th>total rel (medium)</th><th>energy (medium)</th><th>spatial shape</th>
<th>angular shape</th><th>flux on zero-support addresses</th><th>flux on below-noise addresses</th></tr>{ftr}</table>
{body}</body></html>"""
    (out / "index.html").write_text(page, encoding="utf8")
    (out / "scores.json").write_text(json.dumps(dict(rows=rows, fields=frows, generator_gaps=gaps, readout=readout,
                                                     records=[dict(r, calls=None) for r in rec]), indent=1, default=float))
    pdf = out / "index.pdf"
    pdf.unlink(missing_ok=True)
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if Path(edge).exists():
        prof = out.parent / "_edge_profile_139d"
        subprocess.call([edge, "--headless", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                         f"--print-to-pdf={pdf}", (out / "index.html").as_uri()])
        last = -1
        for _ in range(120):
            time.sleep(1)
            if pdf.exists() and pdf.stat().st_size == last and last > 0:
                break
            last = pdf.stat().st_size if pdf.exists() else -1
        shutil.rmtree(prof, ignore_errors=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"), builder="experiments/coflo139d/analyze139d.py", view=view,
               sources={p.name: sha(p) for p in sorted(run.iterdir()) if p.suffix in (".npz", ".json") and tag in p.name},
               files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    for r in rows:
        if r["readout"] == "K" and r["medium"]:
            m = r["medium"]
            print(f"{r['key']:14s} eps {m['eps']:.4f}±{(m['se'] or 0):.4f} E {m['energy']:.3f} sys {m['systematic']:.3f} "
                  + " ".join(f"{c[0]}{m['boundary'][c]['step_rms']:.3f}" for c in CLASSES if 'boundary' in m)
                  + f"  {r['verdict']}", flush=True)
    print(json.dumps(gaps), flush=True)


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), **kw)
