"""WL115 reviewer figures and tables (descriptive; reads analysis.json, Stage A / C records, eval maps, references, timing).

python figs_r115.py OUTDIR      -> OUTDIR/*.png, OUTDIR/tables.md
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import common_r115 as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"R0": "#888888", "R3C": "#d1495b", "M": "#edae49", "U": "#2e86ab", "ZS": "#6a4c93", "UL": "#3a7d44", "R3U": "#c05299"}
LABEL = {"R0": "R0 raw", "R3C": "R3C", "M": "M-fixed (WL114 M)", "U": "U (SCF-9)", "ZS": "U zero-shot", "UL": "U LR3-trained",
         "R3U": "R3U LR3-trained"}


def tonemap(x, exposure):
    y = np.clip(np.asarray(x, np.float64).transpose(1, 2, 0) * exposure, 0, None)
    y = y / (1 + y)
    return np.clip(y ** (1 / 2.2), 0, 1)


def fam(a):
    return a.split("_r")[0]


def lum(x):
    return np.tensordot(C.LUMA, np.asarray(x, np.float64), 1)


def interval_bars(ax, d, title, margin=None, color="#2e86ab", ylabel="RMSE ratio"):
    ks = sorted(d["per_realization"], key=lambda k: int(k))
    vals = [math.sqrt(d["per_realization"][k]) for k in ks]
    ax.bar(range(len(ks)), vals, color=color, width=0.6)
    ax.axhline(1.0, color="k", lw=0.8)
    if margin:
        ax.axhline(margin, color="k", lw=0.8, ls="--")
    if d.get("gm"):
        ax.axhspan(d["rmse_lo95"], d["rmse_hi95"], color="#bbbbbb", alpha=0.45, lw=0)
        ax.axhline(d["rmse_ratio"], color="#444444", lw=1.4)
    ax.set_xticks(range(len(ks)), [f"r{k}" for k in ks])
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8)


def fig_identity_dependence(out):
    a = C.read(C.OUT / "stageA" / "audit_usage.json")["summary"]
    rois = ("primary", "sss_interior", "silhouette", "material_boundary", "texture_boundary")
    names = ("relabel_1", "relabel_2", "relabel_3", "sphere_mv", "collapse")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.16
    cols = ("#2e86ab", "#4fa3c7", "#86c3dd", "#d1495b", "#888888")
    for i, n in enumerate(names):
        vals = [a[n][r]["gm_mse_ratio"] if r in a[n] else np.nan for r in rois]
        lo = [a[n][r]["lo95"] if r in a[n] else np.nan for r in rois]
        hi = [a[n][r]["hi95"] if r in a[n] else np.nan for r in rois]
        x = np.arange(len(rois)) + (i - 2) * w
        ax.bar(x, vals, w, color=cols[i], label=n)
        ax.errorbar(x, vals, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], fmt="none", ecolor="k", lw=0.8)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks(range(len(rois)), rois)
    ax.set_ylabel("debiased MSE / unmodified (GM, 6 realizations)")
    ax.set_title("WL114 M (frozen) under arbitrary shape-id relabelings of a physically identical scene (dev views, 4 spp)", fontsize=9)
    ax.legend(fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(out / "wl114_identity_dependence.png", dpi=130)
    plt.close(fig)


def fig_scf_cost(out):
    s = C.read(C.OUT / "stageC" / "synthetic_contract.json")["cost_vs_local_complexity"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m, c in ((16, "#2e86ab"), (64, "#d1495b")):
        rows = sorted([(v["measured_overflow_frac"], v["ms_median"]) for k, v in s.items() if k.startswith(f"m{m}_")])
        ax.plot([max(r[0], 1e-5) for r in rows], [r[1] for r in rows], "o-", color=c, label=f"{int(m ** .5)} x {int(m ** .5)} lattice (m = {m})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("pixels whose footprint holds > 2 surfaces (fraction; 1e-5 = none)")
    ax.set_ylabel("fused SCF-9, ms at 512 x 512")
    ax.set_title("SCF-9 cost against local surface complexity (synthetic fields)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "scf_cost_vs_complexity.png", dpi=130)
    plt.close(fig)


def show_scf(ax_row, scf, title_prefix):
    names = ("v", "S", "A_E", "A_S", "A_SE", "A_SW", "Rg2", "Rg4", "Rg8")
    for i, a in enumerate(ax_row):
        a.imshow(np.asarray(scf[i], np.float32), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a.set_title(f"{title_prefix}{names[i]}", fontsize=7)
        a.axis("off")


def fig_guides(out):
    p = C.OUT / "eval" / "maps" / "CAR1_X00_spp4.npz"
    q = C.OUT / "eval" / "maps" / "LR3_LF00_spp4.npz"
    rows = [x for x in (p, q) if x.exists()]
    if not rows:
        return
    fig, ax = plt.subplots(2 * len(rows), 6, figsize=(15, 5.4 * len(rows)))
    for r, path in enumerate(rows):
        z = np.load(path)
        scf = z["scf"].astype(np.float32)
        a0 = ax[2 * r]
        if "cover" in z.files:
            cov = z["cover"].astype(np.float32)
            idx = np.where(cov.max(0) > 0, cov.argmax(0), -1)
            cmap = plt.get_cmap("tab10")
            img = np.where(idx[..., None] >= 0, cmap(np.clip(idx, 0, 9) / 10.0)[..., :3], 0.0)
            a0[0].imshow(img, interpolation="nearest")
            a0[0].set_title("WL114 slot of the dominant shape id\n(colours = arbitrary ids 0..8)", fontsize=7)
        else:
            alb = z["alb"].astype(np.float32).transpose(1, 2, 0)
            a0[0].imshow(np.clip(alb, 0, 1) ** (1 / 2.2), interpolation="nearest")
            a0[0].set_title("LR3 material descriptor (evaluated\ndiffuse reflectance, mean)", fontsize=7)
        a0[0].axis("off")
        show_scf(list(a0[1:]) + list(ax[2 * r + 1][:4]), scf, "SCF-9 ")
        ax[2 * r + 1][4].imshow((scf[1] < 1) & (scf[0] > 0), cmap="gray", interpolation="nearest")
        ax[2 * r + 1][4].set_title("mixed coverage (S < 1)", fontsize=7)
        ax[2 * r + 1][4].axis("off")
        ax[2 * r + 1][5].imshow(np.clip(scf[2:6].min(0), 0, 1), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax[2 * r + 1][5].set_title("min distance-1 affinity\n(dark = surface change)", fontsize=7)
        ax[2 * r + 1][5].axis("off")
        a0[0].text(0, -0.25, "controlled fixture X00" if "CAR1" in path.name else "LR3 LF00", transform=a0[0].transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "guides_scf9.png", dpi=110)
    plt.close(fig)


def fig_preservation(an, out):
    pres = an["sss_preservation"]
    keys = ["primary"] + [r for r in ("silhouette", "material_boundary", "texture_boundary", "sss_interior", "mixed_coverage",
                                      "key_only_boundary", "contact", "shadow") if pres.get(r, {}).get("gm")]
    n = len(keys)
    fig, ax = plt.subplots(1, n, figsize=(2.3 * n, 3.4), sharey=True)
    for i, k in enumerate(keys):
        interval_bars(ax[i], pres[k], k, margin=1.05 if k == "primary" else 1.10, color=COL["U"])
    fig.suptitle("U / M-fixed debiased RMSE ratio per training realization (sealed115, 4 spp); band = paired t 95 %", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "preservation_per_realization.png", dpi=130)
    plt.close(fig)


def fig_accounting(an, out):
    rows = []
    for name, acc in (("M_r0", an["sss_accounting"].get("M_r0")), ("U_r0", an["sss_accounting"].get("U_r0")),
                      ("R3C_r0", an["sss_accounting"].get("R3C_r0"))):
        if acc:
            rows.append((f"SSS {name}", acc["total"]))
    lr3 = an.get("lr3", {}).get("accounting", {})
    for name in ("UL_r0", "ZS_r0", "R3U_r0", "R0"):
        if name in lr3:
            rows.append((f"LR3 {name}", lr3[name]["total"]))
    if not rows:
        return
    classes = sorted({k for _, t in rows for k in t if k.startswith("cls_")})
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(rows) + 1.8))
    for i, (name, t) in enumerate(rows):
        left = 0.0
        for j, c in enumerate(classes):
            sh = t.get(c, {}).get("share", 0.0)
            ax.barh(i, sh, left=left, color=cmap(j % 20), label=c[4:] if i == 0 else None)
            left += sh
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("share of the debiased TOTAL squared error (4 spp)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    fig.savefig(out / "regional_accounting.png", dpi=130)
    plt.close(fig)


def fig_frontier(an, out):
    t = an["sss_tables"]["sealed115"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for f in ("R0", "R3C", "M", "U"):
        if f in t:
            spps = sorted(int(s) for s in t[f])
            ax[0].plot(spps, [t[f][str(s)] if str(s) in t[f] else t[f][s] for s in spps], "o-", color=COL[f], label=LABEL[f])
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("spp")
    ax[0].set_ylabel("GM relative RMSE (T_ECRO)")
    ax[0].set_title("controlled fixture, sealed115", fontsize=9)
    ax[0].legend(fontsize=8)
    c = an.get("cost")
    if c:
        st = c["static_e2e_ms"]
        for f, arm in (("R0", "R0"), ("R3C", "R3C_r0"), ("M", "M_r0"), ("U", "U_r0")):
            spps = sorted(int(s) for s in st)
            xs = [st[str(s)][arm] if str(s) in st else st[s][arm] for s in spps]
            ys = [t[f][str(s)] if str(s) in t[f] else t[f][s] for s in spps]
            ax[1].plot(xs, ys, "o-", color=COL[f], label=LABEL[f])
        ax[1].set_yscale("log")
        ax[1].set_xlabel("static end-to-end ms (RTX 5080, 512 x 512)")
        ax[1].set_title("quality vs latency (static)", fontsize=9)
        ax[1].legend(fontsize=8)
    lr = an.get("lr3", {})
    if lr.get("table"):
        lt = lr["table"]
        raw = lr["raw_table"]
        sp = sorted(int(s) for s in raw)
        ax[2].plot(sp, [raw[str(s)] if str(s) in raw else raw[s] for s in sp], "o-", color=COL["R0"], label=LABEL["R0"])
        for f in ("ZS", "UL", "R3U"):
            if f in lt:
                s2 = sorted(int(s) for s in lt[f])
                ax[2].plot(s2, [lt[f][str(s)] if str(s) in lt[f] else lt[f][s] for s in s2], "o-", color=COL[f], label=LABEL[f])
        ax[2].set_xscale("log", base=2)
        ax[2].set_yscale("log")
        ax[2].set_xlabel("spp")
        ax[2].set_title("LR3 final views (640 x 360), T_ECRO of the native estimator", fontsize=9)
        ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=130)
    plt.close(fig)


def fig_runtime(an, out):
    c = an.get("cost")
    tl = an.get("lr3", {}).get("timing")
    if not c:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    labels = ["guide pass M\n(coverage + material)", "guide pass U\n(keys + SCF-9 + material)", "SCF-9 alone", "recon M", "recon U",
              "subsystem M", "subsystem U"]
    vals = [c["guides4_M_ms"], c["guides4_U_ms"], c["scf_only_ms"], c["recon_M_ms"], c["recon_U_ms"], c["sub_M_ms"], c["sub_U_ms"]]
    ax[0].barh(range(len(vals)), vals, color=[COL["M"], COL["U"], COL["U"], COL["M"], COL["U"], COL["M"], COL["U"]])
    for i, v in enumerate(vals):
        ax[0].text(v, i, f" {v:.2f}", va="center", fontsize=7)
    ax[0].set_yticks(range(len(vals)), labels, fontsize=7)
    ax[0].set_xlabel("median ms (512 x 512, RTX 5080)")
    ax[0].set_title("controlled fixture: reconstruction subsystem components", fontsize=9)
    if tl:
        ks = [k for k in ("640x360", "512x512", "1280x720") if k in tl]
        comps = ("frame_spp4", "guides4_U", "scf_only", "recon_U", "guides8_scf", "recon_R3U")
        w = 0.8 / len(comps)
        cmap = plt.get_cmap("tab10")
        for j, cn in enumerate(comps):
            ax[1].bar(np.arange(len(ks)) + (j - len(comps) / 2) * w, [tl[k]["components"].get(cn, np.nan) for k in ks], w,
                      color=cmap(j), label=cn)
        ax[1].set_xticks(range(len(ks)), ks)
        ax[1].set_yscale("log")
        ax[1].set_ylabel("median ms")
        ax[1].set_title("LR3: native frame (4 spp) and reconstruction components", fontsize=9)
        ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "runtime_breakdown.png", dpi=130)
    plt.close(fig)


def fig_maps(out):
    md = C.OUT / "eval" / "maps"
    for p in sorted(md.glob("*.npz")):
        z = np.load(p)
        scene = "LR3" if p.name.startswith("LR3_") else "CAR1"
        tag = p.stem.split("_")[1]
        spp = p.stem.split("spp")[-1]
        if scene == "CAR1":
            rd = (C.OUT if tag.startswith("X") else C.OUT114) / "refs" / "CAR1" / f"{tag}.npz"
            arms = ("R0", "R3C_r0", "M_r0", "U_r0")
        else:
            import data_lr3_r115 as DL
            rd = DL.refdir(C.LR3_RES) / f"{tag}.npz"
            arms = ("R0", "ZS_r0", "UL_r0", "R3U_r0")
        if not rd.exists():
            continue
        with np.load(rd) as r:
            m = r["mean"].astype(np.float64)
        ref = m[0:3] + m[3:6] + m[6:9]
        lr_ = lum(ref)
        expo = 0.5 / max(np.percentile(lr_[lr_ > 0], 60), 1e-6)
        arms = [a for a in arms if f"{a}|last" in z.files]
        fig, ax = plt.subplots(3, len(arms) + 1, figsize=(3.2 * (len(arms) + 1), 3.0 * 3 * (lr_.shape[0] / lr_.shape[1]) + 1.2))
        ax[0][0].imshow(tonemap(ref, expo))
        ax[0][0].set_title("T_ECRO reference", fontsize=8)
        inp = z["last_input"].astype(np.float64)
        ax[1][0].imshow(tonemap(inp[0:3] + inp[3:6] + inp[6:9], expo))
        ax[1][0].set_title(f"input frame ({spp} spp)", fontsize=8)
        ax[2][0].axis("off")
        sc = 0.1 * float(lr_.mean())
        for j, a in enumerate(arms):
            y = z[f"{a}|last"].astype(np.float64)
            ax[0][j + 1].imshow(tonemap(y, expo))
            ax[0][j + 1].set_title(f"{a}: one frame", fontsize=8)
            if f"{a}|total|mean" in z.files:
                mu = z[f"{a}|total|mean"].astype(np.float64)
                sd = np.sqrt(np.maximum(z[f"{a}|total|var"].astype(np.float64), 0))
                ax[1][j + 1].imshow(lum(mu - ref), cmap="RdBu_r", vmin=-sc, vmax=sc)
                ax[1][j + 1].set_title(f"{a}: expectation bias (8 frames)", fontsize=8)
                ax[2][j + 1].imshow(lum(sd), cmap="magma", vmin=0, vmax=2 * sc)
                ax[2][j + 1].set_title(f"{a}: per-pixel std", fontsize=8)
        for row in ax:
            for a in row:
                a.axis("off")
        fig.suptitle(f"{scene} {tag}, {spp} spp; identical exposure per row (bias / std colour range +-{sc:.3g} luminance)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"maps_{scene}_{tag}_spp{spp}.png", dpi=100)
        plt.close(fig)


def fig_lr3_crops(out):
    md = C.OUT / "eval" / "maps"
    import data_lr3_r115 as DL
    tiles = []
    for p in sorted(md.glob("LR3_*_spp4.npz")):
        tag = p.stem.split("_")[1]
        rd = DL.refdir(C.LR3_RES) / f"{tag}.npz"
        if not rd.exists():
            continue
        z = np.load(p)
        with np.load(rd) as r:
            m = r["mean"].astype(np.float64)
        ref = m[0:3] + m[3:6] + m[6:9]
        # the 96 x 96 crop with the largest albedo-gradient energy (texture / boundary detail), chosen from the guide only
        alb = lum(z["alb"].astype(np.float64))
        g = np.abs(np.diff(alb, axis=0))[:, :-1] + np.abs(np.diff(alb, axis=1))[:-1, :]
        H, W = g.shape
        best, by, bx = -1, 0, 0
        for y in range(0, H - 96, 24):
            for x in range(0, W - 96, 24):
                s = g[y:y + 96, x:x + 96].sum()
                if s > best:
                    best, by, bx = s, y, x
        tiles.append((tag, z, ref, by, bx))
    if not tiles:
        return
    arms = ("R0", "ZS_r0", "UL_r0", "R3U_r0")
    fig, ax = plt.subplots(len(tiles), len(arms) + 1, figsize=(2.4 * (len(arms) + 1), 2.4 * len(tiles)))
    ax = np.atleast_2d(ax)
    for i, (tag, z, ref, y, x) in enumerate(tiles):
        lr_ = lum(ref)
        expo = 0.5 / max(np.percentile(lr_[lr_ > 0], 60), 1e-6)
        sl = (slice(None), slice(y, y + 96), slice(x, x + 96))
        ax[i][0].imshow(tonemap(ref[sl], expo), interpolation="nearest")
        ax[i][0].set_title(f"{tag} reference", fontsize=7)
        for j, a in enumerate(arms):
            if f"{a}|last" in z.files:
                ax[i][j + 1].imshow(tonemap(z[f"{a}|last"].astype(np.float64)[sl], expo), interpolation="nearest")
                ax[i][j + 1].set_title(a, fontsize=7)
        for a in ax[i]:
            a.axis("off")
    fig.suptitle("LR3 texture / boundary crops (4 spp, one frame; crop = highest albedo-gradient energy, chosen from the guide)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lr3_crops.png", dpi=120)
    plt.close(fig)


def tables(an, verdict, out):
    L = ["# WL115 tables", ""]
    L += ["## Verdicts", "", "| question | disposition |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in verdict.items()]
    L += ["", "## Controlled fixture: GM relative RMSE (sealed115, qualified views, realization mean)", ""]
    t = an["sss_tables"]["sealed115"]
    spps = sorted(int(s) for s in next(iter(t.values())))
    L += ["| arm | " + " | ".join(f"{s} spp" for s in spps) + " |", "|---|" + "---|" * len(spps)]
    for f, row in t.items():
        L += [f"| {f} | " + " | ".join(f"{(row.get(str(s)) or row.get(s) or float('nan')):.4f}" for s in spps) + " |"]
    L += ["", "## U / M-fixed (paired training-level, 4 spp, sealed115)", "", "| ROI | RMSE ratio | 95 % | sd(log MSE) | per realization |", "|---|---|---|---|---|"]
    for k, d in an["sss_preservation"].items():
        if isinstance(d, dict) and d.get("gm"):
            pr = ", ".join(f"{math.sqrt(v):.3f}" for _, v in sorted(d["per_realization"].items(), key=lambda kv: int(kv[0])))
            L += [f"| {k} | {d['rmse_ratio']:.3f} | [{d['rmse_lo95']:.3f}, {d['rmse_hi95']:.3f}] | {d['sd_log']:.3f} | {pr} |"]
    lr = an.get("lr3", {})
    if lr.get("table"):
        L += ["", "## LR3 (640 x 360, qualified final views): GM relative RMSE, realization mean", ""]
        lt = dict(lr["table"])
        sp = sorted(int(s) for s in lr["raw_table"])
        L += ["| arm | " + " | ".join(f"{s} spp" for s in sp) + " |", "|---|" + "---|" * len(sp)]
        L += ["| R0 | " + " | ".join(f"{(lr['raw_table'].get(str(s)) or lr['raw_table'].get(s) or float('nan')):.4f}" for s in sp) + " |"]
        for f in ("ZS", "UL", "R3U"):
            if f in lt:
                L += [f"| {f} | " + " | ".join(f"{(lt[f].get(str(s)) or lt[f].get(s) or float('nan')):.4f}" if (str(s) in lt[f] or s in lt[f]) else "-" for s in sp) + " |"]
        L += ["", "| comparison (4 spp) | ROI | RMSE ratio | 95 % |", "|---|---|---|---|"]
        for name in ("UL_over_R0", "ZS_over_R0"):
            for roi, d in lr[name].items():
                if d.get("gm"):
                    L += [f"| {name} | {roi} | {d['rmse_ratio']:.3f} | [{d['rmse_lo95']:.3f}, {d['rmse_hi95']:.3f}] |"]
        for name in ("ZS_vs_UL", "UL_vs_R3U"):
            for roi, d in lr[name].items():
                if d:
                    L += [f"| {name} (Welch) | {roi} | {d['rmse_ratio']:.3f} | [{d['rmse_lo95']:.3f}, {d['rmse_hi95']:.3f}] |"]
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    an = C.read(C.OUT / "analysis" / "analysis.json")
    verdict = C.read(C.OUT / "analysis" / "verdict.json")
    for f in (lambda: fig_identity_dependence(out), lambda: fig_scf_cost(out), lambda: fig_guides(out),
              lambda: fig_preservation(an, out), lambda: fig_accounting(an, out), lambda: fig_frontier(an, out),
              lambda: fig_runtime(an, out), lambda: fig_maps(out), lambda: fig_lr3_crops(out), lambda: tables(an, verdict, out)):
        try:
            f()
        except Exception as e:                       # a figure failure must not hide the others; reported
            print("FIG_FAIL", repr(e), flush=True)
    print("FIGS_DONE", sorted(p.name for p in out.iterdir()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
