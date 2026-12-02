"""WL114 reviewer figures and tables (descriptive only; reads analysis.json, eval maps, refs, Stage B and timing).

python figs_r114.py OUTDIR      -> OUTDIR/*.png, OUTDIR/tables.md
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import common_r114 as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"R0": "#888888", "R3C": "#d1495b", "A": "#2e86ab", "M": "#edae49", "R3H": "#6a4c93"}


def tonemap(x, exposure):
    y = np.clip(np.asarray(x, np.float64).transpose(1, 2, 0) * exposure, 0, None)
    y = y / (1 + y)
    return np.clip(y ** (1 / 2.2), 0, 1)


def fam(a):
    return a.split("_r")[0]


def per_realization(an, out):
    m = an["material"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, (name, d) in enumerate((("primary", m["primary"]), ("texture_boundary", m["texture_boundary"]))):
        ks = sorted(d["per_realization"], key=int)
        ax[i].bar(range(len(ks)), [d["per_realization"][k] for k in ks], color=COL["M"])
        ax[i].axhline(1.0, color="k", lw=0.8)
        ax[i].axhline(0.9, color="k", lw=0.8, ls="--")
        if d["gm"]:
            ax[i].axhspan(d["lo95"], d["hi95"], color="#cccccc", alpha=0.5)
            ax[i].axhline(d["gm"], color="#555555", lw=1.5)
        ax[i].set_xticks(range(len(ks)), [f"r{k}" for k in ks])
        ax[i].set_title(f"M / A debiased MSE, {name}, 4 spp")
    fig.tight_layout()
    fig.savefig(out / "material_per_realization.png", dpi=130)
    plt.close(fig)


def frontier(an, tim, out):
    tq = an["tables"]["sealed"]["primary"]
    st = tim["static"]["result"] if tim else None
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for f in ("R0", "R3C", "A", "M", "R3H"):
        arms = [a for a in tq if fam(a) == f]
        if not arms:
            continue
        spps = sorted(int(s) for s in tq[arms[0]])
        vals = np.array([[tq[a][str(s)] if isinstance(next(iter(tq[a])), str) else tq[a][s] for s in spps] for a in arms], float)
        mean = np.exp(np.nanmean(np.log(vals), 0))
        ax[0].plot(spps, mean, "o-", color=COL[f], label=f)
        if st and f in ("R0", "R3C", "A", "M"):
            ta = {"R0": "R0", "R3C": "R3C_r0", "A": "A_r0", "M": "M_r0"}[f]
            ms = [st[str(s)][ta]["median_ms"] for s in spps]
            ax[1].plot(ms, mean, "o-", color=COL[f], label=f)
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("spp")
    ax[0].set_ylabel("GM relative RMSE (sealed, primary)")
    ax[0].legend()
    ax[1].set_xlabel("static E2E latency (ms, RTX 5080)")
    ax[1].set_yscale("log")
    ax[1].set_title("quality-cost frontier")
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=130)
    plt.close(fig)


def accounting_fig(an, out):
    acc = an.get("accounting", {})
    X = an["baseline"]["strongest"]
    rows = [("R0", an.get("accounting_R0", {}))] + [(f"{f}_r0", acc.get(f, {}).get("0", {})) for f in ("R3C", "A", "M")]
    classes = [k for k in C.DISJOINT]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for j, q in enumerate(("total", "low", "high")):
        for i, (name, a) in enumerate(rows):
            if q not in a:
                continue
            bottom = 0
            for c in classes:
                s = a[q].get("cls_" + c, {}).get("share", 0)
                ax[j].bar(i, s, bottom=bottom, label=c if i == 0 and j == 0 else None)
                bottom += s
        ax[j].set_xticks(range(len(rows)), [r[0] for r in rows])
        ax[j].set_title(f"{q}: share of debiased squared error (4 spp, sealed)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "regional_accounting.png", dpi=130)
    plt.close(fig)


def maps(out):
    mdir = C.OUT / "eval" / "maps"
    for p in sorted(mdir.glob("CAR1_*_spp4.npz")) + sorted(mdir.glob("CAR1_*_spp1.npz")):
        tag = p.stem.split("_", 1)[1].rsplit("_spp", 1)[0]
        z = np.load(p)
        with np.load(C.OUT / "refs" / "CAR1" / f"{tag}.npz") as r:
            m = r["mean"].astype(np.float64)
        ref = m[0:3] + m[3:6] + m[6:9]
        ex = 1.0 / max(np.percentile(np.tensordot(C.LUMA, ref, 1), 99), 1e-6)
        arms = [a for a in ("R0", "R3C_r0", "A_r0", "M_r0") if f"{a}|total|mean" in z.files]
        fig, ax = plt.subplots(3, len(arms) + 1, figsize=(3.2 * (len(arms) + 1), 9.6))
        ax[0, 0].imshow(tonemap(ref, ex))
        ax[0, 0].set_title("T_ECRO")
        ax[1, 0].imshow(tonemap(z["last_input"].astype(np.float64)[0:3] + z["last_input"].astype(np.float64)[3:6] +
                                z["last_input"].astype(np.float64)[6:9], ex))
        ax[1, 0].set_title("input (last replicate)")
        ax[2, 0].axis("off")
        lr = np.tensordot(C.LUMA, ref, 1)
        for j, a in enumerate(arms):
            mean = z[f"{a}|total|mean"].astype(np.float64)
            var = z[f"{a}|total|var"].astype(np.float64)
            ax[0, j + 1].imshow(tonemap(z[f"{a}|last"].astype(np.float64), ex))
            ax[0, j + 1].set_title(f"{a} (one frame)")
            b = np.tensordot(C.LUMA, mean, 1) - lr
            ax[1, j + 1].imshow(b / max(lr.mean(), 1e-9), cmap="RdBu_r", vmin=-0.2, vmax=0.2)
            ax[1, j + 1].set_title("signed bias / mean (expectation)")
            ax[2, j + 1].imshow(np.sqrt(np.tensordot(C.LUMA ** 2, var, 1)) / max(lr.mean(), 1e-9), cmap="magma", vmin=0, vmax=0.3)
            ax[2, j + 1].set_title("std / mean")
        for a_ in ax.flat:
            a_.set_xticks([])
            a_.set_yticks([])
        fig.tight_layout()
        fig.savefig(out / f"maps_{p.stem}.png", dpi=90)
        plt.close(fig)


def material_guides(out):
    import views_r114 as VW
    V = VW.load()
    tags = [t for t in ("S00", "S02", "S04", "F0_V0") if (C.OUT / "refs" / f"aux_{t}.npz").exists()]
    fig, ax = plt.subplots(len(tags), 4, figsize=(13, 3.2 * len(tags)))
    ax = np.atleast_2d(ax)
    for i, t in enumerate(tags):
        z = np.load(C.OUT / "refs" / f"aux_{t}.npz")
        hist, cls = C.regions({k: z[k] for k in z.files}, V[t]["g"])
        ax[i, 0].imshow(np.clip(z["alb"].transpose(1, 2, 0), 0, 1))
        ax[i, 0].set_title(f"{t}: reflectance (8x8 mean)")
        ax[i, 1].imshow(z["alb_std"], cmap="magma")
        ax[i, 1].set_title("sub-pixel reflectance std")
        ax[i, 2].imshow(z["cover"].argmax(0), cmap="tab10")
        ax[i, 2].set_title("dominant shape id (existing guide)")
        lab = np.zeros(z["sid"].shape)
        for k, c in enumerate(C.DISJOINT):
            if c in cls:
                lab[cls[c]] = k + 1
        ax[i, 3].imshow(lab, cmap="tab10", vmin=0, vmax=10)
        ax[i, 3].set_title("disjoint classes")
        for a_ in ax[i]:
            a_.set_xticks([])
            a_.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "material_guides.png", dpi=90)
    plt.close(fig)


def write_tables(an, tim, sb, out):
    L = ["# WL114 tables (descriptive; generated by figs_r114.py)", ""]
    L.append("## Verdict inputs")
    L.append("```")
    L.append(json.dumps({k: an[k] for k in ("baseline", "qualified_sealed", "realizations")}, indent=1))
    L.append("```")
    for name in ("sealed", "hist", "held", "dev", "edited"):
        t = an["tables"][name]["primary"]
        arms = sorted(t)
        spps = sorted({int(s) for a in arms for s in t[a]})
        L += ["", f"## {name}: GM relative RMSE (primary)", "", "| arm | " + " | ".join(str(s) for s in spps) + " |",
              "|---|" + "---|" * len(spps)]
        for a in arms:
            L.append(f"| {a} | " + " | ".join(("%.4f" % t[a][str(s)]) if t[a].get(str(s)) is not None else "-" for s in spps) + " |")
    m = an["material"]
    L += ["", "## Material (M / A, training-level, 4 spp, qualified sealed)", ""]
    for roi, d in m["regional"].items():
        if d["gm"] is not None:
            L.append(f"- {roi}: GM {d['gm']:.3f} [{d['lo95']:.3f}, {d['hi95']:.3f}] (n = {d['n']}; per realization "
                     + ", ".join(f"{v:.3f}" for _, v in sorted(d["per_realization"].items(), key=lambda kv: int(kv[0]))) + ")")
    if tim:
        L += ["", "## Static E2E latency (ms, median of 30 rounds)", ""]
        st = tim["static"]["result"]
        arms = list(next(iter(st.values())))
        L += ["| spp | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for s, row in st.items():
            L.append(f"| {s} | " + " | ".join("%.2f" % row[a]["median_ms"] for a in arms) + " |")
        L += ["", "## Components (ms)", "```", json.dumps(tim["components"]["result"], indent=1), "```"]
    if sb:
        L += ["", "## Stage B (development views)", "```", json.dumps(sb, indent=1)[:20000], "```"]
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(outdir):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    an = C.read(C.OUT / "analysis" / "analysis.json")
    tim = C.read(C.OUT / "timing" / "timing.json") if (C.OUT / "timing" / "timing.json").exists() else None
    sbp = C.OUT / "stageB" / "digest.json"
    sb = C.read(sbp) if sbp.exists() else None
    for fn in (lambda: per_realization(an, out), lambda: frontier(an, tim, out), lambda: accounting_fig(an, out),
               lambda: maps(out), lambda: material_guides(out), lambda: write_tables(an, tim, sb, out)):
        try:
            fn()
        except Exception as e:  # figures are descriptive; a failing panel is reported, never silently dropped
            print("FIG_ERROR", repr(e), flush=True)
    print("FIGS_DONE", out)


if __name__ == "__main__":
    main(sys.argv[1])
