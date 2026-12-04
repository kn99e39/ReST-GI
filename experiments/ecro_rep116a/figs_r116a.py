"""WL116A reviewer figures and tables (descriptive; reads analysis.json and the stage / timing outputs; numpy + matplotlib).

python figs_r116a.py OUTDIR      -> OUTDIR/*.png, OUTDIR/tables.md
"""
import json
import sys
from pathlib import Path

import numpy as np

import common_r116a as C

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"R0": "#888888", "U": "#2e86ab", "G_exact": "#3a7d44", "T_orig": "#b5838d", "T_exec": "#9c89b8", "T_exact": "#6a4c93",
       "R3C": "#d1495b", "R3U": "#c05299"}
LAB = {"U": "U (WL115)", "T_orig": "T historical (WL116)", "T_exec": "T exact execution", "T_exact": "T exact execution + acquisition",
       "G_exact": "G exact", "R0": "raw frame"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd",
                     "grid.linewidth": 0.6})


def rd(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cost_breakdown(an, out):
    """camera-changing subsystem per generation: guide pass and reconstruction (wall medians, final timing)."""
    rows = []
    for sc, res in (("sss", "512x512"), ("lr3", "640x360"), ("lr3", "1280x720")):
        c = (an["cost"].get(sc) or {}).get(res)
        if not c:
            continue
        w = c["wall_T"]
        rows.append((f"{sc.upper()} {res}", [("U", w["guides_U"], w["recon_U"]), ("T_orig", w["guides_T_orig"], w["recon_T_orig"]),
                                              ("T_exec", w["guides_T_orig"], w["recon_T_exec"]), ("T_exact", w["guides_T_exact"], w["recon_T_exec"])],
                     w["sub_U"]))
    fig, axs = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 3.6))
    for ax, (title, gens, subU) in zip(np.atleast_1d(axs), rows):
        x = np.arange(len(gens))
        g = [a[1] for a in gens]
        r = [a[2] for a in gens]
        ax.bar(x, g, 0.6, color=[COL[a[0]] for a in gens], alpha=0.55, edgecolor="white", linewidth=1.5, label="guide pass + descriptors")
        ax.bar(x, r, 0.6, bottom=g, color=[COL[a[0]] for a in gens], edgecolor="white", linewidth=1.5, label="reconstruction")
        ax.axhline(1.15 * subU, color="k", lw=0.9, ls="--")
        ax.text(-0.45, 1.15 * subU, "1.15 x U", va="bottom", ha="left", fontsize=8)
        for i, (gg, rr) in enumerate(zip(g, r)):
            ax.text(i, gg + rr, f"{gg + rr:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, ["U", "T hist.", "T exec", "T exact"])
        ax.set_title(title)
        ax.set_ylabel("ms (median wall, camera-changing)")
    h, l_ = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Camera-changing reconstruction subsystem (light = guide pass incl. descriptors, dark = reconstruction)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "cost_breakdown.png", dpi=150)
    plt.close(fig)


def recon_phases(an, out):
    """device busy time per reconstruction phase (nsys, renderer-free workload), historical T vs exact execution vs U."""
    nb = an["stageB"]["nsys"]
    names = [("sss_512x512", "SSS 512x512"), ("lr3_640x360", "LR3 640x360"), ("lr3_1280x720", "LR3 1280x720")]
    order = ["features", "stem", "trunk", "head", "beta", "mod_convert", "mod_relation", "mod_accumulate", "mod_stack", "filter", "filter_tck"]
    cmap = plt.get_cmap("tab20")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (n, title) in zip(axs, names):
        d = nb.get(f"nsys_B_recwork_{n}")
        if not d:
            continue
        arms = [a for a in ("U", "T", "Tx") if f"A:{n}/{a}" in d]
        for i, a in enumerate(arms):
            ph = d[f"A:{n}/{a}"]["phases"]
            b = 0.0
            for j, p in enumerate(order):
                if p in ph:
                    val = ph[p].get("device_busy_ms_median", ph[p]["device_busy_ms"])
                    ax.bar(i, val, 0.6, bottom=b, color=cmap(j), edgecolor="white", linewidth=0.8, label=p if (i == len(arms) - 1 or a == "T") else None)
                    b += val
            ax.text(i, b, f"{b:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(arms)), [{"U": "U", "T": "T historical", "Tx": "T exact exec"}[a] for a in arms])
        ax.set_title(title)
        ax.set_ylabel("device busy ms per call (nsys)")
    h, l_ = axs[1].get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l_):
        seen.setdefault(ll, hh)
    fig.legend(seen.values(), seen.keys(), loc="center right", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(out / "recon_phases_device.png", dpi=150)
    plt.close(fig)


def scaling(an, out):
    """reconstruction device time per megapixel vs resolution (graph device spans; Stage A historical, Stage B exact)."""
    sa = an["stageA"].get("stages_lr3", {})
    sb = an["stageB"].get("stages_lr3", {})
    ss = an["stageA"].get("stages_sss", {})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    res = [r for r in ("640x360", "512x512", "1280x720") if r in sa]
    mp = [int(r.split("x")[0]) * int(r.split("x")[1]) / 1e6 for r in res]
    for key, lab, col, src, grp in (("H1/recon_U", "U", COL["U"], sa, "graph_device"), ("H1/recon_T", "T historical", COL["T_orig"], sa, "graph_device"),
                                    ("recon_Tx", "T exact execution", COL["T_exec"], sb, "graph_device_exec_group")):
        y = [src[r][grp].get(key) for r in res]
        if None in y:
            continue
        ax.plot(mp, [a / m for a, m in zip(y, mp)], "o-", color=col, lw=2, ms=6, label=lab)
    ax.set_xlabel("megapixels (LR3: 640x360, 512x512, 1280x720)")
    ax.set_ylabel("reconstruction device ms per megapixel")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Resolution scaling of the reconstruction (CUDA-graph device time)")
    fig.tight_layout()
    fig.savefig(out / "resolution_scaling.png", dpi=150)
    plt.close(fig)


def dram(an, out):
    """nsys GPU-metrics DRAM bandwidth utilization per phase of the historical T at 640 x 360 vs 1280 x 720 (Stage A)."""
    na = an["stageA"]["nsys"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    phases = ["features", "trunk", "head", "mod_convert", "mod_relation", "mod_accumulate", "mod_stack", "filter"]
    x = np.arange(len(phases))
    for i, (n, col) in enumerate((("lr3_640x360", "#9ecae1"), ("lr3_1280x720", "#08519c"))):
        d = na.get(f"nsys_A_recwork_{n}", {}).get(f"A:{n}/T")
        if not d:
            continue
        rdp = [(d["phases"].get(p, {}).get("dram_read_pct") or 0) + (d["phases"].get(p, {}).get("dram_write_pct") or 0) for p in phases]
        ax.bar(x + (i - 0.5) * 0.38, rdp, 0.38, color=col, edgecolor="white", label=n.replace("lr3_", "LR3 "))
    ax.set_xticks(x, phases, rotation=25)
    ax.set_ylabel("DRAM read + write [% of peak]")
    ax.set_title("Historical T reconstruction: DRAM bandwidth utilization by phase (nsys GPU metrics)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "dram_utilization.png", dpi=150)
    plt.close(fig)


def frontier_plot(an, out):
    fr = an["frontier"]
    keys = [k for k in ("sss_512x512", "lr3_640x360") if k in fr]
    fig, axs = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4))
    for ax, k in zip(np.atleast_1d(axs), keys):
        pts = fr[k]["points"]
        for arm in ("R0", "U", "G_exact", "T_orig", "T_exact"):
            p = [q for q in pts if q["arm"] == arm and q["primary_rmse"] is not None]
            if not p:
                continue
            ax.plot([q["e2e_camera_ms"] for q in p], [q["primary_rmse"] for q in p], "o-", color=COL[arm], lw=2, ms=5, label=LAB[arm])
            for q in p:
                ax.annotate(f"{q['spp']}", (q["e2e_camera_ms"], q["primary_rmse"]), textcoords="offset points", xytext=(3, 3), fontsize=7, color="#444444")
        for b in (10, 15, 20):
            ax.axvline(b, color="#999999", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("camera-changing E2E latency, ms (native frame + subsystem, median wall)")
        ax.set_ylabel("primary relative RMSE (GM over views and realizations)")
        ax.set_title(k.replace("_", " ").upper() + "  (labels = spp)")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=150)
    plt.close(fig)


def exec_diagram(out):
    """original vs optimized execution of one TCK pass (schematic, sizes for 512 x 512, R = 2)."""
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.6))
    hist = [("TNet head\n(cuDNN 1x1, fp16 NHWC)", 0.33), ("logits .float()\n.contiguous()\n150ch fp32 NCHW", 1.46),
            ("per pass x relation:\npad + unfold mu/sig/val\n25 taps -> logA", 2.90), ("beta x logA + logits\n(2 x 25 x H x W)", 1.78),
            ("stack 3 passes\n(150 x H x W fp32)", 0.37), ("_atrous x 3 passes\nx 2 components", 0.25)]
    opt = [("TNet head\n(unchanged)", 0.33), ("tiled transpose\nfp16 NHWC -> NCHW\n(exact copy)", 0.26),
           ("_atrous_tck x 3 passes:\nlogA in registers,\nshared LOW / HIGH,\nmax + exp loops", 0.42)]
    for ax, seq, title in ((axs[0], hist, "WL116 historical (PyTorch modulate inside the CUDA graph)"),
                           (axs[1], opt, "WL116A exact execution (bitwise-identical output)")):
        x = 0.0
        for lab, ms in seq:
            w = max(ms, 0.25) * 1.2
            ax.add_patch(plt.Rectangle((x, 0), w, 1, facecolor="#efe9f7" if "atrous" in lab else "#f2f2f2", edgecolor="#6a4c93", lw=1))
            ax.text(x + w / 2, 0.55, lab, ha="center", va="center", fontsize=7)
            ax.text(x + w / 2, -0.15, f"{ms:.2f} ms", ha="center", va="top", fontsize=7, color="#6a4c93")
            x += w + 0.15
        ax.set_xlim(-0.1, 9.5)
        ax.set_ylim(-0.5, 1.2)
        ax.axis("off")
        ax.set_title(title, fontsize=9, loc="left")
    fig.text(0.01, 0.01, "Device ms per call: SSS 512x512, nsys (Stage A historical T, Stage B devkern / nsys). Materialized per-tap tensors removed.",
             fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "execution_diagram.png", dpi=150)
    plt.close(fig)


def tonemap(x, exposure):
    y = np.clip(np.asarray(x, np.float64).transpose(1, 2, 0) * exposure, 0, None)
    y = y / (1 + y)
    return np.clip(y ** (1 / 2.2), 0, 1)


def images(out):
    """original vs optimized reconstructions (sealed view) and the Stage D development error maps."""
    for sc, tag, dtag in (("sss", "Y00", "F1_W0"), ("lr3", "LG01", "LD00")):
        p = C.OUT / "vis" / f"vis_{sc}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        ref = z[f"{tag}_ref"]
        ex = 0.5 / max(float(np.percentile(ref.mean(0), 90)), 1e-6)
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.6))
        panels = [(f"{tag} reference", z[f"{tag}_ref"]), ("4-spp input", z[f"{tag}_input"]), ("T historical (WL116)", z[f"{tag}_T_orig"]),
                  ("T exact execution + acquisition", z[f"{tag}_T_exact"])]
        for ax, (t, im) in zip(axs[0], panels):
            ax.imshow(tonemap(im, ex))
            ax.set_title(t, fontsize=8)
            ax.axis("off")
        d1 = np.abs(z[f"{tag}_T_exec"] - z[f"{tag}_T_orig"]).max(0)
        d2 = np.abs(z[f"{tag}_T_exact"] - z[f"{tag}_T_orig"]).max(0)
        for ax, (t, d) in zip(axs[1][:2], ((f"|T exec - T historical|, max {d1.max():.1e}", d1), (f"|T exact - T historical|, max {d2.max():.1e}", d2))):
            ax.imshow(d, cmap="magma", vmin=0, vmax=max(float(d.max()), 1e-9))
            ax.set_title(t, fontsize=8)
            ax.axis("off")
        dref = z[f"{dtag}_ref"]
        exd = 0.5 / max(float(np.percentile(dref.mean(0), 90)), 1e-6)
        err = lambda y: np.abs(y - dref).mean(0) / (np.abs(dref).mean(0) + 1e-2)
        dv = [("exact", z[f"{dtag}_T_exact"]), ("sub4", z[f"{dtag}_T_sub4"])] + ([("klight1", z[f"{dtag}_T_klight1"])] if f"{dtag}_T_klight1" in z else [])
        vmax = float(np.percentile(err(dv[0][1]), 99))
        for ax, (nm, y) in zip(axs[1][2:], dv[1:] if len(dv) > 2 else dv):
            ax.imshow(err(y) - err(dv[0][1]), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(f"Stage D dev {dtag}: rel. error({nm}) - rel. error(exact)", fontsize=8)
            ax.axis("off")
        fig.suptitle(f"{sc.upper()}: exact generations are bitwise identical (difference maps are exactly zero); Stage D development error maps (red = worse)")
        fig.tight_layout()
        fig.savefig(out / f"images_{sc}.png", dpi=130)
        plt.close(fig)


def tables(an, v, out):
    L = ["# WL116A tables", "", "## Verdicts", ""]
    for k, x in v.items():
        L.append(f"- {k}: {x}")
    L += ["", "## Camera-changing subsystem (median wall ms; ratio to matched U with bootstrap 95 % interval)", "",
          "| workload | U | T hist. | T exec | T exact | T hist./U | T exec/U | T exact/U | G exact/U | added acquisition exact / hist. |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sc in ("sss", "lr3"):
        for res, c in (an["cost"].get(sc) or {}).items():
            if not isinstance(c, dict) or "wall_T" not in c:
                continue
            w, r, g = c["wall_T"], c["T"], c["G"]
            f = lambda d: f"{d['ratio']:.2f} [{d['lo95']:.2f}, {d['hi95']:.2f}]"
            L.append(f"| {sc.upper()} {res} | {w['sub_U']:.2f} | {w['sub_T_orig']:.2f} | {w['sub_T_exec']:.2f} | {w['sub_T_exact']:.2f} | "
                     f"{f(r['sub_T_orig_over_U'])} | {f(r['sub_T_exec_over_U'])} | {f(r['sub_T_exact_over_U'])} | {f(g['sub_G_exact_over_U'])} | "
                     f"{r['added_acq_T_exact_over_orig']['ratio']:.2f} |")
    L += ["", "## Components (median wall ms)", "", "| workload | guides U | guides T hist. | guides T exact | recon U | recon T hist. | recon T exec | frame 1 / 4 / 8 spp |",
          "|---|---|---|---|---|---|---|---|"]
    for sc in ("sss", "lr3"):
        for res, c in (an["cost"].get(sc) or {}).items():
            if not isinstance(c, dict) or "wall_T" not in c:
                continue
            w = c["wall_T"]
            L.append(f"| {sc.upper()} {res} | {w['guides_U']:.2f} | {w['guides_T_orig']:.2f} | {w['guides_T_exact']:.2f} | {w['recon_U']:.2f} | "
                     f"{w['recon_T_orig']:.2f} | {w['recon_T_exec']:.2f} | {w['frame1']:.1f} / {w['frame4']:.1f} / {w['frame8']:.1f} |")
    L += ["", "## Frontier routes (frozen A / B)", ""]
    for k, fr in an["frontier"].items():
        if "routes" not in fr:
            continue
        L.append(f"- {k}: route A holds = {fr['route_A_holds']}, route B holds = {fr['route_B_holds']}; candidate rows A {len(fr['routes']['A'])}, B {len(fr['routes']['B'])}")
        for n in fr["nearest_cost_U"]:
            L.append(f"  - T exact @{n['T_spp']} spp ({n['e2e_T']:.1f} ms) vs cost-nearest U @{n['U_spp']} ({n['e2e_U']:.1f} ms): primary RMSE ratio "
                     f"{n['rmse_gm']:.3f} (hi95 {n['rmse_hi95']:.3f})" if n["rmse_gm"] is not None else f"  - T@{n['T_spp']}: no pair")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    an = rd(C.OUT / "analysis" / "analysis.json")
    v = rd(C.OUT / "analysis" / "verdict.json")
    for f in (cost_breakdown, recon_phases, scaling, dram, frontier_plot):
        try:
            f(an, out)
        except Exception as e:  # noqa: BLE001  (descriptive figures; a missing input skips one figure)
            print("FIG_SKIP", f.__name__, repr(e))
    exec_diagram(out)
    try:
        images(out)
    except Exception as e:  # noqa: BLE001
        print("FIG_SKIP images", repr(e))
    tables(an, v, out)
    print("FIGS_DONE", out)


if __name__ == "__main__":
    main(sys.argv[1])
