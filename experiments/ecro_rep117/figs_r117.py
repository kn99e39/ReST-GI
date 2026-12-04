"""WL117 reviewer figures and tables (matplotlib, CPU) from OUT/analysis, OUT/timing, OUT/vis, OUT/tests.

python figs_r117.py OUTDIR      -> OUTDIR/*.png, OUTDIR/tables.md
"""
import json
import sys
from pathlib import Path

import numpy as np

import common_r117 as C

MODES = ("RAW", "U", "G", "T", "D")
COL = {"RAW": "#7a7a7a", "R0": "#7a7a7a", "U": "#2b6cb0", "G": "#dd8a1f", "T": "#2f9e5b", "D": "#8e5bb5"}


def rd(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tonemap(x, exposure):
    y = np.clip(np.asarray(x, np.float64).transpose(1, 2, 0) * exposure, 0, None)
    y = y / (1 + y)
    return np.clip(y ** (1 / 2.2), 0, 1)


def images(plt, out):
    for sc in ("sss", "lr3"):
        p = C.OUT / "vis" / f"vis_{sc}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        tags = sorted({k.split("_")[0] if not k.startswith("E_") else "_".join(k.split("_")[:2]) for k in z.files})
        for tag in tags:
            ref = z[f"{tag}_ref"]
            ex = 0.5 / max(float(np.percentile(ref.mean(0), 90)), 1e-6)
            den = np.abs(ref).mean(0) + 0.02 * float(np.abs(ref).mean())
            fig, axs = plt.subplots(3, 6, figsize=(17, 8.6))
            axs[0][0].imshow(tonemap(ref, ex))
            axs[0][0].set_title(f"{tag} T_ECRO_current", fontsize=8)
            for j, m in enumerate(MODES):
                axs[0][j + 1].imshow(tonemap(z[f"{tag}_{m}"], ex))
                axs[0][j + 1].set_title(f"{m} (4 spp, replicate 0)" if m != "RAW" else "RAW native 4 spp", fontsize=8)
            e_raw = np.abs(z[f"{tag}_RAW"] - ref).mean(0) / den
            vm = float(np.percentile(e_raw, 99))
            axs[1][0].axis("off")
            axs[1][0].text(0.05, 0.5, "row 2: |output - ref| / ref\n(replicate 0, mean RGB)\nrow 3: signed bias of the\n8-replicate mean / ref", fontsize=8)
            for j, m in enumerate(MODES):
                e = np.abs(z[f"{tag}_{m}"] - ref).mean(0) / den
                axs[1][j + 1].imshow(e, cmap="magma", vmin=0, vmax=vm)
                axs[1][j + 1].set_title(f"{m} rel. abs error (mean {e.mean():.3f})", fontsize=8)
            bv = max(float(np.percentile(np.abs(z[f"{tag}_U_bias"].mean(0) / den), 99)), 1e-3)
            axs[2][0].axis("off")
            for j, m in enumerate(MODES):
                b = z[f"{tag}_{m}_bias"].mean(0) / den
                axs[2][j + 1].imshow(b, cmap="RdBu_r", vmin=-bv, vmax=bv)
                axs[2][j + 1].set_title(f"{m} signed bias / ref (+-{bv:.2f})", fontsize=8)
            for a in axs.ravel():
                a.set_xticks([])
                a.set_yticks([])
            fig.suptitle(f"{sc.upper()} {tag}: integrated pipeline outputs on the current runtime (r0 checkpoints), error and bias maps")
            fig.tight_layout()
            fig.savefig(out / f"images_{sc}_{tag}.png", dpi=110)
            plt.close(fig)


def flow_diagram(plt, out):
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def box(x, y, w, h, t, c="#eef2f7", ec="#334"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5)

    def arr(x0, y0, x1, y1, t=""):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333"))
        if t:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.12, t, fontsize=6.5, ha="center", color="#333")
    ax.text(0.2, 6.9, "Main ECRO runtime (experiments/ecro_rt117 @ d00221f2, unchanged) - owns the transport state and revision", fontsize=9, weight="bold")
    box(0.2, 5.4, 2.4, 1.1, "geometry / lights\n(state edit: geometry_rev;\nlight / transport update:\ntransport_rev)")
    box(3.0, 5.4, 2.6, 1.1, "relation rays + source\n+ gen117 generator\n(CUDA graphs)")
    box(6.0, 5.4, 2.6, 1.1, "GPU 'pc' / coarse table\n(native transport state)")
    box(9.0, 5.4, 4.6, 1.1, "native frozen frame (camera = program input)\nE1 + E2 + HIGH  ->  LOW = E1 + E2, HIGH\n(RAW mode stops here: no checkpoint / guide / graph)", c="#e9f5ec")
    arr(2.6, 5.95, 3.0, 5.95)
    arr(5.6, 5.95, 6.0, 5.95)
    arr(8.6, 5.95, 9.0, 5.95)
    ax.text(0.2, 4.7, "Reconstruction pipeline (experiments/ecro_rep117/pipe_r117.py; optional, experiment-local)", fontsize=9, weight="bold")
    box(0.2, 2.6, 4.2, 1.8, "frozen guide program (camera, scene, lights,\ntable as inputs; fixed 4x4 lattice sub-pixels)\nSCF-9 keys | material | normal / depth / valid\nedir (BSDF-free direct irradiance)\nR1 = primary-vertex lookup of the table\nR1D = R1 on the deranged table (D control)", c="#fff6e6")
    box(4.8, 2.6, 3.0, 1.8, "dependency-keyed cache\nU slot: (camera, geometry_rev)\nG / T / D slots: (camera,\ngeometry_rev, transport_rev)\nlatest entry per slot", c="#fff6e6")
    box(8.2, 2.6, 2.6, 1.8, "torch post (fused)\nSCF-9, material stats,\ndescriptor fields\n(feat, mu, sig, valid)", c="#fff6e6")
    box(11.2, 2.6, 2.4, 1.8, "CUDA-graph reconstructor\nper (arm, realization, res)\nU: CT-AK | G / T / D: TCK\n(WL116A fused operator)", c="#fff6e6")
    arr(6.8, 5.4, 2.3, 4.4, "table (read-only)")
    arr(4.4, 3.5, 4.8, 3.5)
    arr(7.8, 3.5, 8.2, 3.5)
    arr(10.8, 3.5, 11.2, 3.5)
    arr(11.3, 5.4, 12.4, 4.4, "LOW, HIGH")
    box(9.6, 0.6, 4.0, 1.2, "LOW', HIGH'  ->  TOTAL = LOW' + HIGH'\n(the renderer's estimator is never modified)", c="#e9f5ec")
    arr(12.4, 2.6, 11.6, 1.8)
    ax.text(0.2, 1.6, "Not shared (would change the information contract; post-integration inventory):\n"
            "native random camera samples for guide sub-pixels; E1 for edir; event-2 HIGH for R1.\n"
            "Shared exactly: the scene, the camera record, the lights and the native table (read-only).", fontsize=7.5)
    fig.savefig(out / "information_flow.png", dpi=130)
    plt.close(fig)


def timing_figs(plt, tim, out):
    rows = []
    for sc, T in tim.items():
        if not T:
            continue
        for res, g in T.items():
            if isinstance(g, dict) and "wall" in g:
                rows.append((sc, res, g))
    if not rows:
        return
    fig, axs = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 4.2), squeeze=False)
    for ax, (sc, res, g) in zip(axs[0], rows):
        x = np.arange(4)
        cam = [g["wall"][f"camera_{m}_spp4"]["median"] for m in ("RAW", "U", "G", "T")]
        sta = [g["wall"][f"static_{m}_spp4"]["median"] for m in ("RAW", "U", "G", "T")]
        mot = [g["wall"].get(f"motion_{m}_spp4", {}).get("median", np.nan) for m in ("RAW", "U", "G", "T")]
        p99 = [g["wall"][f"camera_{m}_spp4"]["p99"] for m in ("RAW", "U", "G", "T")]
        ax.bar(x - 0.27, cam, 0.26, color=[COL[m] for m in ("RAW", "U", "G", "T")], label="camera-changing (2 cameras)")
        ax.bar(x, mot, 0.26, color=[COL[m] for m in ("RAW", "U", "G", "T")], alpha=0.75, hatch="//", label="motion (new camera / frame)")
        ax.bar(x + 0.27, sta, 0.26, color=[COL[m] for m in ("RAW", "U", "G", "T")], alpha=0.4, label="static (cached guides)")
        ax.scatter(x - 0.27, p99, marker="_", s=120, color="#222", label="camera-changing p99")
        for b in (10, 15, 20):
            ax.axhline(b, color="#bbb", lw=0.7, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(["RAW", "U", "G", "T"])
        ax.set_title(f"{sc.upper()} {res}: integrated frame, 4 spp", fontsize=9)
        ax.set_ylabel("ms (median)")
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "timing_frames.png", dpi=130)
    plt.close(fig)
    # breakdown of a camera-changing frame
    fig, axs = plt.subplots(1, len(rows), figsize=(4.2 * len(rows), 4.2), squeeze=False)
    for ax, (sc, res, g) in zip(axs[0], rows):
        bd = g["breakdown_wall"]
        e2e = [g["wall"][f"camera_{m}_spp4"]["median"] for m in ("U", "G", "T")]
        fr = bd["frame_spp4"]["median"]
        for j, m in enumerate(("U", "G", "T")):
            parts = [("native frame", fr, "#9aa5b1"), ("guides: Dr.Jit", bd[f"guides_drjit_{m}"]["median"], "#f2c14e"),
                     ("guides: torch post", bd[f"guides_post_{m}"]["median"], "#f08a4b"), ("reconstruction", bd[f"recon_{m}"]["median"], COL[m])]
            bot = 0
            for nm, v_, c in parts:
                ax.bar(j, v_, 0.6, bottom=bot, color=c, label=nm if j == 0 else None)
                bot += v_
            ax.scatter(j, e2e[j], marker="D", color="#111", zorder=3, label="measured E2E" if j == 0 else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["U", "G", "T"])
        ax.set_title(f"{sc.upper()} {res}: components (separate) vs E2E", fontsize=9)
        ax.set_ylabel("ms (median)")
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "frame_breakdown.png", dpi=130)
    plt.close(fig)
    # resolution scaling (LR3)
    T = tim.get("lr3")
    if T:
        res = [r for r in ("640x360", "512x512", "1280x720") if r in T]
        px = [int(r.split("x")[0]) * int(r.split("x")[1]) / 1e6 for r in res]
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        for m in ("RAW", "U", "G", "T"):
            ax.plot(px, [T[r]["wall"][f"camera_{m}_spp4"]["median"] for r in res], "o-", color=COL[m], lw=1.6, ms=6, label=m)
        ax.set_xlabel("megapixels (LR3)")
        ax.set_ylabel("camera-changing integrated frame, 4 spp (ms)")
        ax.set_title("LR3 resolution scaling (1280x720 / 512x512 cost-only)", fontsize=9)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "resolution_scaling.png", dpi=130)
        plt.close(fig)


def frontier_fig(plt, an, out):
    fr = an.get("frontier") or {}
    if not fr:
        return
    fig, axs = plt.subplots(1, len(fr), figsize=(6 * len(fr), 4.6), squeeze=False)
    for ax, (sc, f) in zip(axs[0], fr.items()):
        for X in ("R0", "U", "G", "T"):
            pts = sorted([p for p in f["points"] if p["X"] == X and p["e2e_camera_ms"] is not None and p["primary_rmse"] is not None], key=lambda p: p["spp"])
            ax.plot([p["e2e_camera_ms"] for p in pts], [p["primary_rmse"] for p in pts], "o-", color=COL[X], lw=1.6, ms=6, label=("RAW" if X == "R0" else X))
            for p in pts:
                ax.annotate(str(p["spp"]), (p["e2e_camera_ms"], p["primary_rmse"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        for b in (10, 15, 20):
            ax.axvline(b, color="#bbb", lw=0.7, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("measured camera-changing integrated frame (ms)")
        ax.set_ylabel("primary relative RMSE (GM, qualified views)")
        ax.set_title(f"{sc.upper()} {f['resolution']}: quality vs latency (labels = spp)", fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "quality_performance.png", dpi=130)
    plt.close(fig)


def edits_fig(plt, tim, out):
    rows = []
    T = tim.get("sss") or {}
    e = (T.get("512x512") or {}).get("edits") or {}
    for k, r in e.items():
        rows.append((f"SSS {k} edit", r["wall"], "edit_"))
    L = tim.get("lr3") or {}
    u = (L.get("640x360") or {}).get("updates") or {}
    for k, r in u.items():
        rows.append((f"LR3 transport {k}", r["wall"], "update_"))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.18
    for j, m in enumerate(("RAW", "U", "G", "T")):
        ax.bar(np.arange(len(rows)) + (j - 1.5) * w, [r[1][f"{r[2]}{m}"]["median"] for r in rows], w, color=COL[m], label=m)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("first frame after invalidation incl. the native update (ms, median)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "first_frame_after_invalidation.png", dpi=130)
    plt.close(fig)


def fmt(d, k="gm"):
    if not d or d.get(k) is None:
        return "-"
    if "rmse_ratio" in d:
        return f"{d['gm']:.3f} [{d['lo95']:.3f}, {d['hi95']:.3f}] (RMSE {d['rmse_ratio']:.3f}, hi {d['rmse_hi95']:.3f})"
    return f"{d['gm']:.3f} [{d['lo95']:.3f}, {d['hi95']:.3f}]"


def tables(an, v, tim, out):
    L = ["# WL117 tables", "", f"protocol sha256 {an.get('protocol_sha256')}", "", "## Verdicts", ""]
    for k, x in v.items():
        L.append(f"- {k}: {x}")
    L += ["", "## Information-contract matrix (current vs historical runtime, worst case over replay cases)", "",
          "| scene | field | class | worst mean rel | bitwise |", "|---|---|---|---|---|"]
    for sc, m in an.get("information_matrix", {}).items():
        for f, x in m.items():
            L.append(f"| {sc} | {f} | {x['class']} | {x.get('mean_rel', '-') if not isinstance(x.get('mean_rel'), float) else format(x['mean_rel'], '.2e')} | {x.get('bitwise', '-')} |")
    L += ["", "## Integration tests", ""]
    for sc, fl in an.get("execution_tests", {}).get("flags", {}).items():
        L.append(f"- {sc}: " + ", ".join(f"{k}={'PASS' if x else 'FAIL'}" for k, x in fl.items()))
    L.append(f"- timing cache misses: {an.get('execution_tests', {}).get('timing_cache_misses')}")
    L += ["", "## RAW-mode overhead (integrated RAW vs Main's native frame program, same camera)", "",
          "| point | native ms | integrated ms | ratio [95 %] | A/A ratio hi95 | status |", "|---|---|---|---|---|---|"]
    for k, x in an.get("native_preservation", {}).get("raw_overhead", {}).items():
        L.append(f"| {k} | {x['native_ms']:.2f} | {x['integrated_ms']:.2f} | {x['ratio']['ratio']:.3f} [{x['ratio']['lo95']:.3f}, {x['ratio']['hi95']:.3f}] | {x['AA']['hi95']:.3f} | {x['status']} |")
    tr = an.get("transfer", {})
    L += ["", f"## Checkpoint transfer (paired replay, WL116 seeds / references): {tr.get('class')}", ""]
    for sc in ("sss", "lr3"):
        for k, d in (tr.get(sc) or {}).get("families", {}).items():
            L.append(f"- {sc} {k}: {fmt(d)}")
    for sc in ("sss", "lr3"):
        s = an.get(f"{sc}_eval")
        if not s:
            continue
        L += ["", f"## {sc.upper()} utility (fresh, 4 spp, qualified views {s['qualification']['n']})", ""]
        for k in ("U/R0|primary", "G/U|primary", "G/U|transport_boundary", "T/U|primary", "T/U|transport_boundary", "T/G|transport_boundary",
                  "T/D|transport_boundary", "T/G|transport_boundary|high", "T/D|transport_boundary|high", "D/U|transport_boundary"):
            L.append(f"- {k}: {fmt(s['cmp'].get(k))}")
        L.append("")
        L.append("primary relative RMSE (GM) by spp: " + json.dumps({f: {p: (round(x, 4) if x else None) for p, x in t.items()} for f, t in s["tables"]["primary"].items()}))
        for X in ("U", "G", "T"):
            c = s["contract"][X]
            L.append(f"- contract C {X}: pass={c['pass']}; failures per realization " + json.dumps({k: p["fails"] for k, p in c["per_realization"].items()})
                     + "; attribution " + json.dumps(s["attribution"][X]))
        L.append(f"- safety: {json.dumps(s['safety'])}")
    L += ["", "## Cost rows", ""]
    for k, r in an.get("cost", {}).get("rows", {}).items():
        L.append(f"- {k}: sub T/U {r['sub_T_over_U']['ratio']:.3f} [{r['sub_T_over_U']['lo95']:.3f}, {r['sub_T_over_U']['hi95']:.3f}], G/U {r['sub_G_over_U']['ratio']:.3f}; "
                 f"sub ms {json.dumps({m: round(x, 2) for m, x in r['sub_ms'].items()})}; camera 4 spp {json.dumps({m: round(x, 2) for m, x in r['camera_spp4_ms'].items()})}; "
                 f"static 4 spp {json.dumps({m: round(x, 2) for m, x in r['static_spp4_ms'].items()})}; p99 {json.dumps({m: round(x, 2) for m, x in r['camera_spp4_p99_ms'].items()})}; "
                 f"smi {r['vram_smi_after_frames']} MiB; graph pools {json.dumps(r['graph_pools_mb'])}")
    L += ["", "## Camera motion (Amendment 1, descriptive): a new camera every frame", ""]
    for k, r in an.get("cost", {}).get("rows", {}).items():
        L.append(f"- {k}: motion 4 spp {json.dumps({m: round(x, 2) for m, x in (r.get('motion_spp4_ms') or {}).items()})}; p99 "
                 f"{json.dumps({m: round(x, 2) for m, x in (r.get('motion_spp4_p99_ms') or {}).items()})}; motion sub T/U "
                 f"{(r.get('motion_sub_T_over_U') or {}).get('ratio')}; pre-amendment LR3 sensor input {json.dumps(r.get('motion_fresh_sensor_spp4_ms'))}; "
                 f"frozen recordings {json.dumps(r.get('frozen_recordings'))} over {r.get('motion_frames')} motion frames")
    L += ["", "## Frontier routes", ""]
    for sc, f in (an.get("frontier") or {}).items():
        L.append(f"- {sc}: route A {f['route_A_holds']}, route B {f['route_B_holds']}; holding: {f['routes_holding']}")
    L += ["", "## Owner budgets (operating points within the budget; camera-changing / static)", ""]
    for k, b in (an.get("owner_budgets") or {}).items():
        L.append(f"- {k}: " + "; ".join(f"{m} cam {x['camera']} static {x['static']}" for m, x in b.items()))
    L += ["", "## Cold start and first frames", ""]
    for sc, T in tim.items():
        for res, g in (T or {}).items():
            if isinstance(g, dict) and "cold" in g:
                L.append(f"- {sc} {res}: " + json.dumps({k: round(x, 1) for k, x in g["cold"].items()}) + " | " + json.dumps(
                    {k: (round(x, 1) if isinstance(x, (int, float)) else "...") for k, x in g.get("cold_runtime", {}).items()}))
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    an = rd(C.OUT / "analysis" / "analysis.json") or {}
    v = rd(C.OUT / "analysis" / "verdict.json") or {}
    tim = {s: rd(C.OUT / "timing" / f"timing_{s}.json") for s in ("sss", "lr3")}
    images(plt, out)
    flow_diagram(plt, out)
    timing_figs(plt, tim, out)
    frontier_fig(plt, an, out)
    edits_fig(plt, tim, out)
    tables(an, v, tim, out)
    print("FIGS117", sorted(p.name for p in out.glob("*")), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
