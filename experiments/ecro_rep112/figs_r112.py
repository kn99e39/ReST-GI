"""WL112 reviewer artifacts (descriptive; reads the final evidence only, no decision) and the evaluation/112 manifest.

python figs_r112.py FINAL_DIR OUT_DIR [COMMIT]
  matched_triplets.png      matched GM MSE ratios at 4 spp per triplet (C2/B, B/A, C2/A, C2/D, D/B) with 95 % intervals;
                            mechanism line 0.90, no-effect line 1.0
  c2_vs_b_spp.png           C2 / B per spp per triplet with 95 % intervals
  c2_vs_b_rois.png          C2 / B and C2 / D per ROI and per component at 4 spp per triplet
  frontier_<regime>.png     primary RMSE ratio vs R3 at 4 spp against median E2E for A / B / C2 of every triplet
  runtime_breakdown.png     synchronized spans of an edited frame at 4 spp (update, frame, guide / readout, reconstruction)
  images_<key>_spp<k>.png   LDR reference / R3 / f0 A, B, C2, D / f1 C2 / f2 C2, signed error of replicate 0, expectation
                            error (mean of 8 - reference), std over replicates; the R1 / Rq descriptors of the view
  crops_<key>_spp<k>.png    silhouette / material-boundary crops (windows from geometry masks only)
  tables.md                 verdict inputs, matched comparisons, routes, contract C, qualification, timing, futility
  manifest112.json          sha256 of every generated file and of every evidence file (quality, timing, refs, maps)
Display: LDR = clip(x, 0, 1) ^ (1 / 2.2) at exposure 1; error maps = luminance difference / mean primary reference luminance.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common_r112 as K  # noqa: E402

C = K.C
P = C.read(K.HERE / "protocol" / "rep112.json")
TAGS = P["training"]["tags"]
GRID = P["quality"]["spp_grid"]
TC = {"f0": "#1f77b4", "f1": "#2ca02c", "f2": "#9467bd"}
IMG = ("R3", "f0_A", "f0_B", "f0_C2", "f0_D", "f1_C2", "f2_C2")


def ldr(x):
    return np.clip(np.transpose(np.asarray(x, np.float32), (1, 2, 0)), 0, 1) ** (1 / 2.2)


def lum(x):
    return np.tensordot(C.LUMA, np.asarray(x, np.float64), 1)


def errbar(ax, x, r, color, **kw):
    if r is None or r.get("mse_ratio") is None:
        return
    lo, hi = r["ci95"]
    ax.errorbar([x], [r["mse_ratio"]], yerr=[[r["mse_ratio"] - lo], [hi - r["mse_ratio"]]], fmt="o", color=color, ms=4, capsize=2, **kw)


def matched(an, out):
    comps = ("C_vs_B", "B_vs_A", "C_vs_A", "C_vs_D", "D_vs_B")
    lab = {"C_vs_B": "C2 / B\n(mechanism)", "B_vs_A": "B / A\n(generic)", "C_vs_A": "C2 / A", "C_vs_D": "C2 / D\n(semantic)",
           "D_vs_B": "D / B"}
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for i, c in enumerate(comps):
        for k, t in enumerate(TAGS):
            errbar(ax, i + (k - 1) * 0.18, an["matched"][t][c], TC[t], label=t if i == 0 else None)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhline(0.90, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(len(comps)))
    ax.set_xticklabels([lab[c] for c in comps], fontsize=8)
    ax.set_ylabel("GM debiased MSE ratio, 4 spp (decision views)")
    ax.set_title(f"WL112 matched arms per triplet (95 % two-level bootstrap); verdict {an['verdict']}", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "matched_triplets.png", dpi=130)
    plt.close(fig)


def by_spp(an, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for k, t in enumerate(TAGS):
        d = an["matched"][t]["C_vs_B_by_spp"]
        xs = [s for s in GRID if str(s) in d]
        ys = [d[str(s)]["mse_ratio"] for s in xs]
        ax.plot(np.array(xs) * (1 + 0.03 * (k - 1)), ys, "o-", color=TC[t], ms=3, label=t)
        for s in xs:
            ax.plot([s * (1 + 0.03 * (k - 1))] * 2, d[str(s)]["ci95"], color=TC[t], lw=0.7)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhline(0.90, color="k", lw=0.6, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("spp")
    ax.set_ylabel("C2 / B GM MSE ratio (decision views)")
    ax.set_title("C2 / B by spp per triplet (decision at 4 spp)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "c2_vs_b_spp.png", dpi=130)
    plt.close(fig)


def rois(an, out):
    rs = ("primary", "silhouette", "material_boundary", "sss_interior", "control", "contact")
    cs = P["decision"]["localized"]["components"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    panels = ((axs[0], "C_vs_B_rois", rs, "C2 / B per ROI"), (axs[1], "C_vs_B_components", cs, "C2 / B per component"),
              (axs[2], "C_vs_D_rois", P["decision"]["localized"]["rois"], "C2 / D per ROI"))
    for ax, key, names, title in panels:
        for i, n in enumerate(names):
            for k, t in enumerate(TAGS):
                errbar(ax, i + (k - 1) * 0.2, an["matched"][t][key].get(n), TC[t], label=t if i == 0 and ax is axs[0] else None)
        ax.axhline(1.0, color="k", lw=0.8)
        ax.axhline(0.90, color="k", lw=0.6, ls=":")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, fontsize=7)
        ax.set_title(f"{title}, 4 spp", fontsize=9)
    axs[0].set_ylabel("GM debiased MSE ratio (decision views)")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "c2_vs_b_rois.png", dpi=130)
    plt.close(fig)


def frontier(an, out):
    for regime, rr in an["routes"].items():
        fig, ax = plt.subplots(figsize=(6.6, 4.6))
        r3t = None
        for t in TAGS:
            for arm, mk in (("C2", "o-"), ("B", "s--"), ("A", "^:")):
                r = rr.get(t, {}).get(arm)
                if not r:
                    continue
                r3t = r["R3_e2e_ms"]
                pts = r["points"]
                ax.plot([p["e2e_ms"] for p in pts], [p["rmse_ratio"] for p in pts], mk, color=TC[t], ms=3, lw=0.9,
                        alpha=1.0 if arm == "C2" else 0.55, label=f"{t} {arm}")
        if r3t:
            ax.axvline(r3t, color="#d62728", lw=0.8)
            ax.axvline(0.85 * r3t, color="#d62728", lw=0.6, ls=":")
        ax.axhline(1.0, color="#d62728", lw=0.8)
        ax.axhline(1.05, color="#d62728", lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"median end-to-end frame time ({'edit' if regime == 'edited' else 'static'} timing, ms)")
        ax.set_ylabel("primary RMSE ratio vs R3 at 4 spp (GM)")
        ax.set_title(f"{regime}: spp 1-12 per arm; red = R3 at 4 spp", fontsize=9)
        ax.legend(fontsize=6, ncol=3)
        fig.tight_layout()
        fig.savefig(out / f"frontier_{regime}.png", dpi=130)
        plt.close(fig)


def runtime(an, out):
    med = an["timing"]["components"]["median_ms"]
    arms = [a for a in ("R0", "R3", "S111A", "A", "B", "C2") if a in med]
    parts = ("update", "frame", "acquire", "recon")
    cols = {"update": "#bdbdbd", "frame": "#636363", "acquire": "#fdae6b", "recon": "#3182bd"}
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    for i, a in enumerate(arms):
        left = 0.0
        for p in parts:
            ax.barh(i, med[a][p], left=left, color=cols[p], label=p if i == 0 else None)
            left += med[a][p]
        ax.text(left, i, f" {left:.2f} ms (subsystem {med[a]['acquire'] + med[a]['recon']:.2f})", va="center", fontsize=7)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms)
    ax.set_xlabel("synchronized span per edited frame at 512 x 512, 4 spp (ms, median)")
    ax.legend(fontsize=7, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "runtime_breakdown.png", dpi=130)
    plt.close(fig)


def images(final, out):
    for f in sorted((final / "maps").glob("*.npz")):
        z = np.load(f)
        ref = z["ref"].astype(np.float64)
        prim = z["mask_primary"]
        s = float(lum(ref)[prim].mean())
        cols = ["ref"] + [a for a in IMG if f"{a}_rep0" in z.files]
        fig, axs = plt.subplots(4, len(cols), figsize=(2.2 * len(cols), 9.2))
        lim = 0.5
        for j, a in enumerate(cols):
            if a == "ref":
                axs[0, j].imshow(ldr(ref))
                axs[0, j].set_title("T_ECRO reference", fontsize=8)
                axs[1, j].imshow(ldr(z["r1"].astype(np.float64)))
                axs[1, j].set_title("R1 descriptor (LDR)", fontsize=7)
                axs[2, j].imshow(ldr(z["rq"].astype(np.float64)))
                axs[2, j].set_title("Rq descriptor (LDR)", fontsize=7)
                axs[3, j].imshow(prim, cmap="gray")
                axs[3, j].set_title("primary ROI", fontsize=7)
                continue
            img = z[f"{a}_rep0"].astype(np.float64)
            axs[0, j].imshow(ldr(img))
            axs[0, j].set_title(a, fontsize=8)
            axs[1, j].imshow((lum(img) - lum(ref)) / s, cmap="RdBu_r", vmin=-lim, vmax=lim)
            axs[1, j].set_title("signed error, replicate 0", fontsize=7)
            m = z[f"{a}_mean"].astype(np.float64)
            axs[2, j].imshow((lum(m) - lum(ref)) / s, cmap="RdBu_r", vmin=-lim / 4, vmax=lim / 4)
            axs[2, j].set_title(f"expectation error, +-{lim / 4}", fontsize=7)
            axs[3, j].imshow(np.sqrt(np.maximum(lum(z[f"{a}_var"].astype(np.float64)), 0)) / s, cmap="magma", vmin=0, vmax=lim / 4)
            axs[3, j].set_title(f"std over 8, 0..{lim / 4}", fontsize=7)
        for ax in axs.ravel():
            ax.axis("off")
        fig.suptitle(f"{f.stem}: LDR exposure 1; errors = luminance difference / mean primary reference luminance", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"images_{f.stem}.png", dpi=100)
        plt.close(fig)
        crops(z, ref, s, f.stem, out)


def crops(z, ref, s, stem, out, size=96):
    wins = []
    for roi in ("silhouette", "material_boundary"):
        m = z[f"mask_{roi}"].astype(np.float64)
        if m.sum() == 0:
            continue
        cs = np.cumsum(np.cumsum(np.pad(m, ((1, 0), (1, 0))), 0), 1)
        H = m.shape[0] - size
        dens = cs[size:, size:] - cs[:-size, size:] - cs[size:, :-size] + cs[:-size, :-size]
        y, x = np.unravel_index(np.argmax(dens[:H + 1, :H + 1]), dens[:H + 1, :H + 1].shape)
        wins.append((roi, y, x))
    if not wins:
        return
    cols = ["ref"] + [a for a in IMG if f"{a}_rep0" in z.files]
    fig, axs = plt.subplots(2 * len(wins), len(cols), figsize=(1.9 * len(cols), 4.0 * len(wins)))
    axs = np.atleast_2d(axs)
    for i, (roi, y, x) in enumerate(wins):
        for j, a in enumerate(cols):
            img = ref if a == "ref" else z[f"{a}_rep0"].astype(np.float64)
            axs[2 * i, j].imshow(ldr(img[:, y:y + size, x:x + size]), interpolation="nearest")
            axs[2 * i, j].set_title(("reference" if a == "ref" else a) + f" [{roi}]", fontsize=6)
            if a == "ref":
                axs[2 * i + 1, j].imshow(z[f"mask_{roi}"][y:y + size, x:x + size], cmap="gray", interpolation="nearest")
                axs[2 * i + 1, j].set_title(f"{roi} mask", fontsize=6)
            else:
                m = z[f"{a}_mean"].astype(np.float64)
                axs[2 * i + 1, j].imshow(((lum(m) - lum(ref)) / s)[y:y + size, x:x + size], cmap="RdBu_r", vmin=-0.25, vmax=0.25,
                                         interpolation="nearest")
                axs[2 * i + 1, j].set_title("expectation error", fontsize=6)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle(f"{stem}: {size} px crops at the densest {', '.join(w[0] for w in wins)} window (geometry masks only)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"crops_{stem}.png", dpi=110)
    plt.close(fig)


def fmt(x, p=3):
    return "n/a" if x is None or x != x else f"{x:.{p}f}"


def rc(r):
    return "n/a" if not r or r.get("mse_ratio") is None else f"{fmt(r['mse_ratio'])} [{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}]"


def tables(an, final, out):
    L = ["# WL112 final tables (generated by figs_r112.py from analysis.json)", "",
         f"Verdict: **{an['verdict']}**", "", f"Verdict inputs: `{json.dumps(an['verdict_inputs'])}`", "",
         "## Matched comparisons at 4 spp (GM debiased MSE ratio over the qualifying decision views M1-M10, 95 % two-level bootstrap)",
         "", "| triplet | C2 / B | B / A | C2 / A | C2 / D | D / B | C2/B criterion | semantic | mechanism | generic | localized |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in TAGS:
        m = an["matched"][t]
        L.append(f"| {t} | {rc(m['C_vs_B'])} | {rc(m['B_vs_A'])} | {rc(m['C_vs_A'])} | {rc(m['C_vs_D'])} | {rc(m['D_vs_B'])} | "
                 f"{m['C_vs_B_criterion']} | {m['semantic_attribution_pass']} | {m['mechanism_pass']} | {m['generic_pass']} | "
                 f"{', '.join(m['localized_passes']) or '-'} |")
    L += ["", "## C2 / B by spp", "", "| spp | " + " | ".join(TAGS) + " |", "|---" * (len(TAGS) + 1) + "|"]
    for s in GRID:
        L.append(f"| {s} | " + " | ".join(rc(an["matched"][t]["C_vs_B_by_spp"].get(str(s))) for t in TAGS) + " |")
    for key, title in (("C_vs_B_rois", "C2 / B per ROI"), ("C_vs_B_components", "C2 / B per component"), ("C_vs_D_rois", "C2 / D per ROI")):
        names = list(an["matched"][TAGS[0]][key])
        L += ["", f"## {title} (4 spp)", "", "| name | " + " | ".join(TAGS) + " |", "|---" * (len(TAGS) + 1) + "|"]
        for n in names:
            L.append(f"| {n} | " + " | ".join(rc(an["matched"][t][key].get(n)) for t in TAGS) + " |")
    L += ["", "## C2 / B on the edited states and the historical views (descriptive)", "", "| triplet | edited | historical |", "|---|---|---|"]
    for t in TAGS:
        L.append(f"| {t} | {rc(an['matched'][t]['C_vs_B_edited'])} | {rc(an['matched'][t]['C_vs_B_historical'])} |")
    L += ["", "## Routes vs R3 at 4 spp: primary RMSE ratio (time ratio) per spp", ""]
    for regime, rr in an["routes"].items():
        L += [f"### {regime}", "", "| arm | " + " | ".join(str(s) for s in GRID) + " | route |", "|---" * (len(GRID) + 2) + "|"]
        for t in TAGS:
            for arm in ("A", "B", "C2", "D"):
                r = rr.get(t, {}).get(arm)
                if r:
                    pts = {p["spp"]: p for p in r["points"]}
                    route = {k: v.get("pass") for k, v in r.items() if isinstance(v, dict) and "pass" in v}
                    L.append(f"| {t}_{arm} | " + " | ".join(f"{fmt(pts[s]['rmse_ratio'])} ({fmt(pts[s]['time_ratio'], 2)})" if s in pts else "-"
                                                          for s in GRID) + f" | {route or '-'} |")
        L.append("")
    L += ["## Frontier vs B and contract C", ""]
    for t in TAGS:
        f = an["frontier_vs_B"][t]
        c = an["contract_C"][t]
        L.append(f"- {t}: frontier C2@4 vs B@{f['B_point_bracketing']} {rc(f['C4_vs_B_bracket'])}, pass {f['pass']}; contract C pass "
                 f"{c['pass']} (bias {{{', '.join(f'{k}: {fmt(v, 4)}' for k, v in c['bias'].items())}}}, silhouette grad "
                 f"{fmt(c['silhouette_grad_ratio'])}, boundary vs R3 {{{', '.join(f'{k}: {fmt(v[0])} [{fmt(v[1][0])}, {fmt(v[1][1])}]' for k, v in c['boundary_vs_R3'].items())}}})")
    L += ["", "## Mean debiased primary RMSE at 4 spp (all 37 keys)", "", "| arm | rmse |", "|---|---|"]
    for a, v in an["mean_rmse"]["4"].items():
        L.append(f"| {a} | {fmt(v, 5)} |")
    L += ["", "## Qualification", "", "| decision view | ref SE / min RMSE | ROIs ok |", "|---|---|---|"]
    for v, q in an["qualification"].items():
        L.append(f"| {v} | {fmt(q.get('ratio'))} | {all(r.get('ok', True) for r in q.get('rois', {}).values())} |")
    L += ["", "| edited state | total change | noise | qualifies |", "|---|---|---|---|"]
    for k, q in an["edited_qualification"].items():
        L.append(f"| {k} | {fmt(q.get('total_change'), 4)} | {fmt(q.get('noise_total'), 5)} | {q.get('qualifies')} |")
    fu = final / "timing" / "futility.json"
    if fu.exists():
        L += ["", f"## Cost futility (final timing)", "", f"`{json.dumps(C.read(fu))}`"]
    st = an["timing"].get("static", {})
    if st:
        L += ["", "## Static timing, median ms (tag f0 networks)", "", "| spp | R0 | R3 | S111A_r0 | A | B | C2 |", "|---" * 7 + "|"]
        for s in GRID:
            L.append(f"| {s} | " + " | ".join(fmt(st.get(f"{a}_{s}"), 2) for a in ("R0", "R3", "S111A_r0", "f0_A", "f0_B", "f0_C2")) + " |")
    (out / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def manifest(final, out, commit):
    man = {"batch": "WL112 (Denoise_Reconstructor)", "code_commit": commit, "protocol_sha256": C.sha(K.HERE / "protocol" / "rep112.json"),
           "files": {}, "sources": {}}
    for f in sorted(out.iterdir()):
        if f.suffix in (".png", ".md"):
            man["files"][f.name] = {"sha256": C.sha(f), "generator": "figs_r112.py"}
    for name in ("analysis.json", "states.json", "sealed_views.json", "seeds_audit.json", "timing/futility.json"):
        if (final / name).exists():
            man["files"][name.replace("/", "_")] = {"sha256": C.sha(final / name), "source": name}
    for sub in ("quality", "timing", "refs", "maps"):
        for f in sorted((final / sub).iterdir()):
            if f.suffix in (".json", ".npz"):
                man["sources"][f"{sub}/{f.name}"] = C.sha(f)
    C.write(out / "manifest112.json", man)
    print("MANIFEST", len(man["files"]), "files;", len(man["sources"]), "evidence files hashed", flush=True)


def main(final, out, commit=None):
    final, out = Path(final), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    an = C.read(final / "analysis.json")
    matched(an, out)
    by_spp(an, out)
    rois(an, out)
    frontier(an, out)
    runtime(an, out)
    tables(an, final, out)
    images(final, out)
    manifest(final, out, commit)
    print("FIGS112_COMPLETE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
