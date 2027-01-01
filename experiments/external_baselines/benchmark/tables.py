"""tables.py: tables and curves of the benchmark from what summary.py wrote. No GPU.

    python tables.py <out folder> <root ..>          roots: C:/Projects/Baseline_Benchmark, C:/Projects/Baseline_Benchmark/lr3

results.csv, results.md    every method, scene and number of samples on the sealed conditions (mean of both motions and all seeds; +- the spread of the seeds): time, E, E_64, PSNR, SSIM, light, raw and with OptiX; the error that stays without noise; flicker
budget.md                  within 8.3, 16.7 and 33.3 ms a frame: the run with the least E among those that fit, nothing interpolated, with and without the denoiser (whose time counts)
error_over_time.png        E over the time of a frame"""
import csv, json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
SCENE = dict(dining="Dining Room", ship="Spaceship", pillars="Spaceship, pillars", floor="Spaceship, pillars, bright floor", lr3="Living Room 3")
NAME = dict(pt="Path tracing", nrc="NRC", restir="ReSTIR PT Enhanced", restir3="ReSTIR PT Enhanced, averaged frames", ddgiA="DDGI (NVIDIA's settings)", ddgiB="DDGI (linear, no thresholds)", transgi="TransGI (direct light by Mitsuba's film)", transgiD="TransGI", together="TransGI + D3D12 direct light, put together", dnr="DNR (Mitsuba's film)", dnrD="DNR", nelt="NeLT", ours="Ours", ours_plain="Ours, no generator", ours_raw="Ours, OptiX instead of the Reconstructor", ours_plain_raw="Ours, no generator, OptiX instead of the Reconstructor")
STYLE = dict(pt=("#257de0", "o"), nrc=("#f47230", "s"), restir=("#00b894", "^"), restir3=("#008a17", "X"), ddgiB=("#f2a600", "D"), transgiD=("#6a4ce2", "v"), together=("#ee7fac", "P"), dnrD=("#8c6d46", "h"), nelt=("#5f7d8c", "d"), ours=("#ec4647", "*"), ours_plain=("#8a1f20", "p"))
sys.path.insert(0, "C:/Projects/ReST-GI/experiments/coflo158")
from measures import shown          # noqa: E402  (for pictures.py)


def main():
    OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); ROOTS = [Path(x) for x in sys.argv[2:]]
    load = lambda r, n: json.loads((r / n).read_text()) if (r / n).exists() else {}
    rows = []
    for r in ROOTS:
        scores, times, stays, flick, den = load(r, "scores.json"), load(r, "times.json"), load(r, "stay.json"), load(r, "flicker.json"), load(r, "denoise_time.json"); G = {}
        for k, v in scores.items():
            kind, cond, run = k.split("/"); m = re.match(r"(.+?)_(\d+)_s(\d+)$", run)
            if kind == "quality" and cond.split("_")[2] != "dev": G.setdefault((cond.split("_")[0], m[1], int(m[2])), {}).setdefault(int(m[3]), []).append(v)
        for (s, method, n), seeds in G.items():
            if method == "direct": continue
            t = times.get(f"{s}_c1_m1/{method}_{n}", {}); add = 0.
            if method == "together":                                                                # its two halves were timed by themselves
                a, b = times.get(f"{s}_c1_m1/transgi_0", {}), times.get(f"{s}_c1_m1/direct_{n}", {}); t = dict(median=a["median"] + b["median"], p95=a["p95"] + b["p95"]) if a and b else {}
            for what in ("raw", "denoised"):
                own = method in ("ours", "ours_plain")          # (the image has gone through the Reconstructor already, and its time is in it)
                if own and what == "raw": continue
                if own: seeds = {q: [dict(x, denoised=x["raw"]) for x in v] for q, v in seeds.items()}
                full = {q: v for q, v in seeds.items() if len(v) == 2 and all(what in x for x in v)}          # (both motions)
                if not full: continue
                per = {m: np.array([np.mean([x[what][m] for x in v]) for v in full.values()]) for m in ("E", "E_8", "E_64", "psnr", "mae", "ssim", "median", "light")}; add = den.get(s, {}).get("median", np.nan) if what == "denoised" and not own else 0.
                st = [stays.get(f"{s}_c1_{m}/{method}_{n}", {}).get("raw" if own else what) for m in ("m1", "m2")]; fl = flick.get(f"film/{s}_c1_m1/{method}_{n}_s1", {}).get("raw" if own else what)
                rows.append(dict(scene=s, method=method, samples=n, denoiser=what == "denoised", ms=t.get("median", np.nan) + add, p95=t.get("p95", np.nan) + add, seeds=len(full), **{q: float(v.mean()) for q, v in per.items()}, **{q + "_spread": float(v.std(ddof=1)) if len(v) > 1 else np.nan for q, v in per.items() if q in ("E", "E_64", "psnr")},
                                 E_stay=float(np.mean([x["E_open"] for x in st])) if all(st) else np.nan, E_64_stay=float(np.mean([x["E_64_open"] for x in st])) if all(st) else np.nan, flicker=fl["rms"] if fl else np.nan))
    rows.sort(key=lambda q: (list(SCENE).index(q["scene"]), q["denoiser"], list(NAME).index(q["method"]), q["samples"]))
    with open(OUT / "results.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    num = lambda x, d: "" if x is None or not np.isfinite(x) else f"{x:.{d}f}"
    small = lambda x: "" if not np.isfinite(x) else f"{x:.2g}" if abs(x) < .001 else f"{x:.4f}"
    md = ["Sealed conditions, means of two motions, 12 frames each, and the seeds given. ms: median of a frame, with OptiX its own time included. E: relative squared error (linear light); E_64: of blocks of 64 x 64 pixels; stays: without noise, from independent trajectories."]
    for s in SCENE:
        for d in (False, True):
            mine = [q for q in rows if q["scene"] == s and q["denoiser"] == d]
            if mine: md += ["", f"### {SCENE[s]}{', with OptiX' if d else ''}", "", "| method | samples | ms | 95 % | E | E_64 | PSNR dB | SSIM | light | E stays | E_64 stays | flicker | seeds |", "| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
            md += [f"| {NAME[q['method']]} | {q['samples']} | {num(q['ms'], 2)} | {num(q['p95'], 2)} | {small(q['E'])} | {small(q['E_64'])} | {num(q['psnr'], 2)} +- {num(q['psnr_spread'], 2)} | {num(q['ssim'], 3)} | {num(q['light'], 3)} | {small(q['E_stay'])} | {small(q['E_64_stay'])} | {num(q['flicker'], 4)} | {q['seeds']} |" for q in mine]
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf8", newline="\n"); md = ["The run with the least E among those whose median frame, denoiser included, fits into the time. Nothing is interpolated."]
    for budget in (8.3, 16.7, 33.3):
        md += ["", f"### {budget} ms", "", "| scene | method | samples | OptiX | ms | E | E_64 | PSNR dB | SSIM |", "| --- | --- | --: | --- | --: | --: | --: | --: | --: |"]
        for s in SCENE:
            for m in NAME:
                fit = [q for q in rows if q["scene"] == s and q["method"] == m and q["ms"] <= budget]
                if fit: q = min(fit, key=lambda q: q["E"]); md.append(f"| {SCENE[s]} | {NAME[m]} | {q['samples']} | {'yes' if q['denoiser'] else 'no'} | {q['ms']:.2f} | {small(q['E'])} | {small(q['E_64'])} | {q['psnr']:.2f} | {q['ssim']:.3f} |")
    (OUT / "budget.md").write_text("\n".join(md) + "\n", encoding="utf8", newline="\n")

    there = [s for s in SCENE if any(q["scene"] == s and np.isfinite(q["ms"]) for q in rows)]
    if there:
        plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919"})
        fig, ax = plt.subplots(2, len(there), figsize=(3.7 * len(there), 7.2), sharey="row", squeeze=False)
        for i, d in enumerate((False, True)):
            for j, s in enumerate(there):
                a = ax[i, j]
                for m, (c, mark) in STYLE.items():
                    q = [x for x in rows if x["scene"] == s and x["method"] == m and x["denoiser"] == d and np.isfinite(x["ms"])]
                    if q: a.plot([x["ms"] for x in q], [x["E"] for x in q], color=c, marker=mark, ms=5.5, lw=1.8, mec="white", mew=.8, label=NAME[m])
                a.set_xscale("log"); a.set_yscale("log"); a.axvline(16.7, color="#bbbbbb", lw=.8, zorder=0); a.grid(True, which="major", color="#eeeeee", lw=.8); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
                a.set_xticks([1, 2, 5, 10, 20, 50]); a.set_xticklabels(["1", "2", "5", "10", "20", "50"]); a.minorticks_off(); a.set_title(SCENE[s] + (", with OptiX" if d else ""), fontsize=9.5, loc="left")
                if i: a.set_xlabel("time of a frame, ms")
                if not j: a.set_ylabel("relative squared error E")
        seen = {}
        for a in ax.ravel(): seen.update(dict(zip(*a.get_legend_handles_labels()[::-1])))
        fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=len(seen), frameon=False, fontsize=9); fig.suptitle("Error over the time of a frame (line at 16.7 ms); every marker is a number of samples", x=.01, ha="left", fontsize=11); fig.tight_layout(rect=(0, .05, 1, .97)); fig.savefig(OUT / "error_over_time.png", dpi=150)
    print(len(rows), "rows,", there, flush=True)


if __name__ == "__main__": main()
