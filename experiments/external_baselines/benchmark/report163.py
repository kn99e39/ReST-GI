"""report163.py --commit abc: reviewer package of worklog 163 (evaluation/163) from the tables and pictures of the benchmark."""
import argparse, csv, hashlib, html, json, shutil, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(REPO / "experiments/coflo156"), str(REPO / "experiments/coflo158"), str(Path(__file__).resolve().parent)]
from report156 import STYLE, print_pdf, table          # noqa: E402
from tables import NAME, SCENE          # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--commit", required=True); a = ap.parse_args(); R, out = Path("C:/Projects/Baseline_Benchmark"), REPO / "evaluation/163"; T = R / "tables"; out.mkdir(exist_ok=True); LOG = "docs/worklogs/163_WORKLOG_EXTERNAL_BASELINES_ON_COMMON_SCENES.md"
rows = [dict(r, samples=int(r["samples"]), denoiser=r["denoiser"] == "True", **{q: float(r[q] or "nan") for q in ("ms", "E", "E_64", "psnr", "ssim", "E_64_stay", "flicker")}) for r in csv.DictReader(open(T / "results.csv"))]
COLUMNS = (("PSNR, dB", "psnr", 2, max), ("E", "E", 4, min), ("E_64", "E_64", 5, min), ("SSIM", "ssim", 3, max))


def by_scene(s):
    """The tables of a scene, one for each time; bold: the best of a column (samples and ms are what a method was given, not a result)."""
    out = ""
    for budget in (16.7, 33.3):
        best = [min(f, key=lambda r: r["E"]) for m in NAME if m not in ("transgi", "dnr", "ours_plain_raw") for f in [[r for r in rows if r["scene"] == s and r["method"] == m and r["denoiser"] and r["ms"] <= budget]] if f]; tab = []
        top = {q: how(round(r[q], d) for r in best) for _, q, d, how in COLUMNS}
        for r in best: tab.append([NAME[r["method"]], str(r["samples"]), f"{r['ms']:.1f}", *(("<b>%s</b>" if round(r[q], d) == top[q] else "%s") % f"{r[q]:.{d}f}" for _, q, d, _ in COLUMNS)])
        out += f"<h3>Within {budget} ms a frame, OptiX included</h3>" + table(["method", "samples", "ms", *(c[0] for c in COLUMNS)], tab)
    return out


cop = json.loads((R / "lr3/coplanar.json").read_text()); figs = [("01_error_over_time.png", T / "error_over_time.png", "Relative squared error E over the time of a frame, without and with OptiX; every marker is a number of samples, the line stands at 16.7 ms.")]
for i, s in enumerate(SCENE):
    for j, (k, n) in enumerate((("optix", "with OptiX"), ("raw", "without a denoiser"))): figs.append((f"{2 + 2 * i + j:02d}_{s}_equal_time_{k}.png", T / f"equal_time_{s}_{k}.png", f"{SCENE[s]}, motion m1, frame 24: the best of every method within 16.7 ms, {n}. Error: absolute, shown image, black 0, brightest 0.15, the same scale everywhere."))
for old in out.glob("*.png"): old.unlink()
for n, src, _ in figs: shutil.copy(src, out / n)
for n in ("results.csv", "results.md", "budget.md"): shutil.copy(T / n, out / n)
fig = lambda n, c: f'<figure><img src="{n}" alt="{html.escape(c)}"><figcaption>{html.escape(c)}</figcaption></figure>'
NOTE = dict(lr3=f"""<p><b>A defect of this scene:</b> the back of the wall shelf lies in the plane of the wall ({100 * cop['share']:.1f} % of the pixels); which of the two is seen is left to the renderer. It costs path tracing and NRC of our program light that the reference has there. Without these pixels, with OptiX: path tracing, 16 samples 34.8 to 35.4 dB, NRC, 32 samples 31.8 to 33.3, ReSTIR PT Enhanced, 2 samples 31.4 to 32.1 (seed 1); the order stays.</p>""")
scenes = "".join(f'<section class="scene"><h2>{SCENE[s]}</h2>{NOTE.get(s, "")}{by_scene(s)}' + "".join(fig(n, c) for n, _, c in figs if f"_{s}_equal" in n) + "</section>" for s in SCENE)
intro = f"""<p>2026-12-31, one RTX 5080, driver 610.88. Two motions and one camera a scene, drawn from a seed before any run; settings chosen by rule on another motion; 12 frames a motion, 3 to 8 seeds; reference 32,768 samples. Protocol: experiments/external_baselines/benchmark/PROTOCOL.md (code {a.commit}). Ours is not in it.</p>
<p>E: squared error in linear light over the energy of the reference; E_64: of blocks of 64 x 64 pixels. Every method is shown with the number of samples that gives it the least E within the time.</p>
<p>Bold: the best value of a column. Samples and ms are not marked: they are what fits into the time.</p>"""
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL163: external baselines on common scenes</title><style>{STYLE}</style><style>section.scene {{ break-before: page; }} td b {{ font-weight: 700; }}</style></head><body><h1>WL163: external baselines on common scenes</h1>{intro}<h2>All scenes</h2>{fig(figs[0][0], figs[0][2])}{scenes}</body></html>', encoding="utf8"); print_pdf(out / "index.html", out / "index.pdf")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); src = [T / "results.csv", *(q / f for q in (R, R / "lr3") for f in ("conditions.json", "settings.json", "settings_restir.json", "scores.json", "times.json", "stay.json", "flicker.json", "denoise_time.json")), R / "lr3/coplanar.json"]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK", len(figs), "figures")
