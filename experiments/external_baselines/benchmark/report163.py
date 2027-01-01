"""report163.py --commit abc: reviewer package of worklog 163 (evaluation/163) from the tables and pictures of the benchmark."""
import argparse, csv, hashlib, html, json, shutil, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(REPO / "experiments/coflo156"), str(REPO / "experiments/coflo158"), str(Path(__file__).resolve().parent)]
from report156 import STYLE, print_pdf, table          # noqa: E402
from tables import NAME, SCENE          # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--commit", required=True)
ap.add_argument("--out", type=Path, default=REPO / "evaluation/163")
a = ap.parse_args()
R, out = Path("C:/Projects/Baseline_Benchmark"), a.out
T = R / "tables"
out.mkdir(parents=True, exist_ok=True)
LOG = "docs/worklogs/163_WORKLOG_EXTERNAL_BASELINES_ON_COMMON_SCENES.md"
rows = [dict(r, samples=int(r["samples"]), denoiser=r["denoiser"] == "True", **{q: float(r[q] or "nan") for q in ("ms", "E", "E_64", "psnr", "ssim", "E_64_stay", "flicker")}) for r in csv.DictReader(open(T / "results.csv"))]
COLUMNS = (("PSNR, dB", "psnr", 2, max), ("E", "E", 4, min), ("E_64", "E_64", 5, min), ("SSIM", "ssim", 3, max))


LEFT = ("transgi", "dnr", "ours_plain_raw")          # (kept in results.md: TransGI's first runs with noise that pixels share, DNR with Mitsuba's film, ours without generator and Reconstructor)


def coflo_at_four_samples():
    summary = []
    for scene, name in SCENE.items():
        method = "ours_raw" if scene == "lr3" else "ours"
        row, = (r for r in rows if r["scene"] == scene and r["method"] == method
                and r["samples"] == 4 and r["denoiser"])
        denoiser = "OptiX" if scene == "lr3" else "Reconstructor"
        summary.append([name, denoiser, f"{row['ms']:.2f}", f"{row['psnr']:.2f}"])
    return summary


def by_scene(s):
    """The tables of a scene, one for each time; bold: the best of a column (samples and ms are what a method was given, not a result)."""
    out = ""
    slow = any(min(r["ms"] for r in f) > 33.3 for m in NAME if m not in LEFT for f in [[r for r in rows if r["scene"] == s and r["method"] == m and r["denoiser"]]] if f)          # (a method that no shorter table can show)
    for budget in (16.7, 33.3, 80.)[:2 + slow]:
        best = [min(f, key=lambda r: r["E"]) for m in NAME if m not in LEFT for f in [[r for r in rows if r["scene"] == s and r["method"] == m and r["denoiser"] and r["ms"] <= budget]] if f]; tab = []
        top = {q: how(round(r[q], d) for r in best) for _, q, d, how in COLUMNS}
        for r in best: tab.append([NAME[r["method"]], str(r["samples"]), f"{r['ms']:.1f}", *(("<b>%s</b>" if round(r[q], d) == top[q] else "%s") % f"{r[q]:.{d}f}" for _, q, d, _ in COLUMNS)])
        out += f"<h3>Within {budget:g} ms a frame, denoiser included</h3>" + table(["method", "samples", "ms", *(c[0] for c in COLUMNS)], tab)
    return out


figs = [("01_error_over_time.png", T / "error_over_time.png", "Relative squared error E over the time of a frame, without and with OptiX; every marker is a number of samples, the line stands at 16.7 ms.")]
for i, s in enumerate(SCENE):
    for j, (k, n, most) in enumerate((("optix", "with OptiX or our Reconstructor", "16.7"), ("optix_longer", "with OptiX or our Reconstructor", "80" if s in ("dining", "lr3") else "33.3"), ("raw", "without a denoiser", "16.7"))): figs.append((f"{2 + 3 * i + j:02d}_{s}_equal_time_{k}.png", T / f"equal_time_{s}_{k}.png", f"{SCENE[s]}, motion m1, frame 24: the best of every method within {most} ms, {n}. Error: absolute, shown image, black 0, brightest 0.15, the same scale everywhere."))
for old in out.glob("*.png"): old.unlink()
for n, src, _ in figs: shutil.copy(src, out / n)
for n in ("results.csv", "budget.md"): shutil.copy(T / n, out / n)
summary_title = "CoFLO by scene at 4 samples per pixel"
summary_note = ("Latest measured WL163 results, with the learned generator enabled. The RTX 5080 frame time is the "
                "median for motion m1 with the denoiser included. For Living Room 3, the median OptiX pass is added "
                "to the corrected render timing from amendment 8. PSNR is averaged over 12 frames per sealed motion, "
                "two motions and eight seeds.")
summary_columns = ["Scene", "Denoiser", "Frame time (ms)", "PSNR (dB)"]
summary_rows = coflo_at_four_samples()
summary_md = "\n".join("| " + " | ".join(r) + " |" for r in
                       [summary_columns, ["---", "---", "--:", "--:"], *summary_rows])
(out / "results.md").write_text(f"## {summary_title}\n\n{summary_note}\n\n{summary_md}\n\n"
                                + (T / "results.md").read_text(encoding="utf8"), encoding="utf8", newline="\n")
summary_html = f"<h2>{summary_title}</h2><p>{summary_note}</p>" + table(summary_columns, summary_rows)
fig = lambda n, c: f'<figure><img src="{n}" alt="{html.escape(c)}"><figcaption>{html.escape(c)}</figcaption></figure>'
NOTE = dict(dining="""<p>Ours: its Reconstructor was trained before the present partition into patches. DNR: the model of its release, which asks its network once a sample. Ours was run with at most 16 samples, NRC and path tracing with up to 128: at 80 ms they have used more of the time.</p>""",
            lr3="""<p>The shelf stands 1 mm off the wall; in the first round both lay in one plane, and all methods were run again (amendment 5). The scene has no Reconstructor yet: ours goes through OptiX here, as the other methods do. A frame of ours takes about 63 ms: without an environment the renderer asks all light of the lamp anew in every frame (docs/plans/ROOM_LIT_BY_LAMPS_FRAME_TIME.md).</p>""")
scenes = "".join(f'<section class="scene"><h2>{SCENE[s]}</h2>{NOTE.get(s, "")}{by_scene(s)}' + "".join(fig(n, c) for n, _, c in figs if f"_{s}_equal" in n) + "</section>" for s in SCENE)
intro = f"""<p>2026-12-31 and 2027-01-01, one RTX 5080, driver 610.88. Two motions and one camera a scene, drawn from a seed before any run; settings chosen by rule on another motion; 12 frames a motion, 3 to 8 seeds; reference 32,768 samples. Protocol: experiments/external_baselines/benchmark/PROTOCOL.md (code {a.commit}). Ours: coflo/ at 27b14141, 1, 4, 8 and 16 samples, with and without the learned generator, through its own Reconstructor or OptiX; no row was chosen by these results. NeLT is being trained (amendment 7), NIRC was not run.</p>
<p>E: squared error in linear light over the energy of the reference; E_64: of blocks of 64 x 64 pixels. Every method is shown with the number of samples that gives it the least E within the time.</p>
<p>Bold: the best value of a column. Samples and ms are not marked: they are what fits into the time.</p>"""
layout = """<style>
section.scene { break-before: page; }
td b { font-weight: 700; }
h3 { break-after: avoid; }
table { break-inside: avoid; }
@media print {
    section.overview { break-before: page; }
    section.overview figure { break-before: auto; }
}
</style>"""
overview = f'<section class="overview"><h2>All scenes</h2>{fig(figs[0][0], figs[0][2])}</section>'
(out / "index.html").write_text(
    f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
    f'<title>WL163: external baselines on common scenes</title><style>{STYLE}</style>{layout}</head>'
    f'<body><h1>WL163: external baselines on common scenes</h1>{intro}{summary_html}{overview}{scenes}</body></html>',
    encoding="utf8",
)
print_pdf(out / "index.html", out / "index.pdf")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); src = [T / "results.csv", *(q / f for q in (R, R / "lr3m") for f in ("conditions.json", "settings.json", "settings_restir.json", "scores.json", "times.json", "stay.json", "flicker.json", "denoise_time.json"))]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK", len(figs), "figures")
