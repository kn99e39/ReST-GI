"""report154b.py: WL154B: one rule for the relation among the surfaces, as the renderer's default: figures and reviewer package.

    python report154b.py --results results/cluster_rule --former results/sky_scenes/by_default --reference REF.npz --out evaluation/154B --commit abc

Reads dining_*.json and lr3_*.json of the trial (dining_rule.py, lr3_rule.py on the code before), ceramics.txt (ceramics.py), and final/: quality_default, time_default (experiments/coflo155a/default.py), lr3 and bmw27 (second_bounce.py) on the measured
commit, tests.txt; --former: the default before (worklog 151A). All untracked."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo151a")]
from report156 import APART, curve, difference, package, sheet, table  # noqa: E402
from report151a import rows_of                                          # noqa: E402

LOG = "docs/worklogs/154B_WORKLOG_ONE_RULE_FOR_THE_RELATION.md"
NAMES = {"links of every two patches": "links between every two patches", "used: 4 bins, cap 1": "worklog 154: receiver 4 bins, largest receiving cluster by half of the scene's area", "1 bin": ".. receiver 1 bin", "2 bins": ".. receiver 2 bins", "8 bins": ".. receiver 8 bins",
         "cap 0.5": ".. largest receiving cluster x 0.5", "cap 2": ".. x 2", "no cap": ".. of any size", "cap 0 (a patch alone receives)": "a patch alone receives, 4 bins", "2 bins, a patch alone receives": "a patch alone receives, 2 bins",
         "1 bin, a patch alone receives": "the rule: a patch alone receives, 1 bin"}


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "former", "reference", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R, N, F, M, load = a.results, a.results / "final", a.former, np.load(a.reference), lambda p: json.loads(Path(p).read_text())
    tried = {k: {r["name"]: r for p in sorted(R.glob(f"{k}_*.json")) for r in load(p)} for k in ("dining", "lr3")}
    q = {w: {f"{arm}, {s}": float(np.mean([r["psnr"] for r in load(f / "quality_default.json") if r["arm"] == arm and r["spp"] == s])) for arm in ("as_it_is", "by_default") for s in (1, 2, 4, 64)} for w, f in dict(before=F, now=N).items()}
    ms = {w: {f"{r['arm']}, {r['spp']}": r["frame"] for r in load(f / "time_default.json")} for w, f in dict(before=F, now=N).items()}
    gb = {w: max(r["memory_gb"] for r in load(f / "time_default.json")) for w, f in dict(before=F, now=N).items()}
    others = {k: load(N / f"{k}.json") for k in ("lr3", "bmw27") if (N / f"{k}.json").is_file()}
    Q, figures = {w: np.load(f / "quality_default.npz") for w, f in dict(before=F, now=N).items()}, []

    def add(name, text, draw, *args):
        draw(*args, a.out / name)
        figures.append((a.out / name, text))
    add("01_the_renderer_as_it_is_by_default_before_and_now.png", "Frame 0 of the Dining Room as the renderer draws it when nothing is asked of it, with the Reconstructor: before (links between every two patches) and now (one rule); right, path traced.", sheet,
        [[(f"{s} sample{'s' if s > 1 else ''}, {t}", curve(Q[k][f"by_default, {s}, 0"])) for k, t in (("before", "before"), ("now", "now"))] + [("path traced, 8,192 samples", curve(M["frame_0"]))] for s in (1, 4)], 440)
    rows = []
    for k in others:
        z = np.load(N / f"{k}.npz")
        x, y = z["image"].astype(np.float64), z["reference"].astype(np.float64)
        up = 1 / max(float(np.quantile(y, .99)), 1e-9)
        rows.append([(f"{k.upper()}: by default", curve(up * x)), ("difference, blocks of 8 x 8 pixels", np.kron(difference(*(z[:z.shape[0] // 8 * 8].reshape(-1, 8, z.shape[1] // 8, 8, 3).mean((1, 3)) for z in (x, y)), y.mean()), np.ones((8, 8, 1)))), ("path traced, 2,048 samples", curve(up * y))])
    add("02_the_light_scattered_twice_in_another_scene.png", f"The light scattered twice (order n = 2, no generator), by default, against path tracing, each scaled so that its 99th percentile is white; difference: red more and blue less light, full colour at {100 * APART:.0f} % of the image mean.", lambda x, out: rows_of(x, out, 520), rows)
    t = table(["Dining Room, nothing asked of the renderer", "before", "now"], [[f"ms a frame with the Reconstructor, {s} sample{'s' if s > 1 else ''}", *(f"{ms[w][f'by_default, {s}']:.1f}" for w in ms)] for s in (1, 2, 4)]
              + [[f"PSNR with the Reconstructor, sRGB, white at 1, {s} sample{'s' if s > 1 else ''}, dB", *(f"{q[w][f'by_default, {s}']:.2f}" for w in q)] for s in (1, 2, 4)] + [[f"PSNR without it, {s} sample{'s' if s > 1 else ''}, dB", *(f"{q[w][f'as_it_is, {s}']:.2f}" for w in q)] for s in (1, 4, 64)]
              + [["device memory, GB", *(f"{gb[w]:.1f}" for w in gb)]])
    of = lambda k, n, f: f(tried[k][n]) if n in tried[k] else "-"
    t += table(["the values of the relation (code before the change)", "Dining Room: ms a frame, 1 sample, without the Reconstructor", "without noise, dB", "blocks of 8 x 8 pixels off, %", "LR3, n = 2: blocks off, %", "update, ms"],
               [[NAMES[n], of("dining", n, lambda r: f"{r['frame']:.1f}"), of("dining", n, lambda r: f"{r['psnr']:.2f}"), of("dining", n, lambda r: f"{100 * r['blocks']:.2f}"), of("lr3", n, lambda r: f"{100 * r['blocks']:.2f}"), of("lr3", n, lambda r: f"{r['update_ms']:.1f}")] for n in NAMES])
    t += table(["the light scattered twice, by default", "patches", "blocks off path tracing, %", "light, %", "an update after a move, ms", "device memory, GB"],
               [[k.upper(), f"{r['patches']:,}", f"{100 * r['blocks']:.2f}", f"{100 * r['light']:.2f}", f"{r['update_ms']:.1f}", f"{r['memory_gb']:.1f}"] for k, r in others.items()])
    intro = f"""<p>2026-12-29, local RTX 5080, canonical code (<code>coflo/</code>), commit {a.commit}. By the owner's decision of 2026-12-29 the relation among the surfaces follows one rule by default: one link where neither end fills more than a direction bin as the other one sees it, rays for what is closer. A patch alone receives; clusters of patches only send. The two values that were chosen by hand are gone.</p>
<p><b>Result, runtime:</b> a frame of the moving Dining Room of which nothing is asked takes {ms['now']['by_default, 4']:.1f} ms at 4 samples in place of {ms['before']['by_default, 4']:.1f}, at {q['now']['by_default, 4']:.2f} dB in place of {q['before']['by_default, 4']:.2f}.</p>
<p><b>Reuse of the learned Global factors:</b> not touched.</p>"""
    tests = (N / "tests.txt").read_text().strip()
    package(a.out, LOG, "WL154B: one rule for the relation, by default", intro, t, figures, dict(decision="owner, 2026-12-29", frame_ms=ms, psnr=q, memory_gb=gb, tried=tried, other_scenes=others, tests=tests),
            [f / n for f in (F, N) for n in ("quality_default.npz", "time_default.json")] + [N / f"{k}.npz" for k in others] + sorted(R.glob("dining_*.json")) + sorted(R.glob("lr3_*.json")) + [a.reference], a.commit)


if __name__ == "__main__":
    main()
