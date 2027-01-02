"""report166.py --out evaluation/166 --commit abc: worklog 166: the figures and the reviewer package: LR3's frame with the lamp's light kept. Reads results/coflo166 (source_time.json, time_*.json, same_light*.json, image_check.npz)"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
LOG = "docs/worklogs/166_WORKLOG_THE_LIGHT_OF_LAMPS_KEPT_WITHOUT_AN_ENVIRONMENT.md"
NAME = dict(anew="every point asks the lamp at every build (before)", standing="light past the standing shapes kept; every ray asks what moving shapes take", shaded=".. only rays that a moving shape's box can stop ask",
            kept="the rays that bring light kept one by one, every point", shared=".. at a build's share of the points (the default now)")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, SCALE = Path("C:/Projects/ReST-GI/results/coflo166"), .03; src = [O / n for n in ("source_time.json", "time_anew.json", "time_kept.json", "time_shared.json", "same_light.json", "same_light_more.json", "image_check.npz")]
rows = json.loads(src[0].read_text()); alone = {n: json.loads((O / f"time_{n}.json").read_text())[0] for n in ("anew", "kept", "shared")}
STEPS = ("source", "update", "coupling", "response", "generator")
t1 = table(["LR3, the sofa moving, 4 samples; one process for all five ways", "points a build", "source", "update", "coupling", "response", "generator", "frame, ms"],
           [[NAME[r["arm"]], f"{r['points']:,}", *(f"{r['sofa']['steps'][q]:.1f}" for q in STEPS), f"{r['sofa']['frame']:.1f}"] for r in rows])
t2 = table(["each way in a process of its own", "sofa: frame, ms", "sofa: steps beside each other", "table: frame", "table: steps beside each other", "torch at most, GB"],
           [[NAME[n], f"{r['sofa']['frame']:.1f}", f"{r['sofa']['beside']:.1f}", f"{r['table']['frame']:.1f}", f"{r['table']['beside']:.1f}", f"{r['gb']:.1f}"] for n, r in alone.items()])
same = json.loads(src[4].read_text()) + json.loads(src[5].read_text())
t3 = table(["the source state against the mean of N builds that ask anew; sofa at rest", "patches", "light", "by patch, N = 6 / 24 / 96, %", "noise of those means, %", "by patch and bin, %", "place on the patch"],
           [[e["way"], f"{e['patches']} ({e['count']})", f"{e['light']:.4f}", " / ".join(f"{e[f'patch_{n}']:.2f}" for n in (6, 24, 96)), " / ".join(f"{e[f'patch_noise_{n}']:.2f}" for n in (6, 24, 96)),
             " / ".join(f"{e[f'bin_{n}']:.2f}" for n in (6, 24, 96)), " / ".join(f"{e[f'place_{n}']:.4f}" for n in (6, 24, 96))] for e in same if e["sofa"] == 0. and e["patches"] != "all"])
z = np.load(src[6]); y = z["anew"].astype(np.float64); H, W, _ = y.shape
fig, axes = plt.subplots(2, 2, figsize=(17, 10.4), gridspec_kw=dict(wspace=.02, hspace=.1))
panels = [("every point asks the lamp anew, 256 samples", shown(y), None), ("the lamp's light kept (the default now), the same numbers of the camera", shown(z["shared"].astype(np.float64)), None),
          ("kept - anew, ten times enlarged", 10 * (shown(z["shared"].astype(np.float64)) - shown(y)), 1), ("anew with another seed - anew, ten times enlarged", 10 * (shown(z["anew, seed 1"].astype(np.float64)) - shown(y)), 1)]
for ax, (n, v, e) in zip(axes.ravel(), panels):
    h = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(n, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.03, pad=.03, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours")
fig.savefig(out / "01_lr3_kept_against_anew.png", dpi=75, bbox_inches="tight"); plt.close(fig)
fig, ax = plt.subplots(figsize=(11, 4.6)); names = [r["arm"] for r in rows]; left = np.zeros(len(rows)); COL = dict(source="#eb6834", update="#4a3aa7", coupling="#2a78d6", response="#1baf7a", generator="#f0b429", rest="#9aa5b1")
for q in (*STEPS, "rest"):
    v = np.array([r["sofa"]["steps"].get(q, 0.) if q != "rest" else sum(x for k, x in r["sofa"]["steps"].items() if k not in STEPS) for r in rows]); ax.barh(range(len(rows)), v, left=left, color=COL[q], label=q, edgecolor="white"); left += v
ax.set_yticks(range(len(rows))); ax.set_yticklabels([NAME[n] for n in names], fontsize=9); ax.invert_yaxis(); ax.set_xlabel("ms of a build, steps one after the other"); ax.legend(frameon=False, ncol=6, loc="lower right", fontsize=9); ax.grid(axis="x", color="#e4e4e4"); ax.set_axisbelow(True)
fig.savefig(out / "02_lr3_steps_of_a_build.png", dpi=100, bbox_inches="tight"); plt.close(fig)
figs = [("02_lr3_steps_of_a_build.png", "LR3, the sofa moving: the steps of a build as the lamp's light is asked in five ways."), ("01_lr3_kept_against_anew.png", "LR3 with the sofa moved by 12 cm, every step as by default, 640 x 360: the image is the same whether the lamp's light is kept or asked anew.")]
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL166: the light of lamps kept</title><style>{STYLE}</style></head><body><h1>WL166: the light of lamps kept without an environment</h1>'
    f'<p>2027-01-02, local RTX 5080, canonical code {a.commit}. Living Room 3 (no environment, one lamp; 7,152 patches; the scene of worklog 163), 4 samples, with its generator, no denoiser. Numbers, conditions and limits: {LOG}.</p>{t1}{t2}{t3}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-02", machine="local RTX 5080", ways=rows, alone=alone, same_light=same), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
