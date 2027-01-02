"""report165.py --out evaluation/165 --commit abc: worklog 165: the figures and the reviewer package: what the treatments of the chain surfaces change in the image. Reads results/coflo165 (arms_*.npz, dark_*.npz, their tables, times_*.json)"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
LOG = "docs/worklogs/165_WORKLOG_WHAT_THE_STATES_OF_CHAIN_SURFACES_AND_THE_LINKS_TO_THEM_COST_THE_IMAGE.md"
TITLE = dict(original="original (1.4 % of the light scattered twice and more)", pillars="among pillars (12.2 %)", floor="among pillars, floor of 0.5 (17.9 %)")
NAME = {"flux,4": "flux alone, links of 4 bins (the default)", "flux,1": "flux alone, links of 1 bin", "rule,4": "the price's rule, links of 4 bins", "rule,1": "the price's rule, links of 1 bin", "x0.01,4": "a hundredth of the price, links of 4 bins",
        "x0.01,1": "a hundredth of the price, links of 1 bin", "x0.001,1": "a thousandth of the price, links of 1 bin", "flux,4,1": "the default with other random numbers (seed 1)", "dark,4": "chain surfaces answer nothing"}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE = Path("C:/Projects/ReST-GI/results/coflo165"), [], [], .03
f64 = lambda v: v.astype(np.float64)
for i, s in enumerate(("pillars", "floor", "original")):
    z, d = np.load(O / f"arms_{s}.npz"), np.load(O / f"dark_{s}.npz"); src += [O / f"arms_{s}.npz", O / f"dark_{s}.npz"]
    y, x, fine, dark, again = f64(z["reference_0"]), f64(z["flux,4_0"]), f64(z["x0.01,1_0"]), f64(d["dark,4_0"]), f64(d["flux,4_0"])
    panels = [("path traced, 32,768 samples", shown(y), None), ("ours, every order composed, 256 samples: the default (chain surfaces hold their flux alone)", shown(x), None),
              ("the default - path traced", shown(x) - shown(y), 1), ("the default - chain surfaces at a hundredth of the price, links of one bin", shown(x) - shown(fine), 1),
              ("the same, ten times enlarged", 10 * (shown(x) - shown(fine)), 1), ("chain surfaces answer nothing - the default, ten times enlarged", 10 * (shown(dark) - shown(again)), 1)]
    fig, axes = plt.subplots(3, 2, figsize=(17, 15.5), gridspec_kw=dict(wspace=.02, hspace=.1))
    for ax, (n, v, e) in zip(axes.ravel(), panels):
        h = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(n, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.02, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels")
    f = f"0{i + 1}_{s}_frame_0.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig); figs.append((f, f"Spaceship, {TITLE[s]}, frame 0, 640 x 360."))
KINDS = ("all", "ground near", "pillars", "ship, read", "ship, chain"); tb = ""; summary = {}
for s in ("pillars", "floor", "original"):
    t, dk = json.loads((O / f"arms_{s}_table.json").read_text()), json.loads((O / f"dark_{s}_table.json").read_text()); src += [O / f"arms_{s}_table.json", O / f"dark_{s}_table.json"]; base = t["base"]; summary[s] = dict(arms=t, dark=dk)
    cell = lambda r, k: "-" if k not in r else f"{r[k][0]:+.2f} / {r[k][1]:.2f}"
    rows = [[NAME.get(k.split(" | ")[0], k.split(" | ")[0]), *(cell(r, q) for q in KINDS), f"{r['blocks']:.2f}"] for k, r in t["rows"].items() if k.endswith("| reference")]
    tb += f"<h2>{TITLE[s]}</h2>" + table(["against path tracing: light % / relative L2 %", *KINDS, "blocks of 8 x 8, %"], rows)
    rows = [[NAME.get(k.split(" | ")[0], k.split(" | ")[0]), *(cell(r, q) for q in KINDS), f"{r['blocks']:.2f}"] for k, r in t["rows"].items() if k.endswith("| " + base)]
    rows += [[NAME["dark,4"] + " (against the default)", *(cell(r, q) for q in KINDS), f"{r['blocks']:.2f}"] for k, r in dk["rows"].items() if k.startswith("dark,4 | flux,4")]
    tb += table([f"against our own finest arm that fits ({NAME[base]}): light % / relative L2 %", *KINDS, "blocks, %"], rows)
times = {s: json.loads((O / f"times_{s}.json").read_text()) for s in ("pillars", "original")}; src += [O / f"times_{s}.json" for s in times]; summary["times"] = times
tb += "<h2>What a frame costs (in motion, 4 samples, with the scene's generator, no Reconstructor)</h2>" + table(["", "pillars, ms", "pillars, GB", "original, ms", "original, GB", "numbers held"],
      [[NAME[p["arm"]], f"{p['ms']:.1f}", f"{p['gb']:.1f}", f"{q['ms']:.1f}", f"{q['gb']:.1f}", f"{p['held']:,}"] for p, q in zip(times["pillars"], times["original"])])
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL165: chain surfaces</title><style>{STYLE}</style></head><body><h1>WL165: what the states of chain surfaces and the links to them cost the image</h1>'
    f'<p>2027-01-02, local RTX 5080, canonical code {a.commit}. The three Spaceship scenes, 640 x 360, frames 0, 16 and 32 of the measured motion, every order composed (16) so that no generator is in the images; 256 samples, no Reconstructor. '
    f'The arms differ in what the states hold on the chain surfaces (polished metal, the canopy) and in how wide a link to them may be; they share every random number but for the arm with seed 1. Numbers, conditions and limits: {LOG}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-02", machine="local RTX 5080", scenes=summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
