"""report167.py --out evaluation/167 --commit abc: worklog 167: the figure and the reviewer package: the factors of the present generator over placements. Reads results/coflo167/subspaces_*.json"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
LOG = "docs/worklogs/167_WORKLOG_WHAT_THE_FACTORS_OF_THE_GENERATOR_DO_OVER_PLACEMENTS.md"
TITLE = dict(lr3="Living Room 3: the table, shifts and turns of +-45 degrees", pillars="Spaceship among pillars: the ship, any turn", floor="Spaceship, floor of 0.5: the ship, any turn", bmw27="BMW27: the car, shifts and turns of +-25 degrees (LabServer69)")
TITLE = {s: t for s, t in TITLE.items() if (Path("C:/Projects/ReST-GI/results/coflo167") / f"subspaces_{s}.json").is_file()}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O = Path("C:/Projects/ReST-GI/results/coflo167"); src = [O / f"subspaces_{s}.json" for s in TITLE]; D = {s: json.loads(p.read_text()) for s, p in zip(TITLE, src)}; pc = lambda v: f"{100 * v:.1f}"
KS = (1, 4, 8, 16, 24, 32); fig, axes = plt.subplots(1, len(D), figsize=(6 * len(D), 5.2), sharey=True, gridspec_kw=dict(wspace=.05))
for ax, (s, d) in zip(axes, D.items()):
    g = next(iter(d["groups"].values()))["spectra"]
    for q, name, c in (("a", "a", "#eb6834"), ("aP", "a P, the receiver's operator", "#2a78d6"), ("light", "a P g, the light", "#1baf7a")):
        ax.plot(KS, [100 * (1 - g[q][f"within_{k}"]) ** .5 for k in KS], "-o", color=c, lw=2, ms=6, mec="white", mew=1.2, label=name)
    ax.axvline(16, color="#9aa5b1", lw=1, ls="--"); ax.set_yscale("log"); ax.set_xticks(KS); ax.set_title(TITLE[s], loc="left", fontsize=11); ax.set_xlabel("directions kept (16: what a patch has)"); ax.grid(color="#e4e4e4"); ax.set_axisbelow(True)
axes[0].set_ylabel("left outside the best directions, % (amplitude), median of the patches"); axes[0].legend(frameon=False, fontsize=10)
fig.savefig(out / "01_directions_over_placements.png", dpi=100, bbox_inches="tight"); plt.close(fig)
rows, ranks, turns = [], [], []
for s, d in D.items():
    for name, g in d["groups"].items():
        sp = g["spectra"]; rows.append([f"{s}: {name}", pc(g["kept_by_the_rule"]), pc(g["rule"]["mean"]), pc(g["held"]["median"]), f"{pc(g['light']['median'])} ({pc(g['light']['ninth'])}; {pc(g['adapted_mean'])})", pc(g["adapted_nonnegative"]["median"]) if g["adapted_nonnegative"]["median"] < .999 else "-",
                                        " / ".join(f"{sp[q]['for_999']:.0f}, {sp[q]['for_9999']:.0f}" for q in ("a", "aP", "light")), " / ".join(f"{100 * (1 - sp[q]['within_16']) ** .5:.1f}" for q in ("a", "aP"))])
    ranks.append([s, *(f"{d['rank'][q]['for_99']:.1f} / {d['rank'][q]['for_999']:.1f}" for q in ("receivers", "senders", "latent_over_placements"))])
    for deg, t in d["turned"].items(): turns.append([s, deg, str(t["patches"]), pc(t["to_the_patch"]), " / ".join(pc(v) for k, v in t.items() if k.startswith("sectors"))])
t1 = table(["scene: patches", "kept by the present rule, % of patch-placements", "what the rule leaves, mean %", "a held as it is, %", "a held, P adapted: median (ninth decile; mean), %", ".. kept non-negative, %",
            "directions for 99.9 %, 99.99 % of the energy: a / a P / light", "outside the best 16, %: a / a P"], rows)
t2 = table(["how many of the 24 directions of the latent: for 99 % / 99.9 % of the energy", "receivers [a P]", "senders [Q c]", "the latent over the placements"], ranks)
t3 = table(["the thing turned, its patches that face up", "degrees", "patches", "a against a of the rest pose, fixed to the patch, %", "with its sectors shifted by the turn (fixed to the world), %"], turns)
figs = [("01_directions_over_placements.png", "Of the patches of the thing that moves: how much of a, of the receiver's operator a P and of the light a P g over 48 placements lies outside the best k directions.")]
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL167: the factors over placements</title><style>{STYLE}</style></head><body><h1>WL167: what the factors of the generator do over placements</h1>'
    f'<p>2027-01-02, local RTX 5080, canonical code {a.commit}. The generators as they are (no training, no image): per colour a patch gets the incident Global light B (a P g), with a of 1,024 by 16. 48 placements of the moving thing inside its trained range, 40 patches a group. '
    f'All numbers are of the generated light, not of the light against a reference. Numbers, conditions and limits: {LOG}.</p>{t1}{t2}{t3}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-02", machine="local RTX 5080", scenes=D), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
