"""report180.py --out evaluation/180 --commit abc: worklog 180 (A7): figures and the reviewer package from results/coflo180/table.json (table.py)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
LOG = "docs/worklogs/180_WORKLOG_WHERE_THE_SHIP_GENERATORS_ARE_OFF_BY_LIGHT_BY_COUNT_OF_COMPARISONS_AND_BY_CHANGE_OVER_PLACEMENTS.md"
TITLE = dict(original="Spaceship, original", pillars="Spaceship among pillars", floor="Spaceship, floor of 0.5")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O = Path("C:/Projects/ReST-GI/results/coflo180"); D = json.loads((O / "table.json").read_text()); pc = lambda v, n=2: "-" if v is None else f"{100 * v:.{n}f}"
C = dict(error="#2a78d6", noise="#9aa5b1")


def bars(key, file, title, note):
    fig, axes = plt.subplots(1, len(D), figsize=(5.6 * len(D), 4.8), gridspec_kw=dict(wspace=.28))
    for ax, (s, R) in zip(axes, D.items()):
        rows = [t for t in R[key] if t["error"] is not None]; x = np.arange(len(rows))
        ax.bar(x - .2, [100 * abs(t["error"]) for t in rows], .4, yerr=[100 * t["spread"] for t in rows], color=C["error"], ecolor="#333", capsize=2, label="error of the generator (free of the targets' noise)")
        ax.bar(x + .2, [100 * t["noise"] for t in rows], .4, color=C["noise"], label="noise of the targets' mean")
        for k, t in enumerate(rows): ax.text(k, 100 * max(abs(t["error"]), t["noise"]) * 1.12, f"{100 * t['light_share']:.1f} % of the light\n{t['patches']} patches", ha="center", va="bottom", fontsize=7.5, color="#444")
        ax.set_yscale("log"); ax.set_ylim(.3, 6000); ax.set_xticks(x); ax.set_xticklabels([t["name"].replace(" of the mean flux", "").replace(" of spread / mean over placements", "").replace(", ", ",\n").replace(" (", "\n(") for t in rows], fontsize=8)
        ax.set_title(TITLE[s], loc="left", fontsize=11); ax.grid(axis="y", color="#e4e4e4"); ax.set_axisbelow(True)
    axes[0].set_ylabel("relative L2 of the flux per patch, %"); axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(title, x=.08, ha="left", fontsize=12); fig.savefig(out / file, dpi=100, bbox_inches="tight"); plt.close(fig); return file, note


figs = [bars("by_compared", "01_error_by_how_often_a_patch_was_compared.png", "Held records: the error by the share of the 1,500 placements in which the patch was among those compared at every step",
             "The generator's error on the 8 held records by how often a patch was compared in the training (f: the share of the placements in which it is among the patches that hold 95 % of the light). Bars: error and the noise of the targets; above them the share of the light and the number of patches."),
        bars("by_class", "02_error_by_surface_class.png", "Held records: the error by what the patch is", "The same by surface class."),
        bars("by_spread_over_placements", "03_error_by_change_of_the_light_over_placements.png", "Held records: the error by how much the patch's light changes over the placements",
             "The same by quartiles of the spread of the patch's target flux over the 1,500 placements, over its mean.")]
head = ["set of patches", "patches", "share of the light, %", "compared (mean f)", "error, %", "its spread over the 8 records", "noise of the targets, %"]
line = lambda s, t: [f"{TITLE[s]}: {t['name']}", str(t["patches"]), pc(t["light_share"]), "-" if t["compared"] is None else f"{t['compared']:.3f}", pc(t["error"]), pc(t["spread"]), pc(t["noise"])]
tabs = [table(head, [line(s, dict(R["all"], name="all surfaces")) for s, R in D.items()] + [line(s, t) for s, R in D.items() for t in R[k]]) for k in ("by_compared", "by_class", "by_spread_over_placements", "by_flux_quartile", "by_state")]
t_strata = table(["scene, surface, quartile of the mean flux", "always compared: patches, error %, noise %, mean flux", "seldom compared (f < 0.5): patches, error %, noise %, mean flux", "seldom - always, points", "its spread over the records"],
                 [[f"{TITLE[s]}: {t['surface']}, q{t['quartile']}", f"{t['always']}, {pc(t['error_always'])}, {pc(t['noise_always'])}, {t['flux_always']:.2e}", f"{t['seldom']}, {pc(t['error_seldom'])}, {pc(t['noise_seldom'])}, {t['flux_seldom']:.2e}",
                   f"{100 * t['difference']:+.2f}", pc(t["spread"])] for s, R in D.items() for t in R["strata"]] + [[f"{TITLE[s]}: the stated rule", "-", "-", R["rule"]["verdict"], f"{R['rule']['seldom_higher_beyond_spread']} of {R['rule']['strata']} strata"] for s, R in D.items()])
names = sorted({k for R in D.values() for k in R["regression"]["standardised"]})
t_reg = table(["scene", "patches", "R^2", *[f"{n}: with the others / alone" for n in names]],
              [[TITLE[s], str(R["regression"]["patches"]), f"{R['regression']['r2']:.2f}", *[f"{R['regression']['standardised'][n]:+.2f} / {R['regression']['alone'][n]:+.2f}" if n in R["regression"]["standardised"] else "-" for n in names]] for s, R in D.items()])
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL180: where the ship generators are off</title><style>{STYLE}</style></head><body><h1>WL180: where the ship generators are off: by light, by count of comparisons, by change over placements</h1>'
    f'<p>2027-01-03, local RTX 5080, canonical code {a.commit}. The generators of worklog 140E as they are (no training). Error: relative L2 of the flux per patch of S E on the 8 held records of a scene, free of the noise of the targets (two halves). '
    f'f: the share of the 1,500 training placements in which a patch was among those that hold 95 % of the light, which every step compares. Numbers, conditions and limits: {LOG}.</p>'
    f'<h2>By how often a patch was compared, by class, by the change of its light over placements, by flux, by the form of its state</h2>{"".join(tabs)}<h2>The stated rule: strata of equal class and flux quartile</h2>{t_strata}'
    f'<h2>The error of a patch against all at once (standardised coefficients of log error; beside the rule)</h2>{t_reg}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-03", machine="local RTX 5080", scenes=D), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
src = [O / "table.json", *(O / f"{k}_{s}.npz" for s in D for k in ("held", "light")), O / "PROTOCOL_BEFORE_NUMBERS.md"]
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
