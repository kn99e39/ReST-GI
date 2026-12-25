"""WL149A: verdicts, figures and reviewer package of the update of the learned Global factors by their kind.

    python report149a.py --results results/coflo149a/final --out evaluation/149A [--commit abc]

Reads the raw results of the confirmatory runs (untracked), applies the criteria that the worklog froze before them (section 4) and writes the figures,
numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "coflo149"))
from report149 import (BLUE, FINE, GREEN, GREY, INK, ORANGE, SCALE, SCENES, STAGES, STYLE, YELLOW, Pictures, bare, finish, lamp, off, plt, print_pdf, show, table,      # noqa: E402
                       tone)

WORKLOG = "docs/worklogs/149A_WORKLOG_WHICH_FACTORS_OF_A_PATCH_FOLLOW_AN_EDIT.md"
RULE, BEFORE = "bins:0.1", "whole:0.1"
FACTORS = (("only c kept", "c: receives the source's light"), ("only Q kept", "Q: into the latent"), ("only P kept", "P: out of the latent"), ("only a kept", "a: into E"), ("c, a kept", "c and a"), ("all kept", "all four"))


def load(run):
    read = lambda what: {s: json.loads((run / f"{what}_{s}.json").read_text()) for s in SCENES}
    d = {what: read(what) for what in ("reuse", "sequence", "exact", "validity")}
    d["cost"] = {s: {a: [json.loads(p.read_text()) for p in sorted(run.glob(f"cost_{s}_*_{a}.json"))] for a in ("kept", "whole", "new")} for s in SCENES}
    return d


def measure(d, M):
    n, top = {}, lambda v: dict(median=float(np.median(v)), max=float(np.max(v)))
    edits = lambda s: d["reuse"][s]["edits"]
    objects = lambda s: [e for e in edits(s) if not lamp(e["object"])]
    lamps = lambda s: [e for e in edits(s) if lamp(e["object"])]
    n["reuse"] = {s: {arm: dict(renewed=top([e["kept"][arm]["renewed"] for e in objects(s)]), moved=top([e["kept"][arm]["moved"] for e in objects(s)]), renewed_lamps=top([e["kept"][arm]["renewed"] for e in lamps(s)]),
                                worst_patch=float(max(e["kept"][arm]["J"]["max"] for e in edits(s))), **{q: top([e["kept"][arm][q]["flux"] for e in edits(s)]) for q in ("SE", "J")})
                          for arm in edits(s)[0]["kept"]} for s in SCENES}
    n["edits"] = {s: dict(objects=len(objects(s)), lamps=len(lamps(s)), patches=d["reuse"][s]["patches"]) for s in SCENES}
    n["explicit"] = {s: {q: {a: dict(top([(e["new"] if a == "new" else e["kept"][a])[f"explicit_{q}"]["flux"] for e in edits(s)]),
                                     more=float(max((e["new"] if a == "new" else e["kept"][a])[f"explicit_{q}"]["flux"] - e["new"][f"explicit_{q}"]["flux"] for e in edits(s)))) for a in ("new", RULE, BEFORE)}
                         for q in ("SE", "J")} for s in SCENES}
    n["exact"] = {s: d["exact"][s]["builds"] for s in SCENES}
    n["sequence"] = {s: {w: {r: dict(J=[x[r]["J"] for x in rows], SE=[x[r]["SE"] for x in rows], renewed=[x[r]["renewed"] for x in rows]) for r in ("bins", "whole")} for w, rows in d["sequence"][s]["sequences"].items()} for s in SCENES}
    val = {}
    for s in SCENES:
        rows = d["validity"][s]["rows"]
        flux = lambda key: top([r["by_criterion"][key]["flux"] for r in rows])
        groups = {}
        for kind, on in (("moves", [r for r in rows if "turn" not in r["label"]]), ("turns", [r for r in rows if "turn" in r["label"]])):
            if on:
                span = lambda where, k: None if any(r[where][k] is None for r in on) else [float(min(r[where][k] for r in on)), float(np.median([r[where][k] for r in on])), float(max(r[where][k] for r in on))]
                groups[kind] = dict(edits=len(on), **{where: {k: span(where, k) for k in ("token", "kept_off", "physics")} for where in ("moved_patches", "standing_patches")})
        val[s] = dict(edits=len(rows), by_factor={k: top([r["by_factor"][k]["flux"] for r in rows]) for k, _ in FACTORS}, share_at_10={f"{c} | {k}": flux(f"{c} | {k} | 0.1") for c in ("raw", "weighted", "oracle") for k in ("all four", "c, a")},
                      agreement={k: [float(min(r["agreement"][k]["standing"] for r in rows)), float(max(r["agreement"][k]["standing"] for r in rows))] for k in ("raw", "weighted")}, groups=groups)
    n["validity"] = val
    cost = {}
    for s in SCENES:
        pick = lambda a, what: [[r for r in run["rows"] if r["what"] == what] for run in d["cost"][s][a]]
        got = {}
        for a in ("new", "whole", "kept"):
            runs = pick(a, "edit")
            by_edit = np.array([[r["ms"] for r in run] for run in runs]).mean(0)                         # the runs of an arm do the same edits
            got[a] = dict(edit_ms=float(np.median(by_edit)), by_edit=by_edit.tolist(), runs=[float(np.median([r["ms"] for r in run])) for run in runs],
                          stages={g: float(np.median([sum(r["stages"].get(k, 0.) for k in keys) for run in runs for r in run])) for g, keys, _ in STAGES},
                          renewed=None if a == "new" else float(np.median([r["factors"]["renewed"] / r["factors"]["patches"] for run in runs for r in run])))
        for a in ("kept", "whole"):
            diff = np.array(got["new"]["by_edit"]) - np.array(got[a]["by_edit"])
            got[a].update(saved_ms=float(np.median(diff)), saved_quartiles_ms=[float(np.percentile(diff, q)) for q in (25, 75)], saved_share=float(np.median(diff / np.array(got["new"]["by_edit"]))))
        cost[s] = got
    n["cost"] = cost
    images = {}
    for s in SCENES:
        ref, Z = M.reference(s), np.load(M.run / f"images_{s}.npz")
        images[s] = dict({a: off(M(s, a), ref) for a in ("new", "bins", "whole", "none")}, against_new={a: off(M(s, a), M(s, "new")) for a in ("bins", "whole", "none")}, white=M.white(s, ref),
                         **{k: float(Z[k]) for k in ("renewed_bins", "renewed_whole", "links_kept")})
    n["images"] = images
    # the criteria of the worklog, section 4
    v, each = {}, lambda f: {s: f(s) for s in SCENES}
    still = {s: [b for b in n["exact"][s] if b["same_bits"] is not None] for s in SCENES}
    v["W1"] = dict(value=each(lambda s: dict(renewed=max(b["renewed"] for b in still[s]), E=max(b["E"] for b in still[s]))), supported=all(b["renewed"] == 0 and b["E"] <= 1e-5 for s in SCENES for b in still[s]))
    share = each(lambda s: dict(bins=n["reuse"][s][RULE]["renewed"]["median"], whole=n["reuse"][s][BEFORE]["renewed"]["median"], ratio=n["reuse"][s][RULE]["renewed"]["median"] / n["reuse"][s][BEFORE]["renewed"]["median"]))
    v["W2"] = dict(value=share, supported=all(share[s]["ratio"] <= .8 for s in SCENES))
    right = each(lambda s: dict(J=n["reuse"][s][RULE]["J"]["max"], SE=n["reuse"][s][RULE]["SE"]["max"], ratio=n["reuse"][s][RULE]["SE"]["max"] / n["reuse"][s][BEFORE]["SE"]["max"]))
    v["W3"] = dict(value=right, supported=all(r["J"] <= .002 and r["SE"] <= .015 and r["ratio"] <= 1.25 for r in right.values()))
    true = each(lambda s: dict(SE=n["explicit"][s]["SE"][RULE]["more"], J=n["explicit"][s]["J"][RULE]["more"], image=images[s]["bins"]["rms_pct"] - images[s]["new"]["rms_pct"]))
    v["W4"] = dict(value=true, supported=all(r["SE"] <= .003 and r["J"] <= .001 and r["image"] <= .05 for r in true.values()))
    v["W5"] = dict(value=each(lambda s: {w: max(n["sequence"][s][w]["bins"]["J"]) for w in ("walk", "slide")}), supported=all(max(n["sequence"][s][w]["bins"]["J"]) <= .002 for s in SCENES for w in ("walk", "slide")))
    n["verdicts"] = v
    return n


# -------------------------------------------------------------------------------------------------------- figures
def factors_chart(n, out):
    """What E is off by when one kind of factor is kept from the start pose on all patches."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), sharey=True, sharex=True)
    for ax, s in zip(axes, SCENES):
        got = n["validity"][s]["by_factor"]
        for i, (k, _) in enumerate(FACTORS):
            y, m, x = i + (.5 if i > 3 else 0), 100 * got[k]["median"], 100 * got[k]["max"]
            ax.plot([m, x], [y, y], color=GREY, linewidth=2, zorder=2, solid_capstyle="round")
            ax.scatter([x], [y], s=34, color="white", edgecolors="#8f8f8f", linewidths=1.6, zorder=3, label="largest of the edits" if i == 0 else None)
            ax.scatter([m], [y], s=64, color=BLUE, edgecolors="white", linewidths=1, zorder=4, label="median of the edits" if i == 0 else None)
            ax.text(x + .11, y, f"{m:.3f} / {x:.{3 if x < .1 else 2}f}", va="center", fontsize=10, color=INK)
        ax.set_yticks([i + (.5 if i > 3 else 0) for i in range(len(FACTORS))], [label for _, label in FACTORS], fontsize=11)
        ax.set_ylim(len(FACTORS) + .1, -.6)
        ax.set_xlim(-.06, 1.38 * max(100 * n["validity"][t]["by_factor"]["all kept"]["max"] for t in SCENES))
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_xlabel("E off by, % of its flux", color="#444444")
        bare(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .92))


def edits_chart(d, out):
    """Every edit: the patches made again by both rules, and what S E is off by."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.8), sharex="col")
    for j, s in enumerate(SCENES):
        rows = sorted(d["reuse"][s]["edits"], key=lambda e: (lamp(e["object"]), e["kept"][BEFORE]["renewed"]))
        first = sum(not lamp(e["object"]) for e in rows)
        x = np.arange(len(rows)) + .6 * (np.arange(len(rows)) >= first)
        for i, (f, what) in enumerate(((lambda k: k["renewed"], "patches with c and a made again, %"), (lambda k: k["SE"]["flux"], "S E off by, %"))):
            ax = axes[i, j]
            a, b = (np.array([100 * f(e["kept"][arm]) for e in rows]) for arm in (BEFORE, RULE))
            ax.vlines(x, a, b, color=GREY, linewidth=1.6, zorder=2)
            ax.scatter(x, a, s=44, color=ORANGE, edgecolors="white", linewidths=.8, zorder=3, label="rule of WL149")
            ax.scatter(x, b, s=44, color=BLUE, edgecolors="white", linewidths=.8, zorder=4, label="this rule")
            ax.set_ylim(0, 1.12 * max(a.max(), b.max()))
            ax.axvline(first - .2, color="#c9c9c9", linewidth=1)
            ax.set_xticks([(first - 1) / 2, x[-1] - (len(rows) - first - 1) / 2], ["edits of objects", "of lamps"], fontsize=10.5)
            bare(ax, "y")
            if j == 0:
                ax.set_ylabel(what, color="#444444")
            if i == 0:
                ax.set_title(s, fontsize=13, loc="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .95))


def moved_chart(d, out):
    """The patches of the moved object: how far their token goes, and what their carried factors are off by, beside what the physics changes."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    colours = dict(near=BLUE, sss=GREEN, area=YELLOW)
    for ax, k, title in zip(axes, ("kept_off", "physics"), ("E of the generator there, if the factors move along with the object", "the explicit operator's row there, in the patch's own frame")):
        for s, c in colours.items():
            for turned, m in ((False, "o"), (True, "^")):
                rows = [r["moved_patches"] for r in d["validity"][s]["rows"] if ("turn" in r["label"]) == turned]
                if rows:
                    ax.scatter([100 * r["token"] for r in rows], [100 * r[k] for r in rows], s=70, marker=m, color=c, edgecolors="white", linewidths=1, label=f"{s}, {'turned' if turned else 'moved'}", zorder=3)
        ax.axvline(10, color="#8f8f8f", linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks((1, 3, 10, 30, 100), ("1", "3", "10", "30", "100"))
        ax.set_yticks((.3, 1, 3, 10, 30), ("0.3", "1", "3", "10", "30"))
        ax.set_xlabel("change of the token, % of its length (median of the object's patches)", color="#444444")
        ax.set_title(title, fontsize=12, loc="left")
        ax.minorticks_off()
        bare(ax, "both")
    axes[0].set_ylabel("change, % (median of the object's patches)", color="#444444")
    axes[0].text(10.4, axes[0].get_ylim()[0] * 1.15, "tolerance", fontsize=10, color="#666666")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=11, handletextpad=.2)
    finish(fig, out, rect=(0, 0, 1, .92))


def tolerance_chart(n, out):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True, sharex=True)
    for ax, s in zip(axes, SCENES):
        r = n["reuse"][s]
        arms = [a for a in r if a.startswith("bins")]
        x, y = [100 * r[a]["renewed"]["median"] for a in arms], [max(100 * r[a]["SE"]["max"], 1e-3) for a in arms]
        ax.plot(x, y, color=BLUE, linewidth=2, zorder=2)
        ax.scatter(x, y, s=52, color=BLUE, edgecolors="white", linewidths=1, zorder=3, label="this rule, tolerance 0.02 to 0.4 and none made again")
        ax.scatter([100 * r[BEFORE]["renewed"]["median"]], [100 * r[BEFORE]["SE"]["max"]], s=64, color=ORANGE, edgecolors="white", linewidths=1, zorder=4, label="rule of WL149, tolerance 0.1")
        for a, u, w in zip(arms, x, y):
            if a in (RULE, "bins:0.02", "bins:inf"):
                ax.annotate("none made again" if a.endswith("inf") else a.split(":")[1], (u, w), textcoords="offset points", xytext=(7, 7), fontsize=10, color="#444444", fontweight="bold" if a == RULE else None)
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_yscale("log")
        ax.set_yticks((.001, .01, .1, 1), ("0.001 or less", "0.01", "0.1", "1"))
        ax.set_ylim(7e-4, 2.2)
        ax.set_xlabel("patches made again, %\n(median of the object edits)", color="#444444")
        ax.minorticks_off()
        bare(ax, "both")
    axes[0].set_ylabel("largest deviation of S E, %", color="#444444")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .92))


def sequence_chart(n, out):
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.6), sharex=True)
    for j, s in enumerate(SCENES):
        for i, (w, title) in enumerate((("walk", "random walk"), ("slide", "slide, 2 cm a step"))):
            ax, r = axes[i, j], n["sequence"][s][w]
            for rule, c, label in (("whole", ORANGE, "rule of WL149"), ("bins", BLUE, "this rule")):
                y = 100 * np.array(r[rule]["J"])
                ax.plot(range(1, len(y)), y[:-1], color=c, linewidth=2, label=label)
                ax.scatter([len(y) + 1], y[-1:], color=c, s=46, edgecolors="white", zorder=3)
            ax.axhline(.2, color="#8f8f8f", linewidth=1, linestyle=(0, (4, 3)))
            ax.set_ylim(0, .215)
            ax.set_title(f"{s}: {title}", fontsize=12, loc="left")
            bare(ax, "y")
            if i:
                ax.set_xlabel("edit; the mark at the end: back at the start pose", color="#444444")
    for ax in axes[:, 0]:
        ax.set_ylabel("deviation of J, %", color="#444444")
    axes[0, 0].text(1, .203, "bound of W5", fontsize=9.5, color="#666666")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .94))


def cost_chart(n, out):
    fig, ax = plt.subplots(figsize=(13, 6.8))
    top, ticks, names = max(sum(n["cost"][s]["new"]["stages"].values()) for s in SCENES), [], []
    for i, s in enumerate(SCENES):
        for j, (a, label) in enumerate((("new", "all factors new"), ("whole", "rule of WL149"), ("kept", "this rule"))):
            y, x = 3.7 * i + j, 0.
            for g, _, c in STAGES:
                v = n["cost"][s][a]["stages"][g]
                ax.barh(y, v, .84, left=x, color=c, edgecolor="white", linewidth=1.2, label=g if i == j == 0 else None)
                if v > .025 * top:
                    ax.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color="white" if c == BLUE else INK)
                x += v
            ax.text(x + .01 * top, y, f"{n['cost'][s][a]['edit_ms']:.1f} ms", va="center", fontsize=11, color=INK)
            ticks.append(y)
            names.append(f"{s}: {label}")
    ax.set_yticks(ticks, names, fontsize=11)
    ax.set_ylim(max(ticks) + .7, -.7)
    ax.set_xlim(0, 1.12 * top)
    ax.set_xlabel("ms of a state build after an edit (medians over 24 edits, two runs)", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=10.5)
    finish(fig, out, rect=(0, 0, 1, .91))


def edited_images(n, M, out):
    fig, ax = plt.subplots(len(SCENES), 6, figsize=(31, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, r = M.reference(s), n["images"][s]
        img = {a: M(s, a) for a in ("new", "bins")}
        tm, e, f = tone(r["white"]), SCALE * ref.mean(), FINE * ref.mean()
        show(ax[i, 0], tm(ref), f"{s} after the edit: path traced")
        show(ax[i, 1], tm(img["new"]), "all factors made again")
        show(ax[i, 2], tm(img["bins"]), f"this rule: c and a made again on {100 * r['renewed_bins']:.0f} % of the patches")
        for j, (a, label) in enumerate((("new", "all new"), ("bins", "this rule"))):
            show(ax[i, 3 + j], (img[a] - ref).mean(-1), f"{label} - path traced (+-{e:.3g})\nrms {r[a]['rms_pct']:.3f} %, mean {r[a]['mean_pct']:+.3f} %", cmap="RdBu_r", vmin=-e, vmax=e)
        q = r["against_new"]["bins"]
        show(ax[i, 5], (img["bins"] - img["new"]).mean(-1), f"this rule - all new, ten times finer (+-{f:.3g})\nrms {q['rms_pct']:.4f} %, largest pixel {q['largest_pixel_pct']:.3f} %", cmap="RdBu_r", vmin=-f, vmax=f)
    fig.suptitle(f"Every object and the lamp of the scene moved at once. Error maps: mean over RGB, red = too bright, +-{100 * SCALE:.0f} % of the image mean (last column +-{100 * FINE:.1f} %)", fontsize=15, y=.995)
    finish(fig, out, dpi=58, rect=(0, 0, 1, .985))


def control_images(n, M, out):
    fig, ax = plt.subplots(len(SCENES), 4, figsize=(21, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, new, r = M.reference(s), M(s, "new"), n["images"][s]
        f = FINE * ref.mean()
        show(ax[i, 0], tone(r["white"])(new), f"{s}: all factors made again")
        for j, (a, title) in enumerate((("bins", "this rule"), ("whole", "rule of WL149"), ("none", "c and a of the start pose everywhere"))):
            q = r["against_new"][a]
            show(ax[i, 1 + j], (M(s, a) - new).mean(-1), f"{title} - all new (+-{f:.3g})\nrms {q['rms_pct']:.4f} %, largest pixel {q['largest_pixel_pct']:.3f} %", cmap="RdBu_r", vmin=-f, vmax=f)
    fig.suptitle(f"Differences to the image with all factors made again at the edited pose, mean over RGB: +-{100 * FINE:.1f} % of the image mean", fontsize=15, y=.995)
    finish(fig, out, dpi=58, rect=(0, 0, 1, .985))


# -------------------------------------------------------------------------------------------------------- page
QUESTIONS = {
    "W1": ("Exact reuse where the relation has not changed", lambda v: f"made again {v['renewed']}, E off by {v['E']:.1e}"),
    "W2": ("Less is made again: at most 0.8 of the share that the rule of WL149 makes again (medians, object edits)", lambda v: f"{100 * v['bins']:.1f} % against {100 * v['whole']:.1f} %: {v['ratio']:.2f}"),
    "W3": ("What is kept is right: J at most 0.2 %, S E at most 1.5 % from all factors new, and S E at most 1.25 times what the rule of WL149 leaves", lambda v: f"J {100 * v['J']:.4f} %, S E {100 * v['SE']:.3f} %, {v['ratio']:.2f} times"),
    "W4": ("Fidelity is kept: distance to the explicit composition at most 0.3 (S E) and 0.1 points (J) larger, image rms at most 0.05 points", lambda v: f"S E {100 * v['SE']:+.3f}, J {100 * v['J']:+.4f}, image {v['image']:+.4f} points"),
    "W5": ("Nothing adds up over 24 edits: J at most 0.2 %", lambda v: f"walk {100 * v['walk']:.4f} %, slide {100 * v['slide']:.4f} %"),
}


def page(n, figures, commit):
    pct = lambda v, k=1: "-" if v is None else f"{100 * v:.{k}f}"
    verdicts = table(["", *SCENES, "frozen criterion met"], [[f"<b>{k}</b> {q}", *(f(n["verdicts"][k]["value"][s]) for s in SCENES), "<b>yes</b>" if n["verdicts"][k]["supported"] else "<b>no</b>"] for k, (q, f) in QUESTIONS.items()])
    name = lambda a: "rule of WL149, 0.1" if a == BEFORE else "this rule, none made again" if a.endswith("inf") else f"this rule, {a.split(':')[1]}"
    reuse = table(["Rule, tolerance", *(f"{s}: made again (of the moved) | S E | J" for s in SCENES)],
                  [[f"<b>{name(a)}</b>" if a == RULE else name(a), *(f"{pct(n['reuse'][s][a]['renewed']['median'])} ({pct(n['reuse'][s][a]['moved']['median'], 0)}) | {pct(n['reuse'][s][a]['SE']['max'], 3)} | {pct(n['reuse'][s][a]['J']['max'], 4)}" for s in SCENES)] for a in n["reuse"]["near"]])
    factors = table(["Kept from the start pose on all patches", *SCENES], [[label, *(f"{pct(n['validity'][s]['by_factor'][k]['median'], 3)} / {pct(n['validity'][s]['by_factor'][k]['max'], 3)}" for s in SCENES)] for k, label in FACTORS])
    choice = table(["10 % of the patches made again, chosen by", *SCENES], [[f"{label}, {'all four factors kept elsewhere' if k == 'all four' else 'c and a kept elsewhere'}", *(f"{pct(n['validity'][s]['share_at_10'][f'{c} | {k}']['median'], 3)} / {pct(n['validity'][s]['share_at_10'][f'{c} | {k}']['max'], 3)}" for s in SCENES)]
                    for k in ("all four", "c, a") for c, label in (("raw", "distance of the token"), ("weighted", "distance weighted with the generator's derivatives"), ("oracle", "what the patch is really off by"))])
    span = lambda v, k=1: "-" if v is None else f"{100 * v[0]:.{k}f} to {100 * v[2]:.{k}f}"
    moved = table(["Patches of the moved object (smallest to largest edit, %)", "edits", "change of the token", "E there, factors carried along", "explicit operator's row there", "standing patches: token", "E there", "explicit row"],
                  [[f"{s}, objects {'moved' if k == 'moves' else 'turned'}", g["edits"], span(g["moved_patches"]["token"]), span(g["moved_patches"]["kept_off"]), span(g["moved_patches"]["physics"]), span(g["standing_patches"]["token"], 2),
                    span(g["standing_patches"]["kept_off"], 2), span(g["standing_patches"]["physics"], 2)] for s in SCENES for k, g in n["validity"][s]["groups"].items()])
    cost = table(["State build after an edit (ms)", *SCENES], [[label, *(f"{n['cost'][s][a]['edit_ms']:.1f} ({', '.join(f'{x:.1f}' for x in n['cost'][s][a]['runs'])})" for s in SCENES)] for a, label in (("new", "all factors new: median (its two runs)"), ("whole", "rule of WL149"), ("kept", "this rule"))] + [
        ["this rule saves: median (quartiles)", *(f"{n['cost'][s]['kept']['saved_ms']:.1f} ({n['cost'][s]['kept']['saved_quartiles_ms'][0]:.1f} to {n['cost'][s]['kept']['saved_quartiles_ms'][1]:.1f})" for s in SCENES)],
        ["stage 'generator': all new / WL149 / this rule", *(" / ".join(f"{n['cost'][s][a]['stages']['generator: factors and E']:.1f}" for a in ("new", "whole", "kept")) for s in SCENES)]])
    images = table(["Image after the edit of WL148", *SCENES], [[label, *(f"{n['images'][s][a]['rms_pct']:.3f} / {n['images'][s][a]['mean_pct']:+.3f}" for s in SCENES)] for a, label in (
        ("new", "all factors new, against path tracing: rms / mean (%)"), ("bins", "this rule"), ("whole", "rule of WL149"), ("none", "c and a of the start pose everywhere"))] + [
        [f"{label} against all new: rms / largest pixel (%)", *(f"{n['images'][s]['against_new'][a]['rms_pct']:.4f} / {n['images'][s]['against_new'][a]['largest_pixel_pct']:.3f}" for s in SCENES)] for a, label in (("bins", "this rule"), ("whole", "rule of WL149"))] + [
        ["patches made again: this rule / rule of WL149 (%)", *(f"{pct(n['images'][s]['renewed_bins'])} / {pct(n['images'][s]['renewed_whole'])}" for s in SCENES)]])
    drawn = ", ".join("{}: {objects} of objects, {lamps} of lamps".format(s, **n["edits"][s]) for s in SCENES)
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL149A: which learned factors of a patch follow an edit</title>", STYLE, "</head><body>",
         "<h1>WL149A: which of a patch's learned factors have to follow a geometry edit</h1>",
         "<p><b>Status.</b> Confirmatory runs on the local RTX 5080 with the canonical code (<code>coflo/</code>); questions, criteria, seeds and scripts were frozen before them "
         f"(<code>{WORKLOG}</code>, sections 1 to 4{'' if commit is None else f'; commit {commit}'}). Not adopted; the decision is the owner's.</p>",
         "<p><b>The question.</b> A Global generator makes four factors for a patch: c and Q take the source's light into a common latent, P and a take the latent to the light that arrives. After an edit the rule of WL149 kept or renewed "
         "the four together, and renewed every patch of a moved object. The factors do not go out of date together, and a patch that has moved without turning keeps most of them. This rule makes Q and P, one small matrix each, anew everywhere, and keeps c and a, "
         "which are made for every direction bin, where the patch's token and frame have changed by no more than 0.1, on the moved object too. The generator and the composition are unchanged.</p>",
         "<h2>Frozen questions</h2>", verdicts, "<h2>Which factor goes out of date</h2>", factors,
         f"<p>Deviation of the learned incident Global state E from the one with all factors new, % of its flux, median / largest over {n['validity']['near']['edits']} edits of objects a room. E is zero on the glass sphere by construction.</p>",
         "<h2>How much is made again, and what the rest is off by</h2>", reuse,
         f"<p>Single edits from the start pose ({drawn}): moves of 2 to 50 cm, turns of 5 to 90 degrees. Made again: median over the edits of objects, in brackets the share of the moved "
         "object's own patches; deviations from all factors new, %: the largest over all edits. J is the light that all states together send to every address, S E the learned Global contribution by itself.</p>",
         "<h2>Patches of the moved object</h2>", moved, "<h2>Is the token's distance the right measure?</h2>", choice, "<p>Deviation of E, %, median / largest over the edits. The oracle makes those patches again whose own E would be off most.</p>",
         "<h2>What it saves</h2>", cost, "<h2>Images</h2>", images, "<p>256 x 256, 64 camera samples, draft state. The edit moves every object and the lamp of the room at once; poses and references are those of WL148.</p>"]
    text = {"01": "What E is off by when one kind of factor is kept from the start pose on all patches and the others are new. Numbers: median / largest over the edits.",
            "02": "Every edit once: the share of the patches with c and a made again (above) and what the learned contribution S E is off by from all factors new (below), for the rule of WL149 and for this one.",
            "03": "The moved object's own patches: left, what their E is off by if their factors are carried along with the object; right, how much the explicit transport to them changes. Glass is left out: E is zero on it.",
            "04": "Share of the patches made again against the largest deviation of S E over the edits, for the tolerances 0.02, 0.05, 0.1, 0.2 and 0.4 (from right to left) and with nothing made again. In use: 0.1.",
            "05": "Deviation of J from all factors new over 24 edits in a row and after the return to the start pose.",
            "06": "Stages of the state build after an edit.", "07": "Every object and the lamp moved: path traced, all factors new, this rule, and the differences.",
            "08": "Controls at the same poses: this rule, the rule of WL149, and c and a of the start pose on all patches."}
    h += [f"<figure><img src='{x}'><figcaption><b>{x}</b>. {text[x[:2]]}</figcaption></figure>" for x in figures]
    return "\n".join(h + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    run, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d, M = load(run), Pictures(run)
    n = measure(d, M)
    figures = ["01_which_factor_goes_out_of_date.png", "02_every_edit_share_made_again_and_deviation_for_both_rules.png", "03_patches_of_the_moved_object_token_change_against_error.png", "04_tolerance_share_made_again_and_deviation.png",
               "05_long_sequences_of_edits.png", "06_state_build_after_an_edit_for_both_rules.png", "07_after_an_edit_path_traced_vs_all_new_vs_this_rule_with_error_maps.png", "08_after_an_edit_controls_against_all_factors_new.png"]
    factors_chart(n, out / figures[0])
    edits_chart(d, out / figures[1])
    moved_chart(d, out / figures[2])
    tolerance_chart(n, out / figures[3])
    sequence_chart(n, out / figures[4])
    cost_chart(n, out / figures[5])
    edited_images(n, M, out / figures[6])
    control_images(n, M, out / figures[7])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    (out / "summary.json").write_text(json.dumps(dict(status="confirmatory runs of a frozen protocol; not adopted", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures, verdicts=n["verdicts"]), indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="confirmatory runs of a frozen protocol", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/ and coflo_playground/, freeze commit {a.commit}",
                    sources="results/coflo149a/final/ (not tracked); references and poses results/coflo148/final/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * SCALE:.0f} % of each scene's image mean; differences between arms +-{100 * FINE:.1f} %",
                    raw={p.name: sha(p) for p in sorted(run.iterdir()) if p.is_file()},
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    for k, v in n["verdicts"].items():
        print(k, "supported" if v["supported"] else "not supported", v["value"])
    print("package written:", out)


if __name__ == "__main__":
    main()
