"""WL149: verdicts, figures and reviewer package of the selective update of the learned Global factors.

    python report149.py --results results/coflo149/final --out evaluation/149 [--commit abc]

Reads the raw results of the confirmatory runs (untracked), applies the criteria that the worklog froze before them (section 3) and writes the figures,
numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "coflo145"))
from report146h_chain_records import STYLE, plt, print_pdf, show, table, tone            # noqa: E402

WORKLOG = "docs/worklogs/149_WORKLOG_SELECTIVE_UPDATE_OF_THE_GLOBAL_FACTORS.md"
SCENES = ("near", "sss", "area", "glass")
TOLERANCE = "0.1"
BLUE, ORANGE, GREEN, YELLOW, GREY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#b5b5b5", "#191919"
DEPENDENCIES = (("token", "everything new", INK), ("features", "own features", YELLOW), ("links_1", "links, first round", BLUE), ("links", "links, all rounds", GREEN), ("means", "means over all patches", ORANGE))
STAGES = (("relation, covers, geometry of the patches", ("link_relation", "link_update", "patch_geometry", "spatial_weights", "surfaces", "medium_operator", "dielectric_operator"), GREY),
          ("source", ("state_source",), "#d8d8d8"), ("generator: factors and E", ("state_generator",), BLUE), ("responses S", ("state_response",), YELLOW), ("coupling C", ("state_coupling",), GREEN),
          ("light through glass and mirrors", ("state_chains",), ORANGE), ("read state", ("state_assemble", "state_finalize"), "#8f8f8f"))
lamp = lambda name: name.startswith("light")


def load(run):
    read = lambda what: {s: json.loads((run / f"{what}_{s}.json").read_text()) for s in SCENES}
    d = {what: read(what) for what in ("dependency", "reuse", "sequence", "exact")}
    d["cost"] = {s: {a: [json.loads(p.read_text()) for p in sorted(run.glob(f"cost_{s}_{a}_*.json"))] for a in ("kept", "new")} for s in SCENES}
    return d


def off(a, b):
    d = (a - b).mean(-1)
    return dict(rms_pct=float(100 * np.sqrt((d ** 2).mean()) / b.mean()), mean_pct=float(100 * d.mean() / b.mean()), largest_pixel_pct=float(100 * np.abs(d).max() / b.mean()))


class Pictures:
    """Images at the edited poses of WL148 and their path-traced references."""

    def __init__(self, run):
        self.run, self.last = run, ROOT / "results/coflo148/final"
        self.lamps = {s: np.load(ROOT / f"results/coflo148a/lamps_{s}.npz") for s in SCENES}

    def reference(self, scene):
        Z = np.load(self.last / f"edit_ref_{scene}.npz")
        ref = Z["image"].astype(np.float64) if "image" in Z.files else sum(Z[k].astype(np.float64) for k in ("n0", "d1", "c1", "h"))
        return ref.reshape(256, 256, 3)

    def __call__(self, scene, arm):
        Z = np.load(self.run / f"images_{scene}.npz")
        return Z[f"{arm}_direct"].astype(np.float64) + Z[f"{arm}_state"]

    def facts(self, scene):
        Z = np.load(self.run / f"images_{scene}.npz")
        return {k: float(Z[k]) for k in ("renewed", "largest_change", "links_kept")}

    def white(self, scene, ref):
        return float(np.percentile(ref[self.lamps[scene]["edited"] == 0], 99.0 if scene == "glass" else 99.5))


def measure(d, M):
    n = {}
    objects = lambda s: [e for e in d["reuse"][s]["edits"] if not lamp(e["object"])]
    kept = lambda e, t=TOLERANCE: e["kept"][t]
    top = lambda rows: dict(median=float(np.median(rows)), max=float(np.max(rows)))
    n["selectivity"] = {s: dict(objects=top([kept(e)["renewed"] for e in objects(s)]), lamps=top([kept(e)["renewed"] for e in d["reuse"][s]["edits"] if lamp(e["object"])]), edits=len(d["reuse"][s]["edits"]),
                                objects_edits=len(objects(s)), links_kept=top([e["links_kept"] for e in objects(s)]), factor_megabytes=d["reuse"][s]["bytes"] / 1e6, patches=d["reuse"][s]["patches"]) for s in SCENES}
    n["reuse"] = {s: {t: dict(renewed=top([e["kept"][t]["renewed"] for e in objects(s)]), **{q: top([e["kept"][t][q]["flux"] for e in d["reuse"][s]["edits"]]) for q in ("SE", "J")},
                              worst_patch=float(max(e["kept"][t]["J"]["max"] for e in d["reuse"][s]["edits"]))) for t in d["reuse"][s]["edits"][0]["kept"]} for s in SCENES}
    n["explicit"] = {s: {q: dict(new=top([e["new"][f"explicit_{q}"]["flux"] for e in d["reuse"][s]["edits"]]), kept=top([kept(e)[f"explicit_{q}"]["flux"] for e in d["reuse"][s]["edits"]]),
                                 stale=top([kept(e, "stale")[f"explicit_{q}"]["flux"] for e in d["reuse"][s]["edits"]]),
                                 kept_minus_new_max=float(max(kept(e)[f"explicit_{q}"]["flux"] - e["new"][f"explicit_{q}"]["flux"] for e in d["reuse"][s]["edits"])),
                                 stale_minus_new_max=float(max(kept(e, "stale")[f"explicit_{q}"]["flux"] - e["new"][f"explicit_{q}"]["flux"] for e in d["reuse"][s]["edits"])))
                         for q in ("SE", "J")} for s in SCENES}
    n["sequence"] = {s: {w: {r: dict(J=[x[r]["J"]["flux"] for x in rows], renewed=[x[r]["renewed"] for x in rows], largest_change=max(x[r]["largest_change"] for x in rows)) for r in ("making", "last build")} | dict(
        labels=[x["label"] for x in rows]) for w, rows in d["sequence"][s]["sequences"].items()} for s in SCENES}
    n["exact"] = {s: d["exact"][s]["builds"] for s in SCENES}
    middle = lambda rows, f: float(np.median([f(e) for e in rows]))
    dep = {}
    for s in SCENES:
        rows = d["dependency"][s]["edits"]
        ob = [e for e in rows if not lamp(e["object"])]
        turned = [e for e in ob if "turn" in e["label"]]
        moved = [e for e in ob if "turn" not in e["label"]]
        dep[s] = {k: dict(edits=len(v), tokens={w: middle(v, lambda e: e[w]["median"]) for w, *_ in DEPENDENCIES} | dict(no_means=middle(v, lambda e: e["no_means"]["median"])), renewed=middle(v, lambda e: e["renewed"]),
                          directions_changed=middle(v, lambda e: e["directions_changed"]["median"]),
                          rows={a: {q: middle(v, lambda e: e["lamps"][a][q]) for q in ("median", "q90", "over_0.01", "over_0.03", "over_0.1")} for a in ("explicit", "learned", "kept_against_new", "learned_against_explicit")},
                          signs={a: middle(v, lambda e: e["signs"][a]["median"]) for a in ("explicit", "learned", "learned_against_explicit")},
                          agreement=middle(v, lambda e: e["lamps"]["agreement"])) for k, v in (("all", ob), ("moves", moved), ("turns", turned)) if v}
    n["dependency"] = dep
    cost = {}
    for s in SCENES:
        pick = lambda a, what: [[r for r in run["rows"] if r["what"] == what] for run in d["cost"][s][a]]
        got = {}
        for a in ("kept", "new"):
            edits, still = pick(a, "edit"), pick(a, "no edit")
            by_edit = np.array([[r["ms"] for r in run] for run in edits]).mean(0)                               # the runs of an arm do the same edits
            got[a] = dict(edit_ms=float(np.median(by_edit)), by_edit=by_edit.tolist(), no_edit_ms=float(np.median([run[-1]["ms"] for run in still])),
                          stages={g: float(np.median([sum(r["stages"].get(k, 0.) for k in keys) for run in edits for r in run])) for g, keys, _ in STAGES})
        diff = np.array(got["new"]["by_edit"]) - np.array(got["kept"]["by_edit"])
        got["saved_ms"], got["saved_share"] = float(np.median(diff)), float(np.median(diff / np.array(got["new"]["by_edit"])))
        got["saved_quartiles_ms"] = [float(np.percentile(diff, q)) for q in (25, 75)]
        got["renewed"] = float(np.median([r["factors"]["renewed"] / r["factors"]["patches"] for run in pick("kept", "edit") for r in run]))
        cost[s] = got
    n["cost"] = cost
    images = {}
    for s in SCENES:
        ref = M.reference(s)
        images[s] = dict({a: off(M(s, a), ref) for a in ("new", "kept", "stale", "explicit", "without")}, against_new={a: off(M(s, a), M(s, "new")) for a in ("kept", "stale", "explicit", "without")}, white=M.white(s, ref), **M.facts(s))
    n["images"] = images
    # the criteria of the worklog, section 3
    v = {}
    still = {s: [b for b in n["exact"][s] if b["same_bits"] is not None] for s in SCENES}
    v["V1"] = dict(value={s: dict(renewed=max(b["renewed"] for b in still[s]), same_bits=all(b["same_bits"] for b in still[s]), E=max(b["E"] for b in still[s])) for s in SCENES},
                   supported=all(b["renewed"] == 0 and b["E"] <= 1e-5 for s in SCENES for b in still[s]))
    v["V2"] = dict(value={s: n["selectivity"][s]["objects"] for s in SCENES}, supported=all(n["selectivity"][s]["objects"]["median"] <= .20 and n["selectivity"][s]["objects"]["max"] <= .50 for s in SCENES))
    v["V3"] = dict(value={s: {q: n["reuse"][s][TOLERANCE][q]["max"] for q in ("J", "SE")} for s in SCENES}, supported=all(n["reuse"][s][TOLERANCE]["J"]["max"] <= .002 and n["reuse"][s][TOLERANCE]["SE"]["max"] <= .015 for s in SCENES))
    v["V4"] = dict(value={s: dict(SE=n["explicit"][s]["SE"]["kept_minus_new_max"], J=n["explicit"][s]["J"]["kept_minus_new_max"], image=images[s]["kept"]["rms_pct"] - images[s]["new"]["rms_pct"]) for s in SCENES},
                   supported=all(n["explicit"][s]["SE"]["kept_minus_new_max"] <= .003 and n["explicit"][s]["J"]["kept_minus_new_max"] <= .001 and images[s]["kept"]["rms_pct"] - images[s]["new"]["rms_pct"] <= .05 for s in SCENES))
    v["V5"] = dict(value={s: {w: max(n["sequence"][s][w]["making"]["J"]) for w in ("walk", "slide")} for s in SCENES}, supported=all(max(n["sequence"][s][w]["making"]["J"]) <= .002 for s in SCENES for w in ("walk", "slide")))
    v["V6"] = dict(value={s: cost[s]["saved_share"] for s in SCENES}, supported=all(cost[s]["saved_share"] >= .10 for s in SCENES))
    n["verdicts"] = v
    return n


# -------------------------------------------------------------------------------------------------------- figures
def bare(ax, axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=axis, color="#e4e4e4", linewidth=.8)
    ax.set_axisbelow(True)


def finish(fig, out, dpi=110, **kw):
    fig.tight_layout(**kw)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def errors_chart(d, out):
    """Every edit as a mark: what the kept factors are off by, beside what the generator itself is off by."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.9), sharey=True)
    marks = ((lambda e, q: e["new"][f"explicit_{q}"]["flux"], INK, "o", "all factors new, against the explicit composition: the generator's own error"),
             (lambda e, q: e["kept"]["stale"][q]["flux"], ORANGE, "o", "no factor renewed, against all factors new"),
             (lambda e, q: e["kept"][TOLERANCE][q]["flux"], BLUE, "o", "selective update, against all factors new"))
    rng = np.random.default_rng(0)
    for ax, q, title in zip(axes, ("SE", "J"), ("learned Global contribution S E", "light J that the state is made from")):
        for i, s in enumerate(SCENES):
            for k, (f, c, m, label) in enumerate(marks):
                v = np.array([max(f(e, q), 1e-5) for e in d["reuse"][s]["edits"]])
                ax.scatter(100 * v, i + .24 * (k - 1) + rng.uniform(-.05, .05, len(v)), s=46, color=c, marker=m, edgecolors="white", linewidths=.8, label=label if i == 0 else None, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(8e-4, 12)
        ax.set_xticks((1e-3, 1e-2, 1e-1, 1, 10), ("0.001 or less", "0.01", "0.1", "1", "10"))
        ax.set_xlabel("distance of the patch fluxes, % (log scale)", color="#444444")
        ax.set_title(title, fontsize=13, loc="left")
        bare(ax)
    axes[0].set_yticks(range(len(SCENES)), SCENES, fontsize=12)
    axes[0].set_ylim(len(SCENES) - .5, -.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=11, handletextpad=.2)
    finish(fig, out, rect=(0, 0, 1, .92))


def tolerance_chart(n, out):
    """Per room: share of the patches made again against the largest deviation, one mark for each tolerance."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True, sharex=True)
    for ax, s in zip(axes, SCENES):
        r = n["reuse"][s]
        x = [100 * r[t]["renewed"]["median"] for t in r]
        for q, c, label in (("SE", BLUE, "S E"), ("J", GREEN, "J")):
            y = [100 * r[t][q]["max"] for t in r]
            ax.plot(x, y, color=c, linewidth=2, zorder=2)
            ax.scatter(x, y, s=52, color=c, edgecolors="white", linewidths=1, zorder=3)
            ax.text(x[0] + 1.5, y[0], label, color=INK, fontsize=11, va="center")
        for t, a, b in zip(r, x, [100 * r[t]["SE"]["max"] for t in r]):
            if t in ("stale", TOLERANCE, "0.02"):                           # the tolerances between lie on the line in their order
                ax.annotate("none made again" if t == "stale" else f"tolerance {t}", (a, b), textcoords="offset points", xytext=(6, 8), fontsize=9.5, color="#444444", fontweight="bold" if t == TOLERANCE else None)
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_yscale("log")
        ax.set_yticks((.01, .1, 1), ("0.01", "0.1", "1"))
        ax.set_xlabel("patches made again, %\n(median of the object edits)", color="#444444")
        bare(ax, "both")
    axes[0].set_ylabel("largest deviation from all factors new, %", color="#444444")
    finish(fig, out)


def dependency_chart(n, out):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    for ax, s in zip(axes, SCENES):
        got = n["dependency"][s]
        kinds = [k for k in ("moves", "turns") if k in got]
        top = max(100 * v for k in kinds for v in got[k]["tokens"].values())
        for j, k in enumerate(kinds):
            for i, (w, label, c) in enumerate(DEPENDENCIES):
                y = i + 6 * j
                v = 100 * got[k]["tokens"][w]
                ax.barh(y, v, .8, color=c, edgecolor="white")
                ax.text(v + .015 * top, y, f"{v:.2f}", va="center", fontsize=10, color=INK)
        ax.set_yticks([i + 6 * j for j in range(2) for i in range(5)], [f"{label}" for _ in range(2) for _, label, _ in DEPENDENCIES], fontsize=10.5)
        ax.set_ylim(10.7, -1.5)
        ax.set_xlim(0, 1.2 * top)
        ax.set_title(s, fontsize=13, loc="left", pad=12)
        for j, k in enumerate(kinds):
            ax.text(0, 6 * j - .72, "objects moved" if k == "moves" else "objects turned", fontsize=10.5, color="#444444", style="italic")
        ax.set_xlabel("change of a patch's token, %", color="#444444")
        bare(ax)
    finish(fig, out)


def rows_chart(n, out):
    """Share of the standing patches whose incident Global transport changes by more than a threshold: explicit against learned, and what is made again."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, s in zip(axes, SCENES):
        got = n["dependency"][s]["all"]
        y = 0
        ticks, names = [], []
        for t, label in (("over_0.01", "changes by more than 1 %"), ("over_0.03", "by more than 3 %"), ("over_0.1", "by more than 10 %")):
            for a, c in (("explicit", INK), ("learned", BLUE)):
                v = 100 * got["rows"][a][t]
                ax.barh(y, v, .8, color=c, edgecolor="white", label={"explicit": "explicit composition (physics)", "learned": "learned, all factors new"}[a] if t == "over_0.01" else None)
                ax.text(v + .4, y, f"{v:.1f}", va="center", fontsize=10, color=INK)
                y += 1
            ticks.append(y - 1.5)
            names.append(label)
            y += .7
        v = 100 * got["renewed"]
        ax.barh(y, v, .8, color=ORANGE, edgecolor="white", label="factors made again (of all patches)")
        ax.text(v + .4, y, f"{v:.1f}", va="center", fontsize=10, color=INK)
        ax.set_yticks([*ticks, y], [*names, "made again"], fontsize=10.5)
        ax.set_ylim(y + .8, -.8)
        ax.set_xlim(0, 32)
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_xlabel("share of the patches, %", color="#444444")
        bare(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .92))


def sequence_chart(n, out):
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.6), sharex=True)
    for j, s in enumerate(SCENES):
        for i, (w, title) in enumerate((("walk", "random walk"), ("slide", "slide, 2 cm a step"))):
            ax, r = axes[i, j], n["sequence"][s][w]
            for rule, c, label in (("last build", ORANGE, "compared with the build before"), ("making", BLUE, "compared with the making (as shipped)")):
                y = 100 * np.array(r[rule]["J"])
                ax.plot(range(1, len(y)), y[:-1], color=c, linewidth=2, label=label)
                ax.scatter([len(y) + 1], y[-1:], color=c, s=46, edgecolors="white", zorder=3)
            ax.axhline(.2, color="#8f8f8f", linewidth=1, linestyle=(0, (4, 3)))
            ax.set_ylim(0, .215 if max(max(r[k]["J"]) for k in ("making", "last build")) < .002 else None)
            ax.set_title(f"{s}: {title}", fontsize=12, loc="left")
            bare(ax, "y")
            if i:
                ax.set_xlabel("edit; the mark at the end: back at the start pose", color="#444444")
    for ax in axes[:, 0]:
        ax.set_ylabel("deviation of J, %", color="#444444")
    axes[0, 0].text(1, .203, "bound of V5", fontsize=9.5, color="#666666")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .94))


def cost_chart(n, out):
    fig, ax = plt.subplots(figsize=(13, 5.4))
    top = max(sum(n["cost"][s]["new"]["stages"].values()) for s in SCENES)
    ticks, names = [], []
    for i, s in enumerate(SCENES):
        for j, (a, label) in enumerate((("new", "all factors new"), ("kept", "selective update"))):
            y, x = 2.6 * i + j, 0.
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
    finish(fig, out, rect=(0, 0, 1, .89))


SCALE = .03                                         # of the reference's image mean: the one scale of all error maps
FINE = .003


def edited_images(n, M, out):
    fig, ax = plt.subplots(len(SCENES), 6, figsize=(31, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, new, kept, r = M.reference(s), M(s, "new"), M(s, "kept"), n["images"][s]
        tm, e, f = tone(r["white"]), SCALE * ref.mean(), FINE * ref.mean()
        show(ax[i, 0], tm(ref), f"{s} after the edit: path traced")
        show(ax[i, 1], tm(new), "all factors made again")
        show(ax[i, 2], tm(kept), f"selective update: {100 * r['renewed']:.0f} % of the patches made again")
        for j, a in enumerate(("new", "kept")):
            img = new if a == "new" else kept
            show(ax[i, 3 + j], (img - ref).mean(-1), f"{'all new' if a == 'new' else 'selective'} - path traced (+-{e:.3g})\nrms {r[a]['rms_pct']:.3f} %, mean {r[a]['mean_pct']:+.3f} %", cmap="RdBu_r", vmin=-e, vmax=e)
        q = r["against_new"]["kept"]
        show(ax[i, 5], (kept - new).mean(-1), f"selective - all new, ten times finer (+-{f:.3g})\nrms {q['rms_pct']:.4f} %, largest pixel {q['largest_pixel_pct']:.3f} %", cmap="RdBu_r", vmin=-f, vmax=f)
    fig.suptitle(f"Every object and the lamp of the scene moved at once. Error maps: mean over RGB, red = too bright, +-{100 * SCALE:.0f} % of the image mean (last column +-{100 * FINE:.1f} %)", fontsize=15, y=.995)
    finish(fig, out, dpi=58, rect=(0, 0, 1, .985))


def control_images(n, M, out):
    fig, ax = plt.subplots(len(SCENES), 5, figsize=(26, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, new, r = M.reference(s), M(s, "new"), n["images"][s]
        f, e = FINE * ref.mean(), SCALE * ref.mean()
        show(ax[i, 0], tone(r["white"])(new), f"{s}: all factors made again")
        for j, (a, title) in enumerate((("kept", "selective update"), ("stale", "no factor made again"), ("explicit", "explicit orders in place of the generator"))):
            q = r["against_new"][a]
            show(ax[i, 1 + j], (M(s, a) - new).mean(-1), f"{title} - all new (+-{f:.3g})\nrms {q['rms_pct']:.4f} %, largest pixel {q['largest_pixel_pct']:.3f} %", cmap="RdBu_r", vmin=-f, vmax=f)
        q = r["against_new"]["without"]
        show(ax[i, 4], (M(s, "without") - new).mean(-1), f"without the Global state - all new (+-{e:.3g})\nrms {q['rms_pct']:.2f} %, mean {q['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Differences to the image with all factors made again at the edited pose, mean over RGB: +-{100 * FINE:.1f} % of the image mean, last column +-{100 * SCALE:.0f} %", fontsize=15, y=.995)
    finish(fig, out, dpi=58, rect=(0, 0, 1, .985))


# -------------------------------------------------------------------------------------------------------- page
QUESTIONS = {
    "V1": ("Exact reuse where the relation has not changed", lambda v: f"made again {v['renewed']}, same bits {'yes' if v['same_bits'] else 'no'}, E off by {v['E']:.1e}"),
    "V2": ("The update is selective: median at most 20 %, never above 50 % of the patches", lambda v: f"median {100 * v['median']:.1f} %, largest {100 * v['max']:.1f} %"),
    "V3": ("What is kept is right: J at most 0.2 %, S E at most 1.5 % from all factors new", lambda v: f"J {100 * v['J']:.3f} %, S E {100 * v['SE']:.2f} %"),
    "V4": ("Fidelity is kept: distance to the explicit composition at most 0.3 (S E) and 0.1 points (J) larger, image rms at most 0.05 points",
           lambda v: f"S E {100 * v['SE']:+.2f}, J {100 * v['J']:+.3f}, image {v['image']:+.4f} points"),
    "V5": ("Nothing adds up over 24 edits: J at most 0.2 %", lambda v: f"walk {100 * v['walk']:.3f} %, slide {100 * v['slide']:.3f} %"),
    "V6": ("It saves at least 10 % of a build", lambda v: f"{100 * v:.1f} %"),
}


def page(n, figures, commit):
    pct = lambda v, k=1: f"{100 * v:.{k}f}"
    verdicts = table(["", *SCENES, "frozen criterion met"], [[f"<b>{k}</b> {q}", *(f(n["verdicts"][k]["value"][s]) for s in SCENES), "<b>yes</b>" if n["verdicts"][k]["supported"] else "<b>no</b>"] for k, (q, f) in QUESTIONS.items()])
    reuse = table(["Tolerance", *(f"{s}: made again (%) | J | S E (largest deviation, %)" for s in SCENES)],
                  [["none made again" if t == "stale" else t, *(f"{pct(n['reuse'][s][t]['renewed']['median'])} | {pct(n['reuse'][s][t]['J']['max'], 3)} | {pct(n['reuse'][s][t]['SE']['max'], 2)}" for s in SCENES)] for t in n["reuse"]["near"]])
    explicit = table(["Distance to the explicit composition, median / largest over the edits (%)", *SCENES],
                     [[f"{label}, {q}", *(f"{pct(n['explicit'][s][k][a]['median'], 2)} / {pct(n['explicit'][s][k][a]['max'], 2)}" for s in SCENES)] for k, q in (("SE", "S E"), ("J", "J")) for a, label in (("new", "all factors new"), ("kept", "selective update"), ("stale", "none made again"))])
    dep = []
    for s in SCENES:
        for k, r in n["dependency"][s].items():
            if k != "all":
                dep.append([f"{s}, objects {'moved' if k == 'moves' else 'turned'} ({r['edits']})", *(pct(r["tokens"][w], 2) for w, *_ in DEPENDENCIES), pct(r["tokens"]["no_means"], 2), pct(r["renewed"]),
                            pct(r["rows"]["explicit"]["median"], 2), pct(r["rows"]["learned"]["median"], 2), pct(r["rows"]["kept_against_new"]["median"], 2), pct(r["rows"]["learned_against_explicit"]["median"], 1), f"{r['agreement']:.2f}"])
    dep = table(["Medians over the standing patches, then over the edits", *(f"token (%): {label}" for _, label, _ in DEPENDENCIES), "all new but the means", "made again (%)", "row of the operator changes (%): explicit", "learned", "selective update off by (%)",
                 "generator off from explicit by (%)", "rank agreement token / physics"], dep)
    cost = table(["State build after an edit (ms)", *SCENES], [
        ["all factors new", *(f"{n['cost'][s]['new']['edit_ms']:.1f}" for s in SCENES)], ["selective update", *(f"{n['cost'][s]['kept']['edit_ms']:.1f}" for s in SCENES)],
        ["saved: median (quartiles)", *(f"{n['cost'][s]['saved_ms']:.1f} ({n['cost'][s]['saved_quartiles_ms'][0]:.1f} to {n['cost'][s]['saved_quartiles_ms'][1]:.1f})" for s in SCENES)],
        ["stage 'generator': new / selective", *(f"{n['cost'][s]['new']['stages']['generator: factors and E']:.1f} / {n['cost'][s]['kept']['stages']['generator: factors and E']:.1f}" for s in SCENES)],
        ["without an edit: new / kept", *(f"{n['cost'][s]['new']['no_edit_ms']:.1f} / {n['cost'][s]['kept']['no_edit_ms']:.1f}" for s in SCENES)],
        ["kept factors on the device (MB)", *(f"{n['selectivity'][s]['factor_megabytes']:.0f}" for s in SCENES)]])
    images = table(["Image after the edit of WL148", *SCENES], [[label, *(f"{n['images'][s][a]['rms_pct']:.3f} / {n['images'][s][a]['mean_pct']:+.3f}" for s in SCENES)] for a, label in (
        ("new", "all factors new, against path tracing: rms / mean (%)"), ("kept", "selective update"), ("stale", "none made again"), ("explicit", "explicit orders in place of the generator"), ("without", "without the Global state"))] + [
        ["selective update against all new: rms / largest pixel (%)", *(f"{n['images'][s]['against_new']['kept']['rms_pct']:.4f} / {n['images'][s]['against_new']['kept']['largest_pixel_pct']:.3f}" for s in SCENES)],
        ["patches made again (%)", *(pct(n["images"][s]["renewed"]) for s in SCENES)]])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL149: selective update of the learned Global factors</title>", STYLE, "</head><body>",
         "<h1>WL149: after a geometry edit, keeping the learned Global factors that still hold</h1>",
         "<p><b>Status.</b> Confirmatory runs on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>); questions, criteria, seeds and scripts were frozen before them "
         f"(<code>{WORKLOG}</code>, sections 1 to 4{'' if commit is None else f'; commit {commit}'}). Not adopted; the decision is the owner's.</p>",
         "<p><b>The question.</b> After a geometry edit, can the valid factors of the learned transport representation be kept while only the needed ones are renewed? The factors of a patch (c, Q, P, a) are functions of its token and its pose. After an edit the "
         "tokens of all patches are computed anew, which costs little; the factors are made again where the patch has moved or its token is more than 10 % away from the one they were made from, and kept elsewhere. The incident Global state E is put together from "
         "kept and new factors at every build. Nothing of the generator or of the composition is changed.</p>",
         "<h2>Frozen questions</h2>", verdicts, "<p>V7, what makes factors invalid and whether the physics asks for it, was measured without a criterion: figures 03 and 04.</p>",
         "<h2>Factor reuse: how much, and what it is off by</h2>", reuse,
         f"<p>{n['selectivity']['near']['edits']} random edits per room, each from the start pose: moves of 2 to 50 cm, turns of 5 to 90 degrees, lamps too. Shares: median over the edits of objects; deviations: the largest over all edits. "
         "J is the light that all states together send to every address, S E the learned Global contribution by itself; distances of the patch fluxes.</p>", explicit,
         "<h2>What makes a factor invalid</h2>", dep,
         "<p>The token recursion was run with some inputs of the start pose and the others of the edited pose. 'Rows of the operator': the transport from a source state to the incident Global state of a patch, seen through five source states that the "
         "scene's lamps would give from other places and that stay the same through the edit, so that the operator alone changes.</p>",
         "<h2>What it saves</h2>", cost, "<h2>Images</h2>", images, "<p>256 x 256, 64 camera samples, draft state. The edit moves every object and the lamp of the room at once; poses and references are those of WL148.</p>"]
    text = {"01": "Every mark is one edit. Blue: what the selective update is off by. Orange: what the factors of the start pose would be off by. Black: what the generator is off by from the explicit composition of the same orders with all its factors new.",
            "02": "Share of the patches whose factors are made again against the largest deviation over the edits, for the tolerances 0.02, 0.05, 0.1, 0.2 and 0.4 (from right to left) and with nothing made again. The tolerance in use is 0.1.",
            "03": "Change of a standing patch's token (median over the patches, then over the edits) with all inputs new, and with only one kind of input new.",
            "04": "Share of the standing patches whose incident Global transport changes by more than 1, 3 and 10 %, for the explicit composition and for the generator, and share of the patches whose factors are made again.",
            "05": "Deviation of J from all factors new over 24 edits in a row and after the return to the start pose, for the rule in use and for a rule that compares with the build before.",
            "06": "Stages of the state build after an edit with all factors new and with the selective update.",
            "07": "Every object and the lamp moved: path traced, all factors new, selective update, and the differences.",
            "08": "Controls at the same poses: selective update, no factor made again, explicit orders in place of the generator, no Global state."}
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
    figures = ["01_error_of_the_selective_update_beside_the_error_of_the_generator.png", "02_tolerance_share_made_again_and_deviation.png", "03_what_changes_the_tokens.png", "04_physically_changed_transport_and_renewed_factors.png",
               "05_long_sequences_of_edits.png", "06_state_build_all_factors_new_vs_selective_update.png", "07_after_an_edit_path_traced_vs_all_new_vs_selective_with_error_maps.png", "08_after_an_edit_controls_against_all_factors_new.png"]
    errors_chart(d, out / figures[0])
    tolerance_chart(n, out / figures[1])
    dependency_chart(n, out / figures[2])
    rows_chart(n, out / figures[3])
    sequence_chart(n, out / figures[4])
    cost_chart(n, out / figures[5])
    edited_images(n, M, out / figures[6])
    control_images(n, M, out / figures[7])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="confirmatory runs of a frozen protocol; not adopted", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures, verdicts=n["verdicts"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="confirmatory runs of a frozen protocol", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/ and coflo_playground/, freeze commit {a.commit}",
                    sources="results/coflo149/final/ (not tracked); references and poses results/coflo148/final/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * SCALE:.0f} % of each scene's image mean; differences between arms +-{100 * FINE:.1f} %",
                    raw={p.name: sha(p) for p in sorted(run.iterdir()) if p.is_file()},
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    for k, v in n["verdicts"].items():
        print(k, "supported" if v["supported"] else "not supported", v["value"])
    print("package written:", out)


if __name__ == "__main__":
    main()
