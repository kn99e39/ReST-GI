"""WL149B: figures and reviewer package of what an edit leaves of a state build.

    python report149b.py --results results/coflo149b/final --out evaluation/149B [--commit abc]

Reads the raw results (untracked) and writes the figures, numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "coflo149"))
from report149 import BLUE, GREEN, GREY, INK, ORANGE, SCENES, STYLE, YELLOW, bare, finish, lamp, plt, print_pdf, show, table, tone      # noqa: E402

WORKLOG = "docs/worklogs/149B_WORKLOG_WHAT_OF_A_STATE_AN_EDIT_LEAVES_AS_IT_IS.md"
QUANTITIES = (("s", "s: light of the source"), ("q", "q: its first response"), ("E1", "E1: q through the links"), ("c", "c: light through chains"), ("E", "E: learned"), ("I", "I = E1 + c + E"), ("G", "G: all that is sent"), ("J", "J: G through the links"), ("R", "R: what the camera reads"))
CLASSES = (("1e-05", "the same (within 1e-5)", "#0b3c78"), ("0.001", "within 0.1 %", BLUE), ("0.01", "within 1 %", "#8fbcf0"), ("0.03", "within 3 %", "#f7c59f"), (None, "more than 3 %", ORANGE))
FINE = .01                                          # error maps: of the image mean
TIGHT = "0.01"                                      # the tolerance of the bound in M4

# step of cost.py: (name on the page, group, share of its work that an exact update has left, the same with the tolerance), from an edit's row of parts.py
one, none = (lambda r: 1.), (lambda r: 0.)
outside = lambda r, n: 1 - r["change"][n]["within"][TIGHT] if n in r["change"] else 0.
border = lambda r, n: r.get("boundary", {}).get(n, {}).get(TIGHT, 0.)
new_links = lambda r: min(1., r["inputs"]["entries"]["changed"] + r["inputs"]["entries"]["lost"])
stale_links = lambda r: min(1., new_links(r) + r["inputs"]["entries"]["changed_sender"])
moved_light = lambda r: 1 - r["inputs"]["patches"]["source"]
new_paths = lambda r: 0. if r["inputs"]["chains"] is None else 1 - r["inputs"]["chains"]["same"]
STEPS = {
    "relation": ("links brought up to date (already the changed part alone)", "relation", one, one), "geometry": ("form factors of the links", "relation", new_links, new_links),
    "tokens and factors": ("tokens of all patches, factors where needed (already selective)", "learned", one, one), "E": ("E from the factors", "learned", one, one),
    "source": ("light at the source points, s", "source", moved_light, moved_light), "q": ("q = S s", "responses", moved_light, moved_light), "q.domain": ("q on media and glass", "responses", moved_light, moved_light),
    "C q.tables": ("tables of the coupling", "coupling", one, one), "C q": ("E1: before and after the entries", "coupling", lambda r: 1 - r["inputs"]["patches"]["E1"], lambda r: 1 - r["inputs"]["patches"]["E1"]), "C q.entries": ("E1: the entries", "coupling", stale_links, stale_links),
    "chains: paths": ("chains: paths", "chains", new_paths, new_paths), "chains: maps": ("chains: maps and records", "chains", new_paths, new_paths), "chains: c": ("chains: c", "chains", new_paths, new_paths),
    "G": ("G = q + S I", "responses", one, lambda r: r["tolerance"][TIGHT]["patches"]), "G.domain": ("G on media and glass", "responses", one, lambda r: border(r, "I")),
    "C G.tables": ("tables of the coupling, second", "coupling", one, one), "C G": ("J: before and after the entries", "coupling", one, lambda r: r["tolerance"][TIGHT]["entries"]), "C G.entries": ("J: the entries", "coupling", one, lambda r: r["tolerance"][TIGHT]["entries"]),
    "R": ("R: response and joins", "read state", one, lambda r: outside(r, "J")), "R.domain": ("R on media and glass", "read state", one, lambda r: border(r, "J"))}
GROUPS = (("relation", GREY), ("source", "#d8d8d8"), ("learned", BLUE), ("responses", YELLOW), ("coupling", GREEN), ("chains", ORANGE), ("read state", "#8f8f8f"), ("rest", "#efefef"))


def measure(run):
    load = lambda what: {s: json.loads((run / f"{what}_{s}.json").read_text()) for s in SCENES}
    parts, cost = load("parts"), load("cost")
    top = lambda v: dict(median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))
    n = dict(rooms={s: {k: parts[s][k] for k in ("patches", "lobed", "full", "entries")} for s in SCENES}, inputs={}, change={}, tolerance={}, cost={})
    for s in SCENES:
        rows = parts[s]["edits"]
        kinds = dict(objects=[r for r in rows if not lamp(r["object"])], lamps=[r for r in rows if lamp(r["object"])])
        n["rooms"][s].update(objects=len(kinds["objects"]), lamps=len(kinds["lamps"]))
        n["inputs"][s], n["change"][s], n["tolerance"][s] = {}, {}, {}
        for k, some in kinds.items():
            if not some:
                n["inputs"][s][k] = n["change"][s][k] = n["tolerance"][s][k] = {}
                continue
            f = {"light at the source points (patches)": lambda r: r["inputs"]["patches"]["source"], "link entries": lambda r: 1 - r["inputs"]["entries"]["changed"],
                 "link entries, sender's q too": lambda r: max(0., 1 - r["inputs"]["entries"]["changed"] - r["inputs"]["entries"]["changed_sender"]), "all that a patch receives by E1 (patches)": lambda r: r["inputs"]["patches"]["E1"]}
            if some[0]["inputs"]["chains"] is not None:
                f["start points of the chains"] = lambda r: r["inputs"]["chains"]["same"]
            n["inputs"][s][k] = {name: top([g(r) for r in some]) for name, g in f.items()}
            n["change"][s][k] = {q: dict(within={b: float(np.mean([r["change"][q]["within"][b] for r in some])) for b, *_ in CLASSES if b}, light_within={b: float(np.mean([r["change"][q]["light_within"][b] for r in some])) for b, *_ in CLASSES if b},
                                         median=top([r["change"][q]["median"] for r in some])) for q, _ in QUANTITIES if q in some[0]["change"]}
            n["tolerance"][s][k] = {t: dict(patches=top([r["tolerance"][t]["patches"] for r in some]), entries=top([r["tolerance"][t]["entries"] for r in some]), J=top([r["tolerance"][t]["J"]["all"] for r in some]),
                                            R=top([r["tolerance"][t]["R"]["all"] for r in some]), worst=top([r["tolerance"][t]["R"]["worst"] for r in some])) for t in some[0]["tolerance"]}
        steps = {}
        med = lambda f: float(np.median([f(r) for r in cost[s]["rows"]]))
        for key, (label, group, exact, tight) in STEPS.items():
            if any(key in r["steps"] for r in cost[s]["rows"]):
                ms = med(lambda r: r["steps"].get(key, 0.))
                a, b = (float(np.median([min(1., f(r)) for r in kinds["objects"]])) for f in (exact, tight))
                fixed = min(ms, cost[s]["fixed"].get(key, 0.))
                steps[key] = dict(label=label, group=group, ms=ms, fixed_ms=fixed, left_exact=a, left_tolerance=b, ms_exact=fixed + (ms - fixed) * a, ms_tolerance=fixed + (ms - fixed) * b)
        rest = med(lambda r: r["rest"])
        whole = {w: sum(x[w] for x in steps.values()) + rest for w in ("ms", "ms_exact", "ms_tolerance")}
        n["cost"][s] = dict(steps=steps, rest=rest, plain_ms=float(np.median(cost[s]["plain_ms"])), awaited_ms=med(lambda r: r["ms"]), sum=whole)
    return n


# -------------------------------------------------------------------------------------------------------- figures
def inputs_chart(n, out):
    names = ["light at the source points (patches)", "start points of the chains", "link entries", "link entries, sender's q too", "all that a patch receives by E1 (patches)"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.1), sharey=True, sharex=True)
    for ax, s in zip(axes, SCENES):
        got = n["inputs"][s]["objects"]
        for i, k in enumerate(names):
            if k in got:
                m, a, b = (100 * got[k][q] for q in ("median", "min", "max"))
                ax.barh(i, m, .7, color=BLUE, edgecolor="white")
                ax.plot([a, b], [i, i], color=INK, linewidth=1.6, solid_capstyle="round")
                ax.text(max(b, m) + 2, i, f"{m:.0f} %", va="center", fontsize=11, color=INK)
            else:
                ax.text(2, i, "no chains here", va="center", fontsize=10, color="#666666")
        ax.set_yticks(range(len(names)), names, fontsize=11)
        ax.set_ylim(len(names) - .5, -.5)
        ax.set_xlim(0, 118)
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_xlabel("same inputs, bit for bit, %", color="#444444")
        bare(ax)
    finish(fig, out)


def change_chart(n, out):
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), sharey=True, sharex=True)
    for ax, s in zip(axes, SCENES):
        got = n["change"][s]["objects"]
        for i, (q, _) in enumerate(QUANTITIES):
            if q not in got:
                ax.text(2, i, "none here", va="center", fontsize=10, color="#666666")
                continue
            last = 0.
            for b, label, c in CLASSES:
                v = 100 * got[q]["within"][b] if b else 100.
                ax.barh(i, v - last, .74, left=last, color=c, edgecolor="white", linewidth=1, label=label if i == 0 else None)
                if v - last > 9:
                    ax.text((v + last) / 2, i, f"{v - last:.0f}", ha="center", va="center", fontsize=9.5, color="white" if c in ("#0b3c78", BLUE, ORANGE) else INK)
                last = v
        ax.set_yticks(range(len(QUANTITIES)), [label for _, label in QUANTITIES], fontsize=11)
        ax.set_ylim(len(QUANTITIES) - .5, -.5)
        ax.set_xlim(0, 100)
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_xlabel("share of the patches, %", color="#444444")
        bare(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .92))


def tolerance_chart(n, out):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=True, sharex=True)
    for ax, s in zip(axes, SCENES):
        got = n["tolerance"][s]["objects"]
        for key, c, label in (("patches", BLUE, "patches that send anew"), ("entries", GREEN, "link entries to work on")):
            x, y = [100 * v[key]["median"] for v in got.values()], [100 * v["R"]["max"] for v in got.values()]
            ax.plot(x, y, color=c, linewidth=2, zorder=2, label=label)
            ax.scatter(x, y, s=50, color=c, edgecolors="white", linewidths=1, zorder=3)
        for t, (dx, dy, side) in {"0.001": (-7, -13, "right"), "0.01": (-8, -4, "right"), "0.1": (-8, 3, "right")}.items():         # the others lie between them in their order
            ax.annotate(f"{100 * float(t):g} %", (100 * got[t]["patches"]["median"], 100 * got[t]["R"]["max"]), textcoords="offset points", xytext=(dx, dy), ha=side, fontsize=9.5, color="#444444")
        ax.set_yscale("log")
        ax.set_yticks((.001, .01, .1, 1), ("0.001", "0.01", "0.1", "1"))
        ax.minorticks_off()
        ax.set_xlim(-14, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.set_title(s, fontsize=13, loc="left")
        ax.set_xlabel("share still to be computed, %\n(median of the object edits)", color="#444444")
        bare(ax, "both")
    axes[0].set_ylabel("largest deviation of R, % (L2)", color="#444444")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=11)
    finish(fig, out, rect=(0, 0, 1, .92))


def cost_chart(n, out):
    fig, ax = plt.subplots(figsize=(14, 7))
    top, ticks, names = max(n["cost"][s]["sum"]["ms"] for s in SCENES), [], []
    for i, s in enumerate(SCENES):
        c = n["cost"][s]
        for j, (key, label) in enumerate((("ms", "as it is"), ("ms_exact", "changed inputs alone, exact"), ("ms_tolerance", "with a tolerance of 1 %"))):
            y, x = 3.7 * i + j, 0.
            for g, colour in GROUPS:
                v = c["rest"] if g == "rest" else sum(z[key] for z in c["steps"].values() if z["group"] == g)
                ax.barh(y, v, .84, left=x, color=colour, edgecolor="white", linewidth=1.2, label=g if i == j == 0 else None)
                if v > .025 * top:
                    ax.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color="white" if colour == BLUE else INK)
                x += v
            ax.text(x + .01 * top, y, f"{x:.1f} ms", va="center", fontsize=11, color=INK)
            ticks.append(y)
            names.append(f"{s}: {label}")
    ax.set_yticks(ticks, names, fontsize=11)
    ax.set_ylim(max(ticks) + .7, -.7)
    ax.set_xlim(0, 1.12 * top)
    ax.set_xlabel("ms, every step awaited by itself; the lower two bars of a room are bounds: cost times the share of the work that is left", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=8, frameon=False, fontsize=10.5)
    finish(fig, out, rect=(0, 0, 1, .94))


def pictures(run, n, out):
    chosen = dict(near="boxA", sss="boxA", area="object", glass="object")
    fig, ax = plt.subplots(len(SCENES), 6, figsize=(31, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        Z, name = np.load(run / f"images_{s}.npz"), chosen[s]
        img = lambda what: Z[f"{what}_direct"].astype(np.float64) + Z[f"{what}_state"]
        new, mean = img(f"{name}|new"), img(f"{name}|new").mean()
        tm, f = tone(np.percentile(new, 99.0 if s == "glass" else 99.5)), FINE * mean
        show(ax[i, 0], tm(img("before")), f"{s}: before the edit")
        show(ax[i, 1], tm(new), f"{Z[f'facts:{name}|label']}: composed in full")
        for j, (t, title) in enumerate((("0.01", "G kept within 1 %"), ("0.03", "within 3 %"), ("0.1", "within 10 %"), ("stale", "nothing sent anew"))):
            share, rms, largest = Z[f"facts:{name}|{t}"]
            show(ax[i, 2 + j], (img(f"{name}|{t}") - new).mean(-1), f"{title}: {100 * share:.0f} % of the patches anew\noff (+-{f:.3g}) rms {rms:.3f} %, largest pixel {largest:.2f} %", cmap="RdBu_r", vmin=-f, vmax=f)
    fig.suptitle(f"One edit a room. Differences to the state composed in full, mean over RGB, red = too bright, +-{100 * FINE:.0f} % of the image mean", fontsize=15, y=.995)
    finish(fig, out, dpi=58, rect=(0, 0, 1, .985))


def image_table(run):
    rows = []
    for s in SCENES:
        Z = np.load(run / f"images_{s}.npz")
        for name in Z["objects"]:
            f = {t: Z[f"facts:{name}|{t}"] for t in ("0.01", "0.03", "0.1", "stale")}
            rows.append(dict(scene=s, edit=str(Z[f"facts:{name}|label"]), **{t: dict(patches=float(v[0]), rms_pct=float(v[1]), largest_pixel_pct=float(v[2])) for t, v in f.items()}))
    return rows


# -------------------------------------------------------------------------------------------------------- page
def page(n, figures, commit):
    pct = lambda v, k=0: f"{100 * v:.{k}f}"
    span = lambda v, k=0: f"{pct(v['median'], k)} ({pct(v['min'], k)} to {pct(v['max'], k)})"
    keys = list(dict.fromkeys(k for s in SCENES for k in n["inputs"][s]["objects"]))
    inputs = "".join(table([f"Same inputs, %, edits of {kind}: median (smallest to largest)", *SCENES], [[k, *(span(n["inputs"][s][kind][k]) if k in n["inputs"][s][kind] else "-" for s in SCENES)] for k in keys]) for kind in ("objects", "lamps"))
    change = table(["Patches within 1e-5 / 0.1 / 1 / 3 %, edits of objects (means, %)", *SCENES], [[label, *("-" if q not in n["change"][s]["objects"] else " / ".join(pct(n["change"][s]["objects"][q]["within"][b]) for b in ("1e-05", "0.001", "0.01", "0.03")) for s in SCENES)] for q, label in QUANTITIES])
    tolerance = table(["G kept where it changes by no more than", *(f"{s}: patches anew | entries | R off by (largest)" for s in SCENES)],
                      [[f"{100 * float(t):g} %", *(f"{pct(n['tolerance'][s]['objects'][t]['patches']['median'])} | {pct(n['tolerance'][s]['objects'][t]['entries']['median'])} | {pct(n['tolerance'][s]['objects'][t]['R']['max'], 3)}" for s in SCENES)] for t in n["tolerance"]["near"]["objects"]])
    steps = [k for k in STEPS if any(k in n["cost"][s]["steps"] for s in SCENES)]
    cell = lambda s, k: "-" if k not in n["cost"][s]["steps"] else "{ms:.2f} | {:.0f} | {:.0f}".format(100 * n["cost"][s]["steps"][k]["left_exact"], 100 * n["cost"][s]["steps"][k]["left_tolerance"], ms=n["cost"][s]["steps"][k]["ms"])
    cost = table(["Step", *(f"{s}: ms | work left, exact % | at 1 % tolerance" for s in SCENES)], [[STEPS[k][0], *(cell(s, k) for s in SCENES)] for k in steps] + [["rest", *(f"{n['cost'][s]['rest']:.2f}" for s in SCENES)]] + [
        ["<b>all steps (ms): as it is / exact bound / bound at 1 %</b>", *("<b>{ms:.1f} / {ms_exact:.1f} / {ms_tolerance:.1f}</b>".format(**n["cost"][s]["sum"]) for s in SCENES)], ["the build itself, not awaited step by step", *(f"{n['cost'][s]['plain_ms']:.1f}" for s in SCENES)]])
    cost += "<p>Recording the kernel in Python, which does not depend on the work and stays in the bounds: " + "; ".join(f"{s}: " + ", ".join(f"{STEPS[k][0]} {v['fixed_ms']:.1f} ms" for k, v in n["cost"][s]["steps"].items() if v["fixed_ms"]) for s in SCENES) + ".</p>"
    images = table(["Edit", "G kept within 1 %: patches anew | rms | largest pixel (%)", "within 3 %", "within 10 %", "nothing sent anew"],
                   [[f"{r['scene']}: {r['edit']}", *("{:.0f} | {:.3f} | {:.2f}".format(100 * r[t]["patches"], r[t]["rms_pct"], r[t]["largest_pixel_pct"]) for t in ("0.01", "0.03", "0.1", "stale"))] for r in n["images"]])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL149B: what of a state an edit leaves as it is</title>", STYLE, "</head><body>", "<h1>WL149B: what of a state build an edit leaves as it is, and what keeping it could save</h1>",
         f"<p><b>Status.</b> Measurement on the local RTX 5080 with the canonical code (<code>coflo/</code>), nothing in it changed. The questions and scripts were frozen before the runs (<code>{WORKLOG}</code>, sections 1 to 3{'' if commit is None else f'; commit {commit}'}). "
         "Outcome: MEASURED; no criterion was set. A bound on a saving is not a saving.</p>",
         "<p><b>The question.</b> The learned factors of most patches survive an edit (WL149, WL149A), and so do most links (WL148). The state that is composed from them is still computed anew, all of it. How much of it changes, and what does the unchanged part cost?</p>",
         "<h2>Inputs that are the same</h2>", inputs, "<h2>How much every quantity changes</h2>", change, "<h2>Keeping what changes little</h2>", tolerance,
         "<p>Patches whose outgoing light G has changed by no more than the tolerance send what they sent before. The change is read off the full recomposition, so this is the best that a choice of patches can do. Deviation of the read state R: relative L2 over all patches, the largest of the edits.</p>",
         "<h2>What the steps cost, and the bound</h2>", cost, "<h2>Images</h2>", images, "<p>256 x 256, 64 camera samples, draft state; against the state composed in full at the same pose.</p>"]
    text = {"01": "Share of the work of a step that has the same inputs after the edit of an object as before, bit for bit. Bars: median of the edits, lines: smallest to largest.", "02": "Relative change of every quantity on every patch after the edit of an object; means over the edits.",
            "03": "What a tolerance leaves to be computed, and what the read state is off by, for the tolerances 0.1, 0.3, 1, 3 and 10 % on G.", "04": "Cost of the steps of a build after an edit, and what would be left of them if only the changed part were computed: exactly, and with 1 % tolerance on G.",
            "05": "One edit a room: before, composed in full, and what images are off by if patches whose light has changed little, or none at all, send anew."}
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
    n = measure(run)
    n["images"] = image_table(run)
    figures = ["01_same_inputs_after_an_edit_of_an_object.png", "02_change_of_every_quantity_patch_by_patch.png", "03_tolerance_work_left_and_deviation_of_the_read_state.png", "04_cost_of_the_steps_and_bounds_of_a_selective_recomposition.png",
               "05_images_with_light_kept_within_a_tolerance_against_full_recomposition.png"]
    inputs_chart(n, out / figures[0])
    change_chart(n, out / figures[1])
    tolerance_chart(n, out / figures[2])
    cost_chart(n, out / figures[3])
    pictures(run, n, out / figures[4])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    (out / "summary.json").write_text(json.dumps(dict(status="MEASURED", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures, bounds_ms={s: n["cost"][s]["sum"] for s in SCENES}, build_ms={s: n["cost"][s]["plain_ms"] for s in SCENES}), indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="measurement, frozen questions, no criterion", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/ and coflo_playground/, freeze commit {a.commit}", sources="results/coflo149b/final/ (not tracked)",
                    error_scale=f"differences to the full recomposition, mean over RGB, +-{100 * FINE:.0f} % of each image's mean", raw={p.name: sha(p) for p in sorted(run.iterdir()) if p.is_file()},
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    for s in SCENES:
        print(s, n["cost"][s]["sum"], "build", n["cost"][s]["plain_ms"])
    print("package written:", out)


if __name__ == "__main__":
    main()
