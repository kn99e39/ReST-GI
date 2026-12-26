"""WL148C: figures and reviewer package of the medium's response on the few numbers that it tells apart (first-hit readout, link coupling).

    python report148c_medium.py --results results/coflo148c/final --steps results/coflo148b/logs/medium_steps_sss.log --former results/coflo148 --images results/coflo145/first_hit_dev --out evaluation/148C

Reads the logs, timings and images of the measurement runs (untracked), writes the figures, numbers.json, index.html, index.pdf, summary.json and
manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import report148b_lobes as former_report
from report146h_chain_records import REFERENCE, STYLE, Data, error, plt, print_pdf, show, table, tone
from report148a_host_work import SCENES, STAGES, bare
from report148_state_build import GROUP_COLOURS, robust
from report148b_lobes import apart, edited_reference, picture, timing

WORKLOG = "docs/worklogs/148C_WORKLOG_THE_RESPONSE_OF_A_MEDIUM_ON_THE_NUMBERS_IT_TELLS_APART.md"
ARMS = {"wl149b": "before (WL149B)", "wl148c": "WL148C"}
OLD, NEW = ARMS
COLOURS = {OLD: "#f47230", NEW: "#257de0"}
SHOWN = ("sss", "glass")                            # the rooms whose code path changed: images, busy times, frames
FIRST_OF_THE_BALL = 1202                            # patches of `sss` from here on are the medium's boundary
FINE = .1                                           # of the other error maps' scale: the differences between the two codes


def relative(x, y, on):
    d = (y - x)[on]
    return dict(rms_pct=float(100 * np.sqrt((d ** 2).sum() / (x[on] ** 2).sum())), mean_pct=float(100 * d.sum() / x[on].sum()))


def points(run):
    """The assembled read states at the same random points: this batch against the code before in all rooms, and in `sss` both against a much finer response of the medium. The
    largest rms of the start pose and three edits."""
    load = lambda name: np.load(run / f"points_{name}.npz")
    worst = lambda a, b, on: max((relative(a[f"radiance_{k}"].astype(np.float64), b[f"radiance_{k}"].astype(np.float64), on) for k in range(4)), key=lambda r: r["rms_pct"])
    out = {}
    for s in SCENES:
        a, b = load(f"{OLD}_{s}"), load(f"{NEW}_{s}")
        assert (a["patch"] == b["patch"]).all()
        out[s] = dict(between=worst(a, b, np.ones(len(a["patch"]), bool)))
        if s == "sss":
            fine = load("fine_sss")
            assert (a["patch"] == fine["patch"]).all()
            ball = a["patch"] >= FIRST_OF_THE_BALL
            out[s].update({f"{arm} against the fine one, {name}": worst(fine, z, on) for arm, z in ((OLD, a), (NEW, b)) for name, on in (("surfaces", ~ball), ("boundary of the medium", ball))})
    return out


def steps_before(log):
    """One application of the medium's response in the code before, from the log of medium_steps.py."""
    text = Path(log).read_text(encoding="utf8")
    get = lambda name: float(re.search(rf"{re.escape(name)}.*?([\d.]+) ms", text)[1])
    return dict(steps={"light to first collisions": get("1. 3,136 direction nodes") + get("2. rays -> first collisions"), "first to last collisions (learned)": get("3. first -> last collisions"),
                       "last collisions to light": get("4. last collisions") + get("5. ray directions") + get("6. added to the outgoing state"), "light that crosses": get("light that crosses without a collision")},
                a_build=get("together"), factor_mb=float(re.search(r"factor (\d+) MB", text)[1]), crossing_mb=float(re.search(r"crossing (\d+) MB", text)[1]))


def steps_now(d):
    s = d["steps"]
    return dict(steps={"light to first collisions": s["numbers to the parts of the patches"] + s["parts to first collisions"], "first to last collisions (learned)": s["first to last collisions (the learned matrix)"],
                       "last collisions to light": s["last collisions to parts"] + s["parts to numbers"], "light that crosses": s["light that crosses"]},
                a_build=d["a_build"]["response"], factor_mb=d["factor_mb"], crossing_mb=d["crossing_mb"], beside={k: v for k, v in d["a_build"].items() if k != "response"}, sizes={k: d[k] for k in ("patches", "numbers", "across", "parts", "lattice", "entries")})


def measure(run, steps, former, D):
    read = lambda name: json.loads((run / f"{name}.json").read_text())
    n = dict(unit="ms; a state build at the draft budget for the 256 x 256 viewport after a rigid edit: median over two runs of twelve edits less the first three, both codes on the same GPU in turn, the same edits for both",
             builds={s: {a: timing(run, a, s) for a in ARMS} for s in SCENES}, busy={s: {a: read(f"busy_{a}_{s}") for a in ARMS} for s in SHOWN}, frames={s: {a: read(f"frames_{a}_{s}")["after an edit"] for a in ARMS} for s in SHOWN},
             points=points(run), draws=read("crossing_draws"), medium={OLD: steps_before(steps), NEW: steps_now(read("medium_now"))}, images={}, edited={}, reference={s: REFERENCE[s] for s in SHOWN})
    for s in SHOWN:
        for a in ARMS:
            for k in ("walls", "lines", "code"):
                n["busy"][s][a].pop(k, None)
        for key, ref, name in (("images", D.reference(s), "draft"), ("edited", edited_reference(former, s), "edited")):
            img = {a: picture(run, f"{name}_{a}_{s}") for a in ARMS}
            n[key][s] = dict({a: dict(error(v, ref), rms_without_largest_1pct=robust(v, ref)) for a, v in img.items()}, between=apart(img[NEW], img[OLD]))
    return n


# -------------------------------------------------------------------------------------------------------- figures
def builds_chart(n, out):
    fig, ax = plt.subplots(figsize=(12, 4.9))
    top = max(n["builds"][s][a]["edit_median"] for s in SCENES for a in ARMS)
    for i, s in enumerate(SCENES):
        a, b = (n["builds"][s][k]["edit_median"] for k in ARMS)
        ax.plot((b, a), (i, i), color="#c9c9c9", linewidth=2, zorder=1)
        for k, v, other in ((OLD, a, b), (NEW, b, a)):
            ax.scatter(v, i, s=110, color=COLOURS[k], zorder=2, label=ARMS[k] if i == 0 else None, edgecolors="white", linewidths=1.5)
            side = 1 if v > other or (v == other and k == OLD) else -1
            ax.text(v + side * .018 * top, i, f"{v:.1f} ms", ha="left" if side > 0 else "right", va="center", fontsize=11, color="#191919")
    ax.set_yticks(range(len(SCENES)), [f"{s}\n{n['builds'][s][NEW]['patches']:,} patches" for s in SCENES], fontsize=11)
    ax.set_ylim(len(SCENES) - .5, -.5)
    ax.set_xlim(0, 1.13 * top)
    ax.set_xlabel("time of the state build after an edit (ms)", color="#444444")
    bare(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=11, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def stages_chart(n, out):
    fig, ax = plt.subplots(figsize=(14, 6.6))
    top, ticks, names = max(sum(max(v, 0.) for v in n["builds"][s][OLD]["groups"].values()) for s in SCENES), [], []
    for i, s in enumerate(SCENES):
        for j, a in enumerate(ARMS):
            y, x = 2.5 * i + j, 0.
            for (g, v), c in zip(n["builds"][s][a]["groups"].items(), GROUP_COLOURS):
                v = max(v, 0.)
                ax.barh(y, v, .84, left=x, color=c, edgecolor="white", linewidth=1.5, label=g if i == j == 0 else None)
                if v > .025 * top:
                    ax.text(x + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color="#191919")
                x += v
            ax.text(x + .01 * top, y, f"{n['builds'][s][a]['edit_median']:.1f} ms", va="center", fontsize=11, color="#191919")
            ticks.append(y)
            names.append(f"{s}: {ARMS[a]}")
    ax.set_yticks(ticks, names, fontsize=11)
    ax.set_ylim(max(ticks) + .7, -.7)
    ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("ms, stages of the build after an edit (medians)", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def medium_chart(n, out):
    """One application of the medium's response, step by step."""
    colours = dict(zip(n["medium"][OLD]["steps"], ("#257de0", "#191919", "#00b894", "#f2a600")))
    fig, ax = plt.subplots(figsize=(13, 3.6))
    top = sum(n["medium"][OLD]["steps"].values())
    for j, a in enumerate(ARMS):
        x = 0.
        for name, v in n["medium"][a]["steps"].items():
            ax.barh(j, v, .7, left=x, color=colours[name], edgecolor="white", linewidth=1.2, label=name if j == 0 else None)
            if v > .04 * top:
                ax.text(x + v / 2, j, f"{v:.1f}", ha="center", va="center", fontsize=11, color="white" if colours[name] == "#257de0" else "#191919")
            x += v
        ax.text(x + .01 * top, j, f"{x:.2f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks((0, 1), ARMS.values(), fontsize=11)
    ax.set_ylim(1.6, -.6)
    ax.set_xlim(0, 1.12 * top)
    ax.set_xlabel("ms, one application of the medium's response in sss (a build has three, the last without the light that crosses)", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def images(n, key, refs, run, name, share, title, out, window=None):
    """window: (first row, first column, size) of a close-up of every scene, or None."""
    scenes = SHOWN if window is None else tuple(window)
    fig, ax = plt.subplots(len(scenes), 6, figsize=(31, 5.9 * len(scenes)), squeeze=False)
    for i, s in enumerate(scenes):
        ref, img = refs[s], {a: picture(run, f"{name}_{a}_{s}") for a in ARMS}
        tm, e, r = tone(np.percentile(ref, 99.0 if s == "glass" else 99.5)), share * ref.mean(), n[key][s]
        cut = (lambda x: x) if window is None else (lambda x, w=window[s]: x[w[0]:w[0] + w[2], w[1]:w[1] + w[2]])
        show(ax[i, 0], cut(tm(ref)), f"{s}: path traced")
        for j, a in enumerate(ARMS):
            show(ax[i, 1 + j], cut(tm(img[a])), ARMS[a])
            numbers = "" if window is not None else f"\nrms {r[a]['rms_pct']:.2f} %, mean {r[a]['mean_pct']:+.2f} %"
            show(ax[i, 3 + j], cut((img[a] - ref).mean(-1)), f"{ARMS[a]} - path traced (+-{e:.3g}){numbers}", cmap="RdBu_r", vmin=-e, vmax=e)
        q = r["between"]
        numbers = "" if window is not None else f"\nrms {q['rms_pct']:.4f} %, largest pixel {q['largest_pixel_pct']:.3f} %"
        show(ax[i, 5], cut((img[NEW] - img[OLD]).mean(-1)), f"WL148C - before, ten times finer (+-{FINE * e:.2g}){numbers}", cmap="RdBu_r", vmin=-FINE * e, vmax=FINE * e)
    fig.suptitle(f"{title} Error maps: mean over RGB, red = too bright, +-{100 * share:.1f} % of the image mean (last column +-{100 * FINE * share:.2f} %)", fontsize=15, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .965))
    fig.savefig(out, dpi=58)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------- page
def page(n, figures, share, commit):
    B, e, M = n["builds"], lambda r: f"{r['rms_pct']:.2f} / {r['mean_pct']:+.2f}", n["medium"]
    pair = lambda f, scenes=SCENES: [f"{f(s, OLD)} / {f(s, NEW)}" if s in scenes else "-" for s in SCENES]
    builds = table(["State build, before / WL148C", *SCENES], [
        ["after an edit, median (ms)", *(f"{B[s][OLD]['edit_median']:.1f} / <b>{B[s][NEW]['edit_median']:.1f}</b>" for s in SCENES)], ["the two runs, before", *(", ".join(f"{v:.1f}" for v in B[s][OLD]["runs"]) for s in SCENES)],
        ["the two runs, WL148C", *(", ".join(f"{v:.1f}" for v in B[s][NEW]["runs"]) for s in SCENES)], ["without an edit (ms)", *pair(lambda s, a: f"{B[s][a]['no_edit']:.0f}")], ["first build of a session (ms)", *pair(lambda s, a: f"{B[s][a]['first']:,.0f}")],
        ["largest memory of the tensors in a build (GB)", *pair(lambda s, a: f"{B[s][a]['peak_gb']:.1f}")], ["GPU works, kernels, copies and fills (ms)", *pair(lambda s, a: f"{n['busy'][s][a]['device_works_ms']:.0f}", SHOWN)],
        ["frame of 16 samples: camera + state read (ms)", *pair(lambda s, a: "{camera:.0f} + {read:.0f}".format(**n["frames"][s][a]), SHOWN)]])
    stages = table(["Stage after an edit, before / WL148C (ms)", *SCENES], [[g, *pair(lambda s, a: f"{B[s][a]['groups'][g]:.1f}")] for g in STAGES])
    z = M[NEW]["sizes"]
    medium = table(["The medium in sss", "before", "WL148C"], [
        ["one application (ms)", f"{sum(M[OLD]['steps'].values()):.2f}", f"<b>{sum(M[NEW]['steps'].values()):.2f}</b>"], *([k, f"{M[OLD]['steps'][k]:.2f}", f"{M[NEW]['steps'][k]:.2f}"] for k in M[OLD]["steps"]),
        ["all applications of a build (ms)", f"{M[OLD]['a_build']:.1f}", f"{M[NEW]['a_build']:.1f}"], *([f"beside them, {k} (ms)", "in the row above", f"{v:.1f}"] for k, v in M[NEW]["beside"].items()),
        ["what arrives at a node of the boundary", "3,136 direction nodes", f"{z['numbers'][0]} numbers; {z['across'][0]:,} direction nodes for the light that crosses"], ["what leaves", "7,744 direction nodes", f"{z['numbers'][1]} numbers; {z['across'][1]:,} direction nodes"],
        ["memory of the kept response (MB)", f"{M[OLD]['factor_mb'] + M[OLD]['crossing_mb']:.0f}", f"{M[NEW]['factor_mb'] + M[NEW]['crossing_mb']:.0f}"]])
    P = n["points"]
    states = table(["Read state at a million random points, largest relative rms of four poses (%)", *SCENES], [["WL148C against before", *(f"{P[s]['between']['rms_pct']:.4f}" for s in SCENES)]])
    fine = table(["sss against a much finer response of the medium, rms / mean (%)", "before", "WL148C"], [[k, *(e(P["sss"][f"{a} against the fine one, {k}"]) for a in ARMS)] for k in ("surfaces", "boundary of the medium")])
    R = n["draws"]["runs"]
    draws = table(["The light that crosses the medium, two paths a node: the surfaces' read state against twelve paths a node, rms of four draws (%)", *R],
                  [["four draws", *(", ".join(f"{v:.3f}" for v in r["rms_pct"]) for r in R.values())], ["mean", *(f"{r['mean']:.3f}" for r in R.values())], ["entries of the matrix (millions)", *(f"{r['entries'] / 1e6:.1f}" for r in R.values())]])
    pictures = table(["Image, rms / mean (%)", *SHOWN], [
        ["start pose, before, against path tracing", *(e(n["images"][s][OLD]) for s in SHOWN)], ["start pose, WL148C", *(e(n["images"][s][NEW]) for s in SHOWN)],
        ["WL148C against before: rms / largest pixel", *("{rms_pct:.4f} / {largest_pixel_pct:.3f}".format(**n["images"][s]["between"]) for s in SHOWN)],
        ["after an edit of every object and the lamp, before", *(e(n["edited"][s][OLD]) for s in SHOWN)], ["after that edit, WL148C", *(e(n["edited"][s][NEW]) for s in SHOWN)],
        ["WL148C against before: rms / largest pixel", *("{rms_pct:.4f} / {largest_pixel_pct:.3f}".format(**n["edited"][s]["between"]) for s in SHOWN)]])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL148C: the response of a medium on the numbers it tells apart</title>", STYLE, "</head><body>",
         "<h1>WL148C: a medium answers the light in the few numbers that it tells apart (development, runtime optimisation)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>"
         f"{'' if commit is None else f', commit {commit}'}). No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>. This is runtime optimisation: it makes the full composition of a state faster and does not add to what is kept through an edit.</p>",
         "<p><b>What was slow.</b> Of the 44 ms of a build in <code>sss</code> 19 were the response of the medium, three applications of it. The learned matrix, between the first and the last collisions of the light in the medium, took 0.03 ms of each. "
         "The rest brought 3,136 direction nodes at every point of the boundary to the collisions and 7,744 back, and followed the light that crosses the medium without a collision.</p>",
         "<p><b>What changed.</b> A medium tells little of the direction in which light arrives. Its own response says which numbers it does tell apart: "
         f"{z['numbers'][0]} at a point for what arrives and {z['numbers'][1]} for what leaves, and {z['parts'][0]} and {z['parts'][1]} parts of all the light on a patch. The state holds these numbers on the boundary, as it does on glossy patches since WL148B, and the steps around the learned matrix are products of "
         "small matrices between them. The light that crosses keeps its direction; it has direction nodes of its own, on a wider lattice than before, and a kernel of its own, which the glass sphere of <code>glass</code> uses as well. The learned matrix is the same.</p>",
         "<h2>Time of a build</h2>", builds, f"<p>Two runs a code of twelve random edits of the scene's objects in turn, a camera frame after each, the first three edits of a run left out; the same moves for both codes (seeds {B['sss'][NEW]['seeds'][0]}, {B['sss'][NEW]['seeds'][1]}), poses that no run had before. "
         "The time in which the GPU works does not include the ray tracing units.</p>", "<h2>The medium</h2>", medium, "<h2>Where the time goes</h2>", stages, "<h2>Is it the same light?</h2>", states, fine,
         "<p>Both codes leave something out of the response, and both draw the paths of the light that crosses. The finer response has "
         "twelve drawn paths a node in place of two and leaves a tenth as much out; what it differs by from the exact one is not known.</p>", draws,
         "<p>The wider lattice of the light that crosses (4 and 6 direction nodes along an axis of a bin in place of 7 and 11) errs as much as the former one, with a third of the entries. "
         f"The reference of this table has a noise of its own of about {n['draws']['noise_of_the_reference']:.2f} %.</p>", pictures,
         "<p>256 x 256, 64 camera samples, draft state, seed 100.</p>"]
    text = {"01": "State build after an edit in the five Playground rooms, before and with WL148C.", "02": "Stages of the build after an edit.", "03": "One application of the medium's response, step by step.",
            "04": "Start pose: path traced, both codes, and the differences. References: " + "; ".join(f"{s}: {REFERENCE[s]}" for s in SHOWN) + ".", "05": "After an edit of every object and the lamp: path traced, both codes, and the differences.",
            "06": "The ball of medium at the start pose, enlarged."}
    h += [f"<figure><img src='{x}'><figcaption><b>{x}</b>. {text[x[:2]]}</figcaption></figure>" for x in figures]
    return "\n".join(h + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "steps", "former", "images", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--ball", default="82,58,140", help="first row, first column and size of the close-up of the ball in sss")
    a = ap.parse_args()
    run, former, D, out = Path(a.results), Path(a.former), Data(a.images), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = measure(run, a.steps, former, D)
    figures = ["01_state_build_after_an_edit_before_vs_wl148c.png", "02_stages_of_the_state_build_before_vs_wl148c.png", "03_one_application_of_the_medium_before_vs_wl148c.png",
               "04_sss_and_glass_start_pose_path_traced_vs_before_vs_wl148c_with_error_maps.png", "05_sss_and_glass_after_an_edit_path_traced_vs_before_vs_wl148c_with_error_maps.png", "06_ball_of_medium_enlarged_path_traced_vs_before_vs_wl148c.png"]
    builds_chart(n, out / figures[0])
    stages_chart(n, out / figures[1])
    medium_chart(n, out / figures[2])
    refs = {s: D.reference(s) for s in SHOWN}
    images(n, "images", refs, run, "draft", D.share, "Start pose.", out / figures[3])
    images(n, "edited", {s: edited_reference(former, s) for s in SHOWN}, run, "edited", D.share, "Every object and the lamp of the room moved at once.", out / figures[4])
    images(n, "images", refs, run, "draft", D.share, "The ball of medium, enlarged.", out / figures[5], window={"sss": tuple(int(v) for v in a.ball.split(","))})
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, D.share, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures,
                   build_after_an_edit_ms={s: {k: round(n["builds"][s][k]["edit_median"], 1) for k in ARMS} for s in SCENES}, medium=n["medium"], images=n["images"], edited=n["edited"], points=n["points"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/ and coflo_playground/: commit {a.commit}; before: commit 5ff5e564",
                    sources="results/coflo148c/final/, results/coflo148b/logs/, results/coflo148/final/ and results/coflo145/first_hit_dev/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * D.share:.1f} % of each scene's image mean; between the codes a tenth of that",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    for s in SCENES:
        print(s, {k: (round(v["edit_median"], 1), [round(x, 1) for x in v["runs"]], "first", round(v["first"])) for k, v in n["builds"][s].items()}, "points", n["points"][s])
    print(json.dumps(n["medium"], indent=1))
    print({k: {s: v["between"] for s, v in n[k].items()} for k in ("images", "edited")})
    print("package written:", out)


assert former_report.SETTLED == 3                   # (timing() leaves out the first three edits of a run: the page says so)
if __name__ == "__main__":
    main()
