"""WL150B: figures, video and reviewer package of the moving Dining Room after the coupling, the link update and the tracer of our own.

    python report150b.py --results results/coflo150b --before results/coflo150a --first results/coflo150 --out evaluation/150B [--commit HASH]

Reads the profiles, images and logs of the runs (untracked), writes the figures, the video as a GIF, numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the
page comes from numbers.json."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145")]
from report import COLOURS, SCALE, STAGES, l2                             # noqa: E402  (experiments/coflo150)
from report146h_chain_records import STYLE, Data, error, plt, print_pdf, table   # noqa: E402
from report148a_host_work import bare                                     # noqa: E402
from report148b_lobes import apart, picture                              # noqa: E402

spec = importlib.util.spec_from_file_location("report150a", HERE.parent / "coflo150a" / "report.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

WORKLOG = "docs/worklogs/150B_WORKLOG_THE_MOVING_DINING_ROOM_WITH_A_TRACER_OF_OUR_OWN.md"
ARMS = {"exact": "as it is", "small": "smallest patches flat"}
RUNS = A.RUNS
ROOMS = A.ROOMS
STEPS = (("wl150a", "WL150A"), ("coupling", "+ coupling"), ("links", "+ link update"), ("now", "+ own tracer = now"))
DARK = ("update", "chains", "generator", "read")


def rooms(run):
    D, out = Data("results/coflo145/first_hit_dev"), {}
    for s in ROOMS:
        x = {a: picture(run, f"draft_{a}_{s}") for a in ("wl150a", "wl150b")}
        p, q = (np.load(run / f"points_{a}_{s}.npz") for a in x)
        t = {a: [r["ms"] for r in json.loads((run / f"timing_{a}_{s}_1.json").read_text(encoding="utf8"))["rows"] if r["what"] not in ("first", "no edit")] for a in x}
        out[s] = dict(ms={a: float(np.median(v[3:])) for a, v in t.items()}, image={a: {k: v for k, v in error(y, D.reference(s)).items() if k in ("rms_pct", "mean_pct")} for a, y in x.items()}, between=apart(x["wl150b"], x["wl150a"]),
                      states_pct=float(100 * max(np.linalg.norm(p[f"radiance_{k}"].astype(np.float64) - q[f"radiance_{k}"]) / np.linalg.norm(p[f"radiance_{k}"].astype(np.float64)) for k in range(4))))
    return out


def measure(run, before, first):
    n = dict(profiles={}, all_factors={}, steps={})
    for a in ARMS:
        n["profiles"][a] = {k: dict(before=A.profile(before / "final" / f"{a}_{k}.json"), now=A.profile(run / "final" / f"{a}_{k}.json")) for k in RUNS}
        n["all_factors"][a] = dict(before=A.profile(before / "final" / f"{a}_all_512_1_all_factors.json"), now=A.profile(run / "final" / f"{a}_all_512_1_all_factors.json"))
        n["steps"][a] = dict(wl150a=n["profiles"][a]["all_512_1"]["before"]["median"]["total"], coupling=A.profile(run / "merge" / "v1_coupling" / f"{a}_all_512_1.json")["median"]["total"],
                             links=A.profile(run / "merge" / "v2_links" / f"{a}_all_512_1.json")["median"]["total"], now=n["profiles"][a]["all_512_1"]["now"]["median"]["total"])
    n["wl150"] = json.loads((first / "profile" / "all_512_1.json").read_text(encoding="utf8"))["median"]["total"]
    old, was = np.load(first / "movie.npz"), {a: np.load(before / "final" / f"movie_{a}.npz") for a in ARMS}
    movies = {a: np.load(run / "final" / f"movie_{a}.npz") for a in ARMS}
    f = lambda z, i: z["ours"][i].astype(np.float64)
    n["frames"] = {a: dict(before=A.frames(was[a], old), now=A.frames(movies[a], old),
                           between={q: float(np.median([l2(f(movies[a], i), f(was[a], i))[q] for i in range(len(old["ours"]))])) for q in ("pixels", "blocks", "light")}) for a in ARMS}
    n["small_against_exact"] = {q: float(np.median([l2(f(movies["small"], i), f(movies["exact"], i))[q] for i in range(len(old["ours"]))])) for q in ("pixels", "blocks", "light")}
    n["equal"] = {a: json.loads((run / "final" / f"equal_{a}.json").read_text(encoding="utf8")) for a in ARMS}
    n["equal_time"] = {a: json.loads((run / "final" / f"equal_time_{a}.json").read_text(encoding="utf8")) for a in ARMS}
    n["rooms"] = rooms(run / "final" / "rooms")
    lines = (run / "final" / "tests.txt").read_text(encoding="utf8").splitlines()
    n["tests"] = lines[0]
    return n, old, movies


def stages_chart(n, out):
    fig, ax = plt.subplots(figsize=(15, 5.4))
    rows = [(f"{ARMS[a]}\n{name}", n["profiles"][a]["all_512_1"][w]) for a in ARMS for w, name in (("before", "WL150A"), ("now", "now"))]
    top = max(p["median"]["total"] for _, p in rows)
    for j, (name, p) in enumerate(rows):
        x, y = 0., j + (.25 if j > 1 else 0)
        for s in STAGES:
            v = p["stages"][s]
            ax.barh(y, v, .7, left=x, color=COLOURS[s], edgecolor="white", linewidth=1, label=STAGES[s] if j == 0 else None)
            if v > .022 * top:
                ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=9.5, color="white" if s in DARK else "#191919")
            x += v
        ax.text(x + .008 * top, y, f"{p['median']['total']:,.0f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks([j + (.25 if j > 1 else 0) for j in range(4)], [name for name, _ in rows], fontsize=11)
    ax.set_ylim(3.75, -.6)
    ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel(f"ms a frame, all five groups move, 512 x 512, 1 sample (medians of the stages, each awaited); path tracer with one sample: {n['profiles']['exact']['all_512_1']['now']['median']['path_traced']:.0f} ms", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .87))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def steps_chart(n, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 3.6), sharex=True)
    top = max(max(v.values()) for v in n["steps"].values())
    for ax, a in zip(axes, ARMS):
        v = [n["steps"][a][k] for k, _ in STEPS]
        ax.barh(range(len(v)), v, .62, color=["#9a9a9a", "#257de0", "#257de0", "#257de0"])
        for j, x in enumerate(v):
            ax.text(x + .01 * top, j, f"{x:,.0f}", va="center", fontsize=11, color="#191919")
        ax.set_yticks(range(len(v)), [t for _, t in STEPS], fontsize=11)
        ax.set_ylim(len(v) - .5, -.5)
        ax.set_xlim(0, 1.12 * top)
        ax.set_title(ARMS[a], fontsize=11.5, loc="left")
        ax.set_xlabel("ms a frame", color="#444444")
        bare(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def over_time(n, arm, who, q):
    d = n["equal_time"][arm]
    return [(d["ms"][who][s], 100 * float(np.mean([r[who][s][q] for r in d["rows"]])), int(s)) for s in d["ms"][who]]


def time_chart(n, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    lines = (("exact", "ours", "#257de0", "ours, as it is"), ("small", "ours", "#f47230", "ours, smallest patches flat"), ("exact", "traced", "#444444", "path tracer"))
    for ax, q, name in zip(axes, ("median", "blocks"), ("median absolute error of a pixel (% of the image mean)", "relative L2 error of 8 x 8 blocks (%)")):
        for arm, who, c, text in lines:
            p = over_time(n, arm, who, q)
            ax.plot([x for x, *_ in p], [y for _, y, _ in p], color=c, linewidth=2, marker="o", markersize=7, label=text)
            for x, y, s in p if who == "ours" else [v for v in p if v[2] in (1, 4, 16, 32, 64)]:
                ax.annotate(str(s), (x, y), xytext=(5, 6), textcoords="offset points", fontsize=9.5, color="#444444")
        ax.set_yscale("log")
        ax.set_xlim(0, None)
        ax.set_xlabel("ms a frame, the edit of the scene included (numbers at the points: samples a pixel)", color="#444444")
        ax.set_ylabel(name, color="#444444")
        ax.grid(color="#e6e6e6")
        ax.minorticks_off()
        t = [v for v in (1, 2, 5, 10, 20, 50, 100, 200) if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
        ax.set_yticks(t, [str(v) for v in t])
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def page(n, figures, commit):
    P, F = n["profiles"], n["frames"]
    e, s = (P[a]["all_512_1"]["now"] for a in ARMS)
    e0, s0 = (P[a]["all_512_1"]["before"] for a in ARMS)
    pair = lambda f, k, fmt="{:,.0f}": " / ".join(f"{fmt.format(f(P[a][k]['before']))} &rarr; <b>{fmt.format(f(P[a][k]['now']))}</b>" for a in ARMS)
    ms = table(["ms a frame, median: as it is / smallest patches flat, WL150A &rarr; now", *RUNS.values()], [
        ["<b>whole frame</b>", *(pair(lambda p: p["median"]["total"], k) for k in RUNS)], ["state build", *(pair(lambda p: p["median"]["build"], k) for k in RUNS)],
        ["image: camera pass and state read", *(pair(lambda p: p["median"]["image"], k) for k in RUNS)], ["slowest frame", *(pair(lambda p: p["slowest"], k) for k in RUNS)],
        ["path tracer with the same samples a pixel, same frames (now)", *(f"{P['exact'][k]['now']['median']['path_traced']:.0f}" for k in RUNS)]])
    heads = [f"{ARMS[a]}, {w}" for a in ARMS for w in ("WL150A", "now")]
    four = lambda f: [f(P[a]["all_512_1"][w]) for a in ARMS for w in ("before", "now")]
    stages = table(["Stage, all five groups move, 512 x 512, 1 sample (ms)", *heads], [[STAGES[k], *(f"{v:.1f}" for v in four(lambda p: p["stages"][k]))] for k in STAGES]
                   + [["largest device memory of torch (GB)", *(f"{v:.1f}" for v in four(lambda p: p["memory_gb"]))]])
    share = lambda p, k: 100 * p["links"][k] / p["links"]["leaves"]
    kept = table(["What an edit leaves as it was, all five groups move", *heads], [
        ["link entries kept (%)", *(f"{v:.0f}" for v in four(lambda p: 100 * p["links"]["entries_kept"] / p["links"]["entries"]))],
        ["links between elements: made anew / tested again / kept (%)", *four(lambda p: "{:.0f} / {:.1f} / {:.0f}".format(*(share(p, k) for k in ("leaves_rebuilt", "leaves_reevaluated", "leaves_kept"))))],
        ["patches whose factors c, a of the Global generator are made anew", *four(lambda p: f"{p['renewed']:.0f} of {p['patches']:,}")],
        ["Global generator's stage with kept factors / with all made anew (ms)", *(f"{P[a]['all_512_1'][w]['stages']['generator']:.1f} / {n['all_factors'][a][w]['stages']['generator']:.1f}" for a in ARMS for w in ("before", "now"))]])
    light = table(["48 frames of the motion, 64 samples, against path tracing with 1,024 (medians, %)", *heads], [
        [name, *(form.format(F[a][w][part][q]) for a in ARMS for w in ("before", "now"))] for name, part, q, form in (
            ("whole image: relative L2 of 8 x 8 blocks", "whole", "blocks", "{:.2f}"), ("whole image: light", "whole", "light", "{:+.2f}"), ("the part read from the state: blocks", "state", "blocks", "{:.2f}"),
            ("the part read from the state: light", "state", "light", "{:+.2f}"))])
    equal = lambda arm, who, spp, q: 100 * float(np.mean([r[who][spp][q] for r in n["equal"][arm]]))
    samples = table(["Error of one image against 8,192 path-traced samples, mean of three frames (%)", "median pixel", "relative L2, pixels", "relative L2, 8 x 8 blocks"],
                    [[f"{name}, {k} sample{'' if k == '1' else 's'}", f"{equal(arm, who, k, 'median'):.1f}", f"{equal(arm, who, k, 'l2'):.1f}", f"{equal(arm, who, k, 'blocks'):.2f}"]
                     for arm, who, name in (("exact", "ours", "now"), ("small", "ours", "now, smallest patches flat"), ("exact", "traced", "path tracer")) for k in n["equal"][arm][0][who]])
    timed = table(["Time and error of one frame, 512 x 512, the edit of the scene included (medians of ten; errors: mean of three frames, %)", "ms", "median pixel", "8 x 8 blocks"],
                  [[f"{name}, {s} sample{'' if s == 1 else 's'}", f"{x:.0f}", f"{y:.1f}", f"{z:.2f}"] for arm, who, name in (("small", "ours", "ours, smallest patches flat"), ("exact", "ours", "ours, as it is"), ("exact", "traced", "path tracer"))
                   for (x, y, s), (_, z, _) in zip(over_time(n, arm, who, "median"), over_time(n, arm, who, "blocks"))])
    R = n["rooms"]
    play = table(["Rooms of the Playground, WL150A / now", *R], [
        ["build after an edit, median (ms)", *("{wl150a:.1f} / {wl150b:.1f}".format(**r["ms"]) for r in R.values())], ["draft image against path tracing, rms (%)", *(f"{r['image']['wl150a']['rms_pct']:.2f} / {r['image']['wl150b']['rms_pct']:.2f}" for r in R.values())],
        ["the states of the two codes differ by, relative rms (%)", *(f"{r['states_pct']:.4f}" for r in R.values())]])
    ratio = lambda p, k: P[p][k]["now"]["median"]["total"] / P[p][k]["now"]["median"]["path_traced"]
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL150B: the moving Dining Room with a tracer of our own</title>", STYLE, "</head><body>",
         "<h1>WL150B: the moving Dining Room with a tracer of our own (development)</h1>",
         f"<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>{'' if commit is None else f', commit {commit}'}); ten files of the training and of the Dr.Jit camera are the uncommitted development code of worklog 140A. "
         f"No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>.</p>",
         f"<p><b>Result.</b> A frame with all five groups of objects moving, 512 x 512 pixels, one sample: {n['wl150']:,.0f} ms in WL150, {e0['median']['total']:,.0f} in WL150A, <b>{e['median']['total']:,.0f} ms</b> now; with the economy of WL150A that is off by default "
         f"and waits for the owner's decision (the smallest patches, 4 % of the area, hold the flux alone) {s0['median']['total']:,.0f} &rarr; <b>{s['median']['total']:,.0f} ms</b>. Mitsuba's path tracer takes {e['median']['path_traced']:.0f} ms for one sample a pixel and "
         f"{P['exact']['all_512_16']['now']['median']['path_traced']:.0f} for 16. With the same samples a pixel the frame is {ratio('exact', 'all_512_1'):.1f} times (as it is) and {ratio('small', 'all_512_1'):.1f} times (with the economy) as long as the path tracer's at one sample, "
         f"{ratio('exact', 'all_512_16'):.1f} and {ratio('small', 'all_512_16'):.1f} times at 16.</p>",
         "<h2>Frame time while the objects move</h2>", ms, stages,
         "<h2>What was changed (runtime optimisation)</h2>",
         "<ul><li><b>Coupling, responses, generator.</b> The matrices of the covered parts are written only where a covered part changed; lobed patches take the light of the coupling by azimuth waves, and the light of sources and caustic chains from the few direction nodes that hold any; "
         "entries that read a lobed sender are done sender after sender; the generator's state is written in place. Same numbers but for rounding.</li>"
         "<li><b>Link update.</b> A cheap test ends most links early; a link between surfaces that stand asks the moved meshes themselves with its own segments and is evaluated again only if an answer changed; the rays of a round have lanes for the pairs that ask for any.</li>"
         "<li><b>A tracer of our own.</b> The camera pass, the caustic chains and the source light run in this package's CUDA / OptiX kernels where they know the whole scene (meshes and rectangles; diffuse, rough plastic, rough conductor; area lights and an environment). "
         "Nothing of Mitsuba or Dr.Jit runs in a frame then, and Mitsuba's scene need not follow an edit. Other scenes go the former way by themselves. Other random numbers, the same expectation.</li></ul>",
         "<h2>What is reused (apart from the speed)</h2>", kept,
         "<p>The relation is reused exactly, but for links within a body that moves, which keep the numbers of an earlier pose (as before). The kept factors of the generator are an approximate reuse, as in WL149; this batch did not change it.</p>",
         "<h2>Is it the same light?</h2>", light, samples,
         f"<p>Against WL150A's images of the same frames the present ones differ by {F['exact']['between']['blocks']:.2f} % (blocks, median; light {F['exact']['between']['light']:+.2f} %) as it is and {F['small']['between']['blocks']:.2f} % with the economy: the tracer draws other samples. "
         f"With the economy against without: {n['small_against_exact']['blocks']:.2f} %.</p>",
         "<h2>Against the path tracer in the same time</h2>", timed,
         "<h2>The rooms of the Playground with this code</h2>", play, f"<p>{n['tests']}</p>"]
    text = {"01": "Where the time of a frame goes: WL150A and now, as it is and with the smallest patches flat.", "02": "The frame after each of the three steps, in the order in which they were merged.",
            "03": "Three frames of the motion: path traced, now, now with the smallest patches flat, and the differences on one scale.", "04": "Error by samples a pixel.", "05": "Error by the time of a frame.", "06": "The motion (48 frames)."}
    return "\n".join(h + [f"<figure><img src='{f}'><figcaption><b>{f}</b>. {text[f[:2]]}</figcaption></figure>" for f in figures] + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "before", "first", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--commit", default=None)
    ap.add_argument("--date", default="2026-12-27")
    a = ap.parse_args()
    run, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n, old, movies = measure(run, Path(a.before), Path(a.first))
    figures = ["01_frame_time_by_stage_wl150a_vs_now_both_arms.png", "02_frame_time_after_each_merged_step.png", "03_three_frames_path_traced_vs_now_vs_small_patches_flat_with_error_maps.png",
               "04_error_by_samples_now_vs_small_patches_flat_vs_path_tracer.png", "05_error_by_frame_time_ours_vs_path_tracer.png", "06_motion_now_beside_small_patches_flat_beside_path_traced.gif"]
    stages_chart(n, out / figures[0])
    steps_chart(n, out / figures[1])
    A.images(old, movies, out / figures[2])
    A.equal_chart(n, out / figures[3])
    time_chart(n, out / figures[4])
    A.video(old, movies, out / figures[5])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date=a.date, machine="local RTX 5080", figures=figures, steps=n["steps"],
                   frame_ms={arm: {k: {w: v["median"] for w, v in p.items()} for k, p in r.items()} for arm, r in n["profiles"].items()}, frames=n["frames"], rooms=n["rooms"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date=a.date, machine="local RTX 5080", code=f"canonical coflo/: commit {a.commit}, with ten uncommitted files of worklog 140A (results/coflo150/overlay_sha256.txt)",
                    sources="results/coflo150b/, results/coflo150a/ and results/coflo150/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * SCALE:.0f} % of each frame's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print(json.dumps(dict(steps=n["steps"], frames=n["frames"], small_against_exact=n["small_against_exact"], rooms={k: (v["ms"], v["states_pct"]) for k, v in n["rooms"].items()}, tests=n["tests"]), indent=1))


if __name__ == "__main__":
    main()
