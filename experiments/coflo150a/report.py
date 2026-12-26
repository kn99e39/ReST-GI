"""WL150A: figures, video and reviewer package of the faster frame of the moving Dining Room.

    python report.py --results results/coflo150a --before results/coflo150 --out evaluation/150A [--commit HASH]

Reads the profiles, images and logs of the runs (untracked), writes the figures, the video as a GIF, numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the
page comes from numbers.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo150"), str(HERE.parent / "coflo145")]
from report import COLOURS, SCALE, STAGES, l2, tone                       # noqa: E402  (experiments/coflo150)
from report146h_chain_records import STYLE, Data, error, plt, print_pdf, show, table   # noqa: E402
from report148a_host_work import bare                                     # noqa: E402
from report148b_lobes import apart, picture                              # noqa: E402

WORKLOG = "docs/worklogs/150A_WORKLOG_THE_FRAME_OF_THE_MOVING_DINING_ROOM_FOUR_TIMES_FASTER.md"
ARMS = {"wl150": "WL150", "exact": "now", "small": "now, smallest patches hold the flux alone (4 % of the area)"}
SHORT = {"wl150": "WL150", "exact": "now", "small": "now, small patches flat"}
RUNS = {"all_512_1": "all five groups move, 512 x 512, 1 sample", "one_512_1": "one group moves, 512 x 512, 1 sample", "all_1024_1": "all five groups, 1024 x 1024, 1 sample", "all_512_16": "all five groups, 512 x 512, 16 samples"}
LINKS = ("moved_surfaces", "leaves", "leaves_rebuilt", "leaves_reevaluated", "leaves_kept", "entries", "entries_kept", "entries_new")
ROOMS = ("near", "sss", "area", "glass", "cushion")


def profile(path):
    d = json.loads(Path(path).read_text(encoding="utf8"))
    one = {s: float(np.median([r["edit"] if s == "edit" else {**r["stages"], **r["camera"]}.get(s, 0.) for r in d["rows"]])) for s in STAGES}
    links = {s: float(np.median([r["links"][s] for r in d["rows"]])) for s in LINKS}
    return dict(median=d["median"], slowest=d["slowest"], stages=one, links=links, renewed=d["renewed"], patches=d["patches"], frames=d["frames"], memory_gb=d["memory_gb"], totals=[r["total"] for r in d["rows"]],
                traced=[r["path_traced"] for r in d["rows"]], parts=d["parts"], flat=d["flat"], lobed=d["lobed"], entries=d["entries"])


def frames(new, old):
    """Images of the 48 frames against the path-traced ones and against WL150's: medians of the relative L2 of 8 x 8 blocks and of the light."""
    f, rows = lambda z, k, i: z[k][i].astype(np.float64), []
    for i in range(len(new["ours"])):
        assert np.allclose(old["v"][i], new["v"][i])
        rows.append(dict(whole=l2(f(new, "ours", i), f(old, "traced", i)), state=l2(f(new, "ours", i) - f(new, "camera", i), f(old, "traced", i) - f(old, "traced_one", i)), against_wl150=l2(f(new, "ours", i), f(old, "ours", i))))
    return {k: {q: float(np.median([r[k][q] for r in rows])) for q in ("pixels", "blocks", "light")} for k in ("whole", "state", "against_wl150")}


def rooms(run):
    D, out = Data("results/coflo145/first_hit_dev"), {}
    for s in ROOMS:
        x = {a: picture(run, f"draft_{a}_{s}") for a in ("wl150", "wl150a")}
        p, q = (np.load(run / f"points_{a}_{s}.npz") for a in x)
        t = {a: [r["ms"] for r in json.loads((run / f"timing_{a}_{s}_1.json").read_text(encoding="utf8"))["rows"] if r["what"] not in ("first", "no edit")] for a in x}
        out[s] = dict(ms={a: float(np.median(v[3:])) for a, v in t.items()}, image={a: {k: v for k, v in error(y, D.reference(s)).items() if k in ("rms_pct", "mean_pct")} for a, y in x.items()}, between=apart(x["wl150a"], x["wl150"]),
                      states_pct=float(100 * max(np.linalg.norm(p[f"radiance_{k}"].astype(np.float64) - q[f"radiance_{k}"]) / np.linalg.norm(p[f"radiance_{k}"].astype(np.float64)) for k in range(4))))
    return out


def measure(run, before):
    n = dict(profiles={a: {} for a in ARMS}, all_factors={})
    for k in RUNS:
        n["profiles"]["wl150"][k] = profile(before / "profile" / f"{k}.json")
        for a in ("exact", "small"):
            n["profiles"][a][k] = profile(run / "final" / f"{a}_{k}.json")
    n["all_factors"]["wl150"] = profile(before / "profile" / "all_512_1_exact.json")
    for a in ("exact", "small"):
        n["all_factors"][a] = profile(run / "final" / f"{a}_all_512_1_all_factors.json")
    old = np.load(before / "movie.npz")
    movies = {a: np.load(run / "final" / f"movie_{a}.npz") for a in ("exact", "small")}
    n["frames"] = {a: frames(m, old) for a, m in movies.items()}
    n["frames"]["wl150"] = frames(old, old)
    f = lambda z, i: z["ours"][i].astype(np.float64)
    n["small_against_exact"] = {q: float(np.median([l2(f(movies["small"], i), f(movies["exact"], i))[q] for i in range(len(old["ours"]))])) for q in ("pixels", "blocks", "light")}
    n["equal"] = dict(wl150=json.loads((before / "equal.json").read_text(encoding="utf8")), **{a: json.loads((run / "final" / f"equal_{a}.json").read_text(encoding="utf8")) for a in ("exact", "small")})
    n["rooms"] = rooms(run / "rooms")
    chain = (run / "final" / "chain.txt").read_text(encoding="utf8")
    line = next((line for line in chain.splitlines() if line.startswith("tests:")), "tests: not run")
    n["tests"] = "All " + line.split()[1] + " test files pass." if line.rstrip().endswith("not OK:") else line
    return n, old, movies


def stages_chart(n, out):
    fig, ax = plt.subplots(figsize=(15, 4.4))
    top = n["profiles"]["wl150"]["all_512_1"]["median"]["total"]
    for j, a in enumerate(ARMS):
        p, x = n["profiles"][a]["all_512_1"], 0.
        for s in STAGES:
            v = p["stages"][s]
            ax.barh(j, v, .66, left=x, color=COLOURS[s], edgecolor="white", linewidth=1, label=STAGES[s] if j == 0 else None)
            if v > .022 * top:
                ax.text(x + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=9.5, color="white" if s in ("update", "chains", "generator", "read") else "#191919")
            x += v
        ax.text(x + .008 * top, j, f"{p['median']['total']:,.0f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks(range(len(ARMS)), [SHORT[a] for a in ARMS], fontsize=11)
    ax.set_ylim(len(ARMS) - .5, -.6)
    ax.set_xlim(0, 1.08 * top)
    ax.set_xlabel(f"ms a frame, all five groups move, 512 x 512, 1 sample (medians of the stages, each awaited); path tracer with one sample: {n['profiles']['exact']['all_512_1']['median']['path_traced']:.0f} ms", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .84))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def zoom_chart(n, out):
    """The two present arms alone: at the scale of WL150 their stages cannot be read."""
    fig, ax = plt.subplots(figsize=(15, 3.6))
    top = n["profiles"]["exact"]["all_512_1"]["median"]["total"]
    for j, a in enumerate(("exact", "small")):
        p, x = n["profiles"][a]["all_512_1"], 0.
        for s in STAGES:
            v = p["stages"][s]
            ax.barh(j, v, .66, left=x, color=COLOURS[s], edgecolor="white", linewidth=1, label=STAGES[s] if j == 0 else None)
            if v > .022 * top:
                ax.text(x + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=9.5, color="white" if s in ("update", "chains", "generator", "read") else "#191919")
            x += v
        ax.text(x + .008 * top, j, f"{p['median']['total']:,.0f} ms", va="center", fontsize=11, color="#191919")
    ax.set_yticks((0, 1), [SHORT[a] for a in ("exact", "small")], fontsize=11)
    ax.set_ylim(1.5, -.6)
    ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("ms a frame, all five groups move, 512 x 512, 1 sample", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .8))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def images(old, movies, out, shown=(0, 16, 32)):
    fig, ax = plt.subplots(len(shown), 6, figsize=(36, 6.2 * len(shown)))
    f = lambda z, k, i: z[k][i].astype(np.float64)
    for r, i in enumerate(shown):
        b, x, y = f(old, "traced", i), f(movies["exact"], "ours", i), f(movies["small"], "ours", i)
        t, e = tone(np.percentile(b, 98.5)), SCALE * b.mean()
        show(ax[r, 0], t(b), f"frame {i}: path traced, 1,024 samples")
        show(ax[r, 1], t(x), "now, 64 samples")
        show(ax[r, 2], t(y), "now, small patches flat, 64 samples")
        show(ax[r, 3], (x - b).mean(-1), f"now - path traced, +-{100 * SCALE:.0f} % of the image mean", cmap="RdBu_r", vmin=-e, vmax=e)
        show(ax[r, 4], (y - b).mean(-1), "small patches flat - path traced, same scale", cmap="RdBu_r", vmin=-e, vmax=e)
        show(ax[r, 5], (y - x).mean(-1), "small patches flat - now, same scale", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.tight_layout()
    fig.savefig(out, dpi=48)
    plt.close(fig)


def equal_chart(n, out):
    fig, axes = plt.subplots(1, 3, figsize=(21, 5))
    mean = lambda rows, who, spp, q: 100 * float(np.mean([r[who][spp][q] for r in rows]))
    lines = (("exact", "ours", "#257de0", "now"), ("small", "ours", "#f47230", "now, small patches flat"), ("exact", "traced", "#444444", "path tracer"))
    for ax, q, name in zip(axes, ("median", "l2", "blocks"), ("median absolute error of a pixel (% of the image mean)", "relative L2 error of the pixels (%)", "relative L2 error of 8 x 8 blocks (%)")):
        for (arm, who, c, text), shift in zip(lines, (8, -12, 8)):
            rows = n["equal"][arm]
            s = list(rows[0][who])
            y = [mean(rows, who, k, q) for k in s]
            ax.plot([int(k) for k in s], y, color=c, linewidth=2, marker="o", markersize=7, label=text)
            ax.annotate(text, (int(s[-1]), y[-1]), xytext=(6, shift), textcoords="offset points", fontsize=11, color="#191919")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("samples a pixel", color="#444444")
        ax.set_ylabel(name, color="#444444")
        ax.grid(color="#e6e6e6")
        ax.set_xlim(.8, 9000)
        ax.set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1,024"])
        ax.minorticks_off()
        t = [v for v in (1, 2, 5, 10, 20, 50, 100, 200) if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]]
        ax.set_yticks(t, [str(v) for v in t])
        for k in ("top", "right"):
            ax.spines[k].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def video(old, movies, out, size=320):
    from PIL import Image, ImageDraw
    pick, frames = np.linspace(0, old["traced"].shape[1] - 1, size).astype(int), []
    t = tone(np.percentile(old["traced"][0].astype(np.float64), 98.5))
    for i in range(len(old["traced"])):
        x = np.concatenate([(255 * t(v[i].astype(np.float64)))[pick][:, pick] for v in (movies["exact"]["ours"], movies["small"]["ours"], old["traced"])], 1).astype(np.uint8)
        im = Image.fromarray(x)
        d = ImageDraw.Draw(im)
        for k, text in enumerate(("now", "now, small patches flat", "path traced")):
            d.text((k * size + 8, 6), text, fill=(255, 255, 255))
        frames.append(im)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=83, loop=0, optimize=True)


def page(n, figures, commit):
    P, F = n["profiles"], n["frames"]
    w, e, s = (P[a]["all_512_1"] for a in ARMS)
    three = lambda f, k="all_512_1": [f(P[a][k]) for a in ARMS]
    ms = table(["ms a frame, median: WL150 / now / now with small patches flat", *RUNS.values()], [
        ["<b>whole frame</b>", *(" / ".join(f"<b>{v:,.0f}</b>" if j else f"{v:,.0f}" for j, v in enumerate(three(lambda p: p["median"]["total"], k))) for k in RUNS)],
        ["state build", *(" / ".join(f"{v:,.0f}" for v in three(lambda p: p["median"]["build"], k)) for k in RUNS)],
        ["image: camera pass and state read", *(" / ".join(f"{v:,.0f}" for v in three(lambda p: p["median"]["image"], k)) for k in RUNS)],
        ["slowest frame", *(" / ".join(f"{v:,.0f}" for v in three(lambda p: p["slowest"], k)) for k in RUNS)],
        ["path tracer with the same samples a pixel, same frames", *(f"{P['exact'][k]['median']['path_traced']:.0f}" for k in RUNS)]])
    stages = table(["Stage, all five groups move, 512 x 512, 1 sample (ms)", *(SHORT[a] for a in ARMS)], [[STAGES[k], *(f"{P[a]['all_512_1']['stages'][k]:.1f}" for a in ARMS)] for k in STAGES]
                   + [["largest device memory of torch (GB)", *(f"{P[a]['all_512_1']['memory_gb']:.1f}" for a in ARMS)]])
    share = lambda p, k: 100 * p["links"][k] / p["links"]["leaves"]
    kept = table(["What an edit leaves as it was, all five groups move", *(SHORT[a] for a in ARMS)], [
        ["link entries kept (%)", *(f"{100 * P[a]['all_512_1']['links']['entries_kept'] / P[a]['all_512_1']['links']['entries']:.0f}" for a in ARMS)],
        ["links between elements: made anew / tested again / kept (%)", *("{:.0f} / {:.0f} / {:.0f}".format(*(share(P[a]["all_512_1"], k) for k in ("leaves_rebuilt", "leaves_reevaluated", "leaves_kept"))) for a in ARMS)],
        ["patches whose factors c, a of the Global generator are made anew", *(f"{P[a]['all_512_1']['renewed']:.0f} of {P[a]['all_512_1']['patches']:,}" for a in ARMS)],
        ["Global generator's stage with kept factors / with all made anew (ms)", *(f"{P[a]['all_512_1']['stages']['generator']:.1f} / {n['all_factors'][a]['stages']['generator']:.1f}" for a in ARMS)]])
    light = table(["48 frames of the motion, 64 samples, against path tracing with 1,024 (medians, %)", *(SHORT[a] for a in ARMS)], [
        ["whole image: relative L2 of 8 x 8 blocks", *(f"{F[a]['whole']['blocks']:.2f}" for a in ARMS)], ["whole image: light", *(f"{F[a]['whole']['light']:+.2f}" for a in ARMS)],
        ["the part read from the state: blocks", *(f"{F[a]['state']['blocks']:.2f}" for a in ARMS)], ["the part read from the state: light", *(f"{F[a]['state']['light']:+.2f}" for a in ARMS)],
        ["against WL150's images of the same frames: blocks", *(f"{F[a]['against_wl150']['blocks']:.2f}" for a in ARMS)]])
    equal = lambda arm, who, spp, q: 100 * float(np.mean([r[who][spp][q] for r in n["equal"][arm]]))
    samples = table(["Error of one image against 8,192 path-traced samples, mean of three frames (%)", "median pixel", "relative L2, pixels", "relative L2, 8 x 8 blocks"],
                    [[f"{name}, {k} sample{'' if k == '1' else 's'}", f"{equal(arm, who, k, 'median'):.1f}", f"{equal(arm, who, k, 'l2'):.1f}", f"{equal(arm, who, k, 'blocks'):.2f}"]
                     for arm, who, name in (("exact", "ours", "now"), ("small", "ours", "now, small patches flat"), ("exact", "traced", "path tracer")) for k in n["equal"][arm][0][who]])
    R = n["rooms"]
    play = table(["Rooms of the Playground, before (WL150) / now", *R], [
        ["build after an edit, median (ms)", *("{wl150:.1f} / {wl150a:.1f}".format(**r["ms"]) for r in R.values())], ["draft image against path tracing, rms (%)", *(f"{r['image']['wl150']['rms_pct']:.2f} / {r['image']['wl150a']['rms_pct']:.2f}" for r in R.values())],
        ["the states of the two codes differ by, relative rms (%)", *(f"{r['states_pct']:.4f}" for r in R.values())]])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL150A: the frame of the moving Dining Room</title>", STYLE, "</head><body>",
         "<h1>WL150A: the frame of the moving Dining Room, four times faster (development)</h1>",
         f"<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>{'' if commit is None else f', commit {commit}'}); ten files of the training and of the camera pass are the uncommitted development code of worklog 140A. "
         f"No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>.</p>",
         f"<p><b>Result.</b> A frame with all five groups of objects moving, 512 x 512 pixels, one sample: {w['median']['total']:,.0f} ms in WL150, <b>{e['median']['total']:,.0f} ms</b> now with the same images, and <b>{s['median']['total']:,.0f} ms</b> "
         f"with an economy that is off by default and waits for the owner's decision (the smallest patches, 4 % of the area, hold the flux alone). Mitsuba's path tracer: {e['median']['path_traced']:.0f} ms for one sample, "
         f"{P['exact']['all_512_16']['median']['path_traced']:.0f} for 16. The pipeline is still {e['median']['total'] / P['exact']['all_512_16']['median']['path_traced']:.0f} times (as it is) and "
         f"{s['median']['total'] / P['exact']['all_512_16']['median']['path_traced']:.0f} times (with the economy) slower than the path tracer with 16 samples.</p>",
         "<p><b>A correction of WL150.</b> Its record and its page say that the caustic chains and the camera pass spent their time on Dr.Jit recording kernels in Python. That was wrong. The recorded kernels took about 18 ms each. "
         "Nine tenths of the 1,171 ms were the carrier's address of hits on meshes and the points of the charts, computed in torch surface by surface: 0.3 s for every set of hits, whatever their number.</p>",
         "<h2>Frame time while the objects move</h2>", ms, stages,
         "<h2>What was changed (runtime optimisation)</h2>",
         "<ul><li>Hits on meshes are addressed by a kernel for all surfaces at once, in the charts' own arithmetic; the charts stay the reference. The addresses are the same.</li>"
         "<li>The caustic chains start from points that are even in area on the triangles of their patches, not from the charts' maps. Same expectation, other points.</li>"
         "<li>The grid points of mesh patches for the covered parts are kept between frames.</li>"
         "<li>After an edit a link is tested again for a mesh only if one of its own segments meets the box of that mesh before or after the edit (it was: if the bundle is not separated from the box by one of its planes).</li></ul>",
         "<h2>What is reused (apart from the speed)</h2>", kept,
         "<p>The relation is reused exactly: the entries after an edit are those of a build from nothing (tests). The kept factors of the generator are an approximate reuse, as in WL149.</p>",
         "<h2>Is it the same light?</h2>", light, samples,
         f"<p>With small patches flat the images differ from those without by {n['small_against_exact']['blocks']:.2f} % (blocks, median of 48 frames), which is about what two draws of the caustic chains differ by.</p>",
         "<h2>The economy that waits for a decision</h2>",
         f"<p>Of the {e['patches']:,} patches the smallest {s['flat'] - e['flat']:,} that are not diffuse hold together less than 4 % of the area: chair legs, feet, handles. Each of them held up to 3,136 numbers a node for the direction of its light, "
         f"{e['memory_gb'] - s['memory_gb']:.1f} GB in all. With <code>small=0.04</code> they answer like diffuse patches of their mean albedo: the light they pass on keeps its amount and loses its direction. "
         "The camera and the caustic chains treat them as before, by their real response. It is a rule by the share of the area, not by a material's name. It is a lossy economy, which <code>docs/Architecture.md</code> rules out, so it is off unless asked for.</p>",
         "<h2>The rooms of the Playground with this code</h2>", play, f"<p>{n['tests']}</p>"]
    text = {"01": "Where the time of a frame goes: WL150, now, and now with small patches flat.", "02": "The two present arms at their own scale.",
            "03": "Three frames of the motion: path traced, now, now with small patches flat, and the differences on one scale.", "04": "Error by samples a pixel.", "05": "The motion (48 frames)."}
    return "\n".join(h + [f"<figure><img src='{f}'><figcaption><b>{f}</b>. {text[f[:2]]}</figcaption></figure>" for f in figures] + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "before", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    run, before, out = Path(a.results), Path(a.before), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n, old, movies = measure(run, before)
    figures = ["01_frame_time_by_stage_wl150_vs_now_vs_small_patches_flat.png", "02_frame_time_by_stage_now_enlarged.png", "03_three_frames_path_traced_vs_now_vs_small_patches_flat_with_error_maps.png",
               "04_error_by_samples_now_vs_small_patches_flat_vs_path_tracer.png", "05_motion_now_beside_small_patches_flat_beside_path_traced.gif"]
    stages_chart(n, out / figures[0])
    zoom_chart(n, out / figures[1])
    images(old, movies, out / figures[2])
    equal_chart(n, out / figures[3])
    video(old, movies, out / figures[4])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures,
                   frame_ms={a: {k: v["median"] for k, v in p.items()} for a, p in n["profiles"].items()}, frames=n["frames"], rooms=n["rooms"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/: commit {a.commit}, with ten uncommitted files of worklog 140A (results/coflo150/overlay_sha256.txt)",
                    sources="results/coflo150a/ and results/coflo150/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * SCALE:.0f} % of each frame's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print(json.dumps(dict(frame={a: round(p["all_512_1"]["median"]["total"], 1) for a, p in n["profiles"].items()}, frames=n["frames"], small_against_exact=n["small_against_exact"], rooms={k: (v["ms"], v["states_pct"]) for k, v in n["rooms"].items()}, tests=n["tests"]), indent=1))


if __name__ == "__main__":
    main()
