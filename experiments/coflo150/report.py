"""WL150: figures, video and reviewer package of the Dining Room while its parts move.

    python report.py --results results/coflo150 --out evaluation/150 [--commit HASH]

Reads the profiles, images and logs of the runs (untracked), writes the figures, the video as a GIF, numbers.json, index.html, index.pdf, summary.json and manifest.json. Every number on the
page comes from numbers.json."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coflo145"))
from report146h_chain_records import STYLE, plt, print_pdf, show, table   # noqa: E402
from report148a_host_work import bare                                     # noqa: E402

WORKLOG = "docs/worklogs/150_WORKLOG_THE_DINING_ROOM_WHILE_ITS_PARTS_MOVE.md"
RUNS = {"all_512_1": "all five groups move, 512 x 512, 1 sample", "one_512_1": "one group moves, 512 x 512, 1 sample", "all_1024_1": "all five groups, 1024 x 1024, 1 sample", "all_512_16": "all five groups, 512 x 512, 16 samples"}
STAGES = {"edit": "move the meshes", "update": "links", "geometry": "generator's inputs", "source": "source light", "generator": "Global generator", "response": "responses", "coupling": "coupling",
          "chains": "caustic chains", "assemble": "assembly", "trace": "camera pass", "read": "state read"}
COLOURS = {"edit": "#8a8a8a", "update": "#257de0", "geometry": "#b9b9b9", "source": "#f2a600", "generator": "#7a4fd0", "response": "#00b894", "coupling": "#5aa9f8", "chains": "#d6453d", "assemble": "#c9c9c9", "trace": "#f58f7c",
           "read": "#404040"}
SCALE = .25                                         # of every error map: +- this share of the reference's mean


def l2(x, y):
    """Relative L2 with both images cut at the reference's 99.9th percentile (single bright samples of the path tracer would decide it), of pixels and of 8 x 8 blocks."""
    c = np.percentile(y, 99.9)
    a, b = np.minimum(x, c), np.minimum(y, c)
    block = lambda z: z.reshape(z.shape[0] // 8, 8, z.shape[1] // 8, 8, 3).mean((1, 3))
    f = lambda p, q: float(100 * np.sqrt(((p - q) ** 2).mean()) / q.mean())
    return dict(pixels=f(a, b), blocks=f(block(a), block(b)), light=float(100 * (x.mean() / y.mean() - 1)))


def measure(run):
    n = dict(profiles={}, frames=[])
    for k in (*RUNS, "all_512_1_exact"):
        d = json.loads((run / "profile" / f"{k}.json").read_text(encoding="utf8"))
        one = {s: float(np.median([r["edit"] if s == "edit" else {**r["stages"], **r["camera"]}.get(s, 0.) for r in d["rows"]])) for s in STAGES}
        links = {s: float(np.median([r["links"][s] for r in d["rows"]])) for s in ("moved_surfaces", "leaves", "leaves_rebuilt", "leaves_reevaluated", "leaves_kept", "entries", "entries_kept", "entries_new")}
        n["profiles"][k] = dict(median=d["median"], slowest=d["slowest"], stages=one, links=links, renewed=d["renewed"], patches=d["patches"], frames=d["frames"], spp=d["spp"], size=d["size"], memory_gb=d["memory_gb"],
                                totals=[r["total"] for r in d["rows"]], traced=[r["path_traced"] for r in d["rows"]], parts=d["parts"], flat=d["flat"], lobed=d["lobed"], chains=d["chains"], tolerance=d["tolerance"])
    m, e = np.load(run / "movie.npz"), np.load(run / "movie_exact.npz")
    f = lambda k, i, z=m: z[k][i].astype(np.float64)
    for i in range(len(m["ours"])):
        ours, traced = f("ours", i), f("traced", i)
        n["frames"].append(dict(frame=i, whole=l2(ours, traced), state=l2(ours - f("camera", i), traced - f("traced_one", i)), kept_against_new=l2(ours, f("ours", i, e))))
    n["frame_medians"] = {k: {q: float(np.median([r[k][q] for r in n["frames"]])) for q in ("pixels", "blocks", "light")} for k in ("whole", "state", "kept_against_new")}
    n["kept_worst_blocks"] = max(r["kept_against_new"]["blocks"] for r in n["frames"])
    n["equal"] = json.loads((run / "equal.json").read_text(encoding="utf8"))
    n["rooms"] = rooms(run / "rooms")
    log = [json.loads(line) for line in (run / "train_1" / "train.log").read_text(encoding="utf8").splitlines()]
    n["training"] = dict(checks=[r for r in log if r["event"] == "check"], still=next(r for r in log if r["event"] == "placements")["light_of_the_first_for_the_others"], seconds=log[-1]["seconds"],
                         settings=json.loads((run / "train_1" / "settings.json").read_text(encoding="utf8")))
    return n, m


def rooms(run):
    """The Playground's rooms with the code before (WL148C) and with this batch: a build after an edit, and the draft image of the start pose against path tracing."""
    from report146h_chain_records import Data, error
    from report148b_lobes import apart, picture
    D, out = Data("results/coflo145/first_hit_dev"), {}
    for s in ("near", "sss", "area", "glass", "cushion"):
        x = {a: picture(run, f"draft_{a}_{s}") for a in ("wl148c", "wl150")}
        p, q = (np.load(run / f"points_{a}_{s}.npz") for a in x)
        t = {a: [r["ms"] for r in json.loads((run / f"timing_{a}_{s}_1.json").read_text(encoding="utf8"))["rows"] if r["what"] not in ("first", "no edit")] for a in x}
        out[s] = dict(ms={a: float(np.median(v[3:])) for a, v in t.items()}, edits=len(t["wl150"]), image={a: {k: v for k, v in error(y, D.reference(s)).items() if k in ("rms_pct", "mean_pct")} for a, y in x.items()}, between=apart(x["wl150"], x["wl148c"]),
                      states_pct=float(100 * max(np.linalg.norm(p[f"radiance_{k}"].astype(np.float64) - q[f"radiance_{k}"]) / np.linalg.norm(p[f"radiance_{k}"].astype(np.float64)) for k in range(4))))
    return out


def tone(top):
    return lambda x: np.clip(np.nan_to_num(x) / top, 0, 1) ** (1 / 2.2)


def images(m, out, frames):
    fig, ax = plt.subplots(len(frames), 5, figsize=(30, 6.2 * len(frames)))
    f = lambda k, i: m[k][i].astype(np.float64)
    for r, i in enumerate(frames):
        a, b, sa, sb = f("ours", i), f("traced", i), f("ours", i) - f("camera", i), f("traced", i) - f("traced_one", i)
        t, ts, e = tone(np.percentile(b, 98.5)), tone(np.percentile(sb, 98.5)), SCALE * b.mean()
        show(ax[r, 0], t(a), f"frame {i}: CoFLO with the trained generator, 64 samples")
        show(ax[r, 1], t(b), "path traced, 1,024 samples, at most 7 events")
        show(ax[r, 2], (a - b).mean(-1), f"CoFLO - path traced, +-{100 * SCALE:.0f} % of the image mean", cmap="RdBu_r", vmin=-e, vmax=e)
        show(ax[r, 3], ts(sa), "CoFLO, light read from the state")
        show(ax[r, 4], ts(sb), "path traced, light of two and more events")
    fig.tight_layout()
    fig.savefig(out, dpi=55)
    plt.close(fig)


def stages_chart(n, out):
    fig, ax = plt.subplots(figsize=(15, 5.4))
    for j, (k, name) in enumerate(RUNS.items()):
        p, x = n["profiles"][k], 0.
        for s in STAGES:
            v = p["stages"][s]
            ax.barh(j, v, .66, left=x, color=COLOURS[s], edgecolor="white", linewidth=1, label=STAGES[s] if j == 0 else None)
            if v > 34:
                ax.text(x + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=9.5, color="white" if s in ("update", "chains", "generator", "read") else "#191919")
            x += v
        ax.text(x + 12, j, f"{p['median']['total']:,.0f} ms\n(path tracer, same samples: {p['median']['path_traced']:.0f} ms)", va="center", fontsize=10.5, color="#191919")
    ax.set_yticks(range(len(RUNS)), [v.replace(", ", ",\n", 1) for v in RUNS.values()], fontsize=10.5)
    ax.set_ylim(len(RUNS) - .5, -.6)
    ax.set_xlim(0, 1.24 * max(n["profiles"][k]["median"]["total"] for k in RUNS))
    ax.set_xlabel("ms a frame while the objects move, medians of the stages, each awaited", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, .87))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def frames_chart(n, out):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    for k, c, text in (("all_512_1", "#257de0", "all five groups move"), ("one_512_1", "#f47230", "one group moves")):
        t = n["profiles"][k]["totals"]
        ax.plot(range(len(t)), t, color=c, linewidth=2, label=text)
    t = n["profiles"]["all_512_1"]["traced"]
    ax.plot(range(len(t)), t, color="#444444", linewidth=2, label="path tracer, 1 sample, same frames")
    ax.set_ylim(0, 1.12 * max(n["profiles"]["all_512_1"]["totals"]))
    ax.set_xlabel("frame of the motion", color="#444444")
    ax.set_ylabel("ms a frame, 512 x 512, 1 sample", color="#444444")
    ax.grid(axis="y", color="#e6e6e6")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="center right", frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def equal_chart(n, out):
    fig, axes = plt.subplots(1, 3, figsize=(21, 5))
    mean = lambda who, spp, q: 100 * float(np.mean([r[who][spp][q] for r in n["equal"]]))
    for ax, q, name in zip(axes, ("median", "l2", "blocks"), ("median absolute error of a pixel (% of the image mean)", "relative L2 error of the pixels (%)", "relative L2 error of 8 x 8 blocks (%)")):
        for who, c, text in (("ours", "#257de0", "CoFLO, trained generator"), ("traced", "#444444", "path tracer")):
            s = list(n["equal"][0][who])
            y = [mean(who, k, q) for k in s]
            ax.plot([int(k) for k in s], y, color=c, linewidth=2, marker="o", markersize=7, label=text)
            ax.annotate(text, (int(s[-1]), y[-1]), xytext=(6, 6), textcoords="offset points", fontsize=11, color="#191919")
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


def training_chart(n, out):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    c = n["training"]["checks"]
    for k, colour, text in (("patch", "#257de0", "flux per patch"), ("bin", "#f47230", "per patch and direction bin"), ("place", "#00b894", "per place on the patch")):
        y = [100 * r[k] for r in c]
        ax.plot([r["step"] for r in c], y, color=colour, linewidth=2, marker="o", markersize=6)
        ax.annotate(f"{text}: {y[-1]:.1f} %", (c[-1]["step"], y[-1]), xytext=(8, -4), textcoords="offset points", fontsize=11, color="#191919")
    still = 100 * float(np.mean(n["training"]["still"]))
    ax.axhline(still, color="#444444", linestyle="--", linewidth=1.4)
    ax.text(2300, still * .84, f"the light of another placement in its place: {still:.1f} % per patch", fontsize=11, color="#444444")
    ax.set_yscale("log")
    ax.set_xlim(0, 1.36 * c[-1]["step"])
    ax.set_xlabel("training step", color="#444444")
    ax.set_ylabel("relative L2 error (%), 8 unseen placements", color="#444444")
    ax.grid(axis="y", color="#e6e6e6")
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def video(m, out, size=384):
    from PIL import Image, ImageDraw
    pick, frames = np.linspace(0, m["ours"].shape[1] - 1, size).astype(int), []
    t = tone(np.percentile(m["traced"][0].astype(np.float64), 98.5))
    for a, b in zip(m["ours"], m["traced"]):
        x = np.concatenate([(255 * t(v.astype(np.float64)))[pick][:, pick] for v in (a, b)], 1).astype(np.uint8)
        im = Image.fromarray(x)
        d = ImageDraw.Draw(im)
        d.text((8, 6), "CoFLO, trained generator", fill=(255, 255, 255))
        d.text((size + 8, 6), "path traced", fill=(255, 255, 255))
        frames.append(im)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=83, loop=0, optimize=True)


def page(n, figures, commit):
    P, F, T = n["profiles"], n["frame_medians"], n["training"]
    a, x, one = P["all_512_1"], P["all_512_1_exact"], P["one_512_1"]
    ms = table(["ms a frame, median", *RUNS.values()], [[label, *(f"{P[k]['median'][q]:,.0f}" for k in RUNS)] for q, label in (("total", "<b>whole frame</b>"), ("edit", "move the meshes"), ("build", "state build"), ("image", "image: camera pass and state read"))]
               + [["slowest frame", *(f"{P[k]['slowest']:,.0f}" for k in RUNS)], ["path tracer with the same samples a pixel, same frames", *(f"{P[k]['median']['path_traced']:.0f}" for k in RUNS)]]
               + [[STAGES[s], *(f"{P[k]['stages'][s]:.1f}" for k in RUNS)] for s in STAGES])
    kept = table(["What an edit leaves as it was", "all five groups move", "one group moves"], [
        ["patches whose costly factors (c, a) of the Global generator are made anew", *(f"{p['renewed']:.0f} of {p['patches']:,}" for p in (a, one))],
        ["link entries kept", *(f"{100 * p['links']['entries_kept'] / p['links']['entries']:.0f} % of {p['links']['entries']:,.0f}" for p in (a, one))],
        ["links between elements: made anew / tested again / kept", *("{:.0f} / {:.0f} / {:.0f} %".format(*(100 * p["links"][k] / p["links"]["leaves"] for k in ("leaves_rebuilt", "leaves_reevaluated", "leaves_kept"))) for p in (a, one))]])
    equal = lambda who, spp, q: 100 * float(np.mean([r[who][spp][q] for r in n["equal"]]))
    errors = table(["Error against 8,192 path-traced samples, mean of three frames (%)", "median pixel", "relative L2, pixels", "relative L2, 8 x 8 blocks"], [[f"{name}, {s} sample{'' if s == '1' else 's'}", f"{equal(w, s, 'median'):.1f}", f"{equal(w, s, 'l2'):.1f}", f"{equal(w, s, 'blocks'):.2f}"]
                    for w, name in (("ours", "CoFLO"), ("traced", "path tracer")) for s in n["equal"][0][w]])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL150: the Dining Room while its parts move</title>", STYLE, "</head><body>",
         "<h1>WL150: the Dining Room while its parts move (development)</h1>",
         f"<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>{'' if commit is None else f', commit {commit}'}); ten files of the training and of the camera pass are the uncommitted development code of worklog 140A. "
         f"No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>.</p>",
         f"<p><b>Result.</b> With all five groups of objects moving in every frame a frame of 512 x 512 pixels takes {a['median']['total']:,.0f} ms: {a['median']['build']:,.0f} for the state, {a['median']['image']:.0f} for the image. "
         f"Mitsuba's path tracer needs {a['median']['path_traced']:.0f} ms for one sample a pixel on the same frames. At present the pipeline has no advantage in time over path tracing in this scene. "
         f"{a['stages']['chains'] + a['stages']['trace']:,.0f} ms of the frame are the caustic chains and the camera pass, which run through Dr.Jit: it records their kernels in Python anew at every launch, and the kernels themselves run for a few milliseconds.</p>",
         "<p><b>Scene.</b> Dining Room of the Dynamic Neural Radiosity release (geometry by Wig42, CC BY 3.0): 53 meshes, 269,538 triangles, 15 materials, lit by an environment map through blinds. Moving: two ceramic groups on the table, the painting, two lamps. "
         f"State: {a['patches']:,} patches, {a['links']['entries'] / 1e6:.1f} million link entries.</p>",
         "<h2>Frame time while the objects move</h2>", ms, "<h2>What is reused (apart from the speed)</h2>", kept,
         f"<p>Making all factors anew in every frame in place of the changed ones costs {x['stages']['generator']:.1f} ms in place of {a['stages']['generator']:.1f} for the Global generator: the selective update works, and it saves {x['stages']['generator'] - a['stages']['generator']:.1f} ms here, since most of that stage is not the factors. "
         f"What the kept factors change in the image: {F['kept_against_new']['blocks']:.2f} % (blocks, median of {len(n['frames'])} frames; largest {n['kept_worst_blocks']:.2f} %).</p>",
         "<h2>Is it the right light?</h2>", f"<p>{len(n['frames'])} frames of the motion, 64 samples, against path tracing with 1,024: relative L2 of 8 x 8 blocks {F['whole']['blocks']:.1f} % (median), light {F['whole']['light']:+.1f} %; of the light read from the state alone {F['state']['blocks']:.1f} %, {F['state']['light']:+.1f} %. "
         f"The generator was trained on {T['settings']['steps'] // T['settings']['steps_per_record']:,} random placements in {T['seconds'] / 60:.0f} minutes; these frames were not among them.</p>", errors,
         "<p>The two columns on the right are decided by the few pixels with the largest errors, the noise of the direct light (sun through the blinds, highlights), which both methods sample in much the same way. The median pixel tells of the indirect light, which CoFLO reads from the state without noise.</p>"]
    R = n["rooms"]
    h += ["<h2>The rooms of the Playground with this code</h2>", table(["before (WL148C) / now", *R], [
        ["build after an edit, median (ms)", *("{wl148c:.1f} / {wl150:.1f}".format(**r["ms"]) for r in R.values())], ["draft image against path tracing, rms (%)", *(f"{r['image']['wl148c']['rms_pct']:.2f} / {r['image']['wl150']['rms_pct']:.2f}" for r in R.values())],
        ["the states of the two codes differ by, relative rms (%)", *(f"{r['states_pct']:.4f}" for r in R.values())]]),
          "<p>Only <code>cushion</code> has uneven mesh patches, whose links are measured in a new way: its image is a little further from path tracing than before.</p>"]
    text = {"01": "Three frames of the motion: CoFLO, path traced, the difference, and the light of two and more scattering events alone.", "02": "Where the time of a frame goes.", "03": "Every frame of the motion.", "04": "Error by samples a pixel.",
            "05": "Training: error on eight placements that were never trained on.", "06": "The motion (48 frames)."}
    return "\n".join(h + [f"<figure><img src='{f}'><figcaption><b>{f}</b>. {text[f[:2]]}</figcaption></figure>" for f in figures] + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    run, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n, m = measure(run)
    figures = ["01_three_frames_coflo_vs_path_traced_with_error_maps.png", "02_frame_time_by_stage_while_objects_move.png", "03_frame_time_of_every_frame.png", "04_error_by_samples_coflo_vs_path_tracer.png", "05_training_error_on_unseen_placements.png",
               "06_motion_coflo_beside_path_traced.gif"]
    images(m, out / figures[0], (0, 16, 32))
    stages_chart(n, out / figures[1])
    frames_chart(n, out / figures[2])
    equal_chart(n, out / figures[3])
    training_chart(n, out / figures[4])
    video(m, out / figures[5])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures, frame_ms={k: v["median"] for k, v in n["profiles"].items()}, frames=n["frame_medians"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/: commit {a.commit}, with ten uncommitted files of worklog 140A (results/coflo150/overlay_sha256.txt)", sources="results/coflo150/ (not tracked)",
                    error_scale=f"CoFLO - path traced, mean over RGB, +-{100 * SCALE:.0f} % of each frame's image mean", files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print(json.dumps(dict(frames=n["frame_medians"], kept_worst=n["kept_worst_blocks"]), indent=1))


if __name__ == "__main__":
    main()
