"""WL148B: figures and reviewer package of the states that hold the numbers of a lobe (first-hit readout, link coupling).

    python report148b_lobes.py --results results/coflo148b/final --former results/coflo148 --images results/coflo145/first_hit_dev --out evaluation/148B

Reads the logs, timings and images of the measurement runs (untracked), writes the figures, numbers.json, index.html, index.pdf, summary.json and
manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from report146h_chain_records import REFERENCE, STYLE, Data, error, plt, print_pdf, show, table, tone
from report148a_host_work import SCENES, STAGES, bare
from report148_state_build import GROUP_COLOURS, robust

WORKLOG = "docs/worklogs/148B_WORKLOG_STATES_THAT_HOLD_THE_NUMBERS_OF_A_LOBE.md"
ARMS = {"wl149a": "before (WL149A)", "wl148b": "WL148B"}
COLOURS = {"wl149a": "#f47230", "wl148b": "#257de0"}
FINE = .1                                           # of the other error maps' scale: the differences between the two codes
SETTLED = 3                                         # edits of a run that are left out: they compile kernels and fill the memory pools


def timing(run, arm, scene):
    runs = [json.loads((run / f"timing_{arm}_{scene}_{k}.json").read_text()) for k in (1, 2)]
    edits = [[x for x in r["rows"] if "moved" in x][SETTLED:] for r in runs]
    rows = [x for e in edits for x in e]
    groups = {g: float(np.median([sum(x["stages"].get(k, 0.) for k in keys) for x in rows])) for g, keys in STAGES.items() if keys}
    ms = [x["ms"] for x in rows]
    return dict(patches=runs[0]["patches"], edits=len(rows), edit_median=float(np.median(ms)), quartiles=[float(np.percentile(ms, q)) for q in (25, 75)], runs=[float(np.median([x["ms"] for x in e])) for e in edits],
                no_edit=float(np.median([r["rows"][1]["ms"] for r in runs])), first=float(np.median([r["rows"][0]["ms"] for r in runs])), groups=dict(groups, rest=float(np.median(ms)) - sum(groups.values())),
                peak_gb=max(x["peak"] for x in rows) / 2 ** 30, reserved_gb=max(r["reserved"] for r in runs) / 2 ** 30, seeds=[r["seed"] for r in runs])


def points(run, scene):
    """The assembled read state of both codes at the same random points: relative rms and mean of the difference, over all points and patches."""
    a, b = (np.load(run / f"points_{arm}_{scene}.npz") for arm in ARMS)
    out = {}
    for k in range(4):
        x, y = (z[f"radiance_{k}"].astype(np.float64) for z in (a, b))
        out["start" if k == 0 else f"edit {k}"] = dict(rms=float(np.sqrt(((y - x) ** 2).mean()) / np.sqrt((x ** 2).mean())), mean=float((y - x).mean() / x.mean()))
    return out


def picture(run, name, start=False):
    Z = np.load(run / f"{name}.npz")
    if "100:direct" in Z.files:
        return Z["100:direct"].astype(np.float64) + Z["100:state"]
    return Z["start_direct" if start else "direct"].astype(np.float64) + Z["start_state" if start else "state"]


def edited_reference(former, scene):
    Z = np.load(former / "final" / f"edit_ref_{scene}.npz")
    return (Z["image"].astype(np.float64) if "image" in Z.files else sum(Z[k].astype(np.float64) for k in ("n0", "d1", "c1", "h"))).reshape(256, 256, 3)


def apart(a, b):
    d = (a - b).mean(-1)
    return dict(rms_pct=float(100 * np.sqrt((d ** 2).mean()) / b.mean()), mean_pct=float(100 * d.mean() / b.mean()), largest_pixel_pct=float(100 * np.abs(d).max() / b.mean()))


def measure(run, former, D, held):
    n = dict(unit="ms; a state build at the draft budget for the 256 x 256 viewport after a rigid edit: median over two runs of twelve edits less the first three, both codes on the same GPU in turn, the same edits for both",
             builds={s: {a: timing(run, a, s) for a in ARMS} for s in SCENES}, busy={s: {a: json.loads((run / f"busy_{a}_{s}.json").read_text()) for a in ARMS} for s in SCENES},
             frames={s: {a: json.loads((run / f"frames_{a}_{s}.json").read_text())["after an edit"] for a in ARMS} for s in SCENES}, points={s: points(run, s) for s in SCENES}, held=held, images={}, edited={}, reference=REFERENCE)
    for s in SCENES:
        for a in ARMS:
            for k in ("walls", "lines", "code"):
                n["busy"][s][a].pop(k, None)
        for key, ref, name in (("images", D.reference(s), "draft"), ("edited", edited_reference(former, s), "edited")):
            img = {a: picture(run, f"{name}_{a}_{s}") for a in ARMS}
            n[key][s] = dict({a: dict(error(v, ref), rms_without_largest_1pct=robust(v, ref)) for a, v in img.items()}, wl148b_against_before=apart(img["wl148b"], img["wl149a"]))
    return n


# -------------------------------------------------------------------------------------------------------- figures
def builds_chart(n, out):
    fig, ax = plt.subplots(figsize=(12, 4.9))
    top = max(n["builds"][s][a]["edit_median"] for s in SCENES for a in ARMS)
    for i, s in enumerate(SCENES):
        a, b = (n["builds"][s][k]["edit_median"] for k in ARMS)
        ax.plot((b, a), (i, i), color="#c9c9c9", linewidth=2, zorder=1)
        for k, v, other in (("wl149a", a, b), ("wl148b", b, a)):
            ax.scatter(v, i, s=110, color=COLOURS[k], zorder=2, label=ARMS[k] if i == 0 else None, edgecolors="white", linewidths=1.5)
            side = 1 if v > other or (v == other and k == "wl149a") else -1
            ax.text(v + side * .018 * top, i, f"{v:.1f} ms", ha="left" if side > 0 else "right", va="center", fontsize=11, color="#191919")
    ax.set_yticks(range(len(SCENES)), [f"{s}\n{n['builds'][s]['wl148b']['patches']:,} patches" for s in SCENES], fontsize=11)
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
    top, ticks, names = max(sum(max(v, 0.) for v in n["builds"][s]["wl149a"]["groups"].values()) for s in SCENES), [], []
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


def held_chart(n, out):
    """What an incident state holds, by the kind of patch, before and now."""
    kinds = (("flat", "diffuse patches: the flux", "#b5b5b5"), ("columns", "glossy patches", "#257de0"), ("mirror", "mirrors", "#f2a600"), ("full", "boundaries of media and glass", "#00b894"))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    top, ticks, names = max(sum(n["held"][s]["before_mb"].values()) for s in SCENES), [], []
    for i, s in enumerate(SCENES):
        for j, (key, label) in enumerate((("before_mb", "before"), ("now_mb", "WL148B"))):
            y, x = 2.5 * i + j, 0.
            for k, name, c in kinds:
                v = n["held"][s][key].get(k, 0.)
                ax.barh(y, v, .84, left=x, color=c, edgecolor="white", linewidth=1.5, label=name if i == j == 0 else None)
                if v > .035 * top:
                    ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=10, color="white" if k == "columns" else "#191919")
                x += v
            ax.text(x + .008 * top, y, f"{x:.0f} MB", va="center", fontsize=10.5, color="#191919")
            ticks.append(y)
            names.append(f"{s}: {label}")
    ax.set_yticks(ticks, names, fontsize=11)
    ax.set_ylim(max(ticks) + .7, -.7)
    ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("MB of an incident state", color="#444444")
    bare(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def images(n, key, refs, run, name, share, title, out):
    fig, ax = plt.subplots(len(SCENES), 6, figsize=(31, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, img = refs[s], {a: picture(run, f"{name}_{a}_{s}") for a in ARMS}
        tm, e, r = tone(np.percentile(ref, 99.0 if s == "glass" else 99.5)), share * ref.mean(), n[key][s]
        show(ax[i, 0], tm(ref), f"{s}: path traced")
        for j, a in enumerate(ARMS):
            show(ax[i, 1 + j], tm(img[a]), ARMS[a])
            show(ax[i, 3 + j], (img[a] - ref).mean(-1), f"{ARMS[a]} - path traced (+-{e:.3g})\nrms {r[a]['rms_pct']:.2f} %, mean {r[a]['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
        q = r["wl148b_against_before"]
        show(ax[i, 5], (img["wl148b"] - img["wl149a"]).mean(-1), f"WL148B - before, ten times finer (+-{FINE * e:.2g})\nrms {q['rms_pct']:.4f} %, largest pixel {q['largest_pixel_pct']:.3f} %", cmap="RdBu_r", vmin=-FINE * e, vmax=FINE * e)
    fig.suptitle(f"{title} Error maps: mean over RGB, red = too bright, +-{100 * share:.1f} % of the image mean (last column +-{100 * FINE * share:.2f} %)", fontsize=15, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=58)
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------- page
def page(n, figures, share, commit):
    B, e = n["builds"], lambda r: f"{r['rms_pct']:.2f} / {r['mean_pct']:+.2f}"
    pair = lambda f: [f"{f(s, 'wl149a')} / {f(s, 'wl148b')}" for s in SCENES]
    builds = table(["State build, before / WL148B", *SCENES], [
        ["after an edit, median (ms)", *(f"{B[s]['wl149a']['edit_median']:.1f} / <b>{B[s]['wl148b']['edit_median']:.1f}</b>" for s in SCENES)], ["its quartiles (ms)", *pair(lambda s, a: "{:.0f} to {:.0f}".format(*B[s][a]["quartiles"]))],
        ["without an edit (ms)", *pair(lambda s, a: f"{B[s][a]['no_edit']:.0f}")], ["first build of a session (ms)", *pair(lambda s, a: f"{B[s][a]['first']:,.0f}")],
        ["GPU works, kernels, copies and fills (ms)", *pair(lambda s, a: f"{n['busy'][s][a]['device_works_ms']:.0f}")], ["kernels, copies and fills", *pair(lambda s, a: f"{n['busy'][s][a]['launches']:.0f}")],
        ["largest memory of the tensors in a build (GB)", *pair(lambda s, a: f"{B[s][a]['peak_gb']:.1f}")], ["frame of 16 samples: camera + state read (ms)", *pair(lambda s, a: "{camera:.0f} + {read:.0f}".format(**n["frames"][s][a]))]])
    stages = table(["Stage after an edit, before / WL148B (ms)", *SCENES], [[g, *pair(lambda s, a: f"{B[s][a]['groups'][g]:.1f}")] for g in STAGES])
    H = n["held"]
    held = table(["What a patch holds at a spatial node", *SCENES], [
        ["glossy responses: patches x numbers", *("; ".join(f"{p} x {r}" for p, r in H[s]["columns"]) or "-" for s in SCENES)], ["mirrors: patches x numbers", *("; ".join(f"{p} x {r}" for p, r in H[s]["mirrors"]) or "-" for s in SCENES)],
        ["boundaries of media and glass: patches x numbers", *(f"{H[s]['full']} x 3136" if H[s]["full"] else "-" for s in SCENES)], ["diffuse patches x 1", *(f"{H[s]['flat']:,}" for s in SCENES)],
        ["an incident state, before / now (MB)", *(f"{sum(H[s]['before_mb'].values()):.0f} / {sum(H[s]['now_mb'].values()):.0f}" for s in SCENES)], ["an outgoing state, before / now (MB)", *(f"{H[s]['outgoing_before_mb']:.0f} / {H[s]['outgoing_now_mb']:.0f}" for s in SCENES)],
        ["a mirror's direction takes light from (numbers, mean)", *("; ".join(f"{v:.0f}" for v in H[s]["lists"]) or "-" for s in SCENES)]])
    pictures = table(["Image, rms / mean (%)", *SCENES], [
        ["start pose, before, against path tracing", *(e(n["images"][s]["wl149a"]) for s in SCENES)], ["start pose, WL148B", *(e(n["images"][s]["wl148b"]) for s in SCENES)],
        ["WL148B against before: rms / largest pixel", *("{rms_pct:.4f} / {largest_pixel_pct:.3f}".format(**n["images"][s]["wl148b_against_before"]) for s in SCENES)],
        ["after the edit of WL148, before", *(e(n["edited"][s]["wl149a"]) for s in SCENES)], ["after the edit, WL148B", *(e(n["edited"][s]["wl148b"]) for s in SCENES)],
        ["WL148B against before: rms / largest pixel", *("{rms_pct:.4f} / {largest_pixel_pct:.3f}".format(**n["edited"][s]["wl148b_against_before"]) for s in SCENES)],
        ["read state at a million random points, largest relative rms of four poses", *(f"{max(v['rms'] for v in n['points'][s].values()):.1e}" for s in SCENES)]])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL148B: states that hold the numbers of a lobe</title>", STYLE, "</head><body>", "<h1>WL148B: a state holds what a response uses of the light (development, runtime optimisation)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>"
         f"{'' if commit is None else f', commit {commit}'}). No protocol was frozen and no verdict is given. Record: <code>{WORKLOG}</code>. This is runtime optimisation: it makes the full composition of a state faster and does not add to what is kept through an edit.</p>",
         "<p><b>What changed.</b> A state held 3,136 direction nodes at every spatial node of a glossy or mirroring patch, and every step moved all of them. The response of such a patch acts on the light through its operator's largest singular directions only, some tens to some hundreds; "
         "so far they were formed inside the response and thrown away again. Now the state holds these numbers themselves, from where light lands to where it is read. A mirror keeps the direction nodes, but the coupling no longer writes down what it sends in all directions: a link entry adds up the few "
         "tens of numbers that its one direction takes light from. The operators and what they leave out are those of WL148.</p>",
         "<h2>Time of a build</h2>", builds, f"<p>Two runs a code of twelve random edits of the scene's objects in turn, a camera frame after each, the first three edits of a run left out; the same moves for both codes (seeds {B['near']['wl148b']['seeds'][0]}, {B['near']['wl148b']['seeds'][1]}), poses that no run had before. "
         "The time in which the GPU works does not include the ray tracing units.</p>", "<h2>Where the time goes</h2>", stages, "<h2>What a state holds</h2>", held, "<h2>Images and states</h2>", pictures,
         "<p>256 x 256, 64 camera samples, draft state, seed 100. The edit of WL148 moves every object and the lamp of the room at once. The read states of both codes were compared at the start pose and after three single edits.</p>"]
    text = {"01": "State build after an edit in the five Playground rooms, before and with WL148B.", "02": "Stages of the build after an edit.", "03": "Size of an incident state by the kind of patch. The outgoing states go down in the same proportion.",
            "04": "Start pose: path traced, both codes, and the differences. References: " + "; ".join(f"{s}: {REFERENCE[s]}" for s in SCENES) + ".", "05": "After an edit of every object and the lamp: path traced, both codes, and the differences."}
    h += [f"<figure><img src='{x}'><figcaption><b>{x}</b>. {text[x[:2]]}</figcaption></figure>" for x in figures]
    return "\n".join(h + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("results", "former", "images", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    run, former, D, out = Path(a.results), Path(a.former), Data(a.images), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = measure(run, former, D, {s: json.loads((run / f"held_{s}.json").read_text()) for s in SCENES})
    figures = ["01_state_build_after_an_edit_before_vs_wl148b.png", "02_stages_of_the_state_build_before_vs_wl148b.png", "03_size_of_a_state_by_kind_of_patch.png",
               "04_five_rooms_start_pose_path_traced_vs_before_vs_wl148b_with_error_maps.png", "05_five_rooms_after_an_edit_path_traced_vs_before_vs_wl148b_with_error_maps.png"]
    builds_chart(n, out / figures[0])
    stages_chart(n, out / figures[1])
    held_chart(n, out / figures[2])
    images(n, "images", {s: D.reference(s) for s in SCENES}, run, "draft", D.share, "Start pose.", out / figures[3])
    images(n, "edited", {s: edited_reference(former, s) for s in SCENES}, run, "edited", D.share, "Every object and the lamp of the room moved at once.", out / figures[4])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, D.share, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures,
                   build_after_an_edit_ms={s: {k: round(n["builds"][s][k]["edit_median"], 1) for k in ARMS} for s in SCENES}, images=n["images"], edited=n["edited"], points=n["points"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-26", machine="local RTX 5080", code=f"canonical coflo/ and coflo_playground/: commit {a.commit}; before: commit 4c1a0cc1",
                    sources="results/coflo148b/final/, results/coflo148/final/ and results/coflo145/first_hit_dev/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * D.share:.1f} % of each scene's image mean; between the codes a tenth of that",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    for s in SCENES:
        print(s, {a_: round(B["edit_median"], 1) for a_, B in n["builds"][s].items()}, "first", {a_: round(B["first"]) for a_, B in n["builds"][s].items()}, "points", max(v["rms"] for v in n["points"][s].values()), "edited", n["edited"][s]["wl148b_against_before"])
    print("package written:", out)


if __name__ == "__main__":
    main()
