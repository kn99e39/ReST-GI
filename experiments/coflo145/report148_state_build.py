"""WL148: figures and reviewer package of the cost of a state build (first-hit readout, link coupling).

    python report148_state_build.py --results results/coflo148 --images results/coflo145/first_hit_dev --out evaluation/148

Reads the logs, timings and images of the measurement runs (untracked), writes the figures, numbers.json, index.html,
index.pdf, summary.json and manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from report146h_chain_records import REFERENCE, STYLE, Data, error, plt, print_pdf, show, table, tone

WORKLOG = "docs/worklogs/148_WORKLOG_STATE_BUILD_COST_AND_WHAT_AN_EDIT_LEAVES.md"
SCENES = ("near", "sss", "area", "glass", "cushion")
ARMS = {"before": "before WL148", "now": "WL148"}
COLOURS = {"before": "#f47230", "now": "#257de0"}
# stages of the backend by what they serve; the assembly is part of state_finalize
GROUPS = {"relation of the coupling": ("link_relation", "link_update"), "light through glass and mirrors": ("delta_chains",), "source state": ("state_source",),
          "surface, medium and glass responses": ("state_response", "spatial_weights", "medium_operator", "dielectric_operator"), "coupling": ("state_coupling",),
          "generator and its inputs": ("state_generator", "relations", "patch_geometry"), "rest": ()}
GROUP_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#b5b5b5")
# the median of the second to fourth of eight edits: the first compiles kernels, and the code before WL148 slows down after about five
TYPICAL, LATE = slice(1, 4), slice(4, None)


def timing(run, arm, scene):
    r = json.loads((run / f"final/timing_{arm}_{scene}.json").read_text())
    edits = [x for x in r["rows"] if "moved" in x]
    typical = sorted(edits[TYPICAL], key=lambda x: x["ms"])[1]                  # the stages are those of this one build
    groups = {g: float(sum(typical["stages"].get(k, 0.) for k in keys)) for g, keys in GROUPS.items() if keys}
    groups["rest"] = float(typical["ms"] - sum(groups.values()))                # (link_relation holds the time of its exposure)
    return dict(patches=r["patches"], first=r["rows"][0]["ms"], no_edit=r["rows"][1]["ms"], edits=[dict(moved=x["moved"], ms=x["ms"]) for x in edits],
                edit_median=typical["ms"], late_median=float(np.median([x["ms"] for x in edits[LATE]])), groups=groups,
                state_on=typical["mode"], reserved_gb=r["reserved"] / 2**30, peak_gb=max(x["peak"] for x in edits) / 2**30, entries=edits[-1]["entries"])


def robust(img, ref, cut=1.):
    """rms without the pixels of the largest ``cut`` percent of the differences (edges of lamps, reflections)."""
    d = np.sort(np.abs((img - ref).mean(-1)).ravel())
    return float(100 * np.sqrt((d[:int(d.size * (1 - cut / 100))] ** 2).mean()) / ref.mean())


class Images:
    def __init__(self, run, former):
        self.run, self.former = run / "final", former

    def start(self, scene):
        Z = np.load(self.run / f"draft_{scene}.npz")
        return Z["100:direct"].astype(np.float64) + Z["100:state"]

    def edited(self, scene, role):
        Z = np.load(self.run / f"edit_{role}_{scene}.npz")
        if role != "ref":
            return Z["direct"].astype(np.float64) + Z["state"]
        return Z["image"].astype(np.float64) if "image" in Z.files else sum(Z[k].astype(np.float64) for k in ("n0", "d1", "c1", "h"))

    def build_ms(self, scene, role):
        return float(np.load(self.run / f"edit_{role}_{scene}.npz")["build_ms"])


def frames(run, former):
    """Camera pass and state read of a frame of 16 samples a pixel (ms), WL147A and now, at the start pose."""
    log = (former / "camera_pass_with_records/frames_and_noise.log").read_text()
    old = {s: dict(camera=float(c), read=float(r), frame=float(f)) for s, c, r, f in re.findall(r"^(\w+): camera ([\d.]+) \+ read ([\d.]+) = frame ([\d.]+) ms", log, re.M)}
    return {s: dict(wl147a=old[s], now=json.loads((run / f"final/frames_{s}.json").read_text())["start pose"]) for s in SCENES}


def orders(run):
    """The state's part of the image of near against the reference's light of two to six events: learned and by explicit path orders."""
    rows = re.findall(r"^near (start|edited)\s+(.+?)\s+state part ([+-][\d.]+) % in the mean, rms ([\d.]+) %", (run / "checks/near_generator_or_flight.log").read_text(), re.M)
    out = {}
    for pose, name, mean, rms in rows:
        out.setdefault(name, {})[pose] = dict(mean_pct=float(mean), rms_pct=float(rms))
    full = re.findall(r"^(.+?)\s+strip against 6 events ([+-][\d.]+) %, against 24 events ([+-][\d.]+) %; whole image ([+-][\d.]+) %, ([+-][\d.]+) % \(rms ([\d.]+) %\)", (run / "checks/near_strip.log").read_text(), re.M)
    for name, s6, s24, _, mean, rms in full:
        out.setdefault(name, {}).update(edited_against_24_events=dict(mean_pct=float(mean), rms_pct=float(rms)), side_of_box_a_in_the_panel=dict(against_6_events_pct=float(s6), against_24_events_pct=float(s24)))
    return out


def measure(run, D, M, former):
    n = dict(unit="ms; a state build at the draft budget for the 256 x 256 viewport, edit_median: the second to fourth of eight edits, late_median: the fifth to eighth, each followed by a camera frame; both codes on the same GPU in turn",
             builds={s: {a: timing(run, a, s) for a in ARMS} for s in SCENES}, frames=frames(run, former), orders_of_near=orders(run), seeds={}, images={}, edited={}, kept={}, held={}, reference=REFERENCE)
    for s in SCENES:
        ref, now, old = D.reference(s), M.start(s), D.now(s)
        both = error(now, old)
        n["images"][s] = dict(wl146h=dict(error(old, ref), rms_without_largest_1pct=robust(old, ref)), wl148=dict(error(now, ref), rms_without_largest_1pct=robust(now, ref)),
                              wl148_against_wl146h=dict(rms_pct=both["rms_pct"], mean_pct=both["mean_pct"]))
        ref, up, new = (M.edited(s, r) for r in ("ref", "updated", "fresh"))
        d = (up - new).mean(-1)
        n["edited"][s] = dict(updated=dict(error(up, ref), rms_without_largest_1pct=robust(up, ref)), from_nothing=dict(error(new, ref), rms_without_largest_1pct=robust(new, ref)),
                              updated_against_from_nothing=dict(rms_pct=float(100 * np.sqrt((d ** 2).mean()) / new.mean()), largest_pixel_pct=float(100 * np.abs(d).max() / new.mean()),
                                                                mean_pct=float(100 * d.mean() / new.mean())),
                              build_ms=dict(updated=M.build_ms(s, "updated"), from_nothing=M.build_ms(s, "fresh")), poses=json.loads((run / f"final/edit_{s}.json").read_text()))
        n["kept"][s] = json.loads((run / f"final/kept_{s}.json").read_text())
        n["held"][s] = json.loads((run / f"final/held_{s}.json").read_text())
        n["seeds"][s] = json.loads((run / f"final/seeds_{s}.json").read_text())
    return n


def seconds(ms):
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def builds_chart(n, out):
    fig, ax = plt.subplots(figsize=(12, 4.9))
    for i, s in enumerate(SCENES):
        a, b = (n["builds"][s][k]["edit_median"] for k in ARMS)
        ax.plot((b, a), (i, i), color="#c9c9c9", linewidth=2, zorder=1)
        for k, v, side in (("before", a, 1), ("now", b, -1)):
            ax.scatter(v, i, s=110, color=COLOURS[k], zorder=2, label=ARMS[k] if i == 0 else None, edgecolors="white", linewidths=1.5)
            ax.text(v * (1.13 if side > 0 else 1 / 1.13), i, seconds(v), ha="left" if side > 0 else "right", va="center", fontsize=11, color="#191919")
    ax.set_yticks(range(len(SCENES)), [f"{s}\n{n['builds'][s]['now']['patches']:,} patches" for s in SCENES], fontsize=11)
    ax.invert_yaxis()
    ax.set_ylim(len(SCENES) - .5, -.5)
    ax.set_xscale("log")
    ax.set_xlim(25, 14000)
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000], ["30 ms", "100 ms", "300 ms", "1 s", "3 s", "10 s"])
    ax.minorticks_off()
    ax.set_xlabel("time of the state build after an edit (log scale)", color="#444444")
    ax.grid(axis="x", color="#e4e4e4", linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=11, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def stages_chart(n, out):
    """Stacked bars per scene, one panel for each code with its own time axis."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
    for ax, arm in zip(axes, ARMS):
        top = max(sum(max(v, 0.) for v in n["builds"][s][arm]["groups"].values()) for s in SCENES)
        for i, s in enumerate(SCENES):
            x = 0.
            for (g, v), c in zip(n["builds"][s][arm]["groups"].items(), GROUP_COLOURS):
                v = max(v, 0.)
                ax.barh(i, v, .62, left=x, color=c, edgecolor="white", linewidth=1.5, label=g if i == 0 else None)
                if v > .06 * top:
                    ax.text(x + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=10, color="#191919")
                x += v
            ax.text(x + .012 * top, i, f"{x:.0f} ms", va="center", fontsize=11, color="#191919")
        ax.set_xlim(0, 1.13 * top)
        ax.set_title(ARMS[arm], fontsize=13, loc="left")
        ax.set_xlabel("ms, stages of the build after an edit (each panel has its own scale)", color="#444444")
        ax.grid(axis="x", color="#e4e4e4", linewidth=.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(SCENES)), SCENES, fontsize=12)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(out, dpi=110)
    plt.close(fig)


def start_images(n, D, M, out):
    fig, ax = plt.subplots(len(SCENES), 5, figsize=(26, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref = D.reference(s)
        tm, e = tone(np.percentile(ref, 99.0 if s == "glass" else 99.5)), D.share * ref.mean()
        show(ax[i, 0], tm(ref), f"{s}: path traced")
        for j, (name, img, r) in enumerate((("WL146H", D.now(s), n["images"][s]["wl146h"]), ("WL148", M.start(s), n["images"][s]["wl148"]))):
            show(ax[i, 1 + j], tm(img), f"{name}, draft state")
            show(ax[i, 3 + j], (img - ref).mean(-1), f"{name}: difference (+-{e:.3g})\nrms {r['rms_pct']:.2f} %, mean {r['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Difference: image - path traced, mean over RGB; red = too bright; one scale, {100 * D.share:.1f} % of each scene's image mean", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=62)
    plt.close(fig)


def edited_images(n, D, M, out):
    fig, ax = plt.subplots(len(SCENES), 5, figsize=(26, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, up, new = (M.edited(s, r) for r in ("ref", "updated", "fresh"))
        tm, e, r = tone(np.percentile(ref, 99.0 if s == "glass" else 99.5)), D.share * ref.mean(), n["edited"][s]
        show(ax[i, 0], tm(D.reference(s)), f"{s} before the edit: path traced")
        show(ax[i, 1], tm(ref), "after the edit: path traced")
        show(ax[i, 2], tm(up), f"state updated in {r['build_ms']['updated']:.0f} ms *")
        show(ax[i, 3], (up - ref).mean(-1), f"updated - path traced (+-{e:.3g})\nrms {r['updated']['rms_pct']:.2f} %, mean {r['updated']['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
        d = r["updated_against_from_nothing"]
        show(ax[i, 4], (up - new).mean(-1), f"updated - built from nothing (+-{e:.3g})\nrms {d['rms_pct']:.3f} %, largest pixel {d['largest_pixel_pct']:.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Every object and the lamp of the scene moved at once. Mean over RGB; red = too bright; one scale, {100 * D.share:.1f} % of each image mean.   "
                 "* the first edit of the process: its time holds the compilation of kernels", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=62)
    plt.close(fig)


OWNERS = (("learned operators as loaded", "the angular operators by azimuth offset, one per material", "materials"),
          ("responses and spatial weights", "the angular operators as their singular directions, and the response of every spatial node", "materials and surfaces"),
          ("carrier (patches, addresses)", "the tables that give a point of a mesh its patch", "surfaces"),
          ("read response and joins", "the response that the camera reads, and the tables that join patches along their edges", "materials and surfaces"),
          ("response of the medium or the glass", "light from any boundary patch to any other, through the medium or the glass", "the object"),
          ("generator features", "the response features the learned Global generator reads", "materials"),
          ("source points", "the points at which the lamps' light is asked", "surfaces"),
          ("relation of the coupling", "links between patches with their visibility, form factors, bins", "pairs of patches: only links of the moved object, or that it blocks, are made again"),
          ("covers of resting objects", "the parts of a surface that an object rests on", "pairs of surfaces: only those near the moved object"),
          ("ray records", "light of the lamps through glass, mirrors and narrow lobes", "the pose: traced again"), ("read state", "what the camera reads; with a medium also the light that leaves its boundary after one event", "the pose: composed again"))


def page(n, figures, commit):
    e = lambda r: f"{r['rms_pct']:.2f} / {r['mean_pct']:+.2f}"
    B = n["builds"]
    builds = table(["Scene", "patches", "after an edit: before (ms)", "now (ms)", "ratio", "fifth to eighth edit in a row: before (ms)", "now", "without an edit: before (ms)", "now", "first build of a session: before (ms)", "now", "device memory reserved: before (GB)", "now"],
                   [[s, f"{B[s]['now']['patches']:,}", f"{B[s]['before']['edit_median']:,.0f}", f"{B[s]['now']['edit_median']:.0f}", f"{B[s]['before']['edit_median'] / B[s]['now']['edit_median']:.0f}",
                     f"{B[s]['before']['late_median']:,.0f}", f"{B[s]['now']['late_median']:.0f}", f"{B[s]['before']['no_edit']:,.0f}", f"{B[s]['now']['no_edit']:.0f}", f"{B[s]['before']['first']:,.0f}", f"{B[s]['now']['first']:,.0f}",
                     f"{B[s]['before']['reserved_gb']:.1f}", f"{B[s]['now']['reserved_gb']:.1f}"] for s in SCENES])
    frame = table(["Frame of 16 samples a pixel: camera pass + state read (ms)", *SCENES], [[name, *(f"{n['frames'][s][k]['camera']:.0f} + {n['frames'][s][k]['read']:.0f} = {n['frames'][s][k]['frame']:.0f}" for s in SCENES)] for k, name in (("wl147a", "WL147A"), ("now", "WL148"))])
    same = max(v for s in SCENES for v in n["seeds"][s]["read_state_relative_l2"].values())
    stages = table(["Stage after an edit, before / now (ms)", *SCENES], [[g, *(f"{B[s]['before']['groups'][g]:,.0f} / {B[s]['now']['groups'][g]:.0f}" for s in SCENES)] for g in GROUPS])
    kept = []
    for s in SCENES:
        by = {}
        for r in n["kept"][s]:
            by.setdefault(r["moved"], []).append(r)
        for name, rows in by.items():
            share = lambda a, b: f"{100 * np.mean([r[a] / r[b] for r in rows]):.0f} %"
            kept.append([f"{s}: {name}", f"{np.mean([r['leaves'] for r in rows]) / 1e6:.2f} M", share("leaves_kept", "leaves"), share("leaves_reevaluated", "leaves"), share("leaves_rebuilt", "leaves"),
                         f"{np.mean([r['entries'] for r in rows]) / 1e6:.2f} M", share("entries_kept", "entries")])
    kept = table(["Moved object", "links", "kept", "asked again (visibility)", "new", "entries of the coupling", "kept"], kept)
    held = table(["Part", "what it is", "belongs to", *(f"{s} (MB)" for s in SCENES)], [[k, what, whose, *(f"{n['held'][s]['held_mb'][k]:,.0f}" if n["held"][s]["held_mb"][k] >= .5 else "-" for s in SCENES)] for k, what, whose in OWNERS])
    images = table(["Scene", "start pose, WL146H: rms / mean (%)", "WL148: rms / mean (%)", "without the largest 1 % of the pixels: WL146H / WL148 (%)", "after the edit, updated: rms / mean (%)", "built from nothing", "updated against built from nothing: rms / largest pixel (%)"],
                   [[s, e(n["images"][s]["wl146h"]), e(n["images"][s]["wl148"]), f"{n['images'][s]['wl146h']['rms_without_largest_1pct']:.2f} / {n['images'][s]['wl148']['rms_without_largest_1pct']:.2f}",
                     e(n["edited"][s]["updated"]), e(n["edited"][s]["from_nothing"]),
                     f"{n['edited'][s]['updated_against_from_nothing']['rms_pct']:.3f} / {n['edited'][s]['updated_against_from_nothing']['largest_pixel_pct']:.2f}"] for s in SCENES])
    near = table(["State's part of <code>near</code> (light of two and more events), rms / mean in % of the reference's", "start pose, six events", "after the edit, six events", "after the edit, 24 events"],
                 [[name, *(e(r[k]) if k in r else "" for k in ("start", "edited", "edited_against_24_events"))] for name in ("learned Global part", "explicit orders 2 to 5", "explicit orders 2 to 6", "explicit orders 2 to 20") for r in (n["orders_of_near"][name],)])
    side = n["orders_of_near"]["learned Global part"]["side_of_box_a_in_the_panel"]
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL148: cost of the state build</title>", STYLE, "</head><body>",
         "<h1>WL148: the cost of a state build, and what an edit leaves as it is (development)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>). No protocol was frozen and no verdict is given. "
         f"Record: <code>{WORKLOG}</code>{'' if commit is None else f' (commit {commit})'}.</p>",
         "<p><b>What a state build is.</b> When an object or a lamp moves, the outgoing light of all surfaces is composed again: E1 = C S s from the source, the learned Global part E of the generator, and "
         "S (E1 + C S (E1 + E)) for the camera to read. A frame needs 16 to 41 ms (WL147A), so after an edit the viewer waited for this build.</p>",
         "<h2>Time of a build</h2>", builds,
         "<p>Eight edits in a row, objects of the scene moved in turn, a camera frame after each; the same random moves for both codes, to poses that no run had before (the code before WL148 compiles kernels for every new "
         "pose). 'After an edit': median of the second to fourth (the first compiles kernels). The first build of a session makes what is kept afterwards. Before WL148 the states of <code>near</code> and <code>sss</code> were "
         "formed in host memory, and after about five edits in a row their builds became slower still; why was not looked into. "
         "The present code keeps its times over 60 edits in a row (<code>near</code>, <code>sss</code>, <code>cushion</code>).</p>",
         f"<p>With the defaults no packet is traced in a build: another seed or a larger packet budget gives the same read state (relative difference at most {same:.1e} in all five scenes, the rounding of sums in single precision).</p>", frame,
         "<h2>Where the time goes</h2>", stages,
         "<h2>What belongs to an object and stays through an edit</h2>",
         "<p>The operators of the composition do not depend on the poses when they are written in the frames of the patches. Before WL148 most of them were sampled or multiplied out again in every build. "
         "Now they are made once, and an edit makes again only the entries of the coupling that the moved object takes part in or blocks, the ray records, and the states.</p>", held, kept,
         "<h2>Images</h2>", images,
         "<p>256 x 256, 64 camera samples, draft state, seed 100. The edit moves (and turns) every object and the lamp of the scene at once; its reference is path traced at the edited poses with the samples and the "
         "path depth of the reference at the start pose. In <code>near</code> that depth is six events, and the learned Global part of the checkpoint was trained on five. 'Explicit orders' below takes every path order from the "
         "one before it with the same S and C and no generator. Events on the near-mirror panel count in the reference and not in the state's orders. The red strip in figure 04 comes from that: it is the side of a box seen in "
         f"the panel, {side['against_6_events_pct']:+.0f} % against the reference of six events and {side['against_24_events_pct']:+.0f} % against one of 24.</p>", near]
    text = {"01": "State build after an edit in the five Playground scenes, before WL148 and now.", "02": "Stages of the build after an edit. The two panels have different scales.",
            "03": "Start pose: path traced, WL146H, WL148, and the differences on one scale. References: " + "; ".join(f"{s}: {REFERENCE[s]}" for s in SCENES) + ".",
            "04": "After an edit of every object and the lamp: path traced, the state updated by the build after the edit, and the same poses built from nothing."}
    h += [f"<figure><img src='{x}'><figcaption><b>{x}</b>. {text[x[:2]]}</figcaption></figure>" for x in figures]
    return "\n".join(h + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    run, D, out = Path(a.results), Data(a.images), Path(a.out)
    M = Images(run, D)
    out.mkdir(parents=True, exist_ok=True)
    n = measure(run, D, M, Path(a.images))
    figures = ["01_state_build_after_an_edit_before_and_after_wl148.png", "02_stages_of_the_state_build_before_and_after_wl148.png",
               "03_five_scenes_start_pose_path_traced_vs_wl146h_vs_wl148_with_error_maps.png", "04_five_scenes_after_an_edit_path_traced_vs_updated_state_with_error_maps.png"]
    builds_chart(n, out / figures[0])
    stages_chart(n, out / figures[1])
    start_images(n, D, M, out / figures[2])
    edited_images(n, D, M, out / figures[3])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures,
                   build_after_an_edit_ms={s: {k: round(n["builds"][s][k]["edit_median"], 1) for k in ARMS} for s in SCENES}, images=n["images"], edited={s: {k: v for k, v in n["edited"][s].items() if k != "poses"} for s in SCENES})
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-26", machine="local RTX 5080", code="canonical coflo/ and coflo_playground/",
                    sources="results/coflo148/final/ and results/coflo145/first_hit_dev/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * D.share:.1f} % of each scene's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print("package written:", out)


if __name__ == "__main__":
    main()
