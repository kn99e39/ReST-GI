"""WL148A: figures and reviewer package of the host's share of a state build (first-hit readout, link coupling).

    python report148a_host_work.py --results results/coflo148a --former results/coflo148 --images results/coflo145/first_hit_dev --out evaluation/148A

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
from report148_state_build import GROUP_COLOURS, GROUPS, Images, robust

WORKLOG = "docs/worklogs/148A_WORKLOG_HOST_WORK_OF_A_STATE_BUILD.md"
SCENES = ("near", "sss", "area", "glass", "cushion")
ARMS = {"wl148": "WL148", "now": "WL148A"}
COLOURS = {"wl148": "#f47230", "now": "#257de0"}
WAITING, RAYS = "#d9d9d9", "#f2a900"
STAGES = {g: (*keys, "state_chains") if g == "light through glass and mirrors" else keys for g, keys in GROUPS.items()}
TYPICAL, LATE = slice(1, 4), slice(4, None)                         # edits, as in WL148: the first one compiles kernels


def timing(run, arm, scene):
    r = json.loads((run / f"timing_{arm}_{scene}.json").read_text())
    edits = [x for x in r["rows"] if "moved" in x]
    typical = sorted(edits[TYPICAL], key=lambda x: x["ms"])[1]                  # the stages are those of this one build
    groups = {g: float(sum(typical["stages"].get(k, 0.) for k in keys)) for g, keys in STAGES.items() if keys}
    groups["rest"] = float(typical["ms"] - sum(groups.values()))
    return dict(patches=r["patches"], first=r["rows"][0]["ms"], no_edit=r["rows"][1]["ms"], edits=[dict(moved=x["moved"], ms=x["ms"], apply_ms=x["apply_ms"]) for x in edits],
                edit_median=typical["ms"], late_median=float(np.median([x["ms"] for x in edits[LATE]])), apply_ms=float(np.median([x["apply_ms"] for x in edits])), groups=groups,
                reserved_gb=r["reserved"] / 2**30, peak_gb=max(x["peak"] for x in edits) / 2**30, entries=edits[-1]["entries"], seed=r["seed"])


def busy(run, arm, scene):
    """Time of a build, and of it the time in which the device works: kernels, copies and fills (the profiler's time line) and the rays that the
    ray tracing units follow, which that time line does not hold (timed by marks on the device's queue)."""
    r, rays = (json.loads((run / f"{name}_{arm}_{scene}.json").read_text()) for name in ("busy", "rays"))
    return dict({k: r[k] for k in ("wall_ms", "returned_ms", "with_profiler_ms", "launches", "waits")}, kernels_ms=r["device_works_ms"], rays_ms=rays["rays_ms"], ray_launches=rays["launches"],
                device_works_ms=min(r["device_works_ms"] + rays["rays_ms"], r["wall_ms"]))


class Pictures(Images):
    """Images of this batch, with the references and the poses of WL148; the former code's images are those of WL148."""

    def __init__(self, run, former):
        self.run, self.last = run, former / "final"
        self.lamps = {s: np.load(run / f"lamps_{s}.npz") for s in SCENES}

    def wl148(self, scene):
        Z = np.load(self.last / f"draft_{scene}.npz")
        return Z["100:direct"].astype(np.float64) + Z["100:state"]

    def edited(self, scene, role):
        if role != "ref":
            return super().edited(scene, role)
        Z = np.load(self.last / f"edit_ref_{scene}.npz")
        return Z["image"].astype(np.float64) if "image" in Z.files else sum(Z[k].astype(np.float64) for k in ("n0", "d1", "c1", "h"))

    def white(self, scene, ref, pose):
        """The radiance shown as white: the 99.5th percentile (99th in glass, for its caustic) of the pixels that see no lamp."""
        return float(np.percentile(ref[self.lamps[scene][pose] == 0], 99.0 if scene == "glass" else 99.5))


def measure(run, former, D, M):
    n = dict(unit="ms; a state build at the draft budget for the 256 x 256 viewport, edit_median: the second to fourth of eight edits, late_median: the fifth to eighth, each followed by a camera frame; both codes on the same GPU in turn",
             builds={s: {a: timing(run, a, s) for a in ARMS} for s in SCENES}, limits={s: {a: busy(run, a, s) for a in ARMS} for s in SCENES},
             frames={s: {a: json.loads((run / f"frames_{a}_{s}.json").read_text()) for a in ARMS} for s in SCENES}, images={}, edited={}, seeds={}, same={}, kept={}, white={}, reference=REFERENCE)
    for s in SCENES:
        ref, now, old = D.reference(s), M.start(s), M.wl148(s)
        both = error(now, old)
        n["images"][s] = dict(wl148=dict(error(old, ref), rms_without_largest_1pct=robust(old, ref)), wl148a=dict(error(now, ref), rms_without_largest_1pct=robust(now, ref)),
                              wl148a_against_wl148=dict(rms_pct=both["rms_pct"], mean_pct=both["mean_pct"]))
        n["white"][s] = dict(start=M.white(s, ref, "start"))
        ref, up, new = (M.edited(s, r) for r in ("ref", "updated", "fresh"))
        n["white"][s]["edited"] = M.white(s, ref, "edited")
        d = (up - new).mean(-1)
        n["edited"][s] = dict(updated=dict(error(up, ref), rms_without_largest_1pct=robust(up, ref)), from_nothing=dict(error(new, ref), rms_without_largest_1pct=robust(new, ref)),
                              updated_against_from_nothing=dict(rms_pct=float(100 * np.sqrt((d ** 2).mean()) / new.mean()), largest_pixel_pct=float(100 * np.abs(d).max() / new.mean()), mean_pct=float(100 * d.mean() / new.mean())),
                              build_ms=dict(updated=M.build_ms(s, "updated"), from_nothing=M.build_ms(s, "fresh")))
        n["seeds"][s] = json.loads((run / f"seeds_{s}.json").read_text())
        n["same"][s] = float(re.search(r"relative L2 difference ([\d.e+-]+)", (run / f"logs/updated_same_{s}.log").read_text()).group(1))
        n["kept"][s] = json.loads((run / f"kept_{s}.json").read_text())
    n["first_build_cold_kernels_ms"] = {s: json.loads((run / f"cold_{s}.json").read_text())["rows"][0]["ms"] for s in SCENES}
    return n


def bare(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#e4e4e4", linewidth=.8)
    ax.set_axisbelow(True)


def builds_chart(n, out):
    fig, ax = plt.subplots(figsize=(12, 4.9))
    top = max(n["builds"][s]["wl148"]["edit_median"] for s in SCENES)
    for i, s in enumerate(SCENES):
        a, b = (n["builds"][s][k]["edit_median"] for k in ARMS)
        ax.plot((b, a), (i, i), color="#c9c9c9", linewidth=2, zorder=1)
        for k, v, side in (("wl148", a, 1), ("now", b, -1)):
            ax.scatter(v, i, s=110, color=COLOURS[k], zorder=2, label=ARMS[k] if i == 0 else None, edgecolors="white", linewidths=1.5)
            ax.text(v + side * .018 * top, i, f"{v:.0f} ms", ha="left" if side > 0 else "right", va="center", fontsize=11, color="#191919")
    ax.set_yticks(range(len(SCENES)), [f"{s}\n{n['builds'][s]['now']['patches']:,} patches" for s in SCENES], fontsize=11)
    ax.set_ylim(len(SCENES) - .5, -.5)
    ax.set_xlim(0, 1.1 * top)
    ax.set_xlabel("time of the state build after an edit (ms)", color="#444444")
    bare(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=11, handletextpad=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def limits_chart(n, out):
    """Per scene one bar for each code: the part of the build in which the device works, on kernels and on rays, and the rest, in which it has nothing to do."""
    fig, ax = plt.subplots(figsize=(12, 5.6))
    top = max(n["limits"][s]["wl148"]["wall_ms"] for s in SCENES)
    ticks, names = [], []
    for i, s in enumerate(SCENES):
        for j, a in enumerate(ARMS):
            r, y = n["limits"][s][a], 2.5 * i + j
            x = 0.
            for v, c, ink, label in ((r["kernels_ms"], COLOURS["now"], "white", "GPU: kernels, copies, fills"), (r["rays_ms"], RAYS, "#191919", "GPU: rays (OptiX)"),
                                     (r["wall_ms"] - r["device_works_ms"], WAITING, "#191919", "the GPU waits for the host")):
                ax.barh(y, v, .84, left=x, color=c, edgecolor="white", linewidth=1.5, label=label if i == j == 0 else None)
                if v > .03 * top:
                    ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=10, color=ink)
                x += v
            ax.text(r["wall_ms"] + .012 * top, y, f"{r['wall_ms']:.0f} ms, {r['waits']:.0f} waits of the host", va="center", fontsize=10, color="#191919")
            ticks.append(y)
            names.append(f"{s}: {ARMS[a]}")
    ax.set_yticks(ticks, names, fontsize=11)
    ax.set_ylim(max(ticks) + .7, -.7)
    ax.set_xlim(0, 1.24 * top)
    ax.set_xlabel("ms of a state build after an edit", color="#444444")
    bare(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def stages_chart(n, out):
    """Stacked bars per scene, one panel for each code, on one time axis."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True, sharex=True)
    top = max(sum(max(v, 0.) for v in n["builds"][s][a]["groups"].values()) for s in SCENES for a in ARMS)
    for ax, arm in zip(axes, ARMS):
        for i, s in enumerate(SCENES):
            x = 0.
            for (g, v), c in zip(n["builds"][s][arm]["groups"].items(), GROUP_COLOURS):
                v = max(v, 0.)
                ax.barh(i, v, .62, left=x, color=c, edgecolor="white", linewidth=1.5, label=g if i == 0 else None)
                if v > .04 * top:
                    ax.text(x + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=10, color="#191919")
                x += v
            ax.text(x + .012 * top, i, f"{x:.0f} ms", va="center", fontsize=11, color="#191919")
        ax.set_xlim(0, 1.13 * top)
        ax.set_title(ARMS[arm], fontsize=13, loc="left")
        ax.set_xlabel("ms, stages of the build after an edit", color="#444444")
        bare(ax)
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
        tm, e = tone(n["white"][s]["start"]), D.share * ref.mean()
        show(ax[i, 0], tm(ref), f"{s}: path traced")
        for j, (name, img, r) in enumerate((("WL148", M.wl148(s), n["images"][s]["wl148"]), ("WL148A", M.start(s), n["images"][s]["wl148a"]))):
            show(ax[i, 1 + j], tm(img), f"{name}, draft state")
            show(ax[i, 3 + j], (img - ref).mean(-1), f"{name}: difference (+-{e:.3g})\nrms {r['rms_pct']:.2f} %, mean {r['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Difference: image - path traced, mean over RGB; red = too bright; one scale, {100 * D.share:.1f} % of each scene's image mean. Exposure from the pixels that see no lamp", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=62)
    plt.close(fig)


def edited_images(n, D, M, out):
    fig, ax = plt.subplots(len(SCENES), 5, figsize=(26, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, up, new = (M.edited(s, r) for r in ("ref", "updated", "fresh"))
        tm, e, r = tone(n["white"][s]["edited"]), D.share * ref.mean(), n["edited"][s]
        show(ax[i, 0], tm(D.reference(s)), f"{s} before the edit: path traced")
        show(ax[i, 1], tm(ref), "after the edit: path traced")
        show(ax[i, 2], tm(up), "after the edit: state updated")
        show(ax[i, 3], (up - ref).mean(-1), f"updated - path traced (+-{e:.3g})\nrms {r['updated']['rms_pct']:.2f} %, mean {r['updated']['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
        d = r["updated_against_from_nothing"]
        show(ax[i, 4], (up - new).mean(-1), f"updated - built from nothing (+-{e:.3g})\nrms {d['rms_pct']:.3f} %, largest pixel {d['largest_pixel_pct']:.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Every object and the lamp of the scene moved at once. Mean over RGB; red = too bright; one scale, {100 * D.share:.1f} % of each image mean. Exposure from the pixels that see no lamp", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=62)
    plt.close(fig)


def page(n, figures, commit):
    e = lambda r: f"{r['rms_pct']:.2f} / {r['mean_pct']:+.2f}"
    B, L = n["builds"], n["limits"]
    builds = table(["Scene", "patches", "after an edit: WL148 (ms)", "WL148A (ms)", "ratio", "fifth to eighth edit in a row: WL148", "WL148A", "without an edit: WL148", "WL148A", "first build of a session: WL148 (ms)", "WL148A", "with no compiled kernels on disk", "device memory reserved: WL148 (GB)", "WL148A"],
                   [[s, f"{B[s]['now']['patches']:,}", f"{B[s]['wl148']['edit_median']:.0f}", f"<b>{B[s]['now']['edit_median']:.0f}</b>", f"{B[s]['wl148']['edit_median'] / B[s]['now']['edit_median']:.1f}",
                     f"{B[s]['wl148']['late_median']:.0f}", f"{B[s]['now']['late_median']:.0f}", f"{B[s]['wl148']['no_edit']:.0f}", f"{B[s]['now']['no_edit']:.0f}", f"{B[s]['wl148']['first']:,.0f}", f"{B[s]['now']['first']:,.0f}",
                     f"{n['first_build_cold_kernels_ms'][s]:,.0f}", f"{B[s]['wl148']['reserved_gb']:.1f}", f"{B[s]['now']['reserved_gb']:.1f}"] for s in SCENES])
    pair = lambda f: [f"{f(s, 'wl148')} / {f(s, 'now')}" for s in SCENES]
    limits = table(["A build after an edit, WL148 / WL148A", *SCENES], [
        ["time (ms)", *pair(lambda s, a: f"{L[s][a]['wall_ms']:.0f}")], ["of it the GPU works (ms)", *pair(lambda s, a: f"{L[s][a]['device_works_ms']:.0f}")],
        ["share of the time in which the GPU works", *pair(lambda s, a: f"{100 * L[s][a]['device_works_ms'] / L[s][a]['wall_ms']:.0f} %")],
        ["of it rays (OptiX) (ms)", *pair(lambda s, a: f"{L[s][a]['rays_ms']:.1f}")], ["kernels, copies and fills on the GPU", *pair(lambda s, a: f"{L[s][a]['launches']:,.0f}")], ["torch operations for which the host waits", *pair(lambda s, a: f"{L[s][a]['waits']:.0f}")],
        ["host: apply the edit to the scene (ms)", *pair(lambda s, a: f"{B[s][a]['apply_ms']:.1f}")]])
    frame = table(["Frame of 16 samples a pixel: camera pass + state read (ms)", *SCENES], [[ARMS[a], *("{camera:.0f} + {read:.0f} = {frame:.0f}".format(**n["frames"][s][a]["after an edit"]) for s in SCENES)] for a in ARMS])
    stages = table(["Stage after an edit, WL148 / WL148A (ms)", *SCENES], [[g, *pair(lambda s, a: f"{B[s][a]['groups'][g]:.0f}")] for g in STAGES])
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
    images = table(["Scene", "start pose, WL148: rms / mean (%)", "WL148A: rms / mean (%)", "without the largest 1 % of the pixels: WL148 / WL148A (%)", "WL148A against WL148: rms / mean (%)", "after the edit, updated: rms / mean (%)", "built from nothing", "updated against built from nothing: rms / largest pixel (%)"],
                   [[s, e(n["images"][s]["wl148"]), e(n["images"][s]["wl148a"]), f"{n['images'][s]['wl148']['rms_without_largest_1pct']:.2f} / {n['images'][s]['wl148a']['rms_without_largest_1pct']:.2f}", e(n["images"][s]["wl148a_against_wl148"]),
                     e(n["edited"][s]["updated"]), e(n["edited"][s]["from_nothing"]),
                     f"{n['edited'][s]['updated_against_from_nothing']['rms_pct']:.3f} / {n['edited'][s]['updated_against_from_nothing']['largest_pixel_pct']:.2f}"] for s in SCENES])
    same = max(v for s in SCENES for v in n["seeds"][s]["read_state_relative_l2"].values())
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL148A: host work of a state build</title>", STYLE, "</head><body>",
         "<h1>WL148A: a state build after an edit without the waits for the host (development)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>). No protocol was frozen and no verdict is given. "
         f"Record: <code>{WORKLOG}</code>{'' if commit is None else f' (commit {commit})'}. Follow-up of WL148, whose numbers (commit 005ebe37) are measured again here beside the new ones.</p>",
         "<p><b>What a state build is.</b> When an object or a lamp moves, the outgoing light of all surfaces is composed again: E1 = C S s from the source, the learned Global part E of the generator, and "
         "S (E1 + C S (E1 + E)) for the camera to read. WL148 left out what an edit does not change. In what remained the GPU had nothing to do for a large part of the time: Python recorded kernels and waited for "
         "numbers from the GPU. This batch takes most of that away. The composition and its rules are the same; a few details of the computation differ and are listed in the record (section 5).</p>",
         "<h2>Time of a build</h2>", builds,
         f"<p>Eight edits in a row, objects of the scene moved in turn, a camera frame after each; the same random moves for both codes (seed {B['near']['now']['seed']}), to poses that no run had before. 'After an edit': median of the second to fourth. "
         "'With no compiled kernels on disk': the first build of all, when the new kernels are compiled; they are then kept in a folder of the user.</p>",
         "<h2>What limits a build</h2>", limits,
         "<p>The time in which the GPU works is the union of all its kernels, copies and fills on the time line of the profiler, and the launches of the ray tracing units, which that time line does not show and which are timed by marks "
         "on the GPU's queue; both in builds of their own. The time of the build is measured without either.</p>", frame,
         "<h2>Where the time goes</h2>", stages,
         "<p>WL148 waited for the GPU at the end of every stage. Now a stage lies between two marks on the GPU's queue, so a wait for the host counts for the stage in which it falls.</p>",
         "<h2>What an edit leaves as it is</h2>", kept,
         "<h2>Images</h2>", images,
         f"<p>256 x 256, 64 camera samples, draft state, seed 100. The edit moves (and turns) every object and the lamp of the scene at once; poses and references are those of WL148. Another seed or a larger packet budget gives the same read state "
         f"(relative difference at most {same:.1e} in all five scenes); so does an update against a build from nothing (relative L2: " + ", ".join(f"{s} {n['same'][s]:.1e}" for s in SCENES) + ").</p>"]
    text = {"01": "State build after an edit in the five Playground scenes, WL148 and WL148A.", "02": "The time of a build after an edit, divided into the time in which the GPU works, on kernels and on rays, and the time in which it has nothing to do.",
            "03": "Stages of the build after an edit, both codes on one time axis.",
            "04": "Start pose: path traced, WL148, WL148A, and the differences on one scale. White is the 99.5th percentile (glass: 99th) of the pixels that see no lamp. References: " + "; ".join(f"{s}: {REFERENCE[s]}" for s in SCENES) + ".",
            "05": "After an edit of every object and the lamp: path traced, the state updated by the build after the edit, and its difference to the same poses built from nothing."}
    h += [f"<figure><img src='{x}'><figcaption><b>{x}</b>. {text[x[:2]]}</figcaption></figure>" for x in figures]
    return "\n".join(h + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--former", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    run, former, D, out = Path(a.results), Path(a.former), Data(a.images), Path(a.out)
    M = Pictures(run, former)
    out.mkdir(parents=True, exist_ok=True)
    n = measure(run, former, D, M)
    figures = ["01_state_build_after_an_edit_wl148_vs_wl148a.png", "02_gpu_work_and_waiting_in_a_state_build_wl148_vs_wl148a.png", "03_stages_of_the_state_build_wl148_vs_wl148a.png",
               "04_five_scenes_start_pose_path_traced_vs_wl148_vs_wl148a_with_error_maps.png", "05_five_scenes_after_an_edit_path_traced_vs_updated_state_with_error_maps.png"]
    builds_chart(n, out / figures[0])
    limits_chart(n, out / figures[1])
    stages_chart(n, out / figures[2])
    start_images(n, D, M, out / figures[3])
    edited_images(n, D, M, out / figures[4])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-26", machine="local RTX 5080", figures=figures,
                   build_after_an_edit_ms={s: {k: round(n["builds"][s][k]["edit_median"], 1) for k in ARMS} for s in SCENES}, limits=n["limits"], images=n["images"], edited=n["edited"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-26", machine="local RTX 5080", code="canonical coflo/ and coflo_playground/; WL148: commit 005ebe37",
                    sources="results/coflo148a/, results/coflo148/final/ and results/coflo145/first_hit_dev/ (not tracked)", error_scale=f"image - reference, mean over RGB, +-{100 * D.share:.1f} % of each scene's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print("package written:", out)


if __name__ == "__main__":
    main()
