"""WL147A: figures and reviewer package of the frame time of the first-hit readout (WL147 and WL147A).

    python report147a_frame_time.py --results results/coflo145/first_hit_dev --out evaluation/147A

Reads the logs and images of the measurement runs (untracked), writes the figures, numbers.json, index.html, index.pdf,
summary.json and manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from report146h_chain_records import REFERENCE, SCENES, STYLE, Data, error, plt, print_pdf, show, table, tone

WORKLOG = "docs/worklogs/147A_WORKLOG_FRAME_TIME_GLASS_IN_THE_RECORDED_LOOP.md"
STAGES = ("start of WL147", "end of WL147", "WL147A")
COLOURS = ("#257de0", "#f47230", "#00b894")
# (camera pass, state read) in ms. Start: frame_and_build_times/base_*.log; the read of cushion was 335 ms before the first item of
# WL147 (section 23, 5 ms camera pass). End: WL147, section 30, item 6.
BEFORE = {"glass": (51, 35), "near": (31, 50), "area": (9, 34), "sss": (20, 59), "cushion": (5, 335)}
AFTER = {"glass": (31.1, 6.5), "near": (14.7, 8.4), "area": (13.4, 6.3), "sss": (10.4, 11.7), "cushion": (6.0, 31.6)}


def measure(D, run):
    n = dict(unit="ms; a frame is one camera pass of 16 samples a pixel (256 x 256) and its state read, median of six frames after the kernels are compiled", frames={}, passes={}, images={})
    log = (run / "frames_and_noise.log").read_text(encoding="utf8", errors="replace")
    for s in SCENES:
        now = re.search(rf"^{s}: camera ([\d.]+) \+ read ([\d.]+) = frame ([\d.]+) ms", log, re.M)
        n["frames"][s] = {STAGES[0]: dict(camera=BEFORE[s][0], read=BEFORE[s][1], frame=sum(BEFORE[s])), STAGES[1]: dict(camera=AFTER[s][0], read=AFTER[s][1], frame=round(sum(AFTER[s]), 1)),
                          STAGES[2]: dict(camera=float(now.group(1)), read=float(now.group(2)), frame=float(now.group(3)))}
        text = log + "".join(p.read_text(encoding="utf8", errors="replace") for p in run.glob(f"passes_{s}.log"))
        rows = {}
        for m in re.finditer(rf"^{s}\s+(records|no records)\s+(one loop|by depth)\s+pass ([\d./ ]+) ms; kernels (\d+), GPU ([\d.]+) ms", text, re.M):
            rows[f"{m.group(1)}, {m.group(2)}"] = dict(rounds=[float(x) for x in m.group(3).split(" / ")], kernels=int(m.group(4)), gpu=float(m.group(5)))
        n["passes"][s] = rows
        ref = D.reference(s)
        n["images"][s] = dict(one_frame=error(frame(run, s), ref), four_frames=error(D.now(s), ref))
    n["glass_noise"] = {}
    for m in re.finditer(r"^(depth by depth|one loop)\s+(EMIT|L1)\s+mean ([\d.]+) reference ([\d.]+)\s+difference on the glass ([-+\d.]+) % rms ([\d.]+) %; elsewhere ([-+\d.]+) %", log, re.M):
        n["glass_noise"].setdefault(m.group(1), {})[m.group(2)] = dict(mean=float(m.group(3)), reference=float(m.group(4)), on_glass_mean_pct=float(m.group(5)), on_glass_rms_pct=float(m.group(6)), elsewhere_mean_pct=float(m.group(7)))
    for m in re.finditer(r"^(depth by depth|one loop)\s+open .*?([\d.]+) ms a pass", log, re.M):
        n["glass_noise"][m.group(1)]["pass_ms"] = float(m.group(2))
    return n


def frame(run, scene):
    Z = np.load(run / f"frame_{scene}.npz")
    return Z["direct"].astype(np.float64) + Z["state"]


def chart(n, out, limit=100):
    fig, ax = plt.subplots(figsize=(12, 5.2))
    h = .25
    for i, s in enumerate(SCENES):
        for j, stage in enumerate(STAGES):
            v = n["frames"][s][stage]["frame"]
            y = i + (j - 1) * (h + .02)
            ax.barh(y, min(v, limit), h, color=COLOURS[j], label=stage if i == 0 else None)
            ax.text(min(v, limit) + 1, y, f"{v:.0f} ms" + (" (bar cut)" if v > limit else ""), va="center", fontsize=10, color="#191919")
    ax.set_yticks(range(len(SCENES)), SCENES, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, limit + 16)
    ax.set_xlabel("time of a frame (ms): camera pass of 16 samples a pixel at 256 x 256 + state read", color="#444444")
    ax.grid(axis="x", color="#e4e4e4", linewidth=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def images(D, run, n, out):
    fig, ax = plt.subplots(len(SCENES), 5, figsize=(26, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref, ms = D.reference(s), n["frames"][s][STAGES[2]]["frame"]
        tm, e = tone(np.percentile(ref, 99.0 if s == "glass" else 99.5)), D.share * ref.mean()
        show(ax[i, 0], tm(ref), f"{s}: path traced")
        for j, (name, img) in enumerate(((f"one frame, 16 samples, {ms:.0f} ms", frame(run, s)), ("four frames, 64 samples", D.now(s)))):
            r = error(img, ref)
            show(ax[i, 1 + j], tm(img), name)
            show(ax[i, 3 + j], (img - ref).mean(-1), f"{name.split(',')[0]}: difference (+-{e:.3g})\nrms {r['rms_pct']:.2f} %, mean {r['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Difference: image - path traced, mean over RGB; red = too bright; one scale, {100 * D.share:.1f} % of each scene's image mean", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=62)
    plt.close(fig)


def page(n, figures, commit):
    f = lambda r: f"{r['camera']:.0f} + {r['read']:.0f} = {r['frame']:.0f}"
    e = lambda r: f"{r['rms_pct']:.2f} / {r['mean_pct']:+.2f}"
    frames = table(["Scene", *(f"{s}: camera + read = frame (ms)" for s in STAGES), "one frame against the reference: rms / mean (%)", "four frames"],
                   [[s, *(f(n["frames"][s][k]) for k in STAGES), e(n["images"][s]["one_frame"]), e(n["images"][s]["four_frames"])] for s in SCENES])
    rows = []
    for s in SCENES:
        for name, r in n["passes"][s].items():
            rows.append([f"{s}, {name.replace('one loop', 'one recorded loop').replace('by depth', 'depth by depth')}", " / ".join(f"{x:.1f}" for x in r["rounds"]), f"{r['gpu']:.1f}", r["kernels"]])
    passes = table(["Camera pass, 16 samples a pixel", "wall time of three rounds (ms)", "GPU time of its kernels (ms)", "kernels"], rows)
    g = n["glass_noise"]
    noise = table(["glass, 1,024 samples: pixels of the sphere", "camera pass (ms / 16 samples)", "direct light, rms / mean (%)", "lamp seen through and in the sphere, rms / mean (%)"],
                  [[k, f"{g[k]['pass_ms']:.1f}", f"{g[k]['L1']['on_glass_rms_pct']:.2f} / {g[k]['L1']['on_glass_mean_pct']:+.2f}", f"{g[k]['EMIT']['on_glass_rms_pct']:.0f} / {g[k]['EMIT']['on_glass_mean_pct']:+.2f}"] for k in g])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL147A: frame time of the first-hit readout</title>", STYLE, "</head><body>",
         "<h1>WL147A: frame time of the first-hit readout (development)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>). No protocol was frozen and no verdict "
         f"is given. Records: <code>docs/worklogs/147_WORKLOG_FRAME_TIME_OF_THE_FIRST_HIT_READOUT.md</code> and <code>{WORKLOG}</code>{'' if commit is None else f' (commit {commit})'}. This page covers both.</p>",
         "<p><b>What a frame is.</b> One camera pass of 16 samples a pixel at 256 x 256 (1,048,576 paths) and the read of the resident state at their read points. The state build is not part of it.</p>", frames,
         "<p>Start of WL147: <code>cushion</code> before its first item. <code>near</code> is slower than at the end of WL147 because its camera now also reads the ray records of WL146H.</p>",
         "<h2>What the camera pass costs</h2>", passes,
         "<p>The GPU works for 0.6 to 1.5 ms of a pass. The rest is what Dr.Jit records in Python for every pass, which does not depend on the number of samples. Recording the "
         "depths as one loop (WL147) and, since WL147A, the events on a dielectric boundary as steps of that loop is what removed most of it.</p>",
         "<h2>Noise in the glass sphere</h2>", noise,
         "<p>The numbers that choose between reflection and refraction at the first two events on the object now follow a (0, 2)-sequence over the samples of a pixel, and the point on the lamp at the first hit "
         "after the glass keeps its own.</p>"]
    text = {"01": "Time of a frame in the five Playground scenes.", "02": "The five Playground scenes: path traced, one frame, four frames, and the differences on one scale. References: " + "; ".join(f"{s}: {REFERENCE[s]}" for s in SCENES) + "."}
    h += [f"<figure><img src='{x}'><figcaption><b>{x}</b>. {text[x[:2]]}</figcaption></figure>" for x in figures]
    return "\n".join(h + ["</body></html>"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    D, out = Data(a.results), Path(a.out)
    run = Path(a.results) / "camera_pass_with_records"
    out.mkdir(parents=True, exist_ok=True)
    n = measure(D, run)
    figures = ["01_frame_time_of_the_five_scenes_start_and_end_of_wl147_and_wl147a.png", "02_five_scenes_path_traced_vs_one_frame_vs_four_frames_with_error_maps.png"]
    chart(n, out / figures[0])
    images(D, run, n, out / figures[1])
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, figures, a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, covers=["WL147", "WL147A"], date="2026-12-25", machine="local RTX 5080", figures=figures, frames_ms=n["frames"], images=n["images"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-25", machine="local RTX 5080", code="canonical coflo/ and coflo_playground/",
                    sources="results/coflo145/first_hit_dev/camera_pass_with_records/ and frame_and_build_times/ (not tracked)",
                    error_scale=f"image - reference, mean over RGB, +-{100 * D.share:.1f} % of each scene's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print("package written:", out)


if __name__ == "__main__":
    main()
