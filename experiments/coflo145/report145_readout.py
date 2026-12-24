"""WL145: reviewer package of first_hit_readout.py (evaluation/145/first_hit_readout).

    python report145_readout.py --run <run folder> [<run folder> ...] --out evaluation/145/first_hit_readout
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                 # noqa: E402

EXPOSURE = 1.5
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "text.color": INK})
CASE = {"diffuse": "all surfaces diffuse", "glossy_floor_0.20": "glossy floor, GGX roughness 0.20", "glossy_floor_0.05": "glossy floor, GGX roughness 0.05",
        "glossy_cube_0.10": "glossy cube, GGX roughness 0.10", "mirror_floor": "mirror floor", "mirror_cube": "mirror cube",
        "glass_sphere": "glass sphere (dielectric, IOR 1.5)"}
READ = {"second": "state read at the second hit", "first": "state read at the first hit",
        "firstx": "first hit, narrow lobes continued"}
ARMS = {"traced": "traced coupling and source", "level2_fast": "links (fine), no rays", "level1_fast": "links (medium), no rays",
        "learned_level1_fast": "learned Global part, links (medium), no rays"}
# table columns: (arm, readout)
PAIRS = [("traced", "second"), ("traced", "first"), ("traced", "firstx"), ("level2_fast", "first"), ("level2_fast", "firstx"),
         ("level1_fast", "first"), ("level1_fast", "firstx"), ("learned_level1_fast", "first")]


def columns(row):
    """Figure columns of one case: (arm, readout); the continued readout stands for the links where the case has one."""
    x = "firstx" if "firstx" in row["arms"].get("traced", {}) else "first"
    cols = [("traced", "second"), ("traced", "first")] + ([("traced", "firstx")] if x == "firstx" else [])
    cols += [("level2_fast", x), ("learned_level1_fast", "first")]
    return [(arm, ro) for arm, ro in cols if ro in row["arms"].get(arm, {})]


lum = lambda x: x @ np.array([.2126, .7152, .0722])


def tone(x):
    x = np.clip(np.nan_to_num(x), 0, None) * EXPOSURE
    return np.clip(x / (1 + x), 0, 1) ** (1 / 2.2)


class Run:
    def __init__(self, folders):
        self.rows, self.folder = {}, {}
        for f in map(Path, folders):
            for row in json.loads((f / "first_hit_readout.json").read_text())["rows"]:
                tag = f"{row['case']}_{row['pose']}"
                if tag in self.rows:
                    self.rows[tag]["arms"].update(row["arms"])
                    self.folder[tag].append(f)
                else:
                    self.rows[tag], self.folder[tag] = row, [f]

    def bands(self, tag):
        out = {}
        for f in self.folder[tag]:
            out.update(np.load(f / f"bands_{tag}.npz"))
        return out

    def reference(self, tag):
        row = self.rows[tag]
        depth = 64 if row["delta_surfaces"] else row["orders"]
        for f in self.folder[tag]:
            for name in (f"reference_{tag}_depth{depth}.npz", f"reference_{tag}.npz"):
                if (f / name).exists():
                    r = np.load(f / name)["reference"].astype(np.float64)
                    return (r[0, 0] + r[1, 0]) / 2
        raise FileNotFoundError(tag)


def case_figure(run, tag, out, index, scale):
    row, bands, ref = run.rows[tag], run.bands(tag), run.reference(tag)
    size = int(round(np.sqrt(len(ref))))
    shape = (size, size, 3)
    cols = columns(row)
    fig, ax = plt.subplots(2, len(cols) + 1, figsize=(3.3 * (len(cols) + 1), 7.4), constrained_layout=True)
    ax[0, 0].imshow(tone(ref.reshape(shape)))
    ax[0, 0].set_title("Path-traced reference\n ", fontsize=9)
    ax[1, 0].axis("off")
    m = None
    for c, (arm, ro) in enumerate(cols, 1):
        img = bands[f"{ro}_{arm}"].astype(np.float64)
        kind = "second" if ro == "second" else "first"
        target = bands[f"reference_{kind}_{arm}"].astype(np.float64) if f"reference_{kind}_{arm}" in bands else ref
        ax[0, c].imshow(tone(img.reshape(shape)))
        ax[0, c].set_title(f"CoFLO, {READ[ro]}\n{ARMS[arm]}", fontsize=8.5)
        e = (lum(img) - lum(target)) / scale
        m = ax[1, c].imshow((np.sign(e) * np.sqrt(np.clip(np.abs(e), 0, 1))).reshape(size, size), cmap="RdBu_r", vmin=-1, vmax=1)
        v = row["arms"][arm][ro]["image"]
        ax[1, c].set_title(f"CoFLO - reference; relative RMSE {100 * v['rmse_without_reference_noise']:.1f} %, mean {100 * v['mean']:+.1f} %", fontsize=8.5)
    for a in ax.ravel():
        a.set_xticks([]), a.set_yticks([])
    ticks = [-1, -.75, -.5, -.25, 0, .25, .5, .75, 1]
    bar = fig.colorbar(m, ax=ax[1, :], shrink=.8, pad=.01, ticks=ticks)
    bar.ax.set_yticklabels([f"{np.sign(v) * scale * v * v:+.3f}" for v in ticks])
    bar.set_label("luminance difference (blue: CoFLO darker)")
    fig.suptitle(f"{CASE[row['case']]} (pose {row['pose']})", fontsize=11)
    name = f"{index:02d}_{row['case']}_{row['pose']}_reference_vs_coflo_read_at_second_hit_and_at_first_hit.png"
    fig.savefig(out / name, dpi=130)
    plt.close(fig)
    return name


def summary_figure(run, tags, out, index):
    """Relative RMSE of the image by case: the read at the second hit, the read at the first hit, with and without rays."""
    series = [("traced", "second", "state read at the second hit, traced coupling and source", GREY),
              ("traced", "x", "state read at the first hit, traced coupling and source", BLUE),
              ("level2_fast", "x", "first hit, links (fine), no rays", ORANGE), ("level1_fast", "x", "first hit, links (medium), no rays", AQUA)]
    fig, ax = plt.subplots(figsize=(11.5, .95 * len(tags) + 1.6), constrained_layout=True)
    h = .19
    for i, tag in enumerate(tags):
        arms = run.rows[tag]["arms"]
        for s, (arm, ro, _, colour) in enumerate(series):
            if arm not in arms:
                continue
            if ro == "x":                       # the continued readout where the case has narrow lobes
                ro = "firstx" if "firstx" in arms[arm] else "first"
            v = 100 * arms[arm][ro]["image"]["rmse_without_reference_noise"]
            y = i + (s - 1.5) * (h + .02)
            ax.barh(y, v, height=h, color=colour)
            ax.text(v, y, f"  {v:.1f} %", va="center", fontsize=8)
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([f"{CASE[run.rows[t]['case']]}\n{run.rows[t]['pose']}" for t in tags], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("relative RMSE of the image against the path-traced reference (reference noise taken out), per cent")
    ax.grid(axis="x", color="#dddddd", linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for *_, c in series], labels=[t for _, _, t, _ in series], loc="lower right", fontsize=8.5,
              frameon=False)
    name = f"{index:02d}_relative_rmse_by_case_second_hit_vs_first_hit_traced_vs_links.png"
    fig.savefig(out / name, dpi=140)
    plt.close(fig)
    return name


def table(head, rows):
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=None, help="HTML fragment with the reading of the results, placed after the tables")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(a.run)
    tags = [t for c in CASE for t in run.rows if run.rows[t]["case"] == c]
    # one absolute error scale for every figure
    worst = []
    for tag in tags:
        b, ref = run.bands(tag), run.reference(tag)
        worst += [float(np.percentile(np.abs(lum(b[f"{ro}_{arm}"].astype(np.float64)) - lum(ref)), 99.5)) for arm, ro in columns(run.rows[tag])]
    scale = float(np.median(worst) * 2)
    names = {tag: case_figure(run, tag, out, i, scale) for i, tag in enumerate(tags, 2)}
    names["summary"] = summary_figure(run, tags, out, 1)
    cell = lambda v: f"{100 * v['rmse_without_reference_noise']:.1f} % ({100 * v['mean']:+.1f} %)"

    def get(tag, arm, ro, part):
        v = run.rows[tag]["arms"].get(arm, {}).get(ro, {}).get(part)
        return cell(v) if v else "-"
    head = ["Case"] + [f"{READ[ro]}; {ARMS[arm]}" for arm, ro in PAIRS]
    label = lambda tag: f"{CASE[run.rows[tag]['case']]}, {run.rows[tag]['pose']}"
    image_table = table(head, [[label(t)] + [get(t, arm, ro, "image") for arm, ro in PAIRS] for t in tags])
    indirect_table = table(head, [[label(t)] + [get(t, arm, ro, "indirect") for arm, ro in PAIRS] for t in tags])
    region_rows = []
    for t in tags:
        for region in ("room", "sphere", "cube"):
            cells = []
            for arm, ro in PAIRS:
                r = run.rows[t]["arms"].get(arm, {}).get(ro, {}).get("regions", {}).get(region)
                cells.append(cell(r) if r else "-")
            region_rows.append([label(t), region] + cells)
    region_table = table(["Case", "Pixels whose first surface is"] + head[1:], region_rows)
    time_rows = []
    for t in tags:
        r = run.rows[t]
        for arm in ARMS:
            if arm not in r["arms"]:
                continue
            v = r["arms"][arm]
            s = v["state_seconds"]
            time_rows.append([label(t), ARMS[arm], f"{v.get('entries', '-')}", f"{1000 * s['source']:.0f}", f"{1000 * s['couple_E1']:.0f}",
                              f"{1000 * s['response_single']:.0f}", f"{s['total']:.2f}"])
    time_table = table(["Case", "Arm", "Relation entries", "Source state, ms", "One coupling, ms", "One response S, ms", "Whole state, s"], time_rows)
    lobe_table = table(["Case"] + ["floor", "sphere", "cube", "walls"],
                       [[label(t)] + [("-" if run.rows[t]["lobe_half_angle_degrees"].get(k) is None else f"{run.rows[t]['lobe_half_angle_degrees'][k]:.1f}")
                                      for k in ("floor", "sphere", "cube", "back")] for t in tags])
    any_row = run.rows[tags[0]]
    text = Path(a.text).read_text(encoding="utf8") if a.text else ""
    fig = lambda key: f"<figure><img src='{names[key]}'><figcaption><b>{names[key]}</b></figcaption></figure>"
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL145 first-hit readout of the canonical camera</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1240px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:30px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4 landscape;margin:10mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8px}"
         "h2{break-after:avoid}figure{break-before:page;break-inside:avoid;margin:0}figure img{display:block;max-height:6.5in;max-width:100%;object-fit:contain;margin:0 auto 6px}}"
         "</style></head><body>",
         "<h1>WL145: the state read at the first hit, in the canonical CoFLO camera (development)</h1>",
         "<p><b>Status.</b> Canonical CoFLO code (<code>coflo/</code>): the camera's first-hit readout, the link coupling and the source state from "
         "the link relation. Development runs; no protocol was frozen and no threshold is applied. The quality is for the reviewer to judge.</p>",
         "<p><b>What is compared.</b> The room fixture (two objects, one ceiling light, 256 x 256 pixels) with the floor, the cube or the sphere made "
         "glossy, mirror or glass. The functional states keep their spatial and angular lattices; the higher orders are built by the "
         f"composition's explicit orders up to order {any_row['orders']} (compiled operators, no learned generator: the physical control), except in the "
         "column with the learned Global part. <i>Second hit</i>: the camera computes the direct light at the first and at the second hit and reads "
         "the state at the second hit (the earlier structure). <i>First hit</i>: the camera computes the direct light at the first hit and reads "
         "the state there; at an ideal mirror or a smooth glass boundary the camera path is continued physically to the first surface that is "
         "not of that kind, and the state is read there. <i>Traced</i>: the coupling and the source state are traced with rays. <i>Links</i>: both "
         "come from the link relation, without rays.</p>",
         "<p><b>Numbers.</b> Relative RMSE of the luminance against the path-traced reference, with the reference's noise taken out (two "
         "independent halves), and in brackets the mean difference; both relative to the reference's mean luminance. The camera's own direct "
         f"light (256 samples a pixel) is part of every image. Difference maps of all figures share one absolute scale (full scale {scale:.3f}, "
         "square-root spacing of the colours, blue where CoFLO is darker than the reference). "
         f"Images are shown with exposure {EXPOSURE} and x / (1 + x), gamma 2.2.</p>",
         "<h2>1. Whole image</h2>", image_table, fig("summary"),
         "<h2>2. Indirect part only (image minus emitters and direct light at the first visible surface)</h2>", indirect_table,
         "<p>Not given where the camera continues a path (mirror, glass, narrow lobes): there the camera's part also holds light seen "
         "through those surfaces, so the two splits are not the same quantity.</p>",
         "<h2>3. By the first visible surface</h2>", region_table,
         "<h2>4. Measured lobe half-angle of the surfaces, degrees (dielectric domain: none)</h2>", lobe_table,
         "<p>A lobe below 22.5 degrees (one direction bin) that is not a delta response is continued in the readout "
         "&quot;first hit, narrow lobes continued&quot;.</p>",
         "<h2>4b. Time to build the state (same machine, not an edit-to-image time)</h2>", time_table, text,
         "<h2>5. Images</h2>"] + [fig(t) for t in tags] + ["</body></html>"]
    (out / "index.html").write_text("\n".join(h), encoding="utf8")
    summary = dict(status="development, no frozen protocol", runs=[str(Path(r)).replace("\\", "/") for r in a.run], rows=[run.rows[t] for t in tags],
                   figures=names, error_scale=scale, error_display="sqrt", exposure=EXPOSURE, tone="x / (1 + x), gamma 2.2")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl145_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    (out / "index.html").resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(120):
        time.sleep(1)
        size_ = pdf.stat().st_size if pdf.exists() else -1
        if size_ > 0 and size_ == last:
            break
        last = size_
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = [p for r in a.run for p in sorted(Path(r).iterdir()) if p.suffix in (".json", ".npz")]
    manifest = dict(worklog="docs/worklogs/145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md", status="development, no frozen protocol",
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources={f"{p.parent.name}/{p.name}": sha(p) for p in sources})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("package written:", out, "error scale", scale)


if __name__ == "__main__":
    main()
