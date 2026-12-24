"""WL145: reviewer package of first_hit_limits.py (evaluation/145/first_hit_limits).

    python report145_first_hit.py --exact-light <run folder> --all-from-state <run folder> --out evaluation/145/first_hit_limits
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
INK = "#1a1a1a"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "text.color": INK})
CASE = {"floor_roughness_0.40": "glossy floor, roughness 0.40", "floor_roughness_0.20": "glossy floor, roughness 0.20",
        "floor_roughness_0.10": "glossy floor, roughness 0.10", "floor_roughness_0.05": "glossy floor, roughness 0.05",
        "floor_mirror": "mirror floor", "glass_sphere": "glass sphere (dielectric, IOR 1.5)"}
ARM = {"exact_directions": "first hit, exact directions\n(check of the method)", "one_value_per_bin_22.5deg": "first hit, one value per bin\n(22.5 degrees)",
       "incident_state_nodes_3.75deg": "first hit, incident-state nodes\n(3.75 degrees)", "outgoing_state_nodes_2.25deg": "first hit, outgoing-state nodes\n(2.25 degrees)"}


def tone(x):
    x = np.clip(np.nan_to_num(x), 0, None) * EXPOSURE
    return np.clip(x / (1 + x), 0, 1) ** (1 / 2.2)


def figure(run, rows, name, title, out):
    fig, ax = plt.subplots(len(rows), 5, figsize=(15, 3.05 * len(rows)), constrained_layout=True)
    for r, row in enumerate(rows):
        z = np.load(run / f"{row['case']}.npz")
        ax[r, 0].imshow(tone(z["reference"]))
        ax[r, 0].set_title("path-traced reference" if r == 0 else "", fontsize=9)
        ax[r, 0].set_ylabel(CASE[row["case"]], fontsize=9)
        for c, arm in enumerate(ARM, 1):
            v = row["arms"][arm]
            ax[r, c].imshow(tone(z[arm]))
            head = ARM[arm] + "\n" if r == 0 else ""
            ax[r, c].set_title(f"{head}difference on the tested surface: {100 * v['systematic_rmse']:.1f} %", fontsize=9)
        for a in ax[r]:
            a.set_xticks([]), a.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.savefig(out / name, dpi=110)
    plt.close(fig)
    return name


def table(head, rows):
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-light", required=True)
    ap.add_argument("--all-from-state", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {"exact_light": Path(a.exact_light), "all_from_state": Path(a.all_from_state)}
    data = {k: json.loads((p / "first_hit_limits.json").read_text()) for k, p in runs.items()}
    names = {
        "exact_light": figure(runs["exact_light"], data["exact_light"]["rows"], "01_first_hit_read_direct_light_exact_rest_at_state_angular_resolution.png",
                              "Read at the first hit: light seen directly along the sampled direction exact, everything else at the state's angular resolution", out),
        "all_from_state": figure(runs["all_from_state"], data["all_from_state"]["rows"], "02_first_hit_read_everything_at_state_angular_resolution.png",
                                 "Read at the first hit: all arriving light at the state's angular resolution", out)}
    cell = lambda v: f"{100 * v['systematic_rmse']:.1f} % (mean {100 * v['mean']:+.1f} %)"
    tables = {k: table(["Case"] + [ARM[x].replace("\n", " ") for x in ARM], [[CASE[r["case"]]] + [cell(r["arms"][x]) for x in ARM] for r in d["rows"]])
              for k, d in data.items()}
    d0 = data["exact_light"]
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL145 first-hit read: limits by angular resolution</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:30px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4 landscape;margin:10mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:9px}"
         "h2{break-after:avoid}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure img{display:block;max-height:6.6in;max-width:100%;object-fit:contain;margin:0 auto 6px}}"
         "</style></head><body>",
         "<h1>WL145: what a read at the first hit can show, by the state's angular resolution (development measurement)</h1>",
         "<p><b>Status.</b> A bound measured with a path tracer, not a run of the CoFLO path. No protocol was frozen. The quality is for the "
         "reviewer to judge.</p>",
         "<p><b>What is measured.</b> The camera reads at the first visible surface. A direction is drawn from that surface's BSDF as in a path "
         "tracer, but the radiance is taken along a direction drawn uniformly (in projected solid angle) from the angular cell that holds the "
         "sampled direction. The expected image is the BSDF integrated against the radiance averaged over each cell: the best a state with one "
         "value per cell can give when its positions and values are exact. Cells: the carrier's bins (4 rings in cos, 16 in azimuth) and the "
         "bins split 6 or 10 times per axis (node spacing of the incident (7, 7) and the outgoing (5, 11) state).</p>",
         f"<p><b>Numbers.</b> {d0['size']} x {d0['size']} pixels, {d0['spp']} samples a pixel per arm, reference {d0['reference_spp']}. "
         "<i>Difference on the tested surface</i>: root mean square of the luminance difference to the reference over the pixels whose first "
         "surface is the glossy, mirror or glass one, divided by the reference's mean luminance there; estimated from two independent halves "
         "so that the noise of the images does not count. The arm with exact directions shows the floor of this measurement (it follows one "
         "more bounce than the reference).</p>",
         "<h2>1. Direct light exact, the rest at the state's angular resolution</h2>", tables["exact_light"],
         f"<figure><img src='{names['exact_light']}'><figcaption><b>{names['exact_light']}</b></figcaption></figure>",
         "<h2>2. All arriving light at the state's angular resolution</h2>", tables["all_from_state"],
         f"<figure><img src='{names['all_from_state']}'><figcaption><b>{names['all_from_state']}</b></figcaption></figure>",
         "<h2>3. What this does not cover</h2><ul>"
         "<li>Spatial resolution of the state, errors of the relation and of learned factors: positions and radiance are exact here.</li>"
         "<li>Glossy or specular surfaces as senders (light reflected by a mirror onto other surfaces, caustics through glass): that is a "
         "property of the relation and the state, not of where the camera reads.</li>"
         "<li>Media with direction-dependent transport inside an object.</li>"
         "<li>A read after following mirror and glass events from the camera to the first non-specular surface.</li></ul>",
         "</body></html>"]
    (out / "index.html").write_text("\n".join(h), encoding="utf8")
    summary = dict(status="development measurement, no frozen protocol", runs={k: str(p).replace("\\", "/") for k, p in runs.items()}, data=data,
                   figures=names, exposure=EXPOSURE, tone="x / (1 + x), gamma 2.2")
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
    sources = [p for run in runs.values() for p in sorted(run.iterdir()) if p.suffix in (".json", ".npz")]
    manifest = dict(worklog="docs/worklogs/145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md", status="development, no frozen protocol",
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources={f"{p.parent.name}/{p.name}": sha(p) for p in sources})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("package written:", out)


if __name__ == "__main__":
    main()
