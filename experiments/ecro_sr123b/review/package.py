"""Build the WL123B report from frozen evidence. Presentation does not feed the decision."""
import argparse
import hashlib
import html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
ARMS = ("B", "S", "A", "SA", "R", "SAR")
C2 = dict(zip(ARMS, ("B", "S", "A", "SA", "B", "SA")))
LABELS = {
    "ref": "Exact output", "B": "Piecewise constant", "S": "Sender spatial", "A": "Sender angular",
    "SA": "Joint sender", "R": "Room spatial", "SAR": "Joint sender + room",
}
EXAMPLES = (
    ("S128", "ZC", "Glass sphere floor caustic", "S_ZC:floor_caustic"),
    ("L132", "VTLL", "Lens through-focal", "L_VTLL:through_focal"),
    ("S134", "V0", "Glass sphere stationary receivers", None),
    ("L141", "V0", "Lens stationary receivers", None),
    ("O128", "V0", "Opaque receiver control", None),
)
LUMA = [0.2126, 0.7152, 0.0722]
sys.path.insert(0, str(REPO / "experiments" / "ecro_oi123a"))
from analyzeC123a import CB, B_TOTAL


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def means(root, wl, view, key):
    out = []
    mask = None
    for seed in (0, 1):
        with np.load(root / f"recon_{wl}_{view}_s{seed}.npz") as z:
            beams = dict(zip(z["probe_names"], z["probe_img"].sum(3) @ LUMA))
            total = z["dec"][:, :, list(z["dec_keep"]).index(B_TOTAL)] @ LUMA
            if key and mask is None:
                through = z["through"]
                roi = CB.rois(z["cls"], z["P"], json.loads(str(z["cfg"])), through if np.isfinite(through).any() else None)
                mask = roi[key.split(":", 1)[1]]
            parts = {}
            for arm in ("ref",) + ARMS:
                c1 = beams[f"c1_{arm}"]
                c2 = beams.get(f"c2_{C2.get(arm, arm)}", np.zeros_like(c1))
                parts[arm] = (c1, c2, c1 + c2)
            r = parts["ref"][2]
            out.append({"parts": parts, "complete": {k: total + p[2] - r for k, p in parts.items()}})
    return {mode: {arm: sum(np.asarray(o[mode][arm]) for o in out) * 0.5 for arm in out[0][mode]}
            for mode in ("parts", "complete")} | {"mask": mask}


def scope_crop(ref, mask):
    if mask is None or not mask.any():
        return np.s_[:, :]
    yy, xx = np.nonzero(mask)
    size = max(96, min(156, int(max(np.ptp(yy), np.ptp(xx))) + 30))
    x0 = min(ref.shape[1] - size, max(0, int(xx.mean()) - size // 2))
    y0 = min(ref.shape[0] - size, max(0, int(yy.mean()) - size // 2))
    return np.s_[y0:y0 + size, x0:x0 + size]

def render(out, title, data, kind, maximum):
    part = {"class-1": 0, "class-2": 1, "high": 2}
    panel = data["complete"] if kind == "complete" else {a: values[part[kind]] for a, values in data["parts"].items()}
    selection = scope_crop(data["parts"]["ref"][2], data["mask"])
    imgs = {a: v[selection] for a, v in panel.items()}
    white = max(float(np.quantile(imgs["ref"], 0.99)), 1e-8)
    fig, ax = plt.subplots(2, 7, figsize=(16, 5), layout="constrained")
    for j, arm in enumerate(("ref",) + ARMS):
        a = np.maximum(imgs[arm], 0)
        ax[0, j].imshow(a, cmap="gray", norm=colors.PowerNorm(0.45, vmin=0, vmax=white))
        ax[0, j].set_title(LABELS[arm], fontsize=10)
        d = ax[1, j].imshow(np.abs(imgs[arm] - imgs["ref"]), cmap="magma",
                            norm=colors.PowerNorm(0.5, vmin=0, vmax=maximum))
        for row in ax:
            row[j].set_xticks([])
            row[j].set_yticks([])
    ax[0, 0].set_ylabel("Radiance")
    ax[1, 0].set_ylabel("Absolute residual")
    fig.colorbar(d, ax=ax[1, :].tolist(), fraction=0.022, pad=0.01, label="Linear luminance")
    fig.suptitle(f"{title} | {kind.upper()} reconstruction", fontsize=16)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def errors(path, result):
    rows = [("S_ZC:floor_caustic", "Sphere floor caustic"), ("L_VTLL:through_focal", "Lens through-focal"),
            ("S_V0:receiver_minus_caustic", "Sphere stationary"), ("L_V0:receiver", "Lens stationary"), ("O_V0:receiver", "Opaque")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, layout="constrained")
    palette = plt.cm.tab10(np.arange(len(rows)))
    for ax, measure, label in zip(axes, ("high", "complete"), ("HIGH", "Complete image")):
        for (key, name), c in zip(rows, palette):
            vals = result["rois"][key][measure]
            y = [vals[a]["eps"] for a in ARMS]
            e = [vals[a]["se"] for a in ARMS]
            ax.errorbar(np.arange(len(ARMS)), y, yerr=e, color=c, linewidth=1.6, marker="o", label=name)
        if measure == "high":
            ax.axhline(0.05, color="black", linestyle="--", linewidth=1, label="HIGH tolerance")
        ax.set_xticks(np.arange(len(ARMS)), ARMS)
        ax.set_ylabel("Debiased relative L2")
        ax.set_title(label)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best", fontsize=8)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def pdf(index, tmp):
    target = index.with_suffix(".pdf")
    stamp = time.time_ns()
    profile = tmp / f"edge_{stamp}"
    draft = tmp / f"review_{stamp}.pdf"
    run = subprocess.run(
        [str(EDGE), "--headless", "--disable-gpu", "--disable-breakpad", "--no-first-run", "--no-pdf-header-footer", f"--user-data-dir={profile}",
         f"--print-to-pdf={draft}", index.as_uri()],
        capture_output=True, check=False, timeout=60)
    for _ in range(25):
        if draft.exists() and draft.stat().st_size > 0:
            data = draft.read_bytes()
            if data.rstrip().endswith(b"%%EOF"):
                draft.replace(target)
                return
        time.sleep(1)
    raise RuntimeError(f"HTML-to-PDF output missing (Edge returned {run.returncode})")


def row_cost(fixture, arm, r):
    return (
        f"<tr><th>{fixture}</th><td>{arm}</td><td>{r['queries']:,}</td><td>{r['build_ms']:.3f}</td>"
        f"<td>{r['gather_rgb_ms']:.3f}</td><td>{r['address_weight_count_mean']:.1f} / {r['address_weight_count_max']}</td>"
        f"<td>{r['materialized_stencil_bytes'] / 2**20:.2f}</td></tr>"
    )


def make(root, out, freeze):
    out.mkdir(parents=True, exist_ok=True)
    result = json.loads((root / "stageA.json").read_text(encoding="utf-8"))
    panels = [(title, means(root, wl, view, key), key) for wl, view, title, key in EXAMPLES]
    # Share the absolute residual maximum across every plot and the complete views.
    maximum = max(max(
        max(float(np.abs(v - data["parts"]["ref"]).max()) for v in data["parts"].values()),
        max(float(np.abs(v - data["complete"]["ref"]).max()) for v in data["complete"].values()))
        for _, data, key in panels
    )
    costs = []
    for workload, fixture in (("S128", "Glass sphere"), ("L132", "Lens")):
        d = json.loads((root / f"measure_{workload}.json").read_text(encoding="utf-8"))
        for arm in ("B", "S", "A", "SA"):
            costs.append(row_cost(f"{fixture} sender", arm, d["object"][arm]["class1"]))
        for arm in ("B", "R"):
            costs.append(row_cost(f"{fixture} room", arm, d["room"][arm]))
    fixtures = [("debiased_high_and_complete_image_error.png", "HIGH and complete-image error",
                 "Fixed WL123A regions and two split seeds. Error bars are standard errors from the frozen analysis.")]
    errors(out / fixtures[0][0], result)
    for title, data, key in panels:
        kinds = ("high", "complete", "class-1", "class-2") if key == "S_ZC:floor_caustic" else (
            ("high", "complete", "class-1") if key else ("high",))
        for kind in kinds:
            name = f"{title.lower().replace(' ', '_').replace('-', '_')}_{kind.replace('-', '_')}_reference_arms_residual.png"
            render(out / name, title, data, kind, maximum)
            fixtures.append((name, f"{title} - {kind.upper()}",
                             "Each row uses the same camera and exposure across arms. Absolute errors use the shared linear luminance scale."))
    assets = []
    for src in (HERE.parent / "protocol_stageA.json", root / "stageA.json", root / "measure_S128.json",
                root / "measure_L132.json", root / "chain.status"):
        dest = out / src.name
        shutil.copyfile(src, dest)
        assets.append(dest.name)
    rows = ""
    for key, name in (("S_ZC:floor_caustic", "Glass sphere floor caustic"), ("L_VTLL:through_focal", "Lens through-focal")):
        row = result["rois"][key]["high"]
        rows += "<tr><th>" + html.escape(name) + "</th>" + "".join(f"<td>{row[a]['eps']:.3f}</td>" for a in ARMS) + "</tr>"
    figures = "\n".join(f'<figure><h2>{html.escape(title)}</h2><img src="{file}" alt="{html.escape(title)}">'
                         f'<figcaption>{html.escape(desc)}</figcaption></figure>' for file, title, desc in fixtures)
    style = """
@page { size: A4 landscape; margin: 13mm; }
body { color:#192330; font: 15px/1.45 system-ui, sans-serif; margin: 20px auto; max-width: 1160px; }
h1 { font-size: 2rem; margin: 0 0 10px; } h2 { font-size: 1.3rem; margin: 0 0 12px; }
small { color:#405369; } table { border-collapse: collapse; width:100%; margin:20px 0; }
th, td { padding: 9px 11px; border-bottom: 1px solid #cdd5df; text-align:right; } th:first-child { text-align:left; }
figure { margin: 28px 0 0; } figure img { display:block; max-width:100%; max-height: 143mm; object-fit:contain; margin:auto; }
figcaption { margin-top: 8px; }
.cost { margin-top:38px; } .cost th, .cost td { padding:5px 8px; }
@media print { body { margin:0; } .cost, figure { break-before:page; break-inside:avoid; margin:0; } }
"""
    index = out / "index.html"
    index.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>WL123B Continuous Sender Reconstruction</title>
<style>{style}</style><body>
<small>ReST-GI / ECRO dielectric / reviewer package</small>
<h1>WL123B Continuous Sender Reconstruction</h1>
<p>Stage A <strong>{result['outcome']}</strong>. Completion class <strong>C</strong>.
Frozen implementation <code>{html.escape(freeze)}</code>. 152 probe passes in 76 pairs and 54 focused checks completed.</p>
<p>All oracle arms retain the same SA1m1 and R1 resolution, exact source and local transport. None met the gate
for practical validation. Existing learned checkpoints, runtime relation updates and frame time remain unverified.</p>
<table><thead><tr><th>Loss ROI</th>{''.join(f'<th>{a}</th>' for a in ARMS)}</tr></thead><tbody>{rows}</tbody></table>
<p>The HIGH adequacy tolerance is 0.05. Figure exposures are fixed within each view. The shared absolute residual
scale is [0, {maximum:.5g}] in linear luminance, displayed with a square-root transform.</p>
<p>Joint sender interpolation (SA) reduced the sphere target flux from 76.4% to 68.5% of the exact reference.
Joint sender and room interpolation (SAR) reduced lens target flux from 70.4% to 65.7%.</p>
<p>Arms are {' · '.join(f'{a} {LABELS[a]}' for a in ARMS)}.</p>
<p>{' · '.join(f'<a href="{name}">{name}</a>' for name in assets)}.</p>
<section class="cost">
<h2>Measured RTX 5080 lookup cost</h2>
<p>Warm synchronized medians over nine repeats. Sender measurements use class-1 materialized tables.</p>
<table>
<thead><tr><th>Field</th><th>Arm</th><th>Queries</th><th>Address (ms)</th><th>RGB gather (ms)</th>
<th>Positive taps, mean / max</th><th>Scratch (MiB)</th></tr></thead>
<tbody>{''.join(costs)}</tbody>
</table>
<p>Radiance state stayed at 31,488 bytes for the sphere and 62,208 bytes for the lens. Scratch is the explicit
address/weight array of this implementation. These isolated GPU measurements exclude full transport application and deployment costs.</p>
</section>
{figures}
</body></html>
""", encoding="utf-8")
    pdf(index.resolve(), root)
    reviewed = assets + [a[0] for a in fixtures] + ["index.html", "index.pdf"]
    (out / "manifest.json").write_text(json.dumps({
        "batch": "WL123B", "freeze": freeze, "primary_outcome": result["outcome"],
        "absolute_residual_max_linear_luminance": maximum, "figures": len(fixtures),
        "artifacts": {name: sha(out / name) for name in reviewed},
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("freeze")
    cli.add_argument("--out", type=Path, default=REPO / "evaluation" / "123B")
    args = cli.parse_args()
    make(args.root.resolve(), args.out.resolve(), args.freeze)
