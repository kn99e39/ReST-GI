"""Review images from archived frames and raw WL136 HDR controls."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/receiver136/primary"
PACKAGE = ROOT / "evaluation/136"
CELL = 0.0078125
FOOT = ("SPH", "SPH_short", "SPH_edge", "SPH_moved", "SPH_rgb")

plt.rcParams.update({"font.size": 9, "text.color": "#193644", "axes.titlecolor": "#193644"})


def zload(name):
    with np.load(OUT / name) as z:
        return dict(z)


def save(fig, name):
    fig.savefig(PACKAGE / name, dpi=185, facecolor="white", bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def tone(x):
    a = np.maximum(x, 0)
    return (a / (1 + a)) ** (1 / 2.2)


def crop(mask, pad):
    y, x = np.where(mask)
    return tuple(slice(max(0, t.min() - pad), min(n, t.max() + pad + 1))
                 for t, n in zip([y, x], mask.shape))


def edges(pid):
    edge = np.zeros(pid.shape, bool)
    edge[1:] |= (pid[1:] != pid[:-1]) & (pid[1:] >= 0) & (pid[:-1] >= 0)
    edge[:, 1:] |= (pid[:, 1:] != pid[:, :-1]) & (pid[:, 1:] >= 0) & (pid[:, :-1] >= 0)
    layer = np.zeros((*edge.shape, 4))
    layer[edge] = [0.25, 0.78, 0.75, 0.38]
    return layer


def tile(ax, data, title, overlay=None, **kwargs):
    ax.imshow(data, interpolation="nearest", **kwargs)
    if overlay is not None:
        ax.imshow(overlay, interpolation="nearest")
    ax.set_title(title, pad=4)
    ax.axis("off")


def archive(z):
    ar = ["ref", "D2P", "D3a", "D3S", "D4R", "D4Q"]
    labels = ["Path trace", "D2P physical", "D3 s13211", "D3S scalar", "D4R bridge", "D4Q query"]
    box = crop(z["archive_roi"], 3)
    overlay = edges(z["center_pid"])[box]
    anchor = z["archive_ref"]
    scale = float(np.quantile(anchor[z["archive_roi"]].mean(-1), .995))
    fig, axs = plt.subplots(4, 6, figsize=(12, 6.8), gridspec_kw={"height_ratios": [1.25, 1.25, 1, 1]})
    for col, (key, label) in enumerate(zip(ar, labels)):
        v = z["archive_" + key]
        tile(axs[0, col], tone(z["archive_" + key + "_full"]), label)
        tile(axs[1, col], tone(v), "Indirect" if col == 0 else "")
        tile(axs[2, col], v[box].mean(-1), "Linear ROI" if col == 0 else "", overlay,
             cmap="inferno", vmin=0, vmax=scale)
        tile(axs[3, col], (v[box] - anchor[box]).mean(-1), "Signed residual" if col == 0 else "", overlay,
             cmap="RdBu_r", vmin=-scale, vmax=scale)
    fig.subplots_adjust(wspace=.09, hspace=.25)
    save(fig, "archive.png")
    return scale


def surface(z):
    box = crop(z["surface_roi"], 8)
    overlay = edges(z["pid"])[box]
    incident = z["incident"]
    rad = z["floor_physical"]
    es = float(incident[z["surface_roi"]].mean(-1).max())
    ls = float(rad[z["surface_roi"]].mean(-1).max())
    fig, ax = plt.subplots(3, 6, figsize=(12, 4.9))
    top = [("incident", "Native hit E"), ("incident_lumped", "Mass-lumped hats"),
           ("incident_gram", "Gram projection"),
           ("floor_physical", "Lambert L"), ("floor_learned_13211", "Learned L (s13211)"),
           ("floor_span_13211", "Frozen-span L")]
    names = [("native_lambert", "Native + Lambert"), ("gram_lambert", "Gram + Lambert"),
             ("output_ls", "Signed output LS"), ("output_nnls", "Positive output NNLS"),
             ("learned_13211", "H2 s13211"), ("learned_13212", "H2 s13212")]
    for i, (key, label) in enumerate(top):
        vmax = es if i < 3 else ls
        tile(ax[0, i], z[key][box].mean(-1), label, overlay, cmap="inferno", vmin=0, vmax=vmax)
    for i, (key, label) in enumerate(names):
        d = (z["floor_" + key] - rad)[box].mean(-1)
        tile(ax[1, i], d, label, overlay, cmap="RdBu_r", vmin=-ls, vmax=ls)
        tile(ax[2, i], np.abs(d), "Absolute residual" if i == 0 else "", overlay,
             cmap="magma", vmin=0, vmax=ls)
    fig.subplots_adjust(wspace=.1, hspace=.24)
    save(fig, "surface.png")
    return es, ls


def projected_camera(z):
    box = crop(z["camera_roi"], 5)
    overlay = edges(z["center_pid"])[box]
    anchor = z["camera_physical"]
    scale = float(anchor[z["camera_roi"]].mean(-1).max())
    names = [("physical", "Matched physical"), ("native_lambert", "Native + Lambert"),
             ("output_ls", "Signed LS"), ("output_nnls", "Positive NNLS"),
             ("span_13211", "Fixed-span oracle"), ("learned_13211", "Original H2")]
    fig, ax = plt.subplots(2, 6, figsize=(12, 3.2))
    for i, (key, label) in enumerate(names):
        v = z[f"camera_{key}"]
        tile(ax[0, i], v[box].mean(-1), label, overlay, cmap="inferno", vmin=0, vmax=scale)
        tile(ax[1, i], (v[box] - anchor[box]).mean(-1), "Signed residual" if i == 0 else "",
             overlay, cmap="RdBu_r", vmin=-scale, vmax=scale)
    fig.subplots_adjust(wspace=.1, hspace=.24)
    save(fig, "camera.png")
    return scale


def positions():
    fixtures = {name: zload(f"{name}_fields.npz") for name in FOOT}
    scale = float(fixtures["SPH"]["floor_physical"].mean(-1).max())
    fig, ax = plt.subplots(3, len(FOOT), figsize=(11, 5.4))
    rows = []
    for i, (name, z) in enumerate(fixtures.items()):
        box = crop(z["surface_roi"], 8)
        overlay = edges(z["pid"])[box]
        phys, learned = z["floor_physical"], z["floor_learned_13211"]
        tile(ax[0, i], phys[box].mean(-1), name, overlay, cmap="inferno", vmin=0, vmax=scale)
        tile(ax[1, i], learned[box].mean(-1), "Learned" if i == 0 else "", overlay,
             cmap="inferno", vmin=0, vmax=scale)
        tile(ax[2, i], (learned - phys)[box].mean(-1), "Signed residual" if i == 0 else "",
             overlay, cmap="RdBu_r", vmin=-scale, vmax=scale)
        record = json.loads((PACKAGE / f"{name}.json").read_text())
        cy, cx = record["surface"]["fields"]["physical"]["roi"]["centroid"]
        # The floor has 12 x 12 square carrier patches and 32 native cells per side.
        uv = (np.array([cy, cx]) + .5) * CELL
        distance = float(np.min(np.abs(uv - np.rint(uv / .25) * .25)))
        pid = int(z["pid"][int(round(cy)), int(round(cx))])
        rows.append(dict(scene=name, x_z_metres=(uv[::-1] - 1.5).tolist(), patch=pid, distance_to_edge_m=distance))
    fig.subplots_adjust(wspace=.1, hspace=.26)
    save(fig, "poses.png")
    (PACKAGE / "placement.json").write_text(json.dumps(rows, indent=2) + "\n")
    return scale


def directional():
    a, b = [zload(f"SPH_{t}.npz")["angular"] for t in ("test_a", "test_b")]
    field = (a + b).sum(-1) / 2
    totals = field.sum((0, 1, 3))
    lead = np.argsort(totals)[-3:][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 2.6), layout="constrained")
    for ax, bn in zip(axes, lead):
        v = field[:, :, bn].sum((0, 1))
        fit = v / v.sum()
        z0 = (bn // 16) / 4
        frac = (z0 * .125 + .125**2 / 2) / (z0 * .25 + .25**2 / 2)
        neutral = np.array([frac, frac, 1 - frac, 1 - frac]) / 2
        x = np.arange(4)
        ax.bar(x - .18, fit, .36, color="#146f72", label="Measured")
        ax.bar(x + .18, neutral, .36, color="#cfab73", label="Cosine-neutral")
        ax.set_xticks(x, ["low, low", "low, high", "high, low", "high, high"], fontsize=8)
        ax.set_title(f"Native bin {bn} · {totals[bn]/totals.sum():.1%} of floor FIX flux")
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share within native bin")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "angular.png")


if __name__ == "__main__":
    original = zload("SPH_fields.npz")
    scales = {"archive": archive(original), "surface": surface(original),
              "isolated_camera": projected_camera(original), "positions": positions()}
    directional()
    (PACKAGE / "display_scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    box = crop(original["surface_roi"], 8)
    patch = original["pid"][box]
    np.savez_compressed(PACKAGE / "principal_hdr_crop.npz",
                        origin=np.array([b.start for b in box]), patch=patch, roi=original["surface_roi"][box],
                        **{k: v[box] for k, v in original.items() if k.startswith(("floor_", "incident"))})
