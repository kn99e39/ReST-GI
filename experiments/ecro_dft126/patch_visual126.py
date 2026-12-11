"""WL126A: render the active native parent-patch partition on validated scenes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

for label in ("ecro_fsr124", "ecro_sr115", "ecro_fc125a", "ecro_fs125b", "ecro_dft126"):
    sys.path.insert(0, str(REPO / "experiments" / label))

from backend124 import C, T, PT, dr, mi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def colors(n):
    rng = np.random.default_rng(126126)
    perm = rng.permutation(max(n, 1))
    h = ((perm % n) / max(n, 1) + 0.61803398875) % 1.0
    s = np.full(n, 0.72, np.float32)
    v = np.full(n, 0.92, np.float32)
    rgb = hsv_to_rgb(np.stack([h, s, v], -1)).astype(np.float32)
    return np.vstack([np.zeros((1, 3), np.float32), rgb])


def tone(rgb):
    rgb = np.asarray(rgb, np.float64)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    hi = np.nanpercentile(lum, 99.5)
    return np.clip(np.asarray(rgb) / max(hi, 1e-6), 0, 1)


def ray_patch_map(ctx, cam, res):
    rng = mi.PCG32 if False else None
    ray, pix = PT.gen_rays(cam, res, 1, rng)
    si = ctx.scene.ray_intersect(ray, mi.Bool(True))
    sid = ctx.shape_id(si)
    pid, _ = ctx.patch_bin(si, sid, -ray.d)
    dr.eval(pid)
    dr.sync_thread()
    p = np.asarray(pid, dtype=np.int32)
    if p.size != res * res:
        p = np.asarray(p).reshape(-1)
    return p.reshape(res, res)


def boundary(pid):
    hit = pid >= 0
    edge = np.zeros_like(hit)
    edge[:, 1:] |= hit[:, 1:] & hit[:, :-1] & (pid[:, 1:] != pid[:, :-1])
    edge[:-1, :] |= hit[:-1, :] & hit[1:, :] & (pid[:-1, :] != pid[1:, :])
    edge[1:, :] |= hit[1:, :] & hit[:-1, :] & (pid[1:, :] != pid[:-1, :])
    edge[:, :-1] |= hit[:, :-1] & hit[:, 1:] & (pid[:, :-1] != pid[:, 1:])
    return edge


def load_beauty(case):
    if case.startswith("E2"):
        with np.load(REPO / "results/fs125b/primary/plots" / f"{case}_image.npz") as d:
            return np.asarray(d["full_ref"], np.float32)
    ref = REPO / "results/ecro_sr115/primary/refs" / f"ref_{case}_W0_0.npz"
    with np.load(ref) as d:
        value = sum(np.asarray(d[k], np.float32) for k in ("phys_e1", "phys_e2", "phys_h", "phys_c7_12", "phys_c13_24"))
    return value


def bbox_for(pids, pid):
    mask = np.isin(pid, pids)
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    h, w = pid.shape
    pad = max(8, int(round(.12 * max(mask.sum() / max(mask.sum() ** 0.5, 1), 32))))
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def save_crop_grid(out, case, beauty, pid, cmap, crops):
    fig, axes = plt.subplots(1, len(crops), figsize=(5.2 * len(crops), 4.2), layout="constrained")
    if len(crops) == 1:
        axes = [axes]
    for ax, (label, sy, sx) in zip(axes, crops):
        b = beauty[sy, sx]
        p = pid[sy, sx]
        ax.imshow(tone(b), interpolation="nearest")
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
        e = boundary(p)
        yy, xx = np.nonzero(e)
        ax.scatter(xx, yy, s=.2, c="#fff2a8", marker="s", alpha=.72, linewidths=0)
    fig.savefig(out / f"{case}_roi_overlays.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"batch": "WL126A", "commit": git_head(), "cases": {}}

    for case in ("N5", "N7", "E2_T0", "E2_T1"):
        if case.startswith("E2"):
            geom, light_name = PT.config(case)
            ctx = PT.Ctx(geom)
            cam = PT.FX["camera"]
            res = 256
            beauty = load_beauty(case)
            pids_meta = None
            view_name = "camera"
        else:
            geom, light = C.fixture(case)
            ctx = T.Ctx115(geom, "C")
            cam = C.views(case)["W0"]
            res = 512
            beauty = load_beauty(case)
            view_name = "W0"
            physical = REPO / "results/dft126/primary/physical" / f"{case}.npz"
            pids_meta = np.load(physical)["pids"]

        pid = ray_patch_map(ctx, cam, res)
        n = ctx.N
        palette = colors(n)
        partition = np.zeros((res, res, 3), np.float32)
        hit = pid >= 0
        partition[hit] = palette[np.asarray(pid[hit], dtype=np.int64) + 1]
        edge = boundary(pid)

        beauty_t = tone(beauty)
        overlay = beauty_t.copy()
        overlay[edge] = np.array([1.0, 0.92, 0.22], np.float32)

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), layout="constrained")
        axes[0].imshow(beauty_t)
        axes[0].set_title("Beauty reference")
        axes[1].imshow(partition)
        axes[1].set_title("Active parent-patch partition")
        axes[2].imshow(overlay)
        axes[2].set_title("Patch-boundary overlay")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{case} · {view_name} · {ctx.N} parent patches", x=.02, ha="left")
        fig.savefig(args.out / f"{case}_partition.png", dpi=190)
        plt.close(fig)

        crops = []
        if case.startswith("SSS"):
            pass
        if case in ("N5", "N7"):
            meta = np.load(REPO / "results/dft126/primary/physical" / f"{case}.npz")
            groups = json.loads(str(meta["meta"].item()))["groups"]
            for label, key in (("near_sphere", "sphere"), ("box_b", "boxB"), ("near_floor", "floor")):
                z = bbox_for(np.asarray(groups[key], np.int64), pid)
                if z:
                    crops.append((label, z[0], z[1]))
        else:
            with np.load(REPO / "results/dft126/primary/physical" / f"{case}.npz") as meta:
                groups = json.loads(str(meta["meta"].item()))["groups"]
                z = bbox_for(np.asarray(groups["panel"], np.int64), pid)
                if z:
                    crops.append(("glossy_panel", z[0], z[1]))

        if crops:
            save_crop_grid(args.out, case, beauty_t, pid, palette, crops)

        areas = np.asarray(ctx.G.PAREA, np.float64)
        if hasattr(ctx.G, "PSID"):
            sid = np.asarray(ctx.G.PSID, np.int64)
            per_object = {str(int(k)): int((sid == k).sum()) for k in np.unique(sid)}
        elif hasattr(ctx.G, "POBJ"):
            pobj = np.asarray(ctx.G.POBJ, np.int64)
            per_object = {str(int(k)): int((pobj == k).sum()) for k in np.unique(pobj)}
        else:
            per_object = {}
        projected = {str(int(k)): int((pid == k).sum()) for k in np.unique(pid[pid >= 0])}
        summary["cases"][case] = {
            "view": view_name,
            "resolution": [res, res],
            "total_parent_patches": int(n),
            "per_object_patch_counts": per_object,
            "patch_area_m2": {
                "min": float(areas.min()), "median": float(np.median(areas)),
                "max": float(areas.max())
            },
            "largest_projected_patches": sorted(
                ((count, pid_) for pid_, count in ((int(k), int(v)) for k, v in projected.items())),
                reverse=True
            )[:10],
            "crops": [c[0] for c in crops]
        }

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "provenance.json").write_text(json.dumps({
        "commit": git_head(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip(),
        "cases": summary["cases"],
        "implementation": "experiments/ecro_dft126/patch_visual126.py",
        "patch_rule": "experiments/ecro_lr3_102/mesh102.py:0.25 m object/dominant-normal/grid-cell clipping",
        "beauty_source": "existing same-view WL126/WL125 references; no rerender",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
