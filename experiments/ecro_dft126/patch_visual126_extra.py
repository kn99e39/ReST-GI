"""WL126A amendment: add BMW27 and LR3 patch-layout diagnostics."""
import argparse
import hashlib
import json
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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def tone(rgb):
    rgb = np.asarray(rgb, np.float64)
    hi = np.nanpercentile(rgb, 99.5)
    return np.clip(rgb / max(hi, 1e-9), 0, 1)


def srgb(rgb, exposure=1.0):
    rgb = np.clip(np.asarray(rgb, np.float64) * exposure, 0, None)
    return np.clip(np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(rgb, 1 / 2.4) - 0.055), 0, 1)


def palette(n):
    rng = np.random.default_rng(126127)
    order = rng.permutation(n)
    h = (order / max(n, 1) + 0.61803398875) % 1
    return hsv_to_rgb(np.stack([h, np.full(n, .72), np.full(n, .92)], -1)).astype(np.float32)


def boundary(patch):
    hit = patch >= 0
    edge = np.zeros_like(hit)
    edge[:, 1:] |= hit[:, 1:] & hit[:, :-1] & (patch[:, 1:] != patch[:, :-1])
    edge[:-1, :] |= hit[:-1, :] & hit[1:, :] & (patch[:-1, :] != patch[1:, :])
    return edge


def save_scene_figure(out, name, beauty, patch, edge, summary_title):
    n = int(patch.max()) + 1 if patch.size and patch.max() >= 0 else 1
    colors = palette(n)
    partition = np.zeros((*patch.shape, 3), np.float32)
    hit = patch >= 0
    partition[hit] = colors[patch[hit]]
    overlay = tone(beauty).copy()
    overlay[edge] = (1.0, .92, .22)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    ax[0].imshow(tone(beauty)); ax[0].set_title("Beauty reference")
    ax[1].imshow(partition); ax[1].set_title("Active parent-patch partition")
    ax[2].imshow(overlay); ax[2].set_title("Patch-boundary overlay")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(summary_title, x=.02, ha="left")
    fig.savefig(out / f"{name}_partition.png", dpi=170)
    plt.close(fig)


def bmw27(out):
    sys.path.insert(0, str(REPO / "experiments/ecro_rep115"))
    import lr3_r115 as LR3

    xml = REPO / "results/ecro_bmw118b/scene_v2/scene_bmw118b.xml"
    export = REPO / "results/ecro_bmw118b/scene_v2/export_bmw118b.json"
    cams = json.loads(export.read_text())["cameras"]
    refdir = REPO / "results/ecro_bmw118b/primary/ref_mitsuba"
    lr = LR3.LR3(str(xml))
    ctx = lr.ctx
    g = ctx.G
    lens = np.array([len(m[3]) for m in ctx.meshes], dtype=np.int64)
    foff = np.concatenate([[0], np.cumsum(lens)[:-1]])
    shape_map = np.full(256, -1, dtype=np.int64)
    for shape_index, shape in enumerate(ctx.scene.shapes()):
        raw = LR3.dr.reinterpret_array_v(
            LR3.U, LR3.mi.ShapePtr(shape)
        )
        LR3.dr.eval(raw)
        shape_map[int(np.asarray(raw)[0])] = shape_index

    def exact_patch(cam):
        W, H = 640, 360
        sens = LR3.sensor(cam, (W, H))
        lane = LR3.dr.arange(LR3.U, W * H)
        pos = LR3.mi.Point2f(
            (LR3.F((lane % W) + .5) / W),
            (LR3.F((lane // W) + .5) / H),
        )
        ray, _ = sens.sample_ray(0.0, .5, pos, LR3.mi.Point2f(.5, .5))
        si = ctx.scene.ray_intersect(ray, LR3.mi.Bool(True))
        raw = LR3.dr.reinterpret_array_v(LR3.U, si.shape)
        LR3.dr.eval(si.is_valid(), raw, si.prim_index, si.p, si.n, ray.d)
        LR3.dr.sync_thread()

        valid = np.asarray(si.is_valid(), dtype=bool).reshape(-1)
        sid_raw = np.asarray(raw, dtype=np.int64).reshape(-1)
        sid = np.where(
            (sid_raw >= 0) & (sid_raw < len(shape_map)),
            shape_map[sid_raw],
            -1,
        )
        prim = np.asarray(si.prim_index, dtype=np.int64).reshape(-1)
        point = np.asarray(si.p).reshape(-1, 3)
        normal = np.asarray(si.n).reshape(-1, 3)
        direction = np.asarray(ray.d).reshape(-1, 3)

        sid = np.minimum(sid, len(ctx.meshes) - 1)
        cls = np.zeros(W * H, dtype=np.int64)
        in_range = valid & (sid >= 0) & (foff[sid] + prim >= 0)
        local = foff[sid[in_range]] + prim[in_range]
        cls[in_range] = g.FACE_CLS[local]
        c0 = np.floor(point * (1.0 / g.cell)).astype(np.int64) - g.CMIN
        found = np.zeros(W * H, dtype=bool)
        pid = np.full(W * H, -1, dtype=np.int64)

        ax = cls // 2
        for dz in (0, -1, 1):
            c = c0.copy()
            c[np.arange(W * H), ax] += dz
            inside = (
                valid
                & (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 2] >= 0)
                & (c[:, 0] < g.CDIM[0]) & (c[:, 1] < g.CDIM[1]) & (c[:, 2] < g.CDIM[2])
            )
            code = (
                ((sid * 6 + cls) * g.CDIM[0] + np.maximum(c[:, 0], 0))
                * g.CDIM[1] * g.CDIM[2]
                + np.maximum(c[:, 1], 0) * g.CDIM[2]
                + np.maximum(c[:, 2], 0)
            )
            idx = np.searchsorted(g.KEYS, code)
            hit = inside & (idx < len(g.KEYS)) & (g.KEYS[idx] == code) & ~found
            if hit.any():
                front = np.sum(normal[hit] * (-direction[hit]), axis=1) > 0
                hit_index = np.flatnonzero(hit)
                key_index = idx[hit]
                pid[hit_index] = np.where(front, g.KFRONT[key_index], g.KBACK[key_index])
                found[hit_index] = True
        return pid.reshape(H, W)

    summary = {"scene": "BMW27", "total_parent_patches": 20911,
               "patch_rule": "MeshGeom: 25 cm world grid, object + dominant-normal class",
               "extraction_status": "exact host replay of active patch_of",
               "views": {}}

    for ci, (name, cam) in enumerate(cams.items()):
        patch = exact_patch(cam)
        z = np.load(refdir / f"ref_{ci:02d}.npz")
        beauty = np.asarray(z["mean"], np.float32)[..., :3]
        edge = boundary(patch)
        save_scene_figure(out, f"BMW27_camera_{ci+1:02d}_{name}", beauty, patch, edge,
                          f'BMW27 · camera "{name}" · {ctx.N} parent patches')
        summary["views"][name] = {
            "camera_index": ci,
            "resolution": [640, 360],
            "visible_parent_patches": int(np.unique(patch[patch >= 0]).size),
            "extraction_status": "exact",
        }
    return summary


def lr3(out):
    import mitsuba as mi
    mi.set_variant("scalar_rgb")
    import drjit as dr
    sys.path.insert(0, str(REPO / "experiments/ecro_lr3_102"))
    import mesh102 as MG

    xml = Path(r"C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml")
    scene = mi.load_file(str(xml), resx=1280, resy=720)
    meshes = MG.mesh_arrays(scene, mi)
    g = MG.MeshGeom(meshes)

    lens = np.array([len(m[3]) for m in meshes], dtype=np.int64)
    foff = np.concatenate([[0], np.cumsum(lens)[:-1]])
    W, H = 1280, 720
    sensor = scene.sensors()[0]
    lane = dr.arange(mi.UInt32, W * H)
    pos = mi.Point2f(
        (mi.Float((lane % W) + .5) / W),
        (mi.Float((lane // W) + .5) / H),
    )
    ray, _ = sensor.sample_ray(0.0, .5, pos, mi.Point2f(.5, .5))
    si = scene.ray_intersect(ray, mi.Bool(True))
    sid = mi.UInt32(dr.opaque(mi.UInt32, 0))
    for shape_index, shape in enumerate(scene.shapes()):
        sid = dr.select(si.shape == shape, mi.UInt32(shape_index), sid)
    dr.eval(si.is_valid(), sid, si.prim_index, si.p, si.n, ray.d)

    valid = np.asarray(si.is_valid(), dtype=bool).reshape(-1)
    sid = np.asarray(sid, dtype=np.int64).reshape(-1)
    prim = np.asarray(si.prim_index, dtype=np.int64).reshape(-1)
    point = np.asarray(si.p).reshape(-1, 3)
    normal = np.asarray(si.n).reshape(-1, 3)
    direction = np.asarray(ray.d).reshape(-1, 3)

    cls = np.zeros(W * H, dtype=np.int64)
    in_range = valid & (sid >= 0)
    local = foff[sid[in_range]] + prim[in_range]
    accepted = local < len(g.FACE_CLS)
    local_index = np.flatnonzero(in_range)
    cls[local_index[accepted]] = g.FACE_CLS[local[accepted]]
    c0 = np.floor(point * (1.0 / g.cell)).astype(np.int64) - g.CMIN
    found = np.zeros(W * H, dtype=bool)
    pid = np.full(W * H, -1, dtype=np.int64)
    ax = cls // 2
    for dz in (0, -1, 1):
        c = c0.copy()
        c[np.arange(W * H), ax] += dz
        inside = (
            valid
            & (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 2] >= 0)
            & (c[:, 0] < g.CDIM[0]) & (c[:, 1] < g.CDIM[1]) & (c[:, 2] < g.CDIM[2])
        )
        code = (
            ((sid * 6 + cls) * g.CDIM[0] + np.maximum(c[:, 0], 0))
            * g.CDIM[1] * g.CDIM[2]
            + np.maximum(c[:, 1], 0) * g.CDIM[2]
            + np.maximum(c[:, 2], 0)
        )
        idx = np.searchsorted(g.KEYS, code)
        hit = inside & (idx < len(g.KEYS)) & (g.KEYS[idx] == code) & ~found
        if hit.any():
            front = np.sum(normal[hit] * (-direction[hit]), axis=1) > 0
            hit_index = np.flatnonzero(hit)
            key_index = idx[hit]
            pid[hit_index] = np.where(front, g.KFRONT[key_index], g.KBACK[key_index])
            found[hit_index] = True

    patch = pid.reshape(H, W)
    edge = boundary(patch)
    ref = Path(r"C:\Users\dna10\TransGI-Reproduction-data\runs\living_room_3\reference\static_V0.npz")
    beauty = np.asarray(np.load(ref)["full"], np.float32)
    save_scene_figure(out, "LR3_V0", beauty, patch, edge,
                      f"LR3 · V0 · {g.N} parent patches")

    geom_meta = REPO / "results/ecro_lr3_114a/primary/data/geometry.json"
    meta = json.loads(geom_meta.read_text())
    geom_npz = np.load(REPO / "results/ecro_lr3_114a/primary/data/geometry.npz")
    pobj = geom_npz["pobj"]
    per_object = {}
    for oi in np.unique(pobj):
        count = int((pobj == oi).sum())
        name = str(meta["objects_spec"][int(oi)]["object"])
        per_object[name] = count
    return {
        "scene": "LR3",
        "view": "V0",
        "resolution": [1280, 720],
        "total_parent_patches": int(g.N),
        "extraction_status": "exact host replay of active patch_of",
        "visible_parent_patches": int(np.unique(patch[patch >= 0]).size),
        "per_object_patch_counts": per_object,
        "patch_area_m2": {
            "min": float(g.PAREA.min()), "median": float(np.median(g.PAREA)), "max": float(g.PAREA.max())
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--bmw-only", action="store_true")
    p.add_argument("--lr3-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"batch": "WL126A amendment", "commit": git_head(),
               "cases": {}}
    if not args.lr3_only:
        summary["cases"]["BMW27"] = bmw27(args.out)
    if not args.bmw_only:
        summary["cases"]["LR3"] = lr3(args.out)
    (args.out / "amendment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "amendment_provenance.json").write_text(json.dumps({
        "commit": git_head(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip(),
        "BMW27": "exact patch_of/primary-ray IDs from LR3 runtime on scene_v2",
        "LR3": "beauty and geometry summary only; exact view-space extraction blocked in this runtime",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
