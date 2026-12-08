"""Local spatial projection of the existing HIGH response, with native paths and angular bins."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import trace118e as T
from witness118e import camera_data

HERE = Path(__file__).resolve().parent


class LocalProjection:
    """Four spatial children on geometry-selected curved patches. Pick coordinates once per geometry."""

    def __init__(self, geometry, bins, cosine_max, budget_fraction):
        self.bins = bins
        self.parents = geometry.N
        self.group = np.full(geometry.N, -1, np.int32)
        self.axes = np.zeros((geometry.N, 2), np.uint32)
        self.cut = np.zeros((geometry.N, 2), np.float32)
        eligible = np.flatnonzero(geometry.PCOS <= cosine_max)
        order = np.lexsort((eligible, geometry.PCOS[eligible]))
        self.parent_ids = eligible[order[:math.floor(budget_fraction * geometry.N)]]
        n = len(self.parent_ids)
        self.group[self.parent_ids] = np.arange(n, dtype=np.int32)
        for p in self.parent_ids:
            start = geometry.P_TOFF[p]
            stop = start + geometry.P_TCNT[p]
            v0 = geometry.T_V0[start:stop]
            vertices = np.concatenate((v0, v0 + geometry.T_E1[start:stop], v0 + geometry.T_E2[start:stop]), 0)
            lo, hi = vertices.min(0), vertices.max(0)
            axes = np.argsort(-(hi - lo), kind="stable")[:2]
            self.axes[p] = axes
            self.cut[p] = (lo[axes] + hi[axes]) / 2
        self.row_count = self.parents + 4 * n
        self.parent_of = np.concatenate((np.arange(self.parents), np.repeat(self.parent_ids, 4)))

    def upload(self):
        self.groups_dev = T.P.I32(self.group)
        self.axes_dev = T.U(self.axes.ravel())
        self.cut_dev = T.F(self.cut.ravel())

    def slot(self, coarse_slot, position, active):
        dr, mi, U, F = T.dr, T.mi, T.U, T.F
        patch = coarse_slot // self.bins
        grp = dr.gather(T.P.I32, self.groups_dev, patch, active)
        a0 = dr.gather(U, self.axes_dev, 2 * patch, active)
        a1 = dr.gather(U, self.axes_dev, 2 * patch + 1, active)
        x0 = dr.select(a0 == 0, position.x, dr.select(a0 == 1, position.y, position.z))
        x1 = dr.select(a1 == 0, position.x, dr.select(a1 == 1, position.y, position.z))
        b0 = x0 >= dr.gather(F, self.cut_dev, 2 * patch, active)
        b1 = x1 >= dr.gather(F, self.cut_dev, 2 * patch + 1, active)
        quadrant = dr.select(b0, U(2), U(0)) + dr.select(b1, U(1), U(0))
        child = self.parents + U(dr.maximum(grp, 0)) * 4 + quadrant
        row = dr.select(active & (grp >= 0), child, patch)
        return row * self.bins + coarse_slot % self.bins

    def tables(self, sums, counts):
        means = sums / np.maximum(counts[..., None], 1)
        native_sums = sums[:self.parents].copy()
        native_counts = counts[:self.parents].copy()
        equiv = sums[self.parents:].reshape(-1, 4, self.bins, 3).sum(1)
        count_children = counts[self.parents:].reshape(-1, 4, self.bins).sum(1)
        native_sums[self.parent_ids] += equiv
        native_counts[self.parent_ids] += count_children
        native = (native_sums / np.maximum(native_counts[..., None], 1)).astype(np.float32)
        missing = counts == 0
        means[:self.parents] = native
        means[missing] = native[self.parent_of][missing]
        return native, means.astype(np.float32), native_counts


def estimate_tables(lr, projection, seed, spp, batch):
    ctx = lr.ctx
    nb = T.P.NB
    total_slots = ctx.N * nb
    fine_slots = projection.row_count * nb
    sums = np.zeros((fine_slots, 3), np.float64)
    counts = np.zeros(fine_slots, np.float64)
    for launch, done in enumerate(range(0, spp, batch)):
        n = total_slots * min(batch, spp - done)
        sd = T.dr.opaque(T.mi.UInt64, seed * 1000003 + launch)
        rng = T.mi.PCG32(size=n, initstate=sd, initseq=T.mi.UInt64(0))
        slot = T.dr.arange(T.U, n) % total_slots
        p, normal, (t, bv, nn) = ctx.patch_point(slot // nb, rng.next_float32(), rng.next_float32())
        v = ctx.dir_in_bin(slot % nb, rng.next_float32(), rng.next_float32())
        w = t * v.x + bv * v.y + nn * v.z
        active = T.dr.dot(w, normal) > 1e-3
        ray = T.mi.Ray3f(p + w * 2e-3, -w)
        key = projection.slot(slot, p, active)
        buckets, accepted = T.fast.trace_deep_sym(ctx, ray, rng, lr.L, "probe", T.DEPTH - 1,
                                                   key, fine_slots, probe_y=p, probe_ok=active)
        selected = np.asarray(accepted)
        counts += np.bincount(np.asarray(key)[selected], minlength=fine_slots)
        for name in ("f2", "fh", *T.HIGH[1:]):
            for i in range(3):
                sums[:, i] += buckets[f"{name}{i}"]
        if launch == 0 or (launch + 1) % 16 == 0:
            print("PROBE_PROGRESS", done + min(batch, spp - done), spp, flush=True)
    return projection.tables(sums.reshape(-1, nb, 3), counts.reshape(-1, nb))


def frame(lr, cam, projection, baseline, candidate, spp, seed_, res, batch, stale=None):
    n = math.prod(res)
    sens = T.L3.sensor(cam, res)
    acc = {k: np.zeros((n, 3), np.float64) for k in ("e1", "e2", "native", "candidate", "ref_e1", "ref_e2", "ref_high")}
    if stale is not None:
        old_ctx, old_projection, old_table, edit_sid = stale
        stale_dev = T.P.fl(old_table)
        acc["stale"] = np.zeros((n, 3), np.float64)
    stats = dict(paired_readout_s=0., independent_reference_s=0.)
    baseline_dev, candidate_dev = (T.P.fl(np.ascontiguousarray(v)) for v in (baseline, candidate))
    for launch, done in enumerate(range(0, spp, batch)):
        bb = min(batch, spp - done)
        tick = time.perf_counter()
        rng = T.rng_for(n * bb, seed_, launch)
        ray, pix = lr.gen_rays(sens, res, bb, rng)
        e1, e2, ray2, si, _, sid, patch, thr, active, _ = T.prefix(lr, ray, rng)
        slot, _, _, _ = T.slots(lr.ctx, si, ray2, patch)
        k = projection.slot(slot, si.p, active)
        v0 = T.table_value(baseline_dev, slot, active)
        v1 = T.table_value(candidate_dev, k, active)
        for name, val in zip(("e1", "e2", "native", "candidate"), (e1, e2, thr * v0, thr * v1)):
            acc[name] += T.scatter(val, pix, n)
        if stale is not None:
            old_si = T.mi.SurfaceInteraction3f(si)
            old_si.p -= T.mi.Vector3f(T.dr.select(sid == edit_sid, .03, 0.), 0., 0.)
            old_patch, old_bin = old_ctx.patch_bin(old_si, sid, -ray2.d)
            available = active & (old_patch >= 0)
            old_slot = T.U(T.dr.maximum(old_patch, 0)) * T.P.NB + old_bin
            old_k = old_projection.slot(old_slot, old_si.p, available)
            acc["stale"] += T.scatter(thr * T.table_value(stale_dev, old_k, available), pix, n)
        stats["paired_readout_s"] += time.perf_counter() - tick
        tick = time.perf_counter()
        rng = T.rng_for(n * bb, seed_ + 1_000_000, launch)
        ray, pix = lr.gen_rays(sens, res, bb, rng)
        ref, _ = T.fast.trace_deep_sym(lr.ctx, ray, rng, lr.L, "cam", T.DEPTH, pix, n)
        for name in ("e1", "e2", *T.HIGH):
            key = f"ref_{name}" if name in ("e1", "e2") else "ref_high"
            acc[key] += np.stack([ref[f"{name}{c}"] for c in range(3)], -1)
        stats["independent_reference_s"] += time.perf_counter() - tick
    return {**{k: (v / spp).reshape(res[1], res[0], 3).astype(np.float32) for k, v in acc.items()}, **stats}


def moved_cam(cam, degrees):
    theta = math.radians(degrees)
    rot = np.array([[math.cos(theta), 0, math.sin(theta)], [0, 1, 0], [-math.sin(theta), 0, math.cos(theta)]])
    center = np.asarray(cam["target"])
    eye = np.asarray(cam["origin"])
    return {**cam, "origin": (center + rot @ (eye - center)).tolist()}


def load_fixture(scene_file):
    """WL93E G010 panel and box geometry, with native mesh/Lambert surroundings."""
    case = json.loads(scene_file.read_text())
    mi, P = T.mi, T.P
    mats = {0: .5, 3: .7, 4: .5, 5: .6}
    dictionary = {"type": "scene"}
    for i, rect in enumerate(P.S.stationary_rects() + P.S.box_faces(case["geom"]["A"], 4)
                              + P.S.box_faces(case["geom"]["B"], 5)):
        material = rect[-1]
        if material == 1:
            bsdf = {"type": "roughconductor", "distribution": "ggx", "alpha": .01, "material": "none",
                    "specular_reflectance": .85}
        else:
            bsdf = {"type": "diffuse", "reflectance": mats[material]}
        dictionary[f"rect{i}"] = {"type": "rectangle", "bsdf": bsdf,
                                   "to_world": mi.ScalarTransform4f(P.S.rect_matrix(*rect[:5]).tolist())}
    scene = mi.load_dict(dictionary, optimize=False)
    lr = T.L3.LR3.__new__(T.L3.LR3)
    lr.scene, lr.ctx, lr.L = scene, P.Ctx(scene), P.Lights(case["lights"])
    lr.N = lr.ctx.N
    lr.shape_ids = [s.id() for s in scene.shapes()]
    lr.init_seconds = 0
    return lr, [{**case["camera"], "up": [0, 0, 1]}]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=("bmw", "lr3", "sharp"))
    p.add_argument("xml", type=Path)
    p.add_argument("cameras", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--rigid-from", type=Path)
    p.add_argument("--replica", type=int)
    args = p.parse_args()
    rules = json.loads((HERE / "protocol/stage_bc_spatial.json").read_text())
    s = rules["sampling"]
    count = 1 if args.smoke else s["replicas"]
    if args.replica is not None and not 0 <= args.replica < count:
        p.error(f"--replica must be in [0, {count})")
    res = tuple(s["resolution"])
    T.configure("bmw" if args.scene == "sharp" else args.scene)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scene == "sharp":
        lr, cams = load_fixture(args.xml)
    else:
        lr = T.L3.LR3(str(args.xml))
        cams = camera_data(args.cameras, args.scene)
    if args.scene == "bmw":
        cams.extend(moved_cam(cams[4], d) for d in s["bmw_new_view_yaw_deg"])
    old = None
    if args.rigid_from:
        if args.scene != "bmw":
            raise ValueError("rigid fixture requires the native BMW27")
        edit_name = "lightsReflector__00__HeadlightChrome"
        old = lr
        lr = T.L3.LR3(str(args.xml))
        target = next(shape for shape in lr.scene.shapes() if shape.id() == edit_name)
        edit_params = T.mi.traverse(target)
        v = edit_params["vertex_positions"]
        edit_params["vertex_positions"] = v + T.dr.select(T.dr.arange(T.U, T.dr.width(v)) % 3 == 0, .03, 0.)
        edit_params.update()
        lr.ctx = T.P.Ctx(lr.scene)
        lr.N = lr.ctx.N
        edit_sid = lr.shape_ids.index(edit_name)
        old_projection = LocalProjection(old.ctx.G, T.P.NB, rules["allocation"]["cosine_max"],
                                         rules["allocation"]["max_fraction"])
        old_projection.upload()
        cams = [cams[i] for i in (4, 6, 7)]
    tick = time.perf_counter()
    projection = LocalProjection(lr.ctx.G, T.P.NB, rules["allocation"]["cosine_max"],
                                 rules["allocation"]["max_fraction"])
    projection.upload()
    if args.replica in (None, 0):
        (args.out / "meta.json").write_text(json.dumps(dict(
            xml_sha256=T.digest(args.xml), cameras_sha256=T.digest(args.cameras), cameras=cams,
            mitsuba=T.mi.__version__, drjit=T.dr.__version__, layout_s=time.perf_counter() - tick,
            native_rows=projection.parents, selected_patches=projection.parent_ids.size,
            rows=projection.row_count, nb=projection.bins, lookup_bytes=projection.group.nbytes + projection.axes.nbytes + projection.cut.nbytes,
            build_seconds=lr.init_seconds, shapes=lr.shape_ids,
            selected_shapes=np.bincount(lr.ctx.G.POBJ[projection.parent_ids], minlength=len(lr.shape_ids)).tolist(),
            smoke=args.smoke, rigid_edit="reflector +0.03 m along x" if old is not None else None), indent=2))
        T.save(args.out / "layout.npz", parent_ids=projection.parent_ids, axes=projection.axes, cut=projection.cut)
    root = s["seed_root"] + {"lr3": 50_000_000, "sharp": 100_000_000, "bmw": 0}[args.scene]
    if old is not None:
        root += 150_000_000
    selected = [4] if args.scene == "bmw" and args.smoke else ([0] if args.smoke else list(range(len(cams))))
    replicas = range(count) if args.replica is None else (args.replica,)
    for replica in replicas:
        tables = args.out / f"table_{replica}.npz"
        if tables.exists():
            with np.load(tables) as t:
                baseline, candidate = t["native"], t["candidate"]
        else:
            tick = time.perf_counter()
            table_spp = s["smoke_table_spp"] if args.smoke else s["table_spp"]
            baseline, candidate, counts = estimate_tables(lr, projection, root + replica,
                                                            table_spp, s["table_launch_spp"])
            if not np.isfinite(candidate).all() or (candidate < 0).any():
                raise RuntimeError("invalid refined field")
            T.save(tables, native=baseline, candidate=candidate, counts=counts, seconds=time.perf_counter() - tick,
                   seed=root + replica, spp=table_spp)
            if args.smoke:
                T.fast.install()
                original, c0 = lr.ctx.field_deep(lr.L, table_spp, root + replica, T.DEPTH - 1, b=s["table_launch_spp"])
                b0 = original["f2"] + sum(original[key] for key in ("fh", *T.HIGH[1:]))
                delta = float(np.abs(b0 - baseline).sum() / max(float(b0.sum()), 1e-30))
                if not np.array_equal(c0, counts) or delta > 1e-5:
                    raise RuntimeError(f"pooled native oracle replay mismatch: {delta}")
                (args.out / "native_replay.json").write_text(json.dumps(dict(relative_l1=delta, counts_equal=True)))
        for i in selected:
            path = args.out / f"frame_{replica}_{i}.npz"
            if path.exists():
                continue
            tick = time.perf_counter()
            camera_spp = s["smoke_camera_spp"] if args.smoke else s["camera_spp"]
            stale = None
            if old is not None:
                with np.load(args.rigid_from / f"table_{replica}.npz") as old_data:
                    stale = (old.ctx, old_projection, old_data["candidate"], edit_sid)
            data = frame(lr, cams[i], projection, baseline, candidate, camera_spp, root + 2_000_000 + i * 10000 + replica,
                         res, s["camera_launch_spp"], stale)
            T.save(path, **data, seconds=time.perf_counter() - tick, spp=camera_spp)
            print("FRAME", args.scene, replica, i, time.perf_counter() - tick, flush=True)


if __name__ == "__main__":
    main()
