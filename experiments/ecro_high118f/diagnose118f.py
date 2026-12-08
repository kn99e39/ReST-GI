"""Independent event-2 diagnostics for the frozen WL118F spatial hierarchy."""

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_high118e"))
import spatial118e as E
import trace118e as T
from witness118e import camera_data, gpu_vec

RULE = json.loads((HERE / "protocol/stage_a.json").read_text())["A2"]
RES = (160, 90)
MAX_GRID = 8


def seed(scene, domain, source=0, replica=0, tier=0):
    index = ("bmw", "lr3", "sharp").index(scene)
    return (RULE["sampling"]["seed_root"] + index * 10_000_000 + tier * 1_000_000
            + domain * 10_000 + source * 1000 + replica)


def load_scene(scene, xml, cameras):
    T.configure("bmw" if scene == "sharp" else scene)
    if scene == "sharp":
        lr, cams = load_sharp_mesh(xml)
    else:
        lr = T.L3.LR3(str(xml))
        cams = camera_data(cameras, scene)
    rule = RULE["views"][scene]
    if "base_index" in rule:
        base = cams[rule["base_index"]]
        views = [(split, yaw, E.moved_cam(base, yaw)) for split in ("development", "evaluation")
                 for yaw in rule[f"{split}_yaw"]]
    else:
        views = [(split, i, cams[i]) for split in ("development", "evaluation")
                 for i in rule[f"{split}_index"]]
    return lr, views


def load_sharp_mesh(scene_file):
    """Realize the frozen WL93E analogue using native triangle geometry."""
    case = json.loads(scene_file.read_text())
    mi, p = T.mi, T.P
    albedo = {0: .5, 3: .7, 4: .5, 5: .6}
    shapes = p.S.stationary_rects() + p.S.box_faces(case["geom"]["A"], 4) + p.S.box_faces(case["geom"]["B"], 5)
    dictionary = {"type": "scene"}
    for i, (center, axis_a, axis_b, half_a, half_b, _, _, material) in enumerate(shapes):
        u, v = half_a * axis_a, half_b * axis_b
        vertices = np.asarray([center - u - v, center + u - v, center + u + v, center - u + v])
        if material == 1:
            bsdf = {"type": "roughconductor", "distribution": "ggx", "alpha": .01, "material": "none",
                    "specular_reflectance": .85}
        else:
            bsdf = {"type": "diffuse", "reflectance": albedo[material]}
        props = mi.Properties()
        props["bsdf"] = mi.load_dict(bsdf)
        name = f"rect{i}"
        mesh = mi.Mesh(name, 4, 2, props)
        params = mi.traverse(mesh)
        params["vertex_positions"] = T.F(vertices.astype(np.float32).ravel())
        params["faces"] = T.U(np.asarray([0, 1, 2, 0, 2, 3], np.uint32))
        params.update()
        mesh.set_id(name)
        dictionary[name] = mesh
    scene = mi.load_dict(dictionary, optimize=False)
    lr = T.L3.LR3.__new__(T.L3.LR3)
    lr.scene, lr.ctx, lr.L = scene, p.Ctx(scene), p.Lights(case["lights"])
    lr.N = lr.ctx.N
    lr.shape_ids = [shape.id() for shape in scene.shapes()]
    lr.init_seconds = 0
    assert set(lr.shape_ids) == {f"rect{i}" for i in range(len(shapes))}
    return lr, [{**case["camera"], "up": [0, 0, 1]}]


def collect_queries(lr, scene, views, out):
    n = math.prod(RES)
    fields = {k: [] for k in ("origin", "direction", "position", "normal", "throughput", "slot", "pixel",
                              "region", "view", "lane", "population_weight", "geometry_side")}
    regions = RULE["regions"][scene]
    shape_region = np.full(len(lr.shape_ids), -1, np.int32)
    for i, rule in enumerate(regions.values()):
        for j, name in enumerate(lr.shape_ids):
            if re.search(rule, name):
                shape_region[j] = i
    counts = np.zeros((len(regions), lr.N * T.P.NB), np.int64)
    populations = {}
    for v, (split, label, cam) in enumerate(views):
        rng = T.rng_for(n * 16, seed(scene, 0, replica=v), 0)
        ray, pix = lr.gen_rays(T.L3.sensor(cam, RES), RES, 16, rng)
        _, _, r, si, _, sid, patch, thr, valid, _ = T.prefix(lr, ray, rng)
        slot, _, _, z = T.slots(lr.ctx, si, r, patch)
        native = np.asarray(slot)
        sid = np.asarray(sid)
        ids = np.full(sid.shape, -1, np.int32)
        hit = sid < len(shape_region)
        ids[hit] = shape_region[sid[hit]]
        good = np.asarray(valid)
        take, weights = [], []
        populations[str(v)] = {}
        for region, name in enumerate(regions):
            candidates = np.flatnonzero(good & (ids == region))
            populations[str(v)][name] = len(candidates)
            if split == "development":
                counts[region] += np.bincount(native[candidates], minlength=counts.shape[1])
            size = min(len(candidates), 96)
            if size:
                random = np.random.default_rng(seed(scene, 1, replica=v * 100 + region))
                take.extend(random.choice(candidates, size, replace=False))
                weights.extend([len(candidates) / size] * size)
        rows = np.array(take, dtype=np.int64)
        values = dict(origin=T.rgb(r.o)[rows], direction=T.rgb(r.d)[rows], position=T.rgb(si.p)[rows],
                      normal=T.rgb(si.n)[rows], throughput=T.rgb(thr)[rows], slot=native[rows],
                      pixel=np.asarray(pix)[rows], region=ids[rows], view=np.full(len(rows), v, dtype=np.int32),
                      lane=rows, population_weight=np.asarray(weights), geometry_side=np.asarray(z)[rows])
        for k in fields:
            fields[k].append(values[k])
        print("QUERY", scene, split, label, populations[str(v)], flush=True)
    keys = set()
    for region_counts in counts:
        eligible = np.flatnonzero(region_counts)
        order = np.lexsort((eligible, -region_counts[eligible]))
        keys.update(eligible[order[:24]])
    T.save(out / "queries.npz", **{k: np.concatenate(v) for k, v in fields.items()},
           keys=np.array(sorted(keys), np.int64))
    return populations


def bbox_axes(geometry, parents):
    axes, lower, extent = [], [], []
    for p in parents:
        first = geometry.P_TOFF[p]
        end = first + geometry.P_TCNT[p]
        v = geometry.T_V0[first:end]
        xyz = np.concatenate((v, v + geometry.T_E1[first:end], v + geometry.T_E2[first:end]))
        lo = xyz.min(0)
        spread = xyz.max(0) - lo
        a = np.argsort(-spread, kind="stable")[:2]
        axes.append(a)
        lower.append(lo[a])
        extent.append(spread[a])
    return np.asarray(axes), np.asarray(lower, np.float32), np.asarray(extent, np.float32)


def geometry_cells(position, axes, lower, extent):
    normalized = (np.take_along_axis(position, axes, axis=1) - lower) / np.maximum(extent, 1e-10)
    return np.clip(np.floor(normalized * MAX_GRID).astype(np.int32), 0, MAX_GRID - 1)


def component(vector, index):
    return T.dr.select(index == 0, vector.x, T.dr.select(index == 1, vector.y, vector.z))


def construct(lr, scene, keys, axes, lower, extent, source, replica, tier):
    dr, mi, U, F = T.dr, T.mi, T.U, T.F
    ns = len(keys)
    sums = np.zeros((ns * MAX_GRID**2, 3), np.float64)
    counts = np.zeros(len(sums), np.int64)
    slots = U(np.asarray(keys, np.uint32))
    a_dev = [U(np.asarray(axes[:, d], np.uint32)) for d in range(2)]
    lo_dev = [F(np.ascontiguousarray(lower[:, d])) for d in range(2)]
    span_dev = [F(np.ascontiguousarray(extent[:, d])) for d in range(2)]
    spp = RULE["sampling"]["table_spp_ladder"][tier]
    batch = 512
    for launch, done in enumerate(range(0, spp, batch)):
        n = ns * min(spp - done, batch)
        rng = T.rng_for(n, seed(scene, 2, source, replica, tier), launch)
        row = dr.arange(U, n) % ns
        coarse = dr.gather(U, slots, row)
        p, normal, (t, b, nn) = lr.ctx.patch_point(coarse // T.P.NB, rng.next_float32(), rng.next_float32())
        v = lr.ctx.dir_in_bin(coarse % T.P.NB, rng.next_float32(), rng.next_float32())
        w = t * v.x + b * v.y + nn * v.z
        active = dr.dot(w, normal) > 1e-3
        cell = []
        for a, lo, span in zip(a_dev, lo_dev, span_dev):
            x = component(p, dr.gather(U, a, row))
            u = (x - dr.gather(F, lo, row)) / dr.maximum(dr.gather(F, span, row), 1e-10)
            cell.append(U(dr.clamp(dr.floor(u * MAX_GRID), 0, MAX_GRID - 1)))
        key = (row * MAX_GRID + cell[0]) * MAX_GRID + cell[1]
        ray = mi.Ray3f(p + w * 2e-3, -w)
        data, accepted = T.fast.trace_deep_sym(lr.ctx, ray, rng, lr.L, "probe", 95, key, len(sums),
                                                probe_y=p, probe_ok=active)
        good = np.asarray(accepted)
        counts += np.bincount(np.asarray(key)[good], minlength=len(sums))
        for i in range(3):
            sums[:, i] += sum(data[f"{name}{i}"] for name in ("f2", "fh", *T.HIGH[1:]))
    return sums.reshape(ns, MAX_GRID, MAX_GRID, 3), counts.reshape(ns, MAX_GRID, MAX_GRID)


def conditional(lr, scene, query, source, replica, tier):
    dr, mi, U = T.dr, T.mi, T.U
    n = len(query["slot"])
    o = gpu_vec(query["origin"], mi.Point3f)
    d = gpu_vec(query["direction"], mi.Vector3f)
    slot = U(np.asarray(query["slot"], np.uint32))
    spp = RULE["sampling"]["query_spp_ladder"][tier]
    sums = np.zeros((2, n, 3), np.float64)
    first = np.zeros((2, n), np.float64)
    invalid = np.zeros(n, np.float64)
    for launch, done in enumerate(range(0, spp, 64)):
        npaths = n * min(64, spp - done)
        row = dr.arange(U, npaths) % n
        ss = dr.gather(U, slot, row)
        ray = mi.Ray3f(dr.gather(mi.Point3f, o, row), dr.gather(mi.Vector3f, d, row))
        for method in range(2):
            si, sid, _, active = lr.ctx.surface(ray, mi.Bool(True))
            rng = T.rng_for(npaths, seed(scene, 3 + method, source, replica, tier), launch)
            if method:
                t, b, nn = lr.ctx.patch_frame(ss // T.P.NB)
                v = lr.ctx.dir_in_bin(ss % T.P.NB, rng.next_float32(), rng.next_float32())
                w = t * v.x + b * v.y + nn * v.z
                si.wi = si.to_local(w)
                ok = dr.dot(w, si.n) > 1e-6
                invalid += np.bincount(np.asarray(row), weights=np.asarray(~ok), minlength=n)
                active &= ok
            active &= si.wi.z > 1e-6
            value, first_sid = T.suffix(lr, ray, si, rng, active, mi.Color3f(1.))
            sums[method] += T.scatter(sum(value), row, n)
            same = (first_sid == sid) & (first_sid < lr.ctx.G.NOBJ)
            first[method] += np.bincount(np.asarray(row), weights=np.asarray(same), minlength=n)
    return sums / spp, first / spp, invalid / spp


def choose_light(lr, scene, xml, source, native):
    if source == 0:
        return native, {"kind": "native"}
    if scene == "sharp":
        pos = np.asarray(json.loads(xml.read_text())["lights"][0]["pos"]) + [.25, 0, 0]
    else:
        box = lr.scene.bbox()
        lo, hi = np.asarray(box.min).reshape(3), np.asarray(box.max).reshape(3)
        pos = lo + (hi - lo) * [.50, .78, .53]
    desc = dict(pos=np.asarray(pos, dtype=float).tolist(), rgb=[30., 30., 30.])
    return T.P.Lights([desc]), {"kind": "point", **desc}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=("bmw", "lr3", "sharp"))
    cli.add_argument("xml", type=Path)
    cli.add_argument("cameras", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--tier", type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lr, views = load_scene(args.scene, args.xml, args.cameras)
    query_path = args.out / "queries.npz"
    meta_path = args.out / "meta.json"
    if not meta_path.exists():
        populations = collect_queries(lr, args.scene, views, args.out)
        state = dict(scene=args.scene, xml_sha256=T.digest(args.xml), cameras_sha256=T.digest(args.cameras),
                     population=populations, views=views, regions=list(RULE["regions"][args.scene]),
                     native_parents=lr.N, bins=T.P.NB, mitsuba=T.mi.__version__, drjit=T.dr.__version__)
        meta_path.write_text(json.dumps(state, indent=2))
    with np.load(query_path) as f:
        query = dict(f.items())
    keys = query["keys"]
    axes, lower, extent = bbox_axes(lr.ctx.G, keys // T.P.NB)
    native = lr.L
    for source in range(2):
        lr.L, light = choose_light(lr, args.scene, args.xml, source, native)
        for replica in range(RULE["sampling"]["replicas"]):
            path = args.out / f"tier{args.tier}_source{source}_replica{replica}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            table, counts = construct(lr, args.scene, keys, axes, lower, extent, source, replica, args.tier)
            table_s = time.perf_counter() - start
            print("TABLE", args.scene, args.tier, source, replica, table_s, flush=True)
            ref, first, invalid = conditional(lr, args.scene, query, source, replica, args.tier)
            query_s = time.perf_counter() - start - table_s
            T.save(path, table=table, counts=counts, ref=ref, first=first, invalid=invalid, axes=axes,
                   lower=lower, extent=extent, light=json.dumps(light), seconds=[table_s, query_s])
            print("CONDITIONAL", args.scene, args.tier, source, replica, query_s, flush=True)


if __name__ == "__main__":
    main()
