"""WL118G matched physical projection and surface-address diagnostics."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_high118f"))
import diagnose118f as F
from geometry118g import REGIONS, build

T = F.T
RULE = json.loads((HERE / "protocol/stage_a.json").read_text(encoding="utf-8"))


def args_for(scene):
    home = Path.home()
    legacy = home / "rest_high118f"
    if scene == "bmw":
        folder = home / "rest_stab118c/bmw/scene_v2"
        return folder / "scene_bmw118b.xml", folder / "export_bmw118b.json", legacy / "results/bmw"
    if scene == "lr3":
        return (home / "TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml",
                HERE.parent / "ecro_high118e/protocol/lr3_development_views.json", legacy / "results/lr3")
    fixture = HERE.parent / "ecro_nearmirror93e/scene.json"
    return fixture, fixture, legacy / "results/sharp"


def pack(path):
    with np.load(path) as f:
        return dict(f.items())


def vec(a, kind):
    return kind(*[T.F(np.ascontiguousarray(a[:, j], np.float32)) for j in range(a.shape[1])])


def exact_interaction(pointers, obj, prim, uv, side, direction, active):
    mi, dr = T.mi, T.dr
    pi = dr.zeros(mi.PreliminaryIntersection3f, dr.width(prim))
    pi.t = T.F(1.)
    pi.prim_index = prim
    pi.prim_uv = uv
    pi.shape = dr.gather(mi.ShapePtr, pointers, obj, active)
    ray = mi.Ray3f(mi.Point3f(0.), -direction)
    si = pi.compute_surface_interaction(ray, mi.RayFlags.All, active)
    si.n = dr.select(side, -si.n, si.n)
    si.sh_frame = mi.Frame3f(dr.select(side, -si.sh_frame.n, si.sh_frame.n))
    si.wi = si.to_local(direction)
    return ray, si


def observe(lr, q, pointers):
    mi = T.mi
    ray = mi.Ray3f(vec(q["origin"], mi.Point3f), vec(q["direction"], mi.Vector3f))
    pi = lr.scene.ray_intersect_preliminary(ray)
    si, obj, parent, active = lr.ctx.surface(ray, mi.Bool(True))
    slot, _, _, _ = T.slots(lr.ctx, si, ray, parent)
    flip = T.mi.Bool(lr.ctx.G.PSIDE[q["slot"] // T.P.NB] < 0)
    _, direct = exact_interaction(pointers, obj, si.prim_index, pi.prim_uv, flip, -ray.d, active)
    offset = np.linalg.norm(T.rgb(si.p) - q["position"], axis=1)
    predicted = np.linalg.norm(T.rgb(direct.p) - T.rgb(si.p), axis=1)
    normals = np.linalg.norm(T.rgb(direct.sh_frame.n) - T.rgb(si.sh_frame.n), axis=1)
    valid = (np.asarray(active) & (np.asarray(slot) == q["slot"]) & (offset <= 5e-6) &
             (predicted <= 5e-6) & (normals <= 1e-4) & (np.asarray(direct.prim_index) == np.asarray(si.prim_index)))
    uv = np.column_stack((np.asarray(pi.prim_uv.x), np.asarray(pi.prim_uv.y)))
    return dict(valid=valid, obj=np.asarray(obj), prim=np.asarray(si.prim_index), uv=uv,
                pos_error=predicted, normal_error=normals)


def preflight(lr, q, meta, observed, address, out, grid):
    records = {}
    coverage = address["row"] >= 0
    view = np.asarray([v[0] for v in meta["views"]])[q["view"]]
    for split in ("development", "evaluation"):
        for name in REGIONS[meta["scene"]]:
            chosen = (view == split) & (q["region"] == meta["regions"].index(name))
            if not chosen.any():
                raise RuntimeError(f"No queries for frozen population {split} {name}")
            w = q["population_weight"][chosen]
            records[f"{split}/{name}"] = dict(states=int(chosen.sum()),
                supported=int((chosen & coverage).sum()), collisions=int((chosen & (address["alt_prim"] >= 0)).sum()),
                population_coverage=float(w[coverage[chosen]].sum() / w.sum()))
    record = dict(grid=grid, cases=records, addresses=len(address["parent"]),
                  area_m2_min=float(address["area"].min()), area_m2_max=float(address["area"].max()),
                  max_direct_pos_error=float(observed["pos_error"].max()),
                  max_direct_normal_error=float(observed["normal_error"].max()),
                  eligible=all(v["population_coverage"] >= .98 for v in records.values()))
    (out / "support.json").write_text(json.dumps(record, indent=2))
    print("PREFLIGHT", meta["scene"], record, flush=True)
    return record["eligible"]


def seed(scene, tier, source, replica, domain):
    return (RULE["sampling"]["seed_root"] + ("bmw", "lr3", "sharp").index(scene) * 10_000_000
            + tier * 1_000_000 + source * 10_000 + replica * 100 + domain)


def directions(ctx, parent, bn, rng):
    t, b, n = ctx.patch_frame(parent)
    local = ctx.dir_in_bin(bn, rng.next_float32(), rng.next_float32())
    return t * local.x + b * local.y + n * local.z, n


def gpu_address(address):
    cols = ("parent", "bin", "object", "start", "end", "prim")
    result = {k: T.U(address[k].astype(np.uint32)) for k in cols}
    result["side"] = T.mi.Bool(address["side"] < 0)
    result["cdf"] = T.F(address["cdf"].astype(np.float32))
    result["uv"] = [vec(address["uv"][:, i], T.mi.Point2f) for i in range(3)]
    result["max_steps"] = int((address["end"] - address["start"]).max()).bit_length()
    return result


def draw_piece(a, row, rng):
    dr, mi, U = T.dr, T.mi, T.U
    lo = dr.gather(U, a["start"], row)
    hi = dr.gather(U, a["end"], row) - 1
    v = rng.next_float32()
    for _ in range(a["max_steps"]):
        mid = lo + (hi - lo) // 2
        go_right = dr.gather(T.F, a["cdf"], mid) < v
        step = lo < hi
        lo = dr.select(step & go_right, mid + 1, lo)
        hi = dr.select(step & ~go_right, mid, hi)
    d = mi.warp.square_to_uniform_triangle(mi.Point2f(rng.next_float32(), rng.next_float32()))
    u0, u1, u2 = [dr.gather(mi.Point2f, x, lo) for x in a["uv"]]
    return dr.gather(U, a["prim"], lo), u0 + d.x * (u1-u0) + d.y * (u2-u0)


def accumulate(value, index, n):
    return np.bincount(np.asarray(index), weights=np.asarray(value), minlength=n)


def lane_windows(rows, spp, group):
    assert spp % 64 == 0
    for i in range(0, spp // 64, group):
        ids = range(i, min(i + group, spp // 64))
        yield rows * 64 * len(ids), ids


def rng_window(lanes, sd, launches):
    if len(launches) == 1:
        return T.rng_for(lanes, sd, launches[0])
    streams = [T.rng_for(lanes // len(launches), sd, i) for i in launches]
    result = T.mi.PCG32(size=lanes)
    result.state = T.dr.concat([x.state for x in streams])
    result.inc = T.dr.concat([x.inc for x in streams])
    return result


def table(lr, pointers, address, spp, sd, direct_only=False, materialize=False, group=1, focus=None):
    dr, mi, U = T.dr, T.mi, T.U
    a = gpu_address(address)
    n = len(address["parent"])
    value = np.zeros((3, n, 3))
    metrics = np.zeros((9, n))
    position = np.zeros((2, n, 3))
    for lanes, launches in lane_windows(n, spp, group):
        row = dr.arange(U, lanes) % n
        if focus is not None:
            full_rows, original_row = focus
            assert n == 1
            original_lanes = dr.arange(U, lanes) * full_rows + original_row

        def generators(seed_):
            if focus is None:
                return rng_window(lanes, seed_, launches)
            old = rng_window(lanes * full_rows, seed_, launches)
            selected = mi.PCG32(size=lanes)
            selected.state = dr.gather(mi.UInt64, old.state, original_lanes)
            selected.inc = dr.gather(mi.UInt64, old.inc, original_lanes)
            return selected

        rng = generators(sd)
        primitive, uv = draw_piece(a, row, rng)
        parent, bn, obj = [dr.gather(U, a[k], row) for k in ("parent", "bin", "object")]
        flip = dr.gather(mi.Bool, a["side"], row)
        w, pn = directions(lr.ctx, parent, bn, rng)
        ray, si = exact_interaction(pointers, obj, primitive, uv, flip, w, mi.Bool(True))
        geom_ok = dr.dot(w, si.n) > 1e-6
        direct_ok = geom_ok & (si.wi.z > 1e-6)
        horizon = dr.dot(w, pn) > 1e-3
        if materialize:
            dr.eval(ray, si, geom_ok, direct_ok, horizon, w, primitive, obj, parent, row)
        direct, first = T.suffix(lr, ray, si, generators(sd+20), direct_ok, mi.Color3f(1.))
        if materialize:
            dr.eval(*direct, first)
        colour = sum(direct)
        value[0] += T.scatter(colour, row, n)
        if direct_only:
            continue
        incoming = mi.Ray3f(si.p + w * 2e-3, -w)
        hit, reverse_obj, reverse_parent, reverse_ok = lr.ctx.surface(incoming, horizon)
        accept = horizon & reverse_ok & (dr.norm(hit.p - si.p) < 1e-3)
        if materialize:
            dr.eval(incoming, hit, reverse_obj, reverse_parent, accept)
        reverse, reverse_first = T.suffix(lr, incoming, hit, generators(sd+20),
                                          accept & (hit.wi.z > 1e-6), mi.Color3f(1.))
        if materialize:
            dr.eval(*reverse, reverse_first)
        value[1] += T.scatter(dr.select(accept, colour, 0.), row, n)
        value[2] += T.scatter(sum(reverse), row, n)
        quantities = (accept, geom_ok, direct_ok, horizon, accept & (reverse_obj != obj),
                      accept & ((hit.prim_index != primitive) | (reverse_obj != obj)),
                      accept & (reverse_parent != T.P.I32(parent)),
                      accept & (first != reverse_first),
                      accept & ((hit.wi.z > 1e-6) != direct_ok))
        for i, item in enumerate(quantities):
            metrics[i] += accumulate(item, row, n)
        position[0] += T.scatter(si.p, row, n)
        position[1] += T.scatter(dr.select(accept, si.p, 0.), row, n)
    value[0] /= spp
    value[1:] /= np.maximum(metrics[0, :, None], 1)
    return value, metrics, position


def collision_pairs(lr, q, observed, address, pointers, spp, sd, materialize=False, group=1):
    mi, dr, U = T.mi, T.dr, T.U
    chosen = np.flatnonzero(address["alt_prim"] >= 0)
    n = len(chosen)
    sums = np.zeros((2, n, 3))
    stats = np.zeros((4, n))
    if not n:
        return chosen, sums, stats
    parent = q["slot"][chosen] // T.P.NB
    bin_ = U((q["slot"][chosen] % T.P.NB).astype(np.uint32))
    side = mi.Bool(lr.ctx.G.PSIDE[parent] < 0)
    p = U(parent.astype(np.uint32))
    objs = U(observed["obj"][chosen].astype(np.uint32))
    indices = [U(vals.astype(np.uint32)) for vals in (observed["prim"][chosen], address["alt_prim"][chosen])]
    bary = [vec(vals, mi.Point2f) for vals in (observed["uv"][chosen], address["alt_uv"][chosen])]
    for lanes, launches in lane_windows(n, spp, group):
        row = dr.arange(U, lanes) % n
        w, _ = directions(lr.ctx, dr.gather(U, p, row), dr.gather(U, bin_, row), rng_window(lanes, sd, launches))
        first = []
        for i in range(2):
            ray, si = exact_interaction(pointers, dr.gather(U, objs, row), dr.gather(U, indices[i], row),
                                        dr.gather(mi.Point2f, bary[i], row), dr.gather(mi.Bool, side, row), w, mi.Bool(True))
            ok = (dr.dot(w, si.n) > 1e-6) & (si.wi.z > 1e-6)
            if materialize:
                dr.eval(ray, si, ok, row, w)
            response, next_surface = T.suffix(lr, ray, si, rng_window(lanes, sd+20, launches), ok, mi.Color3f(1.))
            if materialize:
                dr.eval(*response, next_surface)
            sums[i] += T.scatter(sum(response), row, n)
            stats[i] += accumulate(ok, row, n)
            first.append(next_surface)
        stats[2] += accumulate(first[0] != first[1], row, n)
        stats[3] += accumulate((first[0] < lr.ctx.G.NOBJ) & (first[1] < lr.ctx.G.NOBJ), row, n)
    return chosen, sums/spp, stats/spp


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", choices=REGIONS)
    cli.add_argument("out", type=Path)
    cli.add_argument("--tier", type=int, choices=(0, 1), default=0)
    cli.add_argument("--phase", choices=("prepare", "measure", "prepare3d", "3d"), default="measure")
    cli.add_argument("--replica", type=int, choices=range(RULE["sampling"]["replicas"]))
    cli.add_argument("--materialize", action="store_true")
    cli.add_argument("--group", type=int, choices=(1, 4), default=1)
    args = cli.parse_args()
    out, scene, tier = args.out, args.scene, args.tier
    out.mkdir(parents=True, exist_ok=True)
    xml, cameras, historical = args_for(scene)
    meta = json.loads((historical / "meta.json").read_text())
    assert T.digest(xml) == meta["xml_sha256"] and T.digest(cameras) == meta["cameras_sha256"]
    start = time.perf_counter()
    lr, views = F.load_scene(scene, xml, cameras)
    pointers = T.mi.ShapePtr(lr.scene.shapes())
    q = pack(historical / "queries.npz")
    grid = (4, 4, 4) if args.phase in ("prepare3d", "3d") else (8, 8)
    address_file = out / "geometry.npz"
    if address_file.exists():
        stored = pack(address_file)
        address = {k: v for k, v in stored.items() if not k.startswith("obs_")}
        observed = {k[4:]: v for k, v in stored.items() if k.startswith("obs_")}
    else:
        chosen = np.isin(q["region"], [meta["regions"].index(n) for n in REGIONS[scene]])
        q = {k: v[chosen] for k, v in q.items() if k != "keys"}
        observed = observe(lr, q, pointers)
        address = build(lr, q, observed, T.P.MG, grid)
        T.save(address_file, **address, **{f"obs_{k}": v for k, v in observed.items()})
        T.save(out / "query_index.npz", index=np.flatnonzero(chosen))
        (out / "identity.json").write_text(json.dumps(dict(
            previous=meta, query_sha256=T.digest(historical / "queries.npz"), layout_seconds=time.perf_counter()-start,
            sources={str(i): F.choose_light(lr, scene, xml, i, lr.L)[1] for i in range(2)},
            reference_hashes={p.name: T.digest(p) for p in sorted(historical.glob("tier1_*"))}), indent=2))
    index = pack(out / "query_index.npz")["index"]
    q = pack(historical / "queries.npz")
    q = {k: v[index] for k, v in q.items() if k != "keys"}
    if not (json.loads((out / "support.json").read_text())["eligible"] if args.replica is not None
            else preflight(lr, q, meta, observed, address, out, grid)):
        raise SystemExit(3)
    if args.phase in ("prepare", "prepare3d"):
        return
    native = lr.L
    spp = RULE["sampling"]["samples_per_surveyed_address_or_pair"][tier]
    for source in range(2):
        lr.L, _ = F.choose_light(lr, scene, xml, source, native)
        replicas = range(RULE["sampling"]["replicas"]) if args.replica is None else (args.replica,)
        for replica in replicas:
            dest = out / f"tier{tier}_source{source}_replica{replica}.npz"
            if dest.exists():
                continue
            start = time.perf_counter()
            sd = seed(scene, tier, source, replica, 0)
            arrays = table(lr, pointers, address, spp, sd, args.phase == "3d", args.materialize, args.group)
            sampled = time.perf_counter() - start
            pairs = collision_pairs(lr, q, observed, address, pointers, spp, sd+50, args.materialize, args.group)
            elapsed = time.perf_counter() - start
            T.save(dest, value=arrays[0], metrics=arrays[1], position=arrays[2], pairs=pairs[0], endpoints=pairs[1],
                   pair_stats=pairs[2], seconds=np.asarray([sampled, elapsed-sampled]), spp=spp, seed=sd)
            print("REPLICA", scene, tier, source, replica, elapsed, flush=True)


if __name__ == "__main__":
    main()
