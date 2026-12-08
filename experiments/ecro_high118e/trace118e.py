"""WL118E diagnostic tracing and reproducible, per-view camera/query checkpoints."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol/stage_a.json").read_text())
CFG = PROTOCOL["sampling"]
RES = tuple(CFG["resolution"])
DEPTH = 96
HIGH = ("h", "c7_12", "c13_24", "c25_48", "c49_96")


def configure(scene):
    global L3, P, fast, mi, dr, F, U, F64
    for name in ("ecro_bmw118b", "ecro_rep115"):
        sys.path.insert(0, str(HERE.parent / name))
    if scene == "bmw":
        import gen118b  # noqa: F401
    import lr3_r115 as L3
    import fast118b as fast
    P = L3.P
    mi, dr, F, U, F64 = P.mi, P.dr, P.F, P.U, P.F64


def seed(scene, domain, view=0, replica=0, extension=0):
    return (CFG["seed_root"] + extension * 120_000_000 + (scene == "lr3") * 50_000_000
            + domain * 2_000_000 + view * 100_000 + replica * 1_000)


def rng_for(n, seed_, launch):
    return mi.PCG32(size=n, initstate=dr.opaque(mi.UInt64, L3.launch_seed(seed_, launch)), initseq=mi.UInt64(0))


def save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def rgb(x):
    return np.stack([np.asarray(c) for c in (x.x, x.y, x.z)], axis=-1)


def sample(ctx, si, rng, active):
    bs, weight = si.bsdf().sample(ctx.bctx, si, rng.next_float32(),
                                  mi.Point2f(rng.next_float32(), rng.next_float32()), active)
    valid = active & (bs.pdf > 0) & (dr.max(weight) > 0)
    return mi.Ray3f(si.spawn_ray(si.to_world(bs.wo))), dr.select(valid, weight, 0), valid, bs.sampled_type


def prefix(lr, ray, rng):
    ctx = lr.ctx
    si1, sid1, _, active1 = ctx.surface(ray, mi.Bool(True))
    active1 &= si1.wi.z > 1e-6
    low1 = ctx.nee(si1, None, lr.L, rng, active1)
    ray2, thr, valid, sample_type = sample(ctx, si1, rng, active1)
    si2, sid2, patch, active2 = ctx.surface(ray2, valid)
    active2 &= si2.wi.z > 1e-6
    low2 = thr * ctx.nee(si2, None, lr.L, rng, active2)
    return low1, low2, ray2, si2, sid1, sid2, patch, thr, active2, sample_type


def suffix(lr, ray2, si2, rng, active2, initial):
    """Continue from original interaction, beginning with event-2 BSDF sampling."""
    ctx = lr.ctx
    ray, weight, valid, _ = sample(ctx, si2, rng, active2)
    thr = initial * weight
    first = dr.full(U, ctx.G.NOBJ, dr.width(valid))
    acc = [mi.Color3f(0.0) for _ in HIGH]

    def cond(ray, thr, valid, rng, k, first, *acc):
        return valid & (k <= DEPTH)

    def body(ray, thr, valid, rng, k, first, *acc):
        si, sid, _, ok = ctx.surface(ray, valid)
        active = valid & ok & (si.wi.z > 1e-6)
        first = dr.select(active & (k == 3), sid, first)
        term = thr * ctx.nee(si, None, lr.L, rng, active)
        values = [v + dr.select(active & (k >= lo) & (k <= hi), term, 0)
                  for v, lo, hi in zip(acc, (3, 7, 13, 25, 49), (6, 12, 24, 48, DEPTH))]
        ray, weight, valid, _ = sample(ctx, si, rng, active & (k < DEPTH))
        return ray, thr * weight, valid, rng, k + 1, first, *values

    start = dr.full(U, 3, dr.width(valid))
    state = dr.while_loop((ray, thr, valid, rng, start, first, *acc), cond, body, mode="symbolic")
    return state[6:], state[5]


def scatter(colour, index, n):
    channels = []
    for c in (colour.x, colour.y, colour.z):
        buf = dr.zeros(F64, n)
        dr.scatter_reduce(dr.ReduceOp.Add, buf, F64(c), index)
        channels.append(buf)
    return np.stack([np.asarray(c) for c in channels], -1)


def slots(ctx, si, ray, patch):
    pid = U(dr.maximum(patch, 0))
    x, y, z = [dr.dot(-ray.d, axis) for axis in ctx.patch_frame(pid)]
    bn = ctx.bin_of(x, y, z)
    return pid * P.NB + bn, x, y, z


def native_table(lr, table):
    shape = (lr.N, P.NB, 3)
    if table.shape != shape or (table < 0).any() or not np.isfinite(table).all():
        raise ValueError(f"invalid table, expected {shape}, found {table.shape}")
    return P.fl(table)


def table_value(buffer, slot, active):
    i = slot * 3
    return mi.Color3f(*(dr.gather(F, buffer, i + c, active) for c in range(3)))


def compare_identity(lr, cam, scene):
    size = (80, 45)
    sensor = L3.sensor(cam, size)
    n = math.prod(size)
    rng = rng_for(n, seed(scene, 6), 0)
    ray, pix = lr.gen_rays(sensor, size, 1, rng)
    low1, low2, ray2, si2, _, _, patch, thr, active, _ = prefix(lr, ray, rng)
    tail, _ = suffix(lr, ray2, si2, rng, active, thr)
    observed = [scatter(c, pix, n) for c in (low1, low2, *tail)]
    rng = rng_for(n, seed(scene, 6), 0)
    ray, pix = lr.gen_rays(sensor, size, 1, rng)
    reference, _ = fast.trace_deep_sym(lr.ctx, ray, rng, lr.L, "cam", DEPTH, pix, n)
    errors = {}
    for name, x in zip(P.CAM_NAMES, observed):
        y = np.stack([reference[f"{name}{c}"] for c in range(3)], -1)
        errors[name] = dict(max_abs=float(np.abs(x - y).max()),
                            rel_l1=float(np.abs(x - y).sum() / max(y.sum(), 1e-30)))
    return errors


def camera_frame(lr, cam, scene, view, replica, table, spp):
    n = math.prod(RES)
    sensor = L3.sensor(cam, RES)
    accum = {key: np.zeros((n, 3), np.float64) for key in
             ("e1", "e2", "high", "native", "ref_e1", "ref_e2", "ref_high", *HIGH)}
    slot_counts = np.zeros(lr.N * P.NB, np.int64)
    path_energy = np.zeros((3, lr.ctx.G.NOBJ + 1), np.float64)
    native_event2 = np.zeros(lr.ctx.G.NOBJ + 1, np.float64)
    path_modes = np.zeros((lr.ctx.G.NOBJ + 1, 2), np.float64)
    energy_unsupported = np.zeros(4, np.float64)
    b = CFG["camera_launch_spp"]
    extension = {128: 0, 256: 1, 512: 2}[spp]
    for launch, done in enumerate(range(0, spp, b)):
        bb = min(b, spp - done)
        rng = rng_for(n * bb, seed(scene, 0, view, replica, extension), launch)
        ray, pix = lr.gen_rays(sensor, RES, bb, rng)
        low1, low2, ray2, si2, sid1, sid2, patch, thr, active, sampled = prefix(lr, ray, rng)
        slot, _, _, z = slots(lr.ctx, si2, ray2, patch)
        tail_rng = rng_for(n * bb, seed(scene, 3, view, replica + 20, extension), launch)
        tail, first = suffix(lr, ray2, si2, tail_rng, active, mi.Color3f(1.0))
        weighted = [thr * part for part in tail]
        high = sum(weighted)
        native = thr * table_value(table, slot, active)
        for key, val in zip(("e1", "e2", "high", "native", *HIGH), (low1, low2, high, native, *weighted)):
            accum[key] += scatter(val, pix, n)
        sel = np.asarray(active)
        z_back = np.asarray(z)[sel] < 0
        amounts = rgb(high)[sel].sum(-1, dtype=np.float64)
        table_amounts = rgb(native)[sel].sum(-1, dtype=np.float64)
        slot_counts += np.bincount(np.asarray(slot)[sel], minlength=slot_counts.size)
        energy_unsupported += (sel.sum(), z_back.sum(), amounts[z_back].sum(), table_amounts[z_back].sum())
        for i, ids in enumerate((sid1, sid2, first)):
            path_energy[i] += np.bincount(np.asarray(ids)[sel], weights=amounts, minlength=path_energy.shape[1])
        native_event2 += np.bincount(np.asarray(sid2)[sel], weights=table_amounts, minlength=path_energy.shape[1])
        glossy = (np.asarray(sampled)[sel] & int(mi.BSDFFlags.GlossyReflection)) != 0
        mode = np.asarray(sid1)[sel].astype(np.int64) * 2 + glossy
        path_modes += np.bincount(mode, weights=amounts, minlength=path_modes.size).reshape(path_modes.shape)
        rng = rng_for(n * bb, seed(scene, 1, view, replica, extension), launch)
        ray, pix = lr.gen_rays(sensor, RES, bb, rng)
        ref, _ = fast.trace_deep_sym(lr.ctx, ray, rng, lr.L, "cam", DEPTH, pix, n)
        for name in ("e1", "e2", *HIGH):
            key = "ref_high" if name in HIGH else "ref_" + name
            accum[key] += np.stack([ref[f"{name}{c}"] for c in range(3)], -1)
    return {**{k: (a / spp).reshape(RES[1], RES[0], 3).astype(np.float32) for k, a in accum.items()},
            "path_energy": path_energy, "native_event2": native_event2, "event1_path_modes": path_modes,
            "slot_counts": slot_counts, "unsupported": energy_unsupported}


def conditional_queries(lr, cam, scene, view):
    n = math.prod(RES)
    sensor = L3.sensor(cam, RES)
    chunks = []
    spp = CFG["query_spp_per_view"]
    b = CFG["camera_launch_spp"]
    for launch, done in enumerate(range(0, spp, b)):
        bb = min(b, spp - done)
        rng = rng_for(n * bb, seed(scene, 2, view), launch)
        ray, pix = lr.gen_rays(sensor, RES, bb, rng)
        _, _, ray2, si2, sid1, sid2, patch, thr, active, sampled = prefix(lr, ray, rng)
        slot, x, y, z = slots(lr.ctx, si2, ray2, patch)
        sel = np.asarray(active)
        state = np.flatnonzero(sel).astype(np.uint32)
        batch = dict(identity=done * n + state, pixel=np.asarray(pix)[sel], slot=np.asarray(slot)[sel],
                     sid1=np.asarray(sid1)[sel], sid2=np.asarray(sid2)[sel], throughput=rgb(thr)[sel],
                     position=rgb(si2.p)[sel], local=np.stack([np.asarray(v)[sel] for v in (x, y, z)], -1),
                     sampled=np.asarray(sampled)[sel])
        targets = []
        q = CFG["suffix_spp_per_replica"]
        stride = CFG["suffix_batch_spp"]
        m = len(state)
        for replica in range(CFG["suffix_replicas"]):
            sums = np.zeros((m, 3))
            for s, j in enumerate(range(0, q, stride)):
                index = dr.arange(U, m * min(stride, q - j)) % m
                lane = dr.gather(U, U(state), index)
                r = mi.Ray3f(dr.gather(mi.Point3f, ray2.o, lane), dr.gather(mi.Vector3f, ray2.d, lane))
                hit, _, _, valid = lr.ctx.surface(r, mi.Bool(True))
                valid &= hit.wi.z > 1e-6
                rr = rng_for(dr.width(lane), seed(scene, 3 + replica, view), launch * 100 + s)
                values, _ = suffix(lr, r, hit, rr, valid, mi.Color3f(1.0))
                sums += scatter(sum(values), index, m)
            targets.append((sums / q).astype(np.float32))
        chunks.append({**batch, "target_a": targets[0], "target_b": targets[1]})
    return {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}


def construction_audit(lr, scene):
    """Paired reverse-ray audit with identical p/w and downstream random stream."""
    ctx = lr.ctx
    ns = ctx.N * P.NB
    counters = np.zeros((5, ns), np.int64)
    totals = np.zeros((2, ns, 3))
    for launch in range(8):
        n = ns * 4
        slot = dr.arange(U, n) % ns
        rng = rng_for(n, seed(scene, 9), launch)
        p, _, (t, bv, normal) = ctx.patch_point(slot // P.NB, rng.next_float32(), rng.next_float32())
        w = ctx.dir_in_bin(slot % P.NB, rng.next_float32(), rng.next_float32())
        direction = t * w.x + bv * w.y + normal * w.z
        supported = dr.dot(direction, normal) > 1e-3
        old_patch = None
        for j, offset in enumerate((0.002, 0.0001)):
            ray = mi.Ray3f(p + direction * offset, -direction)
            si, _, pid, hit = ctx.surface(ray, supported)
            close = hit & (dr.norm(si.p - p) < 0.001)
            same = close & (pid == P.I32(slot // P.NB))
            active = close & (si.wi.z > 1e-6)
            vals, _ = suffix(lr, ray, si, rng_for(n, seed(scene, 9, replica=1), launch), active, mi.Color3f(1.0))
            totals[j] += scatter(sum(vals), slot, ns)
            for k, v in enumerate((close, same)):
                counters[2 * j + k] += np.bincount(np.asarray(slot)[np.asarray(v)], minlength=ns)
            if j == 0:
                old_patch = same
            else:
                counters[4] += np.bincount(np.asarray(slot)[np.asarray(same & ~old_patch)], minlength=ns)
    return dict(counts=counters, sums=totals, spp=32, offsets=np.array([0.002, 0.0001]))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def metadata(scene, args, lr, cams):
    tree = ET.parse(args.xml)
    files = sorted({args.xml.parent / e.attrib["value"] for e in tree.iter("string")
                    if e.attrib.get("name") == "filename"})
    layout = np.ascontiguousarray(np.column_stack((lr.ctx.G.PC, lr.ctx.G.PN, lr.ctx.G.POBJ)))
    return dict(scene=scene, xml_sha256=digest(args.xml), xml_lf_sha256=hashlib.sha256(
        args.xml.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        assets={p.relative_to(args.xml.parent).as_posix(): digest(p) for p in files if p.is_file()},
        camera_file_sha256=digest(args.cameras), cameras=list(cams), shapes=lr.shape_ids,
        emitters=len(lr.scene.emitters()), build_seconds=lr.init_seconds, patch_count=lr.N,
        layout_sha256=hashlib.sha256(layout.tobytes()).hexdigest(), patch_cell=lr.ctx.G.cell,
        bins=P.NB, nz=P.S.NZ, nphi=P.S.NPHI, table_bytes=lr.N * P.NB * 3 * 4,
        python=platform.python_version(), mitsuba=mi.__version__, drjit=dr.__version__, variant=mi.variant())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("bmw", "lr3"))
    parser.add_argument("xml", type=Path)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--retained-table", type=Path)
    parser.add_argument("--phase", choices=("identity", "camera", "query", "construction", "all"), default="all")
    parser.add_argument("--spp", type=int, choices=(128, 256, 512), default=CFG["camera_spp_per_replica"])
    parser.add_argument("--views", type=int, nargs="+", default=range(6))
    args = parser.parse_args()
    configure(args.scene)
    args.out.mkdir(parents=True, exist_ok=True)
    lr = L3.LR3(str(args.xml))
    cam_data = json.loads(args.cameras.read_text())
    cams = cam_data["cameras"] if args.scene == "bmw" else cam_data["views"]
    if args.scene == "lr3":
        cams = {tag: entry["cam"] for tag, entry in cams.items()
                if tag in {f"LD{i:02d}" for i in range(6)} and entry["cls"] == "dev"}
    cams = dict(list(cams.items())[:6])
    meta_path = args.out / "meta.json"
    meta = metadata(args.scene, args, lr, cams)
    meta_path.write_text(json.dumps(meta, indent=2))
    print("SCENE", args.scene, mi.__version__, lr.N, list(cams), flush=True)
    if args.phase in ("identity", "all") or not (args.out / "identity.json").exists():
        metrics = compare_identity(lr, next(iter(cams.values())), args.scene)
        (args.out / "identity.json").write_text(json.dumps(metrics, indent=2))
        print("IDENTITY", metrics, flush=True)
        if any(x["rel_l1"] > 1e-5 for x in metrics.values()):
            raise RuntimeError("paired event boundary mismatch")
    if args.phase in ("camera", "all"):
        fast.install()
        retained = None
        if args.retained_table:
            with np.load(args.retained_table) as raw:
                retained = np.array(raw["B"])
        for replica in range(CFG["camera_replicas"]):
            tab_path = args.out / f"native_{replica}.npz"
            if retained is not None:
                table = native_table(lr, retained)
            elif not tab_path.exists():
                start = time.perf_counter()
                fr, counts = lr.ctx.field_deep(lr.L, CFG["native_table_lr3_spp_per_replica"],
                                               seed(args.scene, 7, replica=replica), DEPTH - 1, b=4)
                tab = fr["f2"] + sum(fr[key] for key in ("fh", *HIGH[1:]))
                save(tab_path, table=tab, counts=counts, seconds=time.perf_counter() - start,
                     seed=seed(args.scene, 7, replica=replica))
                table = native_table(lr, tab)
                print("TABLE", replica, time.perf_counter() - start, flush=True)
            else:
                with np.load(tab_path) as raw:
                    table = native_table(lr, raw["table"])
            for view, (name, cam) in enumerate(cams.items()):
                if view not in args.views:
                    continue
                out = args.out / f"camera_{view}_{replica}_{args.spp}.npz"
                if not out.exists():
                    start = time.perf_counter()
                    result = camera_frame(lr, cam, args.scene, view, replica, table, args.spp)
                    if retained is not None and replica == 0:
                        lr.set_table(retained)
                        extension = {128: 0, 256: 1, 512: 2}[args.spp]
                        re = lr.frame9(cam, RES, args.spp, seed(args.scene, 0, view, replica, extension),
                                       b=CFG["camera_launch_spp"])
                        result["retained"] = re[6:9].transpose(1, 2, 0).astype(np.float32)
                    extension = {128: 0, 256: 1, 512: 2}[args.spp]
                    save(out, **result, camera=name, seconds=time.perf_counter() - start, spp=args.spp,
                         continuous_seed=seed(args.scene, 0, view, replica, extension),
                         reference_seed=seed(args.scene, 1, view, replica, extension))
                    print("CAMERA", view, replica, args.spp, time.perf_counter() - start, flush=True)
    if args.phase in ("query", "all"):
        for view, (name, cam) in enumerate(cams.items()):
            if view in args.views:
                out = args.out / f"query_{view}.npz"
                if not out.exists():
                    start = time.perf_counter()
                    save(out, **conditional_queries(lr, cam, args.scene, view), camera=name, seconds=time.perf_counter() - start)
                    print("QUERY", view, time.perf_counter() - start, flush=True)
    if args.phase in ("construction", "all") and not (args.out / "construction.npz").exists():
        start = time.perf_counter()
        save(args.out / "construction.npz", **construction_audit(lr, args.scene), seconds=time.perf_counter() - start)
    dr.sync_thread()


if __name__ == "__main__":
    main()
