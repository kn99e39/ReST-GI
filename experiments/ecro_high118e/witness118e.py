"""Cross position and direction at authentic event-2 hits in the same native slot."""

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np

import trace118e as T

SPP = 4096
SHAPE_BMW = ("lightsReflector__00__HeadlightChrome", "carShell__00__CarShellNew", "Floor__00__Floor")
COEFFICIENTS = np.array([[-1, -1, 1, 1], [-1, 1, -1, 1], [1, -1, -1, 1]]) / 2


def choose(raw, shape, parity):
    views = [{"view": view, **{k: a[k] for k in ("identity", "slot", "position", "local", "sid2")}}
             for view in range(parity, 6, 2) for a in [np.load(raw / f"query_{view}.npz")]]
    hits = [(a["view"], a["identity"][select], a["slot"][select], a["position"][select], a["local"][select])
            for a in views if (select := a["sid2"] == shape).any()]
    if not hits:
        return []
    view = np.concatenate([np.full(len(item[1]), item[0]) for item in hits])
    ident, slot, p, w = [np.concatenate([a[i] for a in hits]) for i in range(1, 5)]
    random = np.random.default_rng(118519 + shape + parity * 1000)
    order = np.argsort(slot, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(slot[order])) + 1)
    groups.sort(key=lambda g: (-len(g), int(slot[g[0]])))
    pairs = []
    for g in groups:
        if len(g) < 2 or len(pairs) >= 48:
            break
        keep = random.choice(g, min(12, len(g)), replace=False)
        ij = np.array(list(itertools.combinations(keep, 2)), dtype=int)
        x, y = ij.T
        dpos = np.linalg.norm(p[x] - p[y], axis=1)
        dang = np.linalg.norm(w[x] - w[y], axis=1)
        score = np.where((dpos >= .002) & (dang >= 2 * math.sin(math.radians(1))), dpos * dang, -1)
        i = int(np.argmax(score))
        if score[i] < 0:
            continue
        a, b = ij[i]
        pairs.append(dict(slot=int(slot[a]), view=[int(view[a]), int(view[b])], identity=[int(ident[a]), int(ident[b])],
                          separation_m=float(dpos[i]), direction_degrees=float(np.degrees(2 * np.arcsin(min(dang[i] / 2, 1))))))
    return pairs


def camera_data(path, scene):
    cams = json.loads(path.read_text())["cameras" if scene == "bmw" else "views"]
    if scene == "lr3":
        cams = {k: cams[k]["cam"] for k in (f"LD{i:02d}" for i in range(6))}
    return list(cams.values())[:6]


def recreate(lr, scene, cams, pairs):
    b = T.CFG["camera_launch_spp"]
    n = math.prod(T.RES)
    o = np.zeros((len(pairs), 2, 3), np.float32)
    d = np.zeros_like(o)
    by_launch = {}
    for row, pair in enumerate(pairs):
        for side, (view, identity) in enumerate(zip(pair["view"], pair["identity"])):
            launch, lane = divmod(identity, n * b)
            by_launch.setdefault((view, launch), []).append((row, side, lane))
    for (view, launch), indices in by_launch.items():
        rng = T.rng_for(n * b, T.seed(scene, 2, view), launch)
        ray, _ = lr.gen_rays(T.L3.sensor(cams[view], T.RES), T.RES, b, rng)
        _, _, ray2, si, _, _, patch, _, active, _ = T.prefix(lr, ray, rng)
        slot, _, _, _ = T.slots(lr.ctx, si, ray2, patch)
        rows, sides, lanes = np.asarray(indices).T
        slots = np.asarray(T.dr.gather(T.U, slot, T.U(lanes.astype(np.uint32))))
        np.testing.assert_array_equal(slots, [pairs[int(i)]["slot"] for i in rows])
        assert np.asarray(T.dr.gather(T.mi.Bool, active, T.U(lanes.astype(np.uint32)))).all()
        o[rows, sides] = T.rgb(T.dr.gather(T.mi.Point3f, ray2.o, T.U(lanes.astype(np.uint32))))
        d[rows, sides] = T.rgb(T.dr.gather(T.mi.Vector3f, ray2.d, T.U(lanes.astype(np.uint32))))
    return o, d


def gpu_vec(data, cls):
    return cls(*(T.F(np.ascontiguousarray(v, dtype=np.float32)) for v in data.T))


def trace_crossed(lr, scene, cams, pairs, serial):
    mi, dr, U = T.mi, T.dr, T.U
    o, d = recreate(lr, scene, cams, pairs)
    shape = (len(pairs), 4, 3)
    o = o[:, [0, 0, 1, 1]].reshape(-1, 3)
    camera_d = d[:, [0, 0, 1, 1]].reshape(-1, 3)
    outgoing = -d[:, [0, 1, 0, 1]].reshape(-1, 3)
    n = len(o)
    ori = gpu_vec(o, mi.Point3f)
    cam_dir = gpu_vec(camera_d, mi.Vector3f)
    wo = gpu_vec(outgoing, mi.Vector3f)
    predicted_slot = U(np.repeat([p["slot"] for p in pairs], 4).astype(np.uint32))
    anchor = mi.Ray3f(ori, cam_dir)
    si, _, patch, active = lr.ctx.surface(anchor, mi.Bool(True))
    slot, _, _, _ = T.slots(lr.ctx, si, mi.Ray3f(ori, -wo), patch)
    good = active & (slot == predicted_slot) & (dr.dot(si.n, wo) > 1e-6) & (si.to_local(wo).z > 1e-6)
    keep = np.asarray(good).reshape(-1, 4).all(1)
    source = T.seed(scene, 10, replica=serial)
    sums = []
    for replica in range(2):
        acc = np.zeros((n, 3), np.float64)
        for launch in range(SPP // 256):
            lane = dr.arange(U, n * 256) % n
            ray = mi.Ray3f(dr.gather(mi.Point3f, ori, lane), dr.gather(mi.Vector3f, cam_dir, lane))
            si, _, _, _ = lr.ctx.surface(ray, mi.Bool(True))
            si.wi = si.to_local(dr.gather(mi.Vector3f, wo, lane))
            active = dr.gather(mi.Bool, good, lane)
            rng = T.rng_for(n * 256, source + replica * 100_000, launch)
            tail, _ = T.suffix(lr, ray, si, rng, active, mi.Color3f(1.0))
            acc += T.scatter(sum(tail), lane, n)
        sums.append((acc / SPP).reshape(shape))
    return keep, np.asarray(sums), source


def metrics(keep, values):
    if not keep.any():
        return dict(valid_pairs=0, precision_qualified=False)
    y = values[:, keep]
    effects = np.einsum("ec,rpcd->rped", COEFFICIENTS, y)
    avg = effects.mean(0)
    raw = np.square(avg).sum((0, 2))
    noise = np.square(effects[0] - effects[1]).sum((0, 2)) / 4
    sig = (effects[0] * effects[1]).sum((0, 2))
    fraction = (sig / sig.sum()).tolist() if sig.sum() > 0 else [None] * 3
    return dict(valid_pairs=int(keep.sum()), precision_qualified=bool(keep.sum() >= 12 and noise.sum() <= .5 * raw.sum()),
                contrast_order=["position", "direction", "interaction"],
                signed_cross_product=sig.tolist(), noise_fraction=float(noise.sum() / max(raw.sum(), 1e-30)),
                fraction_of_contrast=fraction,
                radiance_mean=float(y.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("bmw", "lr3"))
    parser.add_argument("xml", type=Path)
    parser.add_argument("cameras", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    T.configure(args.scene)
    lr = T.L3.LR3(str(args.xml))
    cams = camera_data(args.cameras, args.scene)
    if args.scene == "bmw":
        selected = SHAPE_BMW
    else:
        energy = np.zeros(len(lr.shape_ids))
        for path in sorted(args.raw.glob("camera_*_128.npz")):
            with np.load(path) as data:
                energy += data["path_energy"][1, :-1]
        floor = next(x for x in lr.shape_ids if "floor" in x.lower())
        non_floor = max((i for i, n in enumerate(lr.shape_ids) if n != floor), key=energy.__getitem__)
        selected = (floor, lr.shape_ids[non_floor])
    result = dict(spp_per_replica=SPP, scene=args.scene, groups={})
    for i, name in enumerate(selected):
        groups = result["groups"].setdefault(name, {})
        for parity, split in enumerate(("even_development", "odd_holdout")):
            start = time.perf_counter()
            pairs = choose(args.raw, lr.shape_ids.index(name), parity)
            if pairs:
                valid, x, seed = trace_crossed(lr, args.scene, cams, pairs, i * 2 + parity)
                groups[split] = dict(**metrics(valid, x), pairs=pairs, valid=valid.tolist(), seed=seed,
                                     radiance=x.tolist(), seconds=time.perf_counter() - start)
            else:
                groups[split] = dict(valid_pairs=0, pairs=[], precision_qualified=False)
            print(name, split, len(pairs), groups[split].get("fraction_of_contrast"), flush=True)
    out = args.raw / "crossed_states.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
