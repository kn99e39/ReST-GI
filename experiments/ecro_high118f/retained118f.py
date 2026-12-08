"""Retained WL118E counts and WL118D replica aggregation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from diagnose118f import E, T


def count_replay(scene, xml, old, out):
    T.configure(scene)
    lr = T.L3.LR3(str(xml))
    rules = json.loads((Path(E.__file__).parent / "protocol/stage_bc_spatial.json").read_text())
    proj = E.LocalProjection(lr.ctx.G, T.P.NB, rules["allocation"]["cosine_max"], rules["allocation"]["max_fraction"])
    proj.upload()
    with np.load(old / "layout.npz") as saved:
        for name in ("parent_ids", "axes", "cut"):
            np.testing.assert_array_equal(saved[name], getattr(proj, name))
    U, dr, mi = T.U, T.dr, T.mi
    nb = T.P.NB
    total = lr.N * nb
    native_slots = (proj.parent_ids[:, None] * nb + np.arange(nb)).ravel().astype(np.uint32)
    selected = len(native_slots)
    batch = rules["sampling"]["table_launch_spp"]
    lanes_host = (native_slots[None, :] + np.arange(batch, dtype=np.uint32)[:, None] * total).ravel()
    lanes = U(lanes_host)
    coarse = U(np.tile(native_slots, batch))
    for replica in range(4):
        dest = out / f"children_{replica}.npz"
        if dest.exists():
            continue
        start = time.perf_counter()
        with np.load(old / f"table_{replica}.npz") as table:
            seed, spp = int(table["seed"]), int(table["spp"])
            expected = table["counts"][proj.parent_ids]
        counts = np.zeros(proj.row_count * nb, np.int64)
        for launch in range(spp // batch):
            state = dr.opaque(mi.UInt64, seed * 1000003 + launch)
            full = mi.PCG32(size=total * batch, initstate=state, initseq=mi.UInt64(0))
            rng = mi.PCG32(size=selected * batch)
            rng.state = dr.gather(mi.UInt64, full.state, lanes)
            rng.inc = dr.gather(mi.UInt64, full.inc, lanes)
            p, n, (t, b, nn) = lr.ctx.patch_point(coarse // nb, rng.next_float32(), rng.next_float32())
            v = lr.ctx.dir_in_bin(coarse % nb, rng.next_float32(), rng.next_float32())
            w = t * v.x + b * v.y + nn * v.z
            active = dr.dot(w, n) > 1e-3
            key = proj.slot(coarse, p, active)
            si, _, _, valid = lr.ctx.surface(mi.Ray3f(p + w * 2e-3, -w), active)
            accepted = active & valid & (dr.norm(si.p - p) < 1e-3)
            counts += np.bincount(np.asarray(key)[np.asarray(accepted)], minlength=len(counts))
        fine = counts[total:].reshape(len(proj.parent_ids), 4, nb)
        np.testing.assert_array_equal(fine.sum(1), expected)
        T.save(dest, child_counts=fine.astype(np.uint16), seed=seed, spp=spp, seconds=time.perf_counter() - start,
               parent_ids=proj.parent_ids)
        print("COUNT_REPLAY", scene, replica, time.perf_counter() - start, flush=True)


def aggregate(old, out):
    paths = sorted(old.glob("count_r*.npy"))
    if not paths:
        raise FileNotFoundError(old)
    first = np.load(paths[0])
    total_counts = np.zeros(first.shape, np.int64)
    zero_counts = np.zeros(first.shape, np.int64)
    low_counts = np.zeros(first.shape, np.int64)
    equal = np.zeros((*first.shape, 3), np.float64)
    pooled = np.zeros_like(equal)
    records = []
    for path in paths:
        value = path.with_name(path.name.replace("count_", "oracle_"))
        cnt = np.load(path)
        radiance = np.load(value)
        assert radiance.shape == equal.shape and np.isfinite(radiance).all() and (radiance >= 0).all()
        assert (cnt >= 0).all() and (cnt == cnt.astype(np.int64)).all()
        cnt = cnt.astype(np.int64)
        total_counts += cnt
        zero_counts += cnt == 0
        low_counts += (cnt > 0) & (cnt < 8)
        equal += radiance
        pooled += cnt[..., None] * radiance
        records.append(dict(name=path.name, count_sha256=T.digest(path), oracle_sha256=T.digest(value),
                            count_zero=int((cnt == 0).sum()), count_low=int(((cnt > 0) & (cnt < 8)).sum()),
                            zero_count_nonzero_radiance=int(np.count_nonzero(radiance[cnt == 0]))))
    equal /= len(paths)
    pooled /= np.maximum(total_counts[..., None], 1)
    T.save(out / "aggregation.npz", equal=equal.astype(np.float32), pooled=pooled.astype(np.float32),
           total_counts=total_counts, zero_counts=zero_counts, low_counts=low_counts)
    (out / "aggregation.json").write_text(json.dumps(dict(records=records, path=str(old)), indent=2))
    print("AGGREGATION", len(paths), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("bmw", "lr3", "aggregate"))
    cli.add_argument("old", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--xml", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "aggregate":
        aggregate(args.old, args.out)
    else:
        count_replay(args.mode, args.xml, args.old, args.out)


if __name__ == "__main__":
    main()
