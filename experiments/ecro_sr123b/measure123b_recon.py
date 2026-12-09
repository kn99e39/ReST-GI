"""Measure integration on the existing cell measure and time materialised lookups on RTX 5080.

These are isolated RGB table reads. No deployed coupling or end-to-end compatibility is implied.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from jobs123b_recon import J
from tracer123b_recon import Ctx, C, F, U, I32, mi, dr, gather, vectors
import tracerC123a as OLD

MEASURE_DRAW = 32
FIT_DRAW = 256
TIMES = 9
LUMA = np.array([0.2126, 0.7152, 0.0722])


def stats(slot, base, out, valid, area, cosine):
    picked = out[valid]
    ids = slot[valid]
    count = np.bincount(ids, minlength=len(base))
    avg = np.bincount(ids, weights=picked, minlength=len(base)) / np.maximum(count, 1)
    measure = area[ids]
    rad = base[ids]
    return {
        "mean_relative_l1": float((area * count * abs(avg - base)).sum() / max((area * count * base).sum(), 1e-30)),
        "measure_integral_ratio": float((measure * picked).sum() / max((measure * rad).sum(), 1e-30)),
        "cosine_flux_ratio": float((measure * picked * cosine[valid]).sum() / max((measure * rad * cosine[valid]).sum(), 1e-30)),
        "min_reconstructed": float(picked.min()),
        "valid_query_fraction": float(valid.mean()),
    }


def average(samples, label):
    valid, slot = samples["valid"], samples["slot"]
    count = np.bincount(slot[valid], minlength=samples["n_slots"])
    if (count == 0).any():
        raise RuntimeError("an original table entry has no valid samples")
    return np.column_stack([np.bincount(slot[valid], weights=samples[label][valid, c], minlength=len(count))
                            for c in range(3)]) / count[:, None]


def slot_stencil(ctx, p, surf, w, arm):
    return [(cell * C.NB + bin_id, a * b)
            for cell, a in ctx.spatial(p, surf, w, "S" in arm)
            for bin_id, b in ctx.angular(cell, w, "A" in arm)]


def summarize(ctx, arm, stencil_factory, table, slot, valid, area, cosine):
    # Build measures on a disjoint query sample and benchmark repeated actual GPU RGB gathers.
    buffer = [F(np.ascontiguousarray(table[:, i], dtype=np.float32)) for i in range(3)]
    dr.eval(*buffer)

    def stencil():
        s = stencil_factory()
        dr.eval(*(part for item in s for part in item))
        dr.sync_thread()
        return s

    def read(s):
        out = [gather(channel, s) for channel in buffer]
        dr.eval(*out)
        dr.sync_thread()
        return out

    weights = stencil()
    values = np.column_stack([np.asarray(v) for v in read(weights)])
    sample_neighbours = sum(np.asarray(a > 0, dtype=np.int32) for _, a in weights)
    build_ms, gather_ms = [], []
    for _ in range(TIMES):
        t0 = time.perf_counter_ns()
        w = stencil()
        t1 = time.perf_counter_ns()
        r = read(w)
        t2 = time.perf_counter_ns()
        del w, r
        build_ms.append((t1 - t0) * 1e-6)
        gather_ms.append((t2 - t1) * 1e-6)
    return {
        "arm": arm, "queries": len(slot), "address_weight_count_max": int(np.max(sample_neighbours)),
        "address_weight_count_mean": float(np.mean(sample_neighbours)),
        "materialized_stencil_bytes": sum(dr.width(j) * 4 + dr.width(w) * 4 for j, w in weights),
        "rgb_table_bytes": table.size * 4, "build_ms": statistics.median(build_ms), "gather_rgb_ms": statistics.median(gather_ms),
        "measure": stats(slot, table @ LUMA, values @ LUMA, valid, area, cosine),
    }


def dev_oracle(root, source, wl, view):
    out = root / f"measure_{wl}.json"
    if out.exists():
        return
    cfg = J.wl_cfg(source, wl)
    cam = J.view_cam(cfg, view)
    lens = root / "lens_cache"
    lens.mkdir(exist_ok=True)
    old = OLD.Ctx(cfg, cam, J.RES, root=str(lens))
    ctx = Ctx(cfg, cam, J.RES, root=str(lens))
    source_samples = old.slot_field(FIT_DRAW, 1273017537)
    tables = {key: average(source_samples, key) for key in ("value", "value_c1")}
    del source_samples
    rng = np.random.default_rng(1273018547)
    centres, faces, directions = old.slot_centres()
    nslot = len(centres)
    slot = np.repeat(np.arange(nslot), MEASURE_DRAW)
    f = U(faces[slot])
    p0, w0 = vectors(centres[slot].astype(np.float32), mi.Point3f), vectors(directions[slot].astype(np.float32), mi.Vector3f)
    u = [F(v.copy()) for v in rng.random((4, len(slot)), dtype=np.float32)]
    valid, p, w = old._valid_draw(p0, w0, f, u)
    # Use the original probe support to integrate. Cosine-weighted and unweighted results are separate.
    cosine = np.maximum(0, np.asarray(dr.dot(w, old.obj_normal(p, f))))
    valid = np.asarray(valid)
    area = np.repeat(old.L.PAREA[old.L.NRECT:], C.NB) * (2 * np.pi / C.NB)
    obj = {}
    for a in ("B", "S", "A", "SA"):
        obj[a] = {}
        for cls, key in (("class2", "value"), ("class1", "value_c1")):
            obj[a][cls] = summarize(ctx, a, lambda: slot_stencil(ctx, p, f, w, a),
                                    tables[key], slot, valid, area, cosine)
    # Materialise the existing room field with the original PC sender and original R1 room measure.
    nr = ctx.L.NRECT
    ids = np.arange(nr, dtype=np.int32)
    reads = {"p": ctx.L.PC[:nr].astype(np.float32), "w": ctx.L.PN[:nr].astype(np.float32),
             "surf": np.zeros(nr, np.uint32), "pid": ids, "pix": ids, "launch": np.zeros(nr, np.uint32),
             "cls": np.ones(nr, np.uint32), "thr": np.ones((nr, 3), np.float32), "spp": 1}
    table = ctx.probe_arm(reads, 1, "B", 1273025777, FIT_DRAW)["img"].sum(2).reshape(-1, 3)[:nr]
    slot = np.repeat(ids, MEASURE_DRAW)
    pid = U(slot.astype(np.uint32))
    centres = vectors(ctx.L.PC[slot].astype(np.float32), mi.Point3f)
    u = [F(a.copy()) for a in rng.random((2, len(slot)), dtype=np.float32)]
    p, _ = ctx._probe_start_rect(centres, I32(slot), 1, "S1", u)
    rarea = ctx.L.PAREA[:nr]
    room = {a: summarize(ctx, a, lambda: ctx.room(p, pid) if a == "R" else [(pid, F(1))],
                         table, slot, np.ones(len(slot), bool), rarea, np.ones(len(slot)))
            for a in ("B", "R")}
    result = {"workload": wl, "object": obj, "room": room, "fit_draw": FIT_DRAW, "measure_draw": MEASURE_DRAW,
              "rerun_medians": TIMES, "bytes_added_to_radiance": 0,
              "caveat": "Warm isolated GPU materialized queries with synchronized host timing and explicit stencil temporaries. "
                        "The geometry inputs were already available; deployment metadata and full frame cost are outside this measurement."}
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=1), encoding="utf-8")
    temp.replace(out)
    print("measure done", wl, flush=True)


if __name__ == "__main__":
    root, source = map(Path, sys.argv[1:3])
    root.mkdir(parents=True, exist_ok=True)
    dev_oracle(root, source, *sys.argv[3:5])
