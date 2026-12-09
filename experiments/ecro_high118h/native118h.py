"""Preserve, inspect and independently resample WL118G's native variance address."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from address118h import G, SEED, T, scene

RECORD = 353


def generators(lanes, seed, launch, old_rows=0, old_lane=None):
    if not old_rows:
        return T.rng_for(lanes, seed, launch)
    if old_lane is None:
        rng = G.rng_window(lanes*old_rows, seed, range(launch, launch+lanes//64))
    else:
        rng = T.rng_for(64*old_rows, seed, launch)
    offsets = T.dr.arange(T.U, lanes)*old_rows + RECORD if old_lane is None else T.U(old_lane*old_rows+RECORD)
    selected = T.mi.PCG32(size=lanes)
    selected.state = T.dr.gather(T.mi.UInt64, rng.state, offsets)
    selected.inc = T.dr.gather(T.mi.UInt64, rng.inc, offsets)
    return selected


def input_state(lr, ptr, bank, lanes, rng):
    dr, mi = T.dr, T.mi
    rows = dr.zeros(T.U, lanes)
    primitive, uv = G.draw_piece(bank, rows, rng)
    parent, bn, obj = [dr.gather(T.U, bank[k], rows) for k in ("parent", "bin", "object")]
    side = dr.gather(mi.Bool, bank["side"], rows)
    w, pn = G.directions(lr.ctx, parent, bn, rng)
    ray, si = G.exact_interaction(ptr, obj, primitive, uv, side, w, mi.Bool(True))
    ok = (dr.dot(w, si.n) > 1e-6) & (si.wi.z > 1e-6)
    return ray, si, ok


def sample_rgb(lr, ptr, bank, lanes, seed, launch, old_rows=0):
    ray, si, ok = input_state(lr, ptr, bank, lanes, generators(lanes, seed, launch, old_rows))
    suffix, first = T.suffix(lr, ray, si, generators(lanes, seed+20, launch, old_rows), ok, T.mi.Color3f(1.))
    return T.rgb(sum(suffix)), np.asarray(first), np.asarray(ok)


def vec(a):
    return [float(np.asarray(c)[0]) for c in (a.x, a.y, a.z)]


def scalar(x):
    return np.asarray(x)[0].item()


def sample_vertex(lr, si, rng, active):
    dr, mi = T.dr, T.mi
    bsdf = si.bsdf()
    bs, weight = bsdf.sample(lr.ctx.bctx, si, rng.next_float32(),
                              mi.Point2f(rng.next_float32(), rng.next_float32()), active)
    valid = active & (bs.pdf > 0) & (dr.max(weight) > 0)
    ray = mi.Ray3f(si.spawn_ray(si.to_world(bs.wo)))
    return ray, dr.select(valid, weight, 0.), valid, dict(
        bsdf_pdf=scalar(bs.pdf), sampled_type=int(scalar(bs.sampled_type)), weight=vec(weight),
        outgoing_world=vec(ray.d), incident_cos=scalar(si.wi.z), local_outgoing_cos=scalar(bs.wo.z))


def emission(lr, si, rng, active):
    mi, dr = T.mi, T.dr
    probe = mi.PCG32(size=1)
    probe.state, probe.inc = mi.UInt64(rng.state), mi.UInt64(rng.inc)
    ds, ew = lr.scene.sample_emitter_direction(si,
        mi.Point2f(probe.next_float32(), probe.next_float32()), True, active)
    wo = si.to_local(ds.d)
    valid = active & (ds.pdf > 0) & (wo.z > 1e-6)
    f = si.bsdf().eval(lr.ctx.bctx, si, dr.select(valid, wo, mi.Vector3f(0,0,1)), valid)
    result = lr.ctx.nee(si, None, lr.L, rng, active)
    expected = dr.select(valid, f*ew, 0.)
    np.testing.assert_allclose(vec(result), vec(expected), rtol=1e-6, atol=1e-12)
    emitter = next((i for i,e in enumerate(lr.scene.emitters()) if scalar(ds.emitter == mi.EmitterPtr(e))), None)
    pdf = lr.scene.pdf_emitter_direction(si, ds, valid)
    visible = not scalar(lr.scene.ray_test(si.spawn_ray_to(ds.p), valid))
    return result, dict(emitter_index=emitter, emitter_distance_m=scalar(ds.dist), emitter_pdf=scalar(ds.pdf),
                        queried_emitter_pdf=scalar(pdf), emitter_pos=vec(ds.p), emitter_weight=vec(ew),
                        outgoing_cos=scalar(wo.z), bsdf_eval=vec(f), shadow_ray_clear=visible,
                        valid=bool(scalar(valid)))


def inspect_path(lr, ptr, bank, seed, index, old_rows):
    launch, lane = divmod(index, 64)
    fn = lambda sd: generators(1, sd, launch, old_rows, lane)
    ray, si, active = input_state(lr, ptr, bank, 1, fn(seed))
    expected, _ = T.suffix(lr, ray, si, fn(seed+20), active, T.mi.Color3f(1.))
    expected_rgb = vec(sum(expected))
    rng = fn(seed+20)
    ray, weight, active, vertex = sample_vertex(lr, si, rng, active)
    events = [dict(event=2, position=vec(si.p), geom_normal=vec(si.n), shading_normal=vec(si.sh_frame.n),
                   primitive=int(scalar(si.prim_index)), **vertex)]
    accumulated = np.zeros(3)
    for event in range(3, 97):
        if not scalar(active):
            break
        si, sid, _, ok = lr.ctx.surface(ray, active)
        active &= ok & (si.wi.z > 1e-6)
        if not scalar(active):
            break
        direct, detail = emission(lr, si, rng, active)
        values = np.array(vec(weight*direct))
        accumulated += values
        row = dict(event=event, position=vec(si.p), geom_normal=vec(si.n), shading_normal=vec(si.sh_frame.n),
                   primitive=int(scalar(si.prim_index)), shape=lr.shape_ids[int(scalar(sid))],
                   ray_hit_t=scalar(si.t), throughput=vec(weight), contribution=values.tolist(), **detail)
        if event < 96:
            ray, gain, active, step = sample_vertex(lr, si, rng, active)
            weight *= gain
            row.update(step)
        events.append(row)
    np.testing.assert_allclose(accumulated, expected_rgb, rtol=2e-5, atol=1e-9)
    return events, expected_rgb


def audit(lr, ptr, bank, row, old, dest):
    if (dest / "audit.json").exists():
        return
    tick = time.perf_counter()
    archive = old / "tier1_source0_replica1.npz"
    record = G.pack(archive)
    count, seed = int(record["spp"]), int(record["seed"])
    old_rows = record["value"].shape[1]
    batches = []
    for launch in range(0, count//64, 4):
        batches.append(sample_rgb(lr, ptr, bank, 256, seed, launch, old_rows)[0])
    rgb = np.concatenate(batches)
    means = rgb.mean(0, dtype=np.float64)
    target = record["value"][0,RECORD]
    np.testing.assert_allclose(means, target, rtol=2e-6, atol=1e-10)
    lane = int(np.argmax(rgb.sum(1)))
    events, q = inspect_path(lr, ptr, bank, seed, lane, old_rows)
    np.testing.assert_allclose(q, rgb[lane], rtol=2e-5)
    most = max(events[1:], key=lambda e: sum(e["contribution"]))
    T.save(dest/"historical_lanes.npz", rgb=rgb, seed=seed, archived=target)
    result = dict(parent=int(row["parent"][0]), bin=int(row["bin"][0]), record=RECORD,
                  source_checkpoint_sha256=T.digest(archive), audit_seconds=time.perf_counter()-tick,
                  proposals=count, seed=seed, archived=target.tolist(), reconstructed=means.tolist(),
                  peak_proposal_index=lane, peak_rgb=q, peak_fraction=float(sum(q)/rgb.sum(dtype=np.float64)),
                  peak_event=most["event"], path=events)
    (dest/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("AUDIT", most, time.perf_counter()-tick, flush=True)


def targeted(lr, ptr, bank, dest, half):
    for replica in range(4):
        path = dest / f"new_{half}_{replica}.npz"
        if path.exists():
            continue
        tick = time.perf_counter()
        sd = SEED+20_000_000+half*10_000+replica*100
        batches = [sample_rgb(lr, ptr, bank, 4096, sd, k) for k in range(4)]
        rgb, first, ok = [np.concatenate(a) for a in zip(*batches)]
        T.save(path, rgb=rgb, first=first, support=ok, seed=sd, seconds=time.perf_counter()-tick)
        print("TARGET", half, replica, time.perf_counter()-tick, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--half", type=int, choices=(0,1))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lr, pointers, _, old, _ = scene()
    geo = G.pack(old / "geometry.npz")
    row = {k: geo[k][RECORD:RECORD+1] for k in ("parent","bin","object","start","end","side")}
    row.update({k: geo[k] for k in ("uv","prim","cdf")})
    assert row["parent"][0] == 19251 and row["bin"][0] == 53
    bank = G.gpu_address(row)
    if a.audit:
        audit(lr, pointers, bank, row, old, a.out)
    else:
        targeted(lr, pointers, bank, a.out, a.half)
