"""WL139 Stage 2 Phase A: state-representation information loss (diagnosis with physical operators, no learning).

Physical light tracing (physical.py) gives the incident state e_k and the outgoing state b_k of every transport
order k. A representation stores a state on the canonical carrier (coflo.geometry.surfaces, coflo.transport.field;
fields decode radiance directly, uniform in projected solid angle within an address). The camera reads it:

  E@x1   incident state at the first camera hit x1, through the physical response sampled from the camera side:
         L = f cos / pdf * L_i(x1, w_i); camera band n reads e_n
  B@x1   outgoing state at x1 toward the camera: L = L_o(x1, w_camera); camera band n reads b_n
  B@x2   the manuscript camera (Eq. 18): physical first scattering at x1, then the outgoing state at the next
         hit x2 along the sampled direction: L = f cos / pdf * L_o(x2, -w_i); camera band n reads b_(n-1),
         so it gives n = 2 and n >= 3 (n = 1 is the explicit source term q(x1) in the framework)

Modes
  readout   states from exact physical transport, encoded once and read once (one encode / decode)
  composed  the representation is applied at every order: the order-k state is encoded, decoded by sampling, and
            the physical response (E) or the free-space coupling (B) acts on the decoded packets

X is the exact-state control: the same physical incidences connected to the camera with no representation
(physical.CameraSplat). Camera bands follow camera events: n = 1, n = 2, n >= 3 up to the fixture depth (direct
emitter visibility is excluded). Medium surfaces are read only by B@x1 (their incidences have no surface response).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mitsuba as mi  # noqa: E402

mi.set_variant("cuda_ad_rgb")
import drjit as dr  # noqa: E402

import fixtures  # noqa: E402
import physical as P  # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier  # noqa: E402
from coflo.transport.field import AddressField, FunctionalField  # noqa: E402

BANDS = ("n1", "n2", "n3p")
REPRESENTATIONS = {
    "E-A": ("E", None), "E-F1": ("E", (7, 3)), "E-F2": ("E", (7, 7)),
    "B-A": ("B", None), "B-F1": ("B", (3, 7)), "B-F2": ("B", (5, 11)),
}
READS = {"E": ("x1",), "B": ("x1", "x2")}
# order-class slots and the camera band each readout assigns to a slot
SLOTS = {"E": 3, "B": 4}
SLOT_BAND = {("E", "x1"): (0, 1, 2), ("B", "x1"): (0, 1, 2, 2), ("B", "x2"): (1, 2, 2, None)}
CHUNK = 1 << 20


def slot_of(kind, order, depth):
    if kind == "E":
        return min(order, 3) - 1
    if order <= 2:
        return order - 1
    return 3 if order == depth else 2          # B: the deepest order is read by B@x1 only (B@x2 adds one event)


def make_field(carrier, rep):
    nodes = REPRESENTATIONS[rep][1]
    return AddressField(carrier) if nodes is None else FunctionalField(carrier, *nodes)


def field_bytes(carrier, rep):
    nodes = REPRESENTATIONS[rep][1]
    per = 1 if nodes is None else nodes[0] ** 2 * nodes[1] ** 2
    return carrier.NP * carrier.NB * per * 3 * 4


def encode(field, carrier, surface, point, direction, flux):
    """Add packets (surface, point, direction away from surface, flux) to a field in chunks."""
    for s in range(0, len(surface), CHUNK):
        sl = slice(s, s + CHUNK)
        patch, bins, q, _ = carrier.address(surface[sl], point[sl], direction[sl])
        field.add(patch, bins, q, flux[sl])


def decode(field, carrier, count, generator):
    """Draw packets from a field: (surface, point, direction away from surface, flux)."""
    patch, bins, q, flux = field.sample(count, generator)
    if len(patch) == 0:
        return None
    p, _, w = carrier.rays(patch, bins, q)
    return carrier.patch_surface[patch], p, w, flux


# ---------------------------------------------------------------------------------------------- camera readout
class Readout:
    """Camera rays of one half (fixed seeds) reading slot fields of one representation kind."""

    def __init__(self, fixture, carrier, spp, seed, batch=4):
        self.fx, self.car, self.spp, self.seed, self.batch = fixture, carrier, spp, seed, batch
        self.res = fixture.resolution
        self.medium = P.medium_spec_index(fixture)

    def batches(self):
        done = 0
        while done < self.spp:
            b = min(self.batch, self.spp - done)
            self.fx.reseed(self.seed * 100003 + done + 13)
            ray, pixel = self.fx.rays(self.seed * 7919 + done, b)
            yield ray, pixel, self.seed * 104729 + done + 1
            done += b

    def _carrier_hit(self, si):
        fx = self.fx
        index = fx.shape_index(si)
        active = si.is_valid() & (index < len(fx.specs)) & (si.wi.z > 1e-6)
        active &= dr.eq(si.emitter(fx.scene, si.is_valid()), None)
        return index, active

    def _query(self, out, mapping, slots, surface, point, w, factor, pix):
        car = self.car
        for s in range(0, len(surface), CHUNK):
            sl = slice(s, s + CHUNK)
            patch, bins, q, _ = car.address(surface[sl], point[sl], w[sl])
            for slot, field in slots.items():
                band = mapping[slot]
                if band is None:
                    continue
                value = field.radiance(patch, bins, q).to(torch.float64) * factor[sl]
                out[band].index_add_(0, pix[sl], value)

    def read(self, slots, kind, where):
        """slots: {slot: field}. Returns [3, res * res, 3] float64 per-pixel means of the camera bands."""
        out = torch.zeros(3, self.res * self.res, 3, dtype=torch.float64, device="cuda")
        mapping = SLOT_BAND[(kind, where)]
        fx = self.fx
        for ray, pixel, rseed in self.batches():
            si = fx.scene.ray_intersect(ray)
            index, active = self._carrier_hit(si)
            if where == "x1" and kind == "B":
                keep = P.compact(active)
                if dr.width(keep) == 0:
                    continue
                g = lambda z: dr.gather(type(z), z, keep)
                self._query(out, mapping, slots, P.index_torch(g(index)), P.to_torch3(g(si.p)),
                            P.to_torch3(g(si.to_world(si.wi))), torch.ones(dr.width(keep), 3, dtype=torch.float64,
                                                                           device="cuda"), P.index_torch(g(pixel)))
                continue
            if self.medium is not None:
                active &= dr.neq(index, self.medium)
            gen = P.rng(dr.width(active), rseed)
            response = fx.bind(si, active)
            u1, u2 = gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32())
            wo, _, weight, ok = response.sample(dr.select(active, si.wi, mi.Vector3f(0, 0, 1)), u1, u2, active)
            active &= ok
            direction = si.to_world(wo)
            if where == "x1":
                keep = P.compact(active)
                if dr.width(keep) == 0:
                    continue
                g = lambda z: dr.gather(type(z), z, keep)
                self._query(out, mapping, slots, P.index_torch(g(index)), P.to_torch3(g(si.p)), P.to_torch3(g(direction)),
                            P.to_torch_rgb(g(weight)), P.index_torch(g(pixel)))
                continue
            si2 = fx.scene.ray_intersect(si.spawn_ray(direction), active)
            index2, active2 = self._carrier_hit(si2)
            active2 &= active
            keep = P.compact(active2)
            if dr.width(keep) == 0:
                continue
            g = lambda z: dr.gather(type(z), z, keep)
            self._query(out, mapping, slots, P.index_torch(g(index2)), P.to_torch3(g(si2.p)),
                        P.to_torch3(g(si2.to_world(si2.wi))), P.to_torch_rgb(g(weight)), P.index_torch(g(pixel)))
        return out / self.spp


# ---------------------------------------------------------------------------------------------- light transport per half
def readout_pass(fx, car, items, launches, count, depth, seed, readout):
    """Readout mode: items = [(rep, slots)] encoded from one physical light-tracing run; returns partial images
    per arm and the exact-state splat control X."""
    fields = {(r, s): make_field(car, r) for r, slots in items for s in slots}
    splat = P.CameraSplat(fx, depth)
    want_e = any(REPRESENTATIONS[r][0] == "E" for r, _ in items)
    want_b = any(REPRESENTATIONS[r][0] == "B" for r, _ in items)

    def targets(kind, order):
        s = slot_of(kind, order, depth)
        return [f for (r, sl), f in fields.items() if REPRESENTATIONS[r][0] == kind and sl == s]

    def on_inc(order, inc, front):
        out = targets("E", order)
        if not out:
            return
        sel = front.cuda()
        surface, point, toward, flux = inc.surface.cuda()[sel], inc.point.cuda()[sel], inc.toward.cuda()[sel], inc.flux.cuda()[sel]
        for f in out:
            encode(f, car, surface, point, toward, flux)

    def on_dep(order, dep):
        out = targets("B", order)
        if not out or dr.width(dep.surface) == 0:
            return
        surface = P.index_torch(dep.surface)
        point, w = P.to_torch3(dep.point), P.to_torch3(dep.packets.direction)
        flux = P.to_torch_rgb(dep.packets.flux)
        for f in out:
            encode(f, car, surface, point, w, flux)

    for s in range(launches):
        P.trace_light(fx, count, depth, seed + s, on_inc if want_e else None, on_dep if want_b else None, on_hit=splat)
    images = {}
    for r, slots in items:
        kind = REPRESENTATIONS[r][0]
        sf = {s: fields[(r, s)] for s in slots}
        for f in sf.values():
            f.values /= launches
        for where in READS[kind]:
            images[f"{r}@{where}"] = readout.read(sf, kind, where)
    x = torch.as_tensor(splat.bands(launches), device="cuda").reshape(depth + 1, -1, 3)
    images["X"] = torch.stack((x[1], x[2], x[3:].sum(0)))
    return images


def composed_pass(fx, car, rep, slots, launches, count, depth, seed, readout):
    """Composed mode for one representation; only the given slots are accumulated (memory). The composition
    always runs through every order with the same random streams."""
    kind = REPRESENTATIONS[rep][0]
    acc = {s: make_field(car, rep) for s in slots}

    def accumulate(order, state):
        target = acc.get(slot_of(kind, order, depth))
        if target is not None:
            target.values += state.values

    for s in range(launches):
        gen = torch.Generator(device="cuda").manual_seed(seed * 1000003 + s)
        fx.reseed((seed + s) * 100003 + 1)
        packets = P.emit(fx, count, P.rng(count, seed + s))
        for order in range(1, depth + 1):
            if dr.width(packets.flux) == 0:
                break
            si, index, valid = P.intersect(fx, packets)
            stream = seed * 1000003 + s * 101 + order * 7919
            if kind == "E":
                inc, front = P.incidence(si, index, packets, valid)
                sel = front.cuda()
                state = make_field(car, rep)
                encode(state, car, inc.surface.cuda()[sel], inc.point.cuda()[sel], inc.toward.cuda()[sel], inc.flux.cuda()[sel])
                accumulate(order, state)
                if order == depth:
                    break
                drawn = decode(state, car, count, gen)
                del state
                if drawn is None:
                    break
                _, point, toward, flux = drawn
                arriving = P.arrive(fx, point, toward, flux)
                si, index, valid = P.intersect(fx, arriving)
                packets = P.scatter(fx, si, index, arriving, stream, valid).packets
            else:
                dep = P.scatter(fx, si, index, packets, stream, valid)
                if dr.width(dep.surface) == 0:
                    break
                state = make_field(car, rep)
                encode(state, car, P.index_torch(dep.surface), P.to_torch3(dep.point), P.to_torch3(dep.packets.direction),
                       P.to_torch_rgb(dep.packets.flux))
                accumulate(order, state)
                if order == depth:
                    break
                drawn = decode(state, car, count, gen)
                del state
                if drawn is None:
                    break
                _, point, w, flux = drawn
                packets = P.depart(point, w, flux)
    for f in acc.values():
        f.values /= launches
    return {f"{rep}@{where}": readout.read(acc, kind, where) for where in READS[kind]}


def plan_passes(car, mode, reps, budget):
    """Memory plan. Each representation's slots are split into chunks that fit the budget (composed mode also holds
    the per-order state); readout mode packs chunks of several representations into one light-tracing run."""
    chunks = []
    for r in reps:
        fb = field_bytes(car, r)
        per = max(1, int(budget // fb) - (1 if mode == "composed" else 0))
        slots = list(range(SLOTS[REPRESENTATIONS[r][0]]))
        chunks += [(r, tuple(slots[i:i + per]), fb * len(slots[i:i + per])) for i in range(0, len(slots), per)]
    if mode == "composed":
        return [[(r, s)] for r, s, _ in chunks]
    passes, current, used = [], [], 0
    for r, s, need in chunks:
        if current and used + need > budget:
            passes.append(current)
            current, used = [], 0
        current.append((r, s))
        used += need
    return passes + [current]


# ---------------------------------------------------------------------------------------------- driver
def pixel_classes(fx, seed=5, spp=16):
    """Conservative pixel classes from jittered camera rays: surface (every ray hits a non-medium carrier surface),
    medium (every ray hits the medium surface) and hit (the carrier spec index when every ray agrees, else -1)."""
    res = fx.resolution
    med = P.medium_spec_index(fx)
    med = -1 if med is None else med
    ray, pixel = fx.rays(seed, spp)
    si = fx.scene.ray_intersect(ray)
    index = np.array(fx.shape_index(si)).astype(np.int64)
    valid = np.array(si.is_valid()) & (index < len(fx.specs))
    index = np.where(valid, index, -1)
    pix = np.array(pixel)
    surface, medium = np.ones(res * res, bool), np.ones(res * res, bool)
    np.logical_and.at(surface, pix, valid & (index != med))
    np.logical_and.at(medium, pix, valid & (index == med))
    lo, hi = np.full(res * res, 10 ** 6), np.full(res * res, -2)
    np.minimum.at(lo, pix, index)
    np.maximum.at(hi, pix, index)
    hit = np.where(lo == hi, lo, -1)
    return surface.reshape(res, res), medium.reshape(res, res), hit.reshape(res, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--mode", choices=("readout", "composed"), required=True)
    ap.add_argument("--reps", required=True, help="comma list of representations")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--launches", type=int, default=32)
    ap.add_argument("--packets", type=int, default=1 << 22)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget-gb", type=float, default=11.)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reps = a.reps.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.fixture.replace(':', '_')}_{a.mode}_{'_'.join(reps)}"
    fx = fixtures.load(a.fixture, resolution=a.resolution)
    car = SurfaceCarrier(fx.specs, device="cuda")
    surface, medium, hit = pixel_classes(fx)
    passes = plan_passes(car, a.mode, reps, a.budget_gb * 2 ** 30)
    log = dict(fixture=a.fixture, identity=fx.identity, mode=a.mode, reps=reps, resolution=a.resolution, launches=a.launches,
               packets=a.packets, spp=a.spp, depth=a.depth, seed=a.seed, patches=car.NP, bins=car.NB,
               specs=[s.shape_id for s in fx.specs], field_bytes={r: field_bytes(car, r) for r in reps},
               passes=[[[r, list(s)] for r, s in p] for p in passes])
    halves, timing = {}, {}
    for h in range(2):
        seed = a.seed + 100000 * h
        readout = Readout(fx, car, a.spp, seed + 77)
        t = time.perf_counter()
        images = {}
        for items in passes:
            if a.mode == "readout":
                part = readout_pass(fx, car, items, a.launches, a.packets, a.depth, seed, readout)
                x = part.pop("X")
                images.setdefault("X", x)
            else:
                (r, slots), = items
                part = composed_pass(fx, car, r, slots, a.launches, a.packets, a.depth, seed, readout)
            for k, v in part.items():
                images[k] = images[k] + v if k in images else v
            torch.cuda.empty_cache()
        timing[f"half{h}_s"] = time.perf_counter() - t
        for k, v in images.items():
            halves.setdefault(k, []).append(v.reshape(3, a.resolution, a.resolution, 3).cpu().numpy().astype(np.float32))
        print(f"{tag} half {h} {timing[f'half{h}_s']:.1f}s", flush=True)
    np.savez_compressed(out / f"{tag}.npz", surface=surface, medium=medium, hit=hit, **{k: np.stack(v) for k, v in halves.items()})
    log.update(timing=timing, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (out / f"{tag}.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps(dict(tag=tag, timing=timing, peak_gpu_bytes=log["peak_gpu_bytes"])), flush=True)


if __name__ == "__main__":
    main()
