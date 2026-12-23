"""WL140 information retention of the per-patch lattice states (protocol_retention.json).

The WL139 Phase A representation diagnosis (experiments/coflo139/phase_a.py, unchanged and reused as a module) with two
more representations: E-L and B-L, the incident and outgoing states on the state layout that the declared rules give
the fixture (coflo.transport.layout). Every operator is physical; nothing is learned. The reference representations
E-F2 (7, 7) and B-F2 (5, 11) run through the same code on the same machine and seeds.

    python retention.py --fixture near:0 --mode composed --reps B-L --depth 6 --seed 1391000 --out OUT

The layout of a fixture is decided once (first call) and stored in OUT/<fixture>_layout.json; later calls reuse its
angular node counts, so every arm of a fixture runs on one layout.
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
sys.path.insert(0, str(ROOT / "experiments/coflo139"))

import phase_a as PA                                                   # noqa: E402  (selects the Mitsuba variant)
import fixtures                                                        # noqa: E402
import scenes_b                                                        # noqa: E402
from coflo.geometry.surfaces import SurfaceCarrier                      # noqa: E402
from coflo.physical.response_sampling import point_response            # noqa: E402
from coflo.transport.field import FunctionalField                      # noqa: E402
from coflo.transport.layout import INCIDENT, OUTGOING, StateLayout, choose_angular  # noqa: E402
from coflo.transport.operator import AngularCompiler                   # noqa: E402

RULE = json.loads((Path(__file__).resolve().parent / "protocol_retention.json").read_text(encoding="utf8"))["layout_rule"]


class _Blocks:
    """In-place arithmetic of the Phase A harness (``f.values /= n``, ``a.values += b.values``) on value blocks."""

    def __init__(self, field):
        self.field = field

    def __itruediv__(self, value):
        self.field.divide_(value)
        return self

    def __iadd__(self, other):
        for mine, theirs in zip(self.field.parts, other.field.parts):
            mine.values += theirs.values
        return self


class LayoutField(FunctionalField):
    @property
    def values(self):
        return _Blocks(self)

    @values.setter
    def values(self, value):            # the result of an in-place operator on the proxy
        pass


def group_coverage(carrier, group_scale, points, seed):
    """[(group, patches)] for the surface groups, and the patches that touch a domain boundary (group < 0)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    patch = torch.arange(carrier.NP, device="cuda").repeat_interleave(points)
    q = torch.rand((len(patch), 4), generator=gen, dtype=torch.float64, device="cuda")
    q[::points] = .5
    group, _ = group_scale(patch, q)
    cover = [(g, torch.unique(patch[group == g])) for g in torch.unique(group).tolist() if g >= 0]
    return cover, torch.unique(patch[group < 0])


def fixture_layout(fx, car, store):
    """The fixture's state layout under the declared rule, with the measured response errors of every group."""
    gs = scenes_b.group_scale_fn(fx, car)
    cover, fixed = group_coverage(car, gs, RULE["coverage_points"], RULE["seed"])
    if store.exists():
        saved = json.loads(store.read_text(encoding="utf8"))
        nodes = {int(g): tuple(v) for g, v in saved["group_nodes"].items()}
        table = saved["errors"]
    else:
        reps = scenes_b.representatives(car, gs, per_group=1, seed=RULE["seed"])
        comp = AngularCompiler(car.nz, car.nphi, INCIDENT[1], OUTGOING[1])
        nodes, table = {}, {}
        for g, rr in sorted(reps.items()):
            p, q, sc = rr[0]
            K = [comp.compile([point_response(fx, car, p, q, sc, seed=17 + k)], RULE["per_node"],
                              seed=RULE["seed"] + 7 * g + 1000003 * k) for k in range(2)]
            nodes[g], table[str(g)] = choose_angular(car, K[0], K[1], INCIDENT[1], OUTGOING[1], RULE["tolerance"],
                                                     tuple(RULE["ladder_in"]), tuple(RULE["ladder_out"]))
            del K
            torch.cuda.empty_cache()
    layout = StateLayout.from_groups(car, cover, nodes, patch_size=fixtures.PATCH_SIZE, fixed=fixed, rule=RULE)
    info = layout.describe()
    if not store.exists():
        store.write_text(json.dumps(dict(group_nodes={str(g): list(v) for g, v in nodes.items()}, errors=table,
                                         fixed_patches=int(len(fixed)), layout=info), indent=1), encoding="utf8")
    return layout, dict(group_nodes={str(g): list(v) for g, v in nodes.items()}, errors=table, fixed_patches=int(len(fixed)),
                        layout=info)


def install(layout):
    """Registers E-L / B-L with the Phase A harness."""
    PA.REPRESENTATIONS.update({"E-L": ("E", "layout"), "B-L": ("B", "layout")})
    make_field, field_bytes = PA.make_field, PA.field_bytes

    def lattices(rep):
        return layout.incident if PA.REPRESENTATIONS[rep][0] == "E" else layout.outgoing

    def make(carrier, rep):
        if PA.REPRESENTATIONS[rep][1] == "layout":
            return LayoutField(carrier, lattices=lattices(rep))
        return make_field(carrier, rep)

    def size(carrier, rep):
        if PA.REPRESENTATIONS[rep][1] == "layout":
            return lattices(rep).nbytes()
        return field_bytes(carrier, rep)

    PA.make_field, PA.field_bytes = make, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--mode", choices=("readout", "composed"), required=True)
    ap.add_argument("--reps", required=True)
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
    name = a.fixture.replace(":", "_")
    tag = f"{name}_{a.mode}_{'_'.join(reps)}"
    fx = fixtures.load(a.fixture, resolution=a.resolution)
    car = SurfaceCarrier(fx.specs, device="cuda")
    t0 = time.perf_counter()
    layout, layout_info = fixture_layout(fx, car, out / f"{name}_layout.json")
    layout_seconds = time.perf_counter() - t0
    install(layout)
    surface, medium, hit = PA.pixel_classes(fx)
    passes = PA.plan_passes(car, a.mode, reps, a.budget_gb * 2 ** 30)
    log = dict(fixture=a.fixture, identity=fx.identity, mode=a.mode, reps=reps, resolution=a.resolution, launches=a.launches,
               packets=a.packets, spp=a.spp, depth=a.depth, seed=a.seed, patches=car.NP, bins=car.NB,
               field_bytes={r: PA.field_bytes(car, r) for r in reps}, layout=layout_info, layout_seconds=layout_seconds,
               passes=[[[r, list(s)] for r, s in p] for p in passes])
    halves, timing = {}, {}
    torch.cuda.reset_peak_memory_stats()
    for h in range(2):
        seed = a.seed + 100000 * h
        readout = PA.Readout(fx, car, a.spp, seed + 77)
        t = time.perf_counter()
        images = {}
        for items in passes:
            if a.mode == "readout":
                part = PA.readout_pass(fx, car, items, a.launches, a.packets, a.depth, seed, readout)
                images.setdefault("X", part.pop("X"))
            else:
                (r, slots), = items
                part = PA.composed_pass(fx, car, r, slots, a.launches, a.packets, a.depth, seed, readout)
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
    print(json.dumps(dict(tag=tag, timing=timing, peak_gpu_bytes=log["peak_gpu_bytes"], field_bytes=log["field_bytes"])), flush=True)


if __name__ == "__main__":
    main()
