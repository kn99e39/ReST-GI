"""What a trained Global generator has learned: its own output against the light it is trained to give, on fresh packets.

    python training_eval.py <protocol.json> --out DIR --arm NAME=GENERATOR [...] [--launches 16] [--seed S] [--keep DIR]

GENERATOR: a checkpoint of scene_train.py or relation_train.py, or compiled:K[:START], the compiled responses without learning on
K x K cells per patch. Two halves: for each the source state and Yg = b_3 + ... + b_(D-2) are light-traced like a training record, with seeds
no training and no validation has used, and every generator predicts S E from that half's source.

An error is a relative L2 from the two halves, sqrt(sum (x_0 - y_0)(x_1 - y_1) / sum y_0 y_1): the noise of the packets is independent between
them and drops out. Its standard error is a jackknife over 40 random groups of patches. Rows: "patch" (flux per patch) and "bin" (per patch and
direction bin); for a GlobalGenerator also "place" (per place node of a patch), "nodes" (the state itself), "profile" and "flat" (where on a patch the light lies), "inside" and "even" (how it lies
inside the bins; global_training.evaluate_nodes). "nothing predicted" is 1 by definition. No generator, coupling or camera of the composition takes
part, so the numbers belong to the training alone; tail_run.py scores the composed states and images. "materials" in the JSON: patches, share of the
area and of the traced light of every material group; "groups" of a row: patch error and light inside each of them.

A relative L2 can be decided by a few patches: on Spaceship with its canopy the light that falls through the canopy on two patches of the floor is 91 % of
the squared flux. Every row therefore has a second set of errors, "rest", without the patches that hold 5 % or more of the squared traced flux of their part
(BRIGHT), and names these ("bright"). Without such patches both sets are the same.

A scene with glass objects (the protocol's entry "glass"): a generator gives what arrives at their boundary, E, and not what leaves it. The rows are those of
the surfaces, and "boundary" of a row holds the same errors on the glass (material group -1). A compiled response without learning knows no glass: light that
meets it ends there, and it has no "boundary". The view looks through the glass.

Written: DIR/<scene>_training_eval.npz (fluxes per patch and bin), DIR/<scene>_training_eval.json (rows), DIR/<scene>_training_view.npz (see place_image: the
light that leaves the places the camera sees, traced and of every GlobalGenerator, means of the two halves). --keep leaves what was traced in
that folder, for later calls with the same seed and launches."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
GROUPS = 40
BRIGHT = .05                # share of the squared flux of its part (surfaces, glass) from which on a patch is left out of the second set of errors
STATE_ROWS = ("place", "nodes", "inside", "even", "inside_share", "profile", "flat", "profile_share")


def relative_error(x, y, groups):
    """(noise-free relative L2, jackknife standard error) of x [2, P, ...] against y [2, P, ...] over groups of patches [P]."""
    d, r = (x[0] - y[0]) * (x[1] - y[1]), y[0] * y[1]
    d, r = (np.bincount(groups, v.reshape(len(v), -1).sum(1), GROUPS) for v in (d, r))
    of = lambda a, b: math.sqrt(max(a, 0.) / max(b, 1e-300))
    part = np.array([of(d.sum() - a, r.sum() - b) for a, b in zip(d, r)])
    return of(d.sum(), r.sum()), float(np.sqrt((GROUPS - 1) / GROUPS * ((part - part.mean()) ** 2).sum()))


def bands(x, y, shares=(.5, .8, .95)):
    """Predicted over traced light of the brightest patches that hold the first half of the light, of the next, and so on."""
    x, y = x.mean(0).reshape(x.shape[1], -1).sum(1), y.mean(0).reshape(y.shape[1], -1).sum(1)
    order = np.argsort(-y)
    upto = np.cumsum(y[order]) / y.sum()
    edges = (0.,) + tuple(shares) + (1.1,)
    return [float(x[i].sum() / y[i].sum()) for lo, hi in zip(edges, edges[1:]) if len(i := order[(upto > lo) & (upto <= hi)])]


def bright_patches(y, parts):
    """[P] bool: the patches that hold BRIGHT or more of the squared traced flux of their part by themselves (y [2, P, bins, 3]; parts: masks)."""
    square = (y[0].sum(1) * y[1].sum(1)).sum(1)
    return np.any([on & (square >= BRIGHT * square[on].sum()) for on in parts], 0)


def error_row(x, y, on, groups, bright=None, state=None):
    """The errors of a generator's fluxes x against the traced ones y [2, P, bins, 3] on the patches `on`, with those of its states (state:
    global_training.evaluate_nodes). bright: also "rest", the same without these patches, and "bright", what they are."""
    def errors(on, state):
        u, v, g = x[:, on], y[:, on], groups[on]
        (patch, patch_se), (fine, fine_se) = relative_error(u.sum(2), v.sum(2), g), relative_error(u, v, g)
        return dict(patch=patch, patch_se=patch_se, bin=fine, bin_se=fine_se, patches=int(on.sum()), bands=bands(u, v),
                    flux_ratio=(u.sum((0, 1, 2)) / np.maximum(v.sum((0, 1, 2)), 1e-300)).tolist(),
                    **({k + e: state[k + e] for k in STATE_ROWS for e in ("", "_se")} if state else {}))
    row = errors(on, state)
    if bright is not None:
        square, flux = (y[0].sum(1) * y[1].sum(1)).sum(1), lambda v, i: float(v[:, i].sum() / 2)
        row["rest"] = errors(on & ~bright, (state or {}).get("rest"))
        row["bright"] = [dict(patch=int(i), share=float(square[i] / square[on].sum()), traced=flux(y, i), predicted=flux(x, i)) for i in np.nonzero(on & bright)[0]]
    return row


def print_row(name, r):
    for label, r in ((name, r), *([(f"{name}, without {len(r['bright'])} bright", r["rest"])] if r.get("bright") else [])):
        print(f"{label:44s} patch {r['patch']:.4f} ± {r['patch_se']:.4f}  bin {r['bin']:.4f} ± {r['bin_se']:.4f}  light {[round(v, 3) for v in r['flux_ratio']]}  "
              f"bright to dim {[round(v, 2) for v in r['bands']]}  " + "  ".join(f"{k} {r[k]:.4f} ± {r[k + '_se']:.4f}" for k in STATE_ROWS if k in r), flush=True)


def seen_places(adapter, car, spp=4, seed=1):
    """(pixel, patch, q [n, 2], weight [n, 3]) of the first hits of the camera on the surfaces of the carrier, through glass, spp rays a pixel. weight: what
    the glass on the way leaves of the light."""
    import drjit as dr
    import mitsuba as mi
    from types import SimpleNamespace
    from coflo.physical.interop import index_torch, rng, to_torch3, to_torch_rgb
    from coflo.physical.tracing import intersect
    from coflo.rendering.transport_camera import TransportCamera
    ray, pixel = adapter.rays(seed, spp)
    weight = mi.Color3f(1.)
    if getattr(adapter, "dielectrics", None):
        _, ray, weight, _, reached = TransportCamera(adapter, car, spp, seed, glass_through=True)._past_glass(ray, rng(dr.width(pixel), seed), mi.Bool(True), None, pixel)
        weight = dr.select(reached, weight, 0.)
    weight = to_torch_rgb(weight + mi.Color3f(0.) * mi.Float(pixel))
    si, index, valid = intersect(adapter, SimpleNamespace(origin=ray.o, direction=ray.d))
    rows = torch.nonzero(valid.torch().bool() & (weight.sum(1) > 0))[:, 0]
    surface, point, back, prim = index_torch(index)[rows], to_torch3(si.p)[rows], -to_torch3(ray.d)[rows], index_torch(si.prim_index)[rows]
    parts = [car.address(surface[k], point[k], back[k], prim[k]) for k in torch.arange(len(rows), device=rows.device).split(1 << 20)]
    return index_torch(pixel)[rows], torch.cat([x[0] for x in parts]), torch.cat([x[2][:, :2] for x in parts]), weight[rows]


def place_image(flux, nodes, car, seen, resolution, spp=4):
    """[height, width, 3] float32: the light that leaves the points the camera sees over all directions, as mean radiance, from fluxes per place
    node of a patch flux [P, S, 3] (nodes [P]: how many of the S a patch has, s x s), interpolated between the nodes as a state is read
    (FunctionalField.radiance). seen: seen_places."""
    pixel, patch, q, weight = seen
    out = torch.zeros((resolution[0] * resolution[1], 3), dtype=torch.float64, device=q.device)
    for n in torch.unique(nodes[patch]).tolist():
        s, at = round(math.sqrt(n)), torch.nonzero(nodes[patch] == n)[:, 0]
        axis = torch.full((s,), 1 / (s - 1), dtype=torch.float64, device=q.device)
        axis[0], axis[-1] = axis[0] / 2, axis[-1] / 2
        mass, where, value = getattr(car, "node_mass", lambda size: None)(s), patch[at], 0.
        x = q[at].double().clamp(0, 1) * (s - 1)
        low = x.long().clamp(max=s - 2)
        for i in (0, 1):
            for j in (0, 1):
                u, v = low[:, 0] + i, low[:, 1] + j
                hat = (1 - (x[:, 0] - u).abs()) * (1 - (x[:, 1] - v).abs())
                size = (axis[u] if mass is None else mass[where, u]) * axis[v] * car.patch_area[where]
                share = torch.where(size > 0, hat / size.clamp_min(1e-300), torch.zeros_like(size))
                value = value + share[:, None] * flux[where, u * s + v].double()
        out.index_add_(0, pixel[at].long(), value * weight[at] / (math.pi * spp))
    return out.view(resolution[1], resolution[0], 3).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", nargs="+", required=True)
    ap.add_argument("--launches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1700000)
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    import scenes
    from relation_train import configuration
    from scene_train import KeptRecords, frame_of
    P, out = scenes.protocol(HERE / a.protocol if not Path(a.protocol).exists() else a.protocol), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    adapter, car, mats, layout, spatial, ops = configuration(P)
    from coflo.training import global_training as GT
    from coflo.training.targets import probe_states
    from coflo.transport.cell_response import CellField
    from coflo.transport.relation_generator import CellGeometry, RelationGenerator
    clock = lambda what: print(f"[{time.time() - t0:7.1f}] {what}", flush=True)
    clock("configuration")
    models, geometry = {}, {}
    for arm in a.arm:
        name, what = arm.split("=", 1)
        if what.startswith("compiled:"):
            _, space, *start = what.split(":")
            models[name] = RelationGenerator(depth=P["depth"], space=int(space), prior="compiled", start=(start or ["s"])[0]).cuda().eval(), {}
        else:
            models[name] = GT.load(what)
    cellular = {n: m for n, (m, _) in models.items() if isinstance(m, RelationGenerator)}
    frame = next((meta["frame"] for n, (_, meta) in models.items() if n not in cellular), None) or frame_of(car)
    relations = {0: (scenes.patch_geometry(P, adapter, car, mats, ops, frame, any(getattr(m, "sight", 0) for m, _ in models.values())), spatial)}
    source = GT.OnlineRecords(lambda index: (adapter, car, mats.group_scale), 1, ops, P["depth"], frame, launches=a.launches, packets=P["packets"],
                              seed=a.seed, relation_rays=P["relation_rays"], layout=lambda carrier: layout, features=mats.features, relations=relations,
                              boundary=(lambda carrier: mats.border) if len(mats.border) else None, population=P["training"].get("population"))
    if a.keep:
        source = KeptRecords(source, a.keep, layout, relations)

    def start_of(m, seed):
        """The state a RelationGenerator starts from, as fluxes per cell."""
        path = Path(a.keep) / f"start_{seed}_{a.launches}_{m.start}_{m.space}_{m.angle}.pt" if a.keep else None
        if path is not None and path.exists():
            return torch.load(path, map_location="cpu")
        GT.clear_for_tracing(ops)
        flux = probe_states(adapter, car, {m.start: CellField(car, m.cells(car))}, P["depth"], P["packets"], a.launches, seed)[m.start].flux().cpu()
        GT.release_device_memory()
        if path is not None:
            torch.save(flux, path)
        return flux

    # both halves are traced first: beside the relations between cells and the summed responses on the device the packets of a large scene do not fit
    records, starts, key = [], [], lambda m: (m.start, m.space, m.angle)
    for h in (0, 1):
        records.append(source.load(0, h).keep_on_host())
        GT.release_device_memory()
        starts.append({k: start_of(m, a.seed + 1000 * (h + 2) + 5) for k, m in {key(m): m for m in cellular.values()}.items()})
        clock(f"half {h}: traced")
    for m in cellular.values():
        if (m.space, m.angle) not in geometry:
            geometry[m.space, m.angle] = CellGeometry.build(adapter, car, ops, spatial, layout, m.cells(car), rays=P["relation_rays"], seed=a.seed + 1)
            geometry[m.space, m.angle].rays = None              # 1.3 GB on BMW27; only a composition reads them again
    clock("relations")
    y, groups = np.stack([r.bins()[0].double().cpu().numpy() for r in records]), np.random.default_rng(0).integers(0, GROUPS, car.NP)
    material = mats.groups.patch_group.cpu().numpy()
    parts = {"surfaces": material >= 0, **({"glass": material < 0} if (material < 0).any() else {})}
    light, states, bright = {n: [] for n in models}, {}, bright_patches(y, parts.values())
    seen, nodes = seen_places(adapter, car), GT.place_nodes(records[0])
    view = lambda flux: place_image(flux, nodes, car, seen, adapter.resolution)
    views = {"traced": view(sum(r.places()[0] for r in records) / 2)}
    for name, (m, _) in models.items():
        with torch.no_grad():
            for h, record in enumerate(records):
                if name in cellular:
                    _, pred = m.outgoing(geometry[m.space, m.angle], starts[h][key(m)].cuda())
                    x = pred.view(car.NP, car.NB, -1, 3).sum(2)
                else:
                    x, places = (torch.cat(v) for v in zip(*(v for _, v in GT.predict_bins(m, record, ops, places=True))))
                    views[name] = views.get(name, 0.) + view(places) / 2
                light[name].append(x.double().cpu().numpy())
        if name not in cellular:
            rows = GT.evaluate_nodes(m, *records, ops, apart=torch.as_tensor(bright))
            states[name] = dict(surfaces=rows, glass=rows.get("boundary"))
        clock(name)
    result = {"nothing predicted": dict(patch=1., bin=1., place=1., nodes=1., flux_ratio=[0., 0., 0.])}
    for name, x in light.items():
        x, rows = np.stack(x), {}
        for part, on in parts.items():
            if part == "glass" and name in cellular:
                continue
            rows[part] = error_row(x, y, on, groups, bright, states.get(name, {}).get(part))
            print_row(name if part == "surfaces" else f"{name}, {part}", rows[part])
        off = np.where(parts["surfaces"], ((x[0] - y[0]).sum(1) * (x[1] - y[1]).sum(1)).sum(1), 0.)
        result[name] = dict(rows["surfaces"], **(dict(boundary=rows["glass"]) if "glass" in rows else {}),
                            groups={int(g): dict(patch=relative_error(x[:, material == g].sum(2), y[:, material == g].sum(2), groups[material == g])[0],
                                                 light=float(x[:, material == g].sum() / max(y[:, material == g].sum(), 1e-300))) for g in np.unique(material)},
                            worst_patches=[dict(patch=int(i), group=int(material[i]), traced=float(y[:, i].sum() / 2), predicted=float(x[:, i].sum() / 2))
                                           for i in np.argsort(-off)[:5]])
    d, r = ((u[:, parts["surfaces"]]).sum(2) for u in (y[:1] - y[1:], y))
    own = math.sqrt(float((d ** 2).sum()) / 4 / max(float((r[0] * r[1]).sum()), 1e-300))
    print(f"noise of the traced light per patch (mean of the halves) {own:.4f}", flush=True)
    np.savez_compressed(out / f"{P['scene']}_training_eval.npz", traced=y.sum(2), patch_area=car.patch_area.cpu().numpy(), patch_group=material,
                        **{f"light_{n}": np.stack(x).sum(2) for n, x in light.items()})
    np.savez_compressed(out / f"{P['scene']}_training_view.npz", surface=np.bincount(seen[0].cpu().numpy(), minlength=adapter.resolution[0] * adapter.resolution[1]).reshape(
        adapter.resolution[::-1]) > 0, **views)
    area, total = car.patch_area.cpu().numpy(), y[:, parts["surfaces"]].sum()
    named = lambda g: ", ".join(dict.fromkeys(v.split("__")[0] for v in mats.groups.info[g]["surfaces"])) if g >= 0 else "glass: " + ", ".join(P["glass"])
    materials = {int(g): dict(name=named(g), patches=int((material == g).sum()),
                              area=float(area[material == g].sum() / area.sum()), light=float(y[:, material == g].sum() / total)) for g in np.unique(material)}
    (out / f"{P['scene']}_training_eval.json").write_text(json.dumps(dict(
        scene=P["scene"], arms=dict(v.split("=", 1) for v in a.arm), launches=a.launches, halves=2, seed=a.seed, patches=car.NP, noise=own, materials=materials,
        rows=result, seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 1e9), indent=1), encoding="utf8")
    clock("OK")


if __name__ == "__main__":
    main()
