"""The glass objects of a scene protocol (its entry "glass", scenes.adapter): their learned boundary response and their operators.

    python glass.py boundary PROTOCOL                  fits one network per (index, roughness) among the objects
    python glass.py check PROTOCOL [--packets N]       one response of every object, learned against physical, on the same light

The boundary response is the WL130B network of the package (coflo.materials.dielectric.LearnK), fitted to the interface alone
(coflo.materials.boundary_training): it knows no scene and no shape. The excursion through the object composes it with the exact flights
between the boundary's points (coflo.transport.dielectric.propagate_atoms), and light enters and leaves as rays (coflo.transport.domain).

check: the light that reaches the objects directly and after one scattering is traced once and answered by three arms, each with two random
streams: "walk", the scene's own BSDF at every interface event (what the targets and the camera use); "physical", the composition with the
exact interface response; "learned", the composition with the network. Rows compare what the exits bring to the next surfaces: relative L2 of the
flux per patch and per place (5 x 5 parts of a patch), the ratio of the flux, and the share of the light that turns back at the first event.
"walk: noise" is the same arm with its other stream.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def network_file(P, ior, alpha):
    return ROOT / P["out"] / f"glass_boundary_{ior:g}_{alpha:g}.pt"


def fit_boundary(P):
    from coflo.materials.boundary_training import train_boundary
    for ior, alpha in sorted({(d["ior"], d.get("alpha", 0.)) for d in P["glass"].values()}):
        path = network_file(P, ior, alpha)
        if path.exists():
            continue
        net, info = train_boundary(alpha > 0, device="cuda", ior=ior, roughness=alpha, log=lambda s: print(s, flush=True), **P["glass_boundary"])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), path)
        path.with_suffix(".json").write_text(json.dumps(dict(info, ior=ior, alpha=alpha, settings=P["glass_boundary"]), default=str), encoding="utf8")


def operators(P, adapter, car, arm="learned"):
    """[DielectricOperator] of the scene's glass objects; arm "physical": with the exact interface response in the place of the network."""
    from coflo.geometry.convex import Rigid
    from coflo.materials.dielectric import LearnK, PhysK, load_boundary_net
    from coflo.transport.domain import DielectricOperator
    out, names = [], [s.shape_id for s in adapter.specs]
    for d in getattr(adapter, "dielectrics", None) or []:
        domain, alpha = adapter.domain(d["shape_id"]), d.get("alpha", 0.)
        response = PhysK(domain) if arm == "physical" else LearnK(domain, load_boundary_net(network_file(P, d["ior"], alpha), rough=alpha > 0, device="cuda"))
        out.append(DielectricOperator(car, names.index(d["shape_id"]), domain, Rigid(device="cuda"), response, max_internal_hits=d.get("max_internal", 32),
                                      state_atoms=P.get("glass_atoms", 1 << 20), roulette=P.get("glass_roulette", .1)))
    return out


def check(P, packets, seed=140650):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.emission import Packets
    from coflo.physical.interop import release_device_memory, rng, to_dr3, to_torch3, to_torch_rgb
    from coflo.physical.tracing import depart, dielectric_walk, incidence, intersect, trace_light
    from coflo.transport.coupling import BoundaryRays
    adapter = scenes.adapter(P, mi)
    car = scenes.kept_carrier(P, adapter, lambda: SurfaceCarrier(adapter.specs, device="cuda"))
    arms = {arm: operators(P, adapter, car, arm) for arm in ("physical", "learned")}
    specs = [d.spec for d in arms["learned"]]
    light = {k: BoundaryRays(specs) for k in (1, 2)}
    for k in range(4):
        trace_light(adapter, packets, 2, seed + k, lambda order, inc: light[order].add(inc), None)
    release_device_memory()
    print("patches", car.NP, "of glass", int(sum(len(d.patches) for d in arms["learned"])), flush=True)

    def landing(point, direction, flux):
        """Flux per patch and per place (5 x 5) that rays leaving a boundary bring to the next surfaces."""
        patch_flux, place = torch.zeros(car.NP, 3, dtype=torch.float64, device="cuda"), torch.zeros(car.NP * 25, 3, dtype=torch.float64, device="cuda")
        for c in range(0, len(point), 1 << 20):
            pk = depart(point[c:c + (1 << 20)], direction[c:c + (1 << 20)], flux[c:c + (1 << 20)])
            si, index, valid = intersect(adapter, pk)
            inc = incidence(si, index, pk, valid)
            on = inc.front
            p, _, q, _ = car.address(inc.surface[on], inc.point[on], inc.toward[on], inc.prim[on])
            cell = (q[:, :2] * 5).long().clamp(0, 4)
            patch_flux.index_add_(0, p, inc.flux[on].double())
            place.index_add_(0, p * 25 + cell[:, 0] * 5 + cell[:, 1], inc.flux[on].double())
        return patch_flux, place

    def walk(point, travel, flux, stream):
        """The excursion with the scene's own BSDF."""
        out = []
        for c in range(0, len(point), 1 << 20):
            o, d, f = (x[c:c + (1 << 20)] for x in (point, travel, flux))
            pk = Packets(to_dr3(o - d * 1e-4, mi.Point3f), to_dr3(d), to_dr3(f, mi.Color3f))
            si, index, valid = intersect(adapter, pk)
            p, w, b, ok = dielectric_walk(adapter, si, pk.direction, rng(len(o), stream + c), valid, index=index)
            keep = ok.torch().bool()
            out.append((to_torch3(p)[keep], to_torch3(w)[keep], (f.double() * to_torch_rgb(b))[keep]))
        return [torch.cat(x) for x in zip(*out)]

    def composed(op, point, travel, flux, stream):
        out = []

        def on_exit(batch):
            keep = batch.atoms.flux.max(1).values > 0
            out.append((batch.atoms.position[keep], batch.atoms.direction[keep], batch.atoms.flux[keep]))

        op._propagate(point, travel, flux, torch.Generator(device="cuda").manual_seed(stream), on_exit)
        return [torch.cat(x) for x in zip(*out)]

    rows = {}
    for order, captured in light.items():
        for k, op in enumerate(arms["learned"]):
            captured.launches = 1
            rays = captured.get(op.spec)
            if rays is None:
                continue
            point, travel, flux = rays
            got, seconds = {}, {}
            for arm in ("walk", "physical", "learned"):
                for stream in (1, 2):
                    t = time.time()
                    e = walk(point, travel, flux, 1000 * stream) if arm == "walk" else composed(arms[arm][k], point, travel, flux, 1000 * stream + 7)
                    torch.cuda.synchronize()
                    seconds[arm] = time.time() - t
                    got[arm, stream] = (*landing(*e), e[2].sum(0), len(e[0]))
                    release_device_memory()
            name = f"{adapter.specs[op.spec].shape_id}, light of order {order}"
            for label, x, y in (("walk: noise", ("walk", 1), ("walk", 2)), ("physical composition", ("physical", 1), ("walk", 2)), ("learned", ("learned", 1), ("walk", 2)),
                                ("learned, other streams", ("learned", 2), ("walk", 1)), ("learned against physical composition", ("learned", 1), ("physical", 2))):
                r = dict(patch=float((got[x][0] - got[y][0]).norm() / got[y][0].norm()), place=float((got[x][1] - got[y][1]).norm() / got[y][1].norm()),
                         flux=(got[x][2] / got[y][2]).tolist(), landed=(got[x][0].sum(0) / got[y][0].sum(0)).tolist(), exits=got[x][3], seconds=seconds[x[0]])
                rows[f"{name}: {label}"] = r
                print(f"{name}, {len(point)} rays: {label:38s} patch {r['patch']:.4f} place {r['place']:.4f} flux {[round(v, 4) for v in r['flux']]} "
                      f"landed {[round(v, 4) for v in r['landed']]} exits {r['exits']} {r['seconds']:.1f} s", flush=True)
            out = got["walk", 1][2] + got["walk", 2][2]
            print(f"{name}: light out over light in {(out / 2 / flux.double().sum(0)).tolist()}", flush=True)
    (ROOT / P["out"] / "glass_check.json").write_text(json.dumps(rows, indent=1), encoding="utf8")


def main():
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("boundary", "check"))
    ap.add_argument("protocol")
    ap.add_argument("--packets", type=int, default=1 << 22)
    a = ap.parse_args()
    import scenes
    P = scenes.protocol(a.protocol if Path(a.protocol).exists() else HERE / a.protocol)
    fit_boundary(P) if a.command == "boundary" else check(P, a.packets)
    print("OK", flush=True)
    os._exit(0)                 # Dr.Jit's shutdown can fault after the results are written


if __name__ == "__main__":
    main()
