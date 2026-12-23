"""Development probe (not a confirmatory run): groups, layout rule, state sizes, step times and peak memory of the
state build on a mesh scene, with a coarse flux check against physical light-traced states.

    python state_probe.py lr3 --out DIR [--launches 2] [--arm family|oracle] [--patch-size 0.25]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch-size", type=float, default=0.25)
    ap.add_argument("--back", default="open")
    ap.add_argument("--arm", default="family")
    ap.add_argument("--launches", type=int, default=2)
    ap.add_argument("--packets", type=int, default=1 << 22)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--spatial-per-node", type=int, default=64)
    ap.add_argument("--tolerance", type=float, default=None, help="development: override the rule's tolerance (0 = reference angular nodes)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--storage", default=None, choices=(None, "host"))
    ap.add_argument("--surface-budget", type=int, default=None, help="largest number of patches per surface by area")
    ap.add_argument("--layout-only", action="store_true", help="stop after the layout: patches, lattice classes, state bytes")
    a = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import materials as M
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.training.targets import probe_states
    from coflo.transport.compose import _couple, _respond, _source
    from coflo.transport.operator import LayoutSpatial

    rule = json.loads((HERE / "protocol_retention.json").read_text(encoding="utf8"))["layout_rule"]
    if a.tolerance is not None:
        rule = dict(rule, tolerance=a.tolerance)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report, clock = dict(scene=a.scene, args=vars(a)), {}

    def timed(name, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        value = fn()
        torch.cuda.synchronize()
        clock[name] = dict(seconds=time.time() - t, peak_torch_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                           held_torch_gb=torch.cuda.memory_allocated() / 2 ** 30)
        print(name, json.dumps(clock[name]), flush=True)
        return value

    scene = scenes.load(a.scene, mi)
    adapter = MeshSceneAdapter(scene, a.patch_size, back=a.back, budget=a.surface_budget)
    car = timed("carrier", lambda: SurfaceCarrier(adapter.specs, device="cuda"))
    report.update(patches=car.NP, surfaces=len(adapter.specs))
    mats = M.SceneMaterials(adapter, car, rule, arm=a.arm, compilers=M.load_compilers() if a.arm == "family" else None)
    layout, features, table = timed("layout_rule", lambda: mats.decide_layout(a.patch_size))
    layout.storage = a.storage
    report["groups"] = mats.describe()
    report["layout"] = layout.describe()
    print(json.dumps(report["layout"], indent=1), flush=True)
    if a.layout_only:
        report["clock"] = clock
        (out / f"{a.scene}_{a.arm}{a.tag}_layout_probe.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf8")
        return
    spatial = timed("spatial_weights", lambda: LayoutSpatial(layout, mats.group_scale, per_node=a.spatial_per_node, seed=11))
    report["texture_lookups_off_surface"] = mats.groups.missed
    ops = timed("operators", lambda: mats.operators(layout, spatial, rule["per_node"], 23, host=a.storage == "host"))
    report["operator_bytes"] = sum(K.numel() * 4 for K in ops.values())
    report["operator_count"] = len(ops)
    report["spatial_bytes"] = sum(W.numel() * 4 for _, _, W, _, _ in spatial.blocks)
    s = timed("source", lambda: _source(adapter, car, a.packets, a.launches, 101, None, layout))
    q = timed("response_q", lambda: _respond(s, ops, spatial, None, adapter, a.launches, a.packets, 102, layout))
    totals = dict(source=s.total().tolist(), q=q.total().tolist())
    del s
    e1 = timed("couple_E1", lambda: _couple(adapter, car, q, a.launches, a.packets, 103, None, layout=layout))
    totals["E1"] = e1.total().tolist()
    single = timed("response_single", lambda: _respond(e1, ops, spatial, None, adapter, a.launches, a.packets, 104, layout))
    totals["single"] = single.total().tolist()
    del e1
    phys = timed("physical_states", lambda: probe_states(adapter, car, {"s": layout.incident_field(), "q": layout.outgoing_field(),
                                                                         "Y2": layout.outgoing_field()}, a.depth, a.packets, a.launches, 105))
    totals.update(phys_source=phys["s"].total().tolist(), phys_q=phys["q"].total().tolist(), phys_Y2=phys["Y2"].total().tolist())

    def patch_flux(f):
        v = torch.zeros(car.NP, dtype=torch.float64, device="cuda")
        for part in f.parts:
            v[part.patches] = part.values.view(part.count, -1).sum(1).double()
        return v

    rel = lambda x, y: float(torch.linalg.norm(patch_flux(x) - patch_flux(y)) / torch.linalg.norm(patch_flux(y)))
    report["patch_flux_relative_l2"] = dict(q=rel(q, phys["q"]), single=rel(single, phys["Y2"]))
    report["totals"] = totals
    report["clock"] = clock
    report["state_bytes"] = dict(incident=layout.nbytes()[0], outgoing=layout.nbytes()[1])
    (out / f"{a.scene}_{a.arm}{a.tag}_state_probe.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("patches", "state_bytes", "operator_bytes", "operator_count", "spatial_bytes",
                                             "patch_flux_relative_l2", "totals", "texture_lookups_off_surface")}, indent=1))


if __name__ == "__main__":
    main()
