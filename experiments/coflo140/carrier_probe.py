"""Build the mesh carrier of a target scene and report its partition, cost and addressing self-check.

  python carrier_probe.py <scene> [--patch-size 0.25] [--back open|two_sided] [--device cpu|cuda] [--out file.json]

The Mitsuba variant is scalar_rgb unless --device cuda is given, so the default run uses no GPU.
"""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def quantiles(x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return {k: float(torch.quantile(x, q)) for k, q in (("min", 0.), ("p01", .01), ("p10", .1), ("median", .5), ("p90", .9), ("p99", .99), ("max", 1.))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--patch-size", type=float, default=0.25)
    ap.add_argument("--back", default="open")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--out")
    args = ap.parse_args()
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb" if args.device == "cuda" else "scalar_rgb")
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.mesh_scene import surface_specs

    t0 = time.time()
    scene = scenes.load(args.scene, mi)
    t_load = time.time() - t0
    t0 = time.time()
    specs, records = surface_specs(scene, mi, args.patch_size, back=args.back, mesh=dict(partition="grid"))
    t_specs = time.time() - t0
    t0 = time.time()
    car = SurfaceCarrier(specs, device=args.device)
    t_build = time.time() - t0
    roles = {}
    for r in records:
        roles.setdefault(r.role, []).append(r.shape_id)
    meshes = [(s.shape_id, car.mesh_chart(s.shape_id).summary()) for s in specs if s.kind == "mesh"]
    pieces = sum(m["pieces"] for _, m in meshes)
    table_bytes = 0
    for s in specs:
        if s.kind == "mesh":
            ch = car.mesh_chart(s.shape_id)
            table_bytes += sum(v.numel() * v.element_size() for v in vars(ch).values() if torch.is_tensor(v))
    per_patch_pieces = torch.cat([car.mesh_chart(s.shape_id).p_cnt.repeat(2 if s.two_sided else 1) for s in specs if s.kind == "mesh"]) if meshes else torch.zeros(1)
    out = dict(scene=args.scene, patch_size=args.patch_size, back=args.back, device=args.device,
               shapes=len(records), surfaces=len(specs), roles={k: len(v) for k, v in roles.items()},
               excluded={k: v for k, v in roles.items() if k != "surface"},
               two_sided_surfaces=int(car.two_sided.sum()), closed_meshes=sum(1 for r in records if r.closed),
               smooth_meshes=sum(1 for r in records if r.smooth and r.role == "surface"),
               bsdfs=sorted({r.bsdf.split(":")[0] for r in records}),
               NP=car.NP, back_patches=int(car.patch_side.sum()), triangles=sum(m["triangles"] for _, m in meshes), pieces=pieces,
               area=float(car.patch_area.sum()), mesh_area=sum(m["mesh_area"] * m["sides"] for _, m in meshes),
               dropped_area=sum(m["dropped_area"] for _, m in meshes),
               patch_area=quantiles(car.patch_area), pieces_per_patch=quantiles(per_patch_pieces.double()),
               below_1pct_cell=float((car.patch_area < 0.01 * args.patch_size ** 2).double().mean()),
               seconds=dict(load=t_load, specs=t_specs, build=t_build), table_bytes=table_bytes,
               max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    # addressing self-check: random addresses -> points -> addresses (point only, and with the triangle index)
    gen = torch.Generator(device=args.device).manual_seed(5)
    n = args.samples
    patch = torch.randint(0, car.NP, (n,), generator=gen, device=args.device)
    bins = torch.randint(0, car.NB, (n,), generator=gen, device=args.device)
    q = torch.rand((n, 4), generator=gen, dtype=torch.float64, device=args.device) * .98 + .01
    t0 = time.time(); p, nrm, w = car.rays(patch, bins, q); t_rays = time.time() - t0
    surface = car.patch_surface[patch]
    t0 = time.time(); a = car.address(surface, p, w); t_point = time.time() - t0
    prim = torch.zeros(n, dtype=torch.long, device=args.device)
    for i, s in enumerate(specs):
        if s.kind == "mesh":
            rows = torch.nonzero(surface == i)[:, 0]
            if len(rows):
                base = car.face_base[car._surface_faces[i][0]]
                prim[rows] = car.mesh_chart(s.shape_id).parent(patch[rows] - base, q[rows, 0], q[rows, 1])
    t0 = time.time(); b = car.address(surface, p, w, prim); t_prim = time.time() - t0
    same_a, same_b = a[0] == patch, b[0] == patch
    out["self_check"] = dict(samples=n, seconds=dict(rays=t_rays, address_point=t_point, address_prim=t_prim),
                             point_patch_match=float(same_a.double().mean()), prim_patch_match=float(same_b.double().mean()),
                             point_q_error=float((a[2] - q)[same_a].abs().max()), prim_q_error=float((b[2] - q)[same_b].abs().max()),
                             bins_match=float((b[1] == bins)[same_b].double().mean()),
                             fallbacks=sum(car.mesh_chart(s.shape_id).fallbacks for s in specs if s.kind == "mesh"))
    out["largest_surfaces"] = sorted(((int((car.patch_surface == i).sum()), s.shape_id, s.kind, bool(s.two_sided)) for i, s in enumerate(specs)), reverse=True)[:12]
    text = json.dumps(out, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
