"""Mesh carrier on a target scene, checked against the scene's own ray hits (GPU).

  python carrier_check.py <scene> [--patch-size 0.25] [--surface-budget N] [--back open|two_sided] [--packets N]
                          [--tag text] [--out dir]

Light packets and camera rays are intersected with the unchanged scene. Every hit on a carrier surface is addressed
(surface, point, direction, triangle index) -> (patch, bin, q) and mapped back by the carrier; the report holds
  * the distance between the hit point and the point the address maps back to, and the angle between directions;
  * the angle between the carrier's local normal and the scene's shading normal at the hit;
  * what fraction of the arriving flux has no address, by cause (one-sided back side, closed two-sided back side);
  * the time per million addresses (with the triangle index, and by point only) and per million mapped-back rays;
  * where the arriving light flux of each order and the camera's first hits land, by the role of the shape (carrier
    surface, emitter, transmissive shape, unsupported shape, nothing): what the carrier does not represent;
  * images: the patch map and the in-patch coordinates seen by the scene camera.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))


def quantiles(x):
    x = x.double()
    if not len(x):
        return {}
    if len(x) > 4_000_000:
        x = x[torch.randint(0, len(x), (4_000_000,), device=x.device)]
    return {k: float(torch.quantile(x, q)) for k, q in (("median", .5), ("p90", .9), ("p99", .99), ("p999", .999), ("max", 1.))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--patch-size", type=float, default=0.25)
    ap.add_argument("--back", default="open")
    ap.add_argument("--packets", type=int, default=2_000_000)
    ap.add_argument("--orders", type=int, default=4)
    ap.add_argument("--surface-budget", type=int, default=None, help="largest number of patches per surface by area")
    ap.add_argument("--tag", default="", help="appended to the scene name in the output file names")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import drjit as dr
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import scenes
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.interop import bool_torch, index_torch, to_torch3, to_torch_rgb
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.physical.tracing import facing, trace_light

    out_dir = Path(args.out) if args.out else None
    scene = scenes.load(args.scene, mi)
    adapter = MeshSceneAdapter(scene, args.patch_size, back=args.back, budget=args.surface_budget, mesh=dict(partition="grid"))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    car = SurfaceCarrier(adapter.specs, device="cuda")
    build = time.time() - t0
    two = car.two_sided
    report = dict(scene=args.scene, patch_size=args.patch_size, back=args.back, surface_budget=args.surface_budget,
                  surface_sizes=adapter.sizes, NP=car.NP, surfaces=len(adapter.specs),
                  shapes_by_role={r: sum(1 for x in adapter.records if x.role == r) for r in sorted({x.role for x in adapter.records})},
                  resolution=list(adapter.resolution), build_seconds=build, carrier_bytes=torch.cuda.memory_allocated())
    spec_two_sided_bsdf = torch.tensor([r.two_sided for r in adapter.records if r.role == "surface"], device="cuda")

    def check(surface, point, toward, prim, flux, front, tag):
        """Address the front (scattering) hits and map them back."""
        sel = front
        s, p, w, pr = surface[sel], point[sel], toward[sel], prim[sel]
        torch.cuda.synchronize(); t = time.time()
        patch, bins, q, cos = car.address(s, p, w, pr)
        torch.cuda.synchronize(); t_prim = time.time() - t
        t = time.time()
        p2, n2, w2 = car.rays(patch, bins, q)
        torch.cuda.synchronize(); t_rays = time.time() - t
        m = min(len(s), 200_000)
        t = time.time()
        patch_p = car.address(s[:m], p[:m], w[:m])[0]
        torch.cuda.synchronize(); t_point = time.time() - t
        total = flux.sum()
        lost = ~front
        closed_back = lost & spec_two_sided_bsdf[surface]      # two-sided material, no back-side patches
        angle = torch.rad2deg(torch.acos((w * w2).sum(-1).clamp(-1, 1)))
        return {tag: dict(hits=int(len(surface)), addressed=int(sel.sum()),
                          flux_without_address=float(flux[lost].sum() / total) if len(flux) else 0.,
                          flux_closed_two_sided_back=float(flux[closed_back].sum() / total) if len(flux) else 0.,
                          point_distance=quantiles(torch.linalg.norm(p - p2, dim=-1)), direction_angle_deg=quantiles(angle),
                          cos_min=float(cos.min()) if len(cos) else None,
                          point_only_patch_match=float((patch_p == patch[:m]).double().mean()) if m else None,
                          seconds_per_million=dict(address_prim=t_prim / max(len(s), 1) * 1e6, rays=t_rays / max(len(s), 1) * 1e6,
                                                   address_point=t_point / max(m, 1) * 1e6))}, (patch, q, n2)

    # ---- role of the shape under every hit (registry id of a shape -> role), as the adapter maps shapes to specs
    ROLES = ("surface", "emitter", "transmissive", "unsupported")
    role_of = {x.shape_id: ROLES.index(x.role) for x in adapter.records}
    ids = [(int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(shape))[0]), role_of[shape.id()]) for shape in scene.shapes()]
    role_table = torch.full((max(i for i, _ in ids) + 1,), len(ROLES), dtype=torch.long, device="cuda")
    for registry, role in ids:
        role_table[registry] = role

    def shares(si, weight):
        """Fraction of the weight on each role ('nothing' = no hit)."""
        hit = bool_torch(si.is_valid())
        registry = index_torch(dr.reinterpret_array_v(mi.UInt32, si.shape)).long().clamp(0, len(role_table) - 1)
        role = torch.where(hit, role_table[registry], torch.full_like(registry, len(ROLES)))
        total = weight.sum().clamp_min(1e-300)
        return {name: float(weight[role == k].sum() / total) for k, name in enumerate(ROLES + ("nothing",))}

    roles = {}
    # ---- light side: every order of a physical light trace
    light = {}

    def on_hit(order, si, index, packets, valid):
        flux = to_torch_rgb(packets.flux).sum(-1).double()
        roles[f"e{order}"] = dict(shares(si, flux), flux=float(flux.sum()))

    def on_incidence(order, inc):
        if not len(inc):
            return
        rep, _ = check(inc.surface, inc.point, inc.toward, inc.prim, inc.flux.sum(-1), inc.front, f"e{order}")
        light.update(rep)

    launched = trace_light(adapter, args.packets, args.orders, 1401, on_incidence=on_incidence, on_hit=on_hit)
    for row in roles.values():
        row["flux_of_launched"] = row.pop("flux") / float(launched.sum())
    report["light"] = light
    # ---- camera side: first hits, with the scene's shading normal
    ray, pixel = adapter.rays(1402, 1)
    si = scene.ray_intersect(ray)
    index = adapter.shape_index(si)
    roles["camera"] = shares(si, torch.ones(dr.width(ray.d.x), dtype=torch.float64, device="cuda"))
    report["landing_by_role"] = roles
    facing(adapter, si, index, ray.d)
    ok = si.is_valid() & (index < len(adapter.specs))
    keep = bool_torch(ok)
    surface, point = index_torch(index)[keep], to_torch3(si.p)[keep]
    toward, prim = -to_torch3(ray.d)[keep], index_torch(si.prim_index)[keep]
    front = bool_torch(si.wi.z > 1e-6)[keep]
    shading = to_torch3(si.sh_frame.n)[keep]
    rep, (patch, q, normal) = check(surface, point, toward, prim, torch.ones(len(surface), dtype=torch.float64, device="cuda"), front, "camera")
    rep["camera"]["normal_angle_deg"] = quantiles(torch.rad2deg(torch.acos((normal * shading[front]).sum(-1).clamp(-1, 1))))
    report.update(rep)
    report["peak_torch_bytes"] = torch.cuda.max_memory_allocated()
    report["mesh_fallbacks"] = sum(car.mesh_chart(s.shape_id).fallbacks for s in adapter.specs if s.kind == "mesh")
    text = json.dumps(report, indent=1)
    print(text)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{args.scene}{args.tag}_check.json").write_text(text)
        width, height = adapter.resolution
        pix = index_torch(pixel)[keep][front]
        image = torch.zeros(width * height, 3, dtype=torch.float64, device="cuda")
        colour = torch.rand((car.NP, 3), generator=torch.Generator().manual_seed(1)).double().cuda() * .8 + .1
        image[pix] = colour[patch]
        chart = torch.zeros(width * height, 3, dtype=torch.float64, device="cuda")
        chart[pix] = torch.stack((q[:, 0], q[:, 1], car.patch_side[patch].double() * .6), -1)
        np.savez_compressed(out_dir / f"{args.scene}{args.tag}_maps.npz", patch=image.view(height, width, 3).cpu().numpy().astype(np.float32),
                            chart=chart.view(height, width, 3).cpu().numpy().astype(np.float32))
        try:
            from PIL import Image
            for name, im in (("patch_map", image), ("chart_uv", chart)):
                arr = (im.view(height, width, 3).clamp(0, 1) * 255).round().byte().cpu().numpy()
                Image.fromarray(arr).save(out_dir / f"{args.scene}{args.tag}_{name}.png")
        except ImportError:
            pass


if __name__ == "__main__":
    main()
