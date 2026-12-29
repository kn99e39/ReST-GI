"""partition.py SCENE OUT.npz NAME;NAME.. [WIDTH HEIGHT]: the patches of a scene as its camera sees them, at rest and at the named tests of moves.json: of every pixel (its middle) the patch that is met first
("<name>|patch", -1 where there is none), how much its surface is turned towards the camera ("<name>|facing", 0 .. 1), and which patches move. And whether the partition is the same after the move: the
patches belong to the surfaces and are carried along, so their number and areas must not change, and a point of a moved surface must have the patch that it had."""

from fast import *                                                      # noqa: F403  (first)

import drjit as dr

from coflo.physical.interop import index_torch, to_torch3
from coflo.physical.tracing import facing, sided


@torch.no_grad()
def seen(scene, W, H):
    ad, car = scene.adapter, scene.carrier
    n = dr.arange(mi.UInt32, W * H)
    uv = mi.Point2f((mi.Float(n % W) + .5) / W, (mi.Float(n // W) + .5) / H)
    ray, _ = ad.sensor.sample_ray(0., .5, uv, mi.Point2f(.5))
    si = ad.scene.ray_intersect(mi.Ray3f(ray))
    index = ad.shape_index(si)
    if sided(ad):
        si = facing(ad, si, index, ray.d)
    surface, point, normal, d, prim = index_torch(index), to_torch3(si.p), to_torch3(si.n), to_torch3(ray.d), index_torch(si.prim_index)
    on = torch.nonzero(si.is_valid().torch().bool() & (surface < len(car.specs)))[:, 0]
    patch, face = torch.full((W * H,), -1, dtype=torch.int32, device="cuda"), torch.zeros(W * H, device="cuda")
    for k in on.split(1 << 20):
        patch[k] = car.address(surface[k], point[k], -d[k], prim[k])[0].int()
        face[k] = (normal[k] * d[k]).sum(1).abs().clamp(0, 1).float()
    return patch.view(H, W).cpu().numpy(), face.view(H, W).cpu().numpy().astype(np.float16)


@torch.no_grad()
def carried(scene, moves, on):
    """(patches, largest change of a patch's area, the largest distance of a point from where the motion takes it, the share of points on the moved patches whose address is the patch they had at rest): points are taken at rest, carried along with their surface, and asked again."""
    car = scene.carrier
    patches = torch.nonzero(on)[:, 0].repeat_interleave(16)
    gen = torch.Generator(device="cuda").manual_seed(1)
    q = .02 + .96 * torch.rand((len(patches), 4), generator=gen, dtype=torch.float64, device="cuda")
    q = car.uniform_q(patches, q) if hasattr(car, "uniform_q") else q
    zero = torch.zeros_like(patches)
    scene.place({})
    area, (at_rest, up, _) = car.patch_area.clone(), car.rays(patches, zero, q)
    before = car.address(car.patch_surface[patches], at_rest, up)[0]     # (a few points of folded shells have another patch than the one they were drawn on, at rest already)
    scene.place(moves)
    now, normal, _ = car.rays(patches, zero, q)
    M = torch.eye(4, dtype=torch.float64, device="cuda").repeat(len(scene.names), 1, 1)
    for name, m in scene.poses(moves).items():
        M[scene.names.index(name)] = torch.as_tensor(m, device="cuda")
    m = M[car.patch_surface[patches]]
    there = torch.einsum("nij,nj->ni", m[:, :3, :3], at_rest) + m[:, :3, 3]
    again = car.address(car.patch_surface[patches], there, normal)[0]
    return int(car.NP), float((car.patch_area / area - 1).abs().max()), float((now - there).norm(dim=1).max()), float((again == before).double().mean())


def main():
    name, out, tests = sys.argv[1], Path(sys.argv[2]), [n for n in sys.argv[3].split(";") if n]
    W, H = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (2560, 1440)
    scene = Scene(name)
    keep, told = dict(surface=scene.carrier.patch_surface.cpu().numpy(), area=scene.carrier.patch_area.cpu().numpy(), names=np.array(scene.names)), {}
    for n in ["rest", *tests]:
        moves, on = scene.test(n)
        if moves:
            P, area, far, same = carried(scene, moves, on)
            told[n] = dict(patches=P, moved=int(on.sum()), largest_change_of_an_area=area, largest_distance_from_the_carried_point=far, points_with_the_patch_they_had=same)
            say(n, told[n])
        else:
            scene.place({})
        keep[f"{n}|patch"], keep[f"{n}|facing"] = seen(scene, W, H)
        keep[f"{n}|moved"] = on.cpu().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **keep)
    out.with_suffix(".json").write_text(json.dumps(told, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
    print("OK", flush=True)
    os._exit(0)
