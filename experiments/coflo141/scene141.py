"""WL141 transport fixture: a closed diffuse room with an area light, one smooth object and one creased object.

The objects are authored in their own frames and placed by rigid poses, so the same physical scene can be carried in
three ways: analytic primitives (sphere, box), the imported mesh carrier, and the candidate mesh carrier. Walls are
rectangles in every arm. An independent reference is Mitsuba's own path integrator, split by transport order.

Import after ``mi.set_variant("cuda_ad_rgb")``.
"""
import math
import os
import tempfile
import time
from dataclasses import replace

import drjit as dr
import mitsuba as mi
import numpy as np
import torch

from coflo.geometry.mesh import MeshData
from coflo.geometry.surfaces import SurfaceCarrier, SurfaceSpec
from coflo.physical.mesh_scene import MeshSceneAdapter
from coflo.rendering.transport_camera import TransportCamera
from coflo.transport.compose import coflo_response, explicit_orders
from coflo.transport.field import FunctionalField
from coflo.transport.operator import AngularCompiler, SpatialWeights
from coflo.transport.readout import assemble_values

from fixtures141 import icosphere, rotation

IMPORTED = dict(chart="area", frame="reference", sweep="class")
CANDIDATE = dict(chart="linear", frame="object", sweep="tilt")
ROOM = (1.5, 1.5, 2.4)                       # half width x, half depth y, height z
ALBEDO = dict(floor=(.7, .7, .7), ceiling=(.7, .7, .7), back=(.7, .7, .7), front=(.7, .7, .7), left=(.6, .15, .12),
              right=(.15, .5, .15), sphere=(.75, .75, .75), cube=(.7, .6, .3), cushion=(.75, .75, .75))
RADIUS, CUBE = 0.5, 0.35                     # sphere radius, cube half edge
WALL_PATCH = 0.5


def rect(c, a, b):
    """to_world of Mitsuba's [-1, 1]^2 rectangle (normal a x b) spanning c +- a +- b."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    n = np.cross(a, b)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = a, b, n / np.linalg.norm(n), c
    return m


def pose(R, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, t
    return m


POSES = {                                    # name -> {object: rest-to-world pose}
    "rest": dict(sphere=pose(rotation((1, 2, 3), 0.6), (-0.6, 0.25, 0.62)),
                 cube=pose(rotation((0, 0, 1), 0.5), (0.75, -0.15, CUBE + 0.01))),
    "edit": dict(sphere=pose(rotation((2, -1, 1), 1.9), (-0.35, -0.2, 0.9)),
                 cube=pose(rotation((0, 0, 1), -0.9) @ rotation((1, 0, 0), 0.35), (0.7, 0.45, CUBE + 0.18))),
}


def cube_mesh(half):
    V = np.array([(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)], np.float64)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return V, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], np.int64), None


def objects(level=4):
    """{name: (V, F, N)} in the object frames."""
    return dict(sphere=icosphere(level, RADIUS), cube=cube_mesh(CUBE))


def _ply(path, V, F, N):
    """Binary little-endian PLY with float32 positions (and normals) and uint32 triangle indices."""
    cols = [V.astype("<f4")] + ([] if N is None else [N.astype("<f4")])
    names = ["x", "y", "z"] + ([] if N is None else ["nx", "ny", "nz"])
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(V)}"] + [f"property float {n}" for n in names] \
        + [f"element face {len(F)}", "property list uchar int vertex_indices", "end_header"]
    faces = np.empty(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
    faces["n"], faces["i"] = 3, F
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(np.ascontiguousarray(np.concatenate(cols, 1)).tobytes())
        f.write(faces.tobytes())


def scene_dict(arm_kind, poses, meshes, resolution=256, light=15.0, folder=None):
    """arm_kind: 'primitive' (analytic sphere and cube) or 'mesh' (triangle meshes, vertices baked into the world).
    Every wall faces the inside of the room (rect: normal a x b)."""
    hx, hy, hz = ROOM
    walls = dict(floor=rect([0, 0, 0], [hx, 0, 0], [0, hy, 0]), ceiling=rect([0, 0, hz], [0, hy, 0], [hx, 0, 0]),
                 left=rect([-hx, 0, hz / 2], [0, hy, 0], [0, 0, hz / 2]), right=rect([hx, 0, hz / 2], [0, 0, hz / 2], [0, hy, 0]),
                 back=rect([0, hy, hz / 2], [hx, 0, 0], [0, 0, hz / 2]), front=rect([0, -hy, hz / 2], [0, 0, hz / 2], [hx, 0, 0]))
    bsdf = lambda k: dict(type="diffuse", reflectance=dict(type="rgb", value=list(ALBEDO[k])))
    d = {"type": "scene"}
    for k, m in walls.items():
        d[k] = dict(type="rectangle", id=k, to_world=mi.ScalarTransform4f(m.tolist()), bsdf=bsdf(k))
    d["light"] = dict(type="rectangle", id="light", to_world=mi.ScalarTransform4f(rect([0, 0, hz - 0.02], [0, .3, 0], [.3, 0, 0]).tolist()),
                      bsdf=dict(type="diffuse", reflectance=dict(type="rgb", value=[0, 0, 0])),
                      emitter=dict(type="area", radiance=dict(type="rgb", value=[light] * 3)))
    for k, (V, F, N) in meshes.items():
        m = poses[k]
        if arm_kind == "primitive":
            scale = np.diag([RADIUS] * 3 + [1.0]) if k == "sphere" else np.diag([CUBE] * 3 + [1.0])
            d[k] = dict(type="sphere" if k == "sphere" else "cube", id=k, to_world=mi.ScalarTransform4f((m @ scale).tolist()), bsdf=bsdf(k))
        else:
            path = os.path.join(folder, f"{k}.ply")
            _ply(path, V @ m[:3, :3].T + m[:3, 3], F, None if N is None else N @ m[:3, :3].T)
            d[k] = dict(type="ply", id=k, filename=path, face_normals=N is None, bsdf=bsdf(k))
    d["sensor"] = dict(type="perspective", fov=52, to_world=mi.ScalarTransform4f.look_at(origin=[0.15, -1.42, 1.25], target=[0.05, 0.3, 0.62], up=[0, 0, 1]),
                       film=dict(type="hdrfilm", width=resolution, height=resolution, rfilter=dict(type="box")))
    return d


class Fixture:
    """One arm of the fixture at one pose: scene, adapter, carrier and the physical operators."""

    def __init__(self, arm, pose_name="rest", *, sizes=None, level=4, resolution=256, options=None, meshes=None,
                 poses=None, carry=None):
        """arm: 'primitive', 'imported' or 'candidate' ('mesh' with explicit ``options``).

        meshes, poses: other objects ({name: (V, F, N)} in object frames and {pose name: {name: pose}}).
        carry: name of the pose the mesh carrier is constructed at; the carrier object is then moved to ``pose_name``
        by ``set_pose`` (kept, not rebuilt). Default: constructed at ``pose_name``."""
        self.arm, self.pose_name = arm, pose_name
        self.meshes = objects(level) if meshes is None else meshes
        poses = POSES if poses is None else poses
        self.poses = poses[pose_name]
        built = poses[carry or pose_name]
        self._tmp = tempfile.TemporaryDirectory()
        kind = "primitive" if arm == "primitive" else "mesh"
        self.scene = mi.load_dict(scene_dict(kind, self.poses, self.meshes, resolution, folder=self._tmp.name))
        sizes = dict(sizes or {})
        self.adapter = MeshSceneAdapter(self.scene, WALL_PATCH, sizes=sizes)
        if kind == "mesh":
            options = options or (IMPORTED if arm == "imported" else CANDIDATE)
            specs = []
            for spec in self.adapter.specs:
                if spec.shape_id in self.meshes:
                    V, F, N = self.meshes[spec.shape_id]
                    spec = SurfaceSpec(spec.shape_id, "mesh", tuple(built[spec.shape_id].reshape(-1).tolist()),
                                       spec.patch_size, MeshData(V, F, N), **options)
                specs.append(spec)
            self.adapter.specs = specs
        else:       # Mitsuba's cube is a mesh to the adapter: carry it as the analytic box, like the analytic sphere
            self.adapter.specs = [SurfaceSpec(s.shape_id, "box", tuple((self.poses["cube"] @ np.diag([CUBE] * 3 + [1.0])).reshape(-1).tolist()),
                                              s.patch_size) if s.shape_id == "cube" else s for s in self.adapter.specs]
        self.carrier = SurfaceCarrier(self.adapter.specs, device="cuda")
        self.built_identity = getattr(self.carrier, "identity", None)     # absent before WL141 (E6 base revision)
        self.built_patches = int(self.carrier.NP)

    def move(self):
        """Apply the rigid edit from the construction pose to the pose of the scene; returns the seconds it took."""
        t0 = time.perf_counter()
        for name in self.meshes:
            self.carrier.set_pose(name, self.poses[name])
        return time.perf_counter() - t0

    def finish(self):
        albedo = torch.tensor([ALBEDO[s.shape_id] for s in self.adapter.specs], dtype=torch.float64, device="cuda")
        car = self.carrier

        def group_scale(patch, q):
            return torch.zeros(len(patch), dtype=torch.long, device="cuda"), albedo[car.patch_surface[patch]]
        self.group_scale = group_scale

    def operators(self, seed=1):
        self.finish()
        self.ops = {0: AngularCompiler(4, 16, 7, 11).compile([lambert], 512, seed=seed)}
        self.spatial = SpatialWeights(self.carrier, 7, 5, self.group_scale, per_node=16, seed=seed + 1)
        return self.ops, self.spatial

    def patches(self, name):
        return torch.nonzero(self.carrier.patch_surface == self.carrier.index[name])[:, 0]


def lambert(wi):
    n = len(wi)
    u = torch.rand(n, 2, dtype=torch.float64, device="cuda")
    r, ph = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    wo = torch.stack((r * torch.cos(ph), r * torch.sin(ph), torch.sqrt(1 - u[:, 0])), -1)
    return wo, torch.ones((n, 3), dtype=torch.float64, device="cuda"), torch.ones(n, dtype=torch.bool, device="cuda")


def remaining_state(fx, depth, *, launches, packets, seed):
    """R = b_2 + ... + b_(depth - 1) on the host (float32 moments): the state the camera's H buffer reads for the
    orders 3 .. depth, built with the physical (compiled Lambert) operators only. Returns (values, per-order totals)."""
    car = fx.carrier
    kept = {}

    def emit(name, field):
        kept[name] = field.values.cpu()
    coflo_response(fx.adapter, car, fx.ops, fx.spatial, emit, launches=launches, packets=packets, seed=seed)
    total = kept["single"].clone()
    orders = {2: float(total.sum())}
    start = FunctionalField(car, 5, 11, values=kept.pop("single").to("cuda"))
    for k, field in explicit_orders(fx.adapter, car, fx.ops, fx.spatial, start, 2, depth - 1, launches=launches,
                                    packets=packets, seed=seed + 50):
        host = field.values.cpu()
        total += host
        orders[k] = float(host.sum())
    return total, orders


def read_bands(fx, values, *, spp, seed, readouts=("L", "A", "R")):
    """Camera pass: {EMIT, L1, L2, H_<readout>} [pixels, 3] float64 on the host."""
    car = fx.carrier
    cam = TransportCamera(fx.adapter, car, spp, seed)
    base, samples = cam.trace()
    out = {k: base[k].cpu().numpy() for k in ("EMIT", "L1", "L2")}
    for ro in readouts:
        v = values.to("cuda").clone()
        if ro != "L":
            assemble_values(v, car, (5, 5, 11, 11), reconstruct=ro == "R")
        out[f"H_{ro}"] = cam.read(samples, FunctionalField(car, 5, 11, values=v)).cpu().numpy()
        del v
        torch.cuda.empty_cache()
    return out


def reference_bands(fx, depth, spp, seed, batch=16):
    """Mitsuba path integrator on the adapter's camera rays: [4, pixels, 3] = EMIT, n1, n2, n3..depth (sample means).
    Equal sampler seeds make the paths of two depths share their prefix, so differences are exact per sample."""
    adapter = fx.adapter
    width, height = adapter.resolution
    pixels = width * height
    depths = (1, 2, 3, depth + 1)
    acc = np.zeros((len(depths), pixels, 3), np.float64)
    done = 0
    while done < spp:
        b = min(batch, spp - done)
        ray, pixel = adapter.rays(seed * 7919 + done, b)
        pix = np.array(pixel).astype(np.int64)
        for k, md in enumerate(depths):
            integrator = mi.load_dict(dict(type="path", max_depth=md, rr_depth=depth + 100))
            sampler = mi.load_dict(dict(type="independent"))
            sampler.seed((seed * 104729 + done + 1) & 0xffffffff, pixels * b)
            value, _, _ = integrator.sample(adapter.scene, sampler, mi.RayDifferential3f(ray), None, mi.Bool(True))
            rgb = np.stack([np.asarray(value[c], np.float64) for c in range(3)], -1)
            rgb[~np.isfinite(rgb).all(-1)] = 0.
            np.add.at(acc[k], pix, rgb)
            del integrator, sampler, value
        done += b
    acc /= spp
    return np.stack((acc[0], acc[1] - acc[0], acc[2] - acc[1], acc[3] - acc[2]))


def object_masks(fx, spp=4, seed=99):
    """{name: [pixels] fraction of camera samples whose first hit is that shape}."""
    adapter = fx.adapter
    width, height = adapter.resolution
    ray, pixel = adapter.rays(seed, spp)
    si = adapter.scene.ray_intersect(ray)
    index = torch.as_tensor(np.array(adapter.shape_index(si)).astype(np.int64))
    pix = torch.as_tensor(np.array(pixel).astype(np.int64))
    out = {}
    for name in fx.meshes:
        i = [s.shape_id for s in adapter.specs].index(name)
        out[name] = (torch.zeros(width * height).index_add_(0, pix, (index == i).float()) / spp).numpy()
    return out


def unit(fx, *, depth, launches, packets, seed, spp, camera_seed, readouts, passes=1):
    """One state and its camera read: {band: [pixels, 3]}, per-order totals of the state moments, seconds.
    The camera read is the mean of ``passes`` passes of ``spp`` samples per pixel with seeds camera_seed + k."""
    torch.cuda.synchronize()
    t0 = time.time()
    values, orders = remaining_state(fx, depth, launches=launches, packets=packets, seed=seed)
    torch.cuda.synchronize()
    t1 = time.time()
    bands = None
    for k in range(passes):
        one = read_bands(fx, values, spp=spp, seed=camera_seed + k, readouts=readouts)
        bands = one if bands is None else {name: bands[name] + one[name] for name in one}
    bands = {name: value / passes for name, value in bands.items()}
    torch.cuda.synchronize()
    return bands, orders, dict(state=t1 - t0, read=time.time() - t1, state_bytes=int(values.numel() * 4))


def camera_hits(adapter, seed, spp):
    """First hits of the adapter's camera on carrier surfaces: (pixel, surface, point, direction to the camera,
    triangle index) of the addressed samples, and the counts (samples, valid hits, addressed)."""
    from coflo.physical.interop import bool_torch, index_torch, to_torch3
    from coflo.physical.tracing import facing
    ray, pixel = adapter.rays(seed, spp)
    si = adapter.scene.ray_intersect(ray)
    index = adapter.shape_index(si)
    w = -ray.d
    facing(adapter, si, index, w)
    ok = bool_torch(si.is_valid() & (index < len(adapter.specs)) & (si.wi.z > 1e-6))
    counts = dict(samples=int(len(ok)), valid=int(bool_torch(si.is_valid()).sum()), addressed=int(ok.sum()))
    rows = torch.nonzero(ok)[:, 0]
    return (index_torch(pixel)[rows], index_torch(index)[rows], to_torch3(si.p)[rows], to_torch3(w)[rows],
            index_torch(si.prim_index)[rows], counts)


def camera_maps(adapter, carrier, seed=141400, chunk=1 << 20):
    """Per pixel (one sample): patch index (-1 where no carrier surface is hit), chart coordinates [pixels, 2],
    world tangent and normal [pixels, 3] and the tangent in the frame of the surface's pose (the rest frame)."""
    width, height = adapter.resolution
    pixel, srf, x, w, prim, _ = camera_hits(adapter, seed, 1)
    n = width * height
    out = dict(patch=np.full(n, -1, np.int32), surface=np.full(n, -1, np.int32), q=np.full((n, 2), np.nan, np.float32),
               tangent=np.full((n, 3), np.nan, np.float32), normal=np.full((n, 3), np.nan, np.float32),
               tangent_local=np.full((n, 3), np.nan, np.float32))
    for s in range(0, len(pixel), chunk):
        sl = slice(s, s + chunk)
        patch, u, v, t, b, nrm = carrier.locate(srf[sl], x[sl], w[sl], prim[sl])
        local = torch.zeros_like(t)
        for i in torch.unique(srf[sl]).tolist():
            sel = srf[sl] == i
            m = carrier._matrices[i][0][:3, :3]
            m = m / torch.linalg.norm(m, dim=0, keepdim=True)
            local[sel] = t[sel] @ m                     # world -> pose frame (rotation part)
        px = pixel[sl].cpu().numpy()
        out["patch"][px], out["surface"][px] = patch.cpu().numpy(), srf[sl].cpu().numpy()
        out["q"][px] = torch.stack((u, v), -1).cpu().numpy()
        out["tangent"][px], out["normal"][px], out["tangent_local"][px] = t.cpu().numpy(), nrm.cpu().numpy(), local.cpu().numpy()
    return out
