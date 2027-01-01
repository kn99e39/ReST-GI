"""The scene of a mesh adapter for kernels that trace rays, without Mitsuba and without Dr.Jit while frames run.

Three passes of a frame trace rays through the scene and ask its materials and emitters: the camera, the chains of narrow lobes, the light that
arrives straight from the emitters. Mitsuba answers such questions in kernels that Dr.Jit 0.4 records in Python at every launch; kernels of this
package's own (cuda_kernel, ray_kernel) are compiled once. For them the scene is here, as tables on the device and functions that read them
(scene_kernel.cuh): the triangles of every shape with their normals and texture coordinates, the shapes at the present poses, the materials,
textures and emitters.

    ok, why = supported(adapter)                # the gate: what the kernels can answer as Mitsuba does; else the caller keeps Mitsuba's path
    scene = KernelScene(adapter, carrier)       # once (set-up reads the loaded scene through Mitsuba)
    given = scene.given(program)                # the kernels' ``Scene`` for a program whose source includes scene_kernel.cuh
    ray_kernel(program, "name")(n, given, ..)   # a kernel that calls nearest(scene.world, ..), tracer::surface, tracer::eval, ..
    scene.follow()                              # after carrier.set_pose / adapter.place: the shapes at the present poses, for every ``given``

Mitsuba stays the loader and the reference: every table is made from what its plugins hold, and the gate measures each material, the
environment and the radiance of each area light against the plugin it stands for before it says yes. Only where a surface of the carrier was loaded
is taken from the carrier's own description (SurfaceSpec), since Mitsuba's shape may have been moved since: the two have to be the same corners at a
rigid motion, triangle by triangle, else the scene is not supported (``_as_loaded``).

What is supported: scenes whose shapes are all triangle meshes or rectangles (which become two triangles), and are to the carrier what they are to
Mitsuba (a cube that the carrier holds as a box is not), without media; materials diffuse, roughplastic and roughconductor (isotropic,
Beckmann or GGX, constant roughness), each alone or in a twosided wrapper, and roughdielectric (the same distributions); reflectances that are one value or a bitmap (bilinear, repeated);
emitters envmap, constant and area lights on meshes with a radiance that is one value or a bitmap (bilinear, repeated). Smooth plastic, smooth conductor and
smooth dielectrics are not: their delta events need another interface than a density per solid angle. A scene that cannot be read at all is one that is
not supported, with the error as the reason.

The poses. A shape that is a surface of the carrier stands where the carrier has it (carrier.world), every other shape where MeshSceneAdapter.place put it (carrier.beside), or where it was loaded. The
triangles are kept as loaded, and a pose is the rigid motion from there. All shapes that never moved are one structure for the ray tracing units
(a ray through a room of many nested boxes is faster through one structure than through one per shape); a shape that moves gets its own, once,
and after that an edit costs the sorting of a few boxes. ``loose`` names shapes that will move, so that the first edit costs no more than the
later ones. A ray can ask the shapes that stand and those that move apart (scene_kernel.cuh, STANDING and MOVING: a shape that moved once is one that moves from then on);
``structures`` counts how often that division was made anew.

Shapes that start to move together, by the same motion, are one body (a car with its wheels, a ship with all that is on it) until one of them moves otherwise, and share a structure. What holds between two things that do not move against each
other holds wherever they are, for whoever keeps such things (coflo.transport.cluster_relation). So a ray can ask the bodies apart: the shapes that never moved have the first bit (STANDING), the BODIES largest others, by the carrier's patches on
them, a bit each, and all that is left the last one (``kinds``). ``divisions`` counts how often that was made anew.

Not followed: edits of materials, textures or emitters after set-up, and edits of the vertices of a shape. A new KernelScene sees the first three (``renew``);
for the last one call ``forget(adapter)`` before it is made. ``lights_edited`` tells whether an emitter was edited since its tables were read: a caller that takes
edits of the lights while it runs asks it.
"""

import math
import re
from pathlib import Path

import numpy as np
import torch

from .cuda_kernel import Program, upload
from .ray_kernel import Group, Mesh, ray_kernel

STANDING, MOVING, ALL = 1, 254, 255                                             # scene_kernel.cuh: kinds of shapes for a ray
BODIES, REST = 6, 128                           # bodies that have a kind of their own beside the shapes that stand; the kind of all others
SHAPE = ("first", "flags", "material", "light", "surface")                      # .. S_FIRST ..
SMOOTH, MAPPED, TWO_SIDED, FLIPPED, QUAD = 1, 2, 4, 8, 16
MATERIAL = ("kind", "flags", "diffuse", "specular")                             # M_KIND ..
KINDS = ("diffuse", "plastic", "conductor", "glass", "body")
BOTH_SIDES, GGX, NONLINEAR = 1, 2, 4
F_DIFFUSE, F_SPECULAR, F_ALPHA, F_ETA, F_INV_ETA_2, F_INSIDE, F_WEIGHT, F_N, F_K, F_THROUGH, THROUGH = 0, 3, 6, 7, 8, 9, 10, 11, 14, 17, 64
F_COLUMNS = F_THROUGH + THROUGH
LIGHT = ("kind", "shape", "first", "triangles", "map")                          # L_KIND ..
LIGHTS = ("envmap", "constant", "area")
G_CHANCE, G_RADIANCE, G_AREA, G_MEAN, G_MIDDLE, G_FACING, G_SIZE, G_COLUMNS = 0, 1, 4, 5, 6, 9, 12, 13
LUMINANCE = np.array([.212671, .715160, .072169])
AGREES = 2e-3                                   # the gate: a material, an environment or a light answers as its plugin does within this (measured: 1e-5, the test)
PARTS = 32                                      # boxes of a shape, at most (body_boxes)
TOGETHER = 1e-9                                 # .. and the poses of shapes that move together are the same within this
STANDS, RIGID = 2e-6, 1e-5                      # by the size of the coordinates: corners that Mitsuba loaded lie where the carrier's description has them, and, of a shape that was moved, on them after a rigid motion
SQUARE = ((-1., -1., 0.), (1., -1., 0.), (1., 1., 0.), (-1., 1., 0.))           # the corners of Mitsuba's rectangle in its own frame
SOURCE = Path(__file__).with_suffix(".cu")


class Unsupported(Exception):
    """What of a scene the kernels cannot answer."""


class Watch:
    """Whether the values that plugins hold (each a SceneParameters of mi.traverse) were replaced since they were last looked at. A value of the device is known by
    the number of its variable, so that looking asks the device nothing and records nothing; an edit puts another variable in its place. The values that were seen
    are kept: no later one can take the number of one of them. without: the start of the names of values that are not looked at."""

    def __init__(self, *params, without=None):
        self.params = [(p, [key for key in p.keys() if without is None or not key.startswith(without)]) for p in params]
        self.seen()

    def _values(self):
        return [params[key] for params, keys in self.params for key in keys]

    def seen(self):
        self._kept = self._values()
        self._marks = [_mark(v) for v in self._kept]

    def edited(self):
        return [_mark(v) for v in self._values()] != self._marks


def _mark(v):
    index = getattr(v, "index", None)
    if isinstance(index, int):
        return index
    if hasattr(v, "matrix"):
        return _mark(v.matrix)
    return tuple(_mark(x) for x in v) if hasattr(v, "__len__") and not isinstance(v, str) else v


def scene_of(adapter):
    """The Mitsuba scene of an adapter for its plugins, not for its rays: it may stand at other poses than the carrier (MeshSceneAdapter.place)."""
    return adapter.mitsuba_scene if hasattr(adapter, "mitsuba_scene") else adapter.scene


# ---------------------------------------------------------------------------------------------------- reading the plugins
def _children(mi, node):
    """{name: object} of the objects that a plugin holds (its nested BSDF, its textures)."""
    class Collect(mi.TraversalCallback):
        def __init__(self):
            mi.TraversalCallback.__init__(self)
            self.found = {}

        def put_parameter(self, name, value, flags, cpptype=None):
            pass

        def put_object(self, name, child, flags):
            self.found[name] = child
    collect = Collect()
    node.traverse(collect)
    return collect.found


def _numbers(x):
    return np.array(x, dtype=np.float64).reshape(-1)


def _matrix(transform, size):
    """The matrix [size, size] of one of Mitsuba's transforms."""
    m = np.array(transform.matrix, dtype=np.float64)
    if m.size != size * size:
        raise Unsupported("a transform that is not one matrix")
    return m.reshape(size, size)


def _kind(node):
    return node.class_().name()


def _said(node, name):
    """What a plugin says of a property that it shows in no other way (its text: 'name = value')."""
    found = re.search(rf"\b{name} = (\w+)", str(node))
    if found is None:
        raise Unsupported(f"{_kind(node)} does not say its {name}")
    return found[1]


class _Textures:
    """The bitmaps of a scene, each once: their texels [H, W, 3] as Mitsuba holds them (linear), and the map from uv to their own coordinates."""

    def __init__(self, mi):
        self.mi, self.texels, self.mappings, self.known, self.kept = mi, [], [], {}, []

    def colour(self, params, prefix, child, what):
        """(RGB value, texture or -1) of a reflectance or radiance: one value everywhere, or a bitmap."""
        mi = self.mi
        if child is None:
            return np.ones(3), -1
        if f"{prefix}.value" in params.keys():
            value = _numbers(params[f"{prefix}.value"])
            if len(value) in (1, 3) and not child.is_spatially_varying():
                return np.broadcast_to(value, 3).copy(), -1
        if f"{prefix}.data" in params.keys() and f"{prefix}.to_uv" in params.keys():
            data = np.array(params[f"{prefix}.data"], dtype=np.float32)
            if data.ndim == 3 and data.shape[2] in (1, 3):
                key = id(child)
                if key not in self.known:
                    self.known[key] = len(self.texels)
                    self.texels.append(np.broadcast_to(data, (*data.shape[:2], 3)).copy())
                    self.mappings.append(_matrix(params[f"{prefix}.to_uv"], 3)[:2])          # (u, v, 1) -> the texture's own coordinates
                    self.kept.append(child)                                     # (so that its id stays its own)
                return np.ones(3), self.known[key]
        raise Unsupported(f"{what}: neither one value nor a bitmap ({_kind(child)})")


_boundaries = {}


def _rough_boundary(mi, dr, ggx, alpha, eta):
    """What roughplastic keeps of its rough boundary (roughplastic.cpp, parameters_changed): the share of the light that goes through from 64 cosines,
    and the mean reflectance from inside. Mitsuba computes them at load with microfacet.h's eval_transmittance and eval_reflectance, which Python cannot
    call for arrays of the device; they are done here step by step as those two do them, with the distribution, the Fresnel term, the refraction
    and the quadrature that Mitsuba offers, so that no number of the plugin is typed here."""
    key = (bool(ggx), float(alpha), float(eta))
    if key not in _boundaries:
        distribution = mi.MicrofacetDistribution(mi.MicrofacetType.GGX if ggx else mi.MicrofacetType.Beckmann, float(alpha), True)
        mu = dr.maximum(1e-6, dr.linspace(mi.Float, 0, 1, THROUGH))
        wi = mi.Vector3f(dr.sqrt(1 - mu * mu), 0, mu)

        def mean(index, through):
            """Over the normals that each wi sees: the part that the boundary of the index lets through, or sends back."""
            nodes, weights = mi.quad.gauss_legendre(32 if index > 1 else 128)
            count = dr.width(nodes)
            lane = dr.arange(mi.UInt32, THROUGH * count * count)
            a, b = (lane // count) % count, lane % count
            w = dr.gather(mi.Vector3f, wi, lane // (count * count))
            m = distribution.sample(w, mi.Point2f(dr.fma(dr.gather(mi.Float, nodes, b), .5, .5), dr.fma(dr.gather(mi.Float, nodes, a), .5, .5)))[0]
            f, cos_theta_t, _, eta_ti = mi.fresnel(dr.dot(w, m), mi.Float(float(index)))
            if through:
                wo = mi.refract(w, m, cos_theta_t, eta_ti)
                part = dr.select(wo.z * w.z >= 0, 0, distribution.smith_g1(wo, m) * (1 - f))
            else:
                wo = mi.reflect(w, m)
                part = dr.select((wo.z <= 0) | (w.z <= 0), 0, distribution.smith_g1(wo, m) * f)
            each = np.array(part * dr.gather(mi.Float, weights, a) * dr.gather(mi.Float, weights, b), dtype=np.float64)
            return each.reshape(THROUGH, count * count).sum(1).astype(np.float32) * np.float32(.25)
        inside = np.float32(2) * (mean(1 / np.float32(eta), False) * np.array(wi.z, dtype=np.float32)).mean(dtype=np.float32)
        _boundaries[key] = mean(float(eta), True), float(inside)
    return _boundaries[key]


def _material(mi, dr, bsdf, textures, medium=None, takes=0.):
    """A material row: (kind, flags, diffuse texture, specular texture), its numbers [F_COLUMNS]. The one place, with _emitters, where the kind of a
    plugin is asked. medium: the adapter's description of the medium whose boundary has this material (which is none, a null). takes: what a glass object with it absorbs
    inside, per unit of length."""
    name, inner, flags, prefix = bsdf.id() or _kind(bsdf), bsdf, 0, ""
    params = mi.traverse(bsdf)
    if _kind(bsdf) == "TwoSidedBRDF":
        sides = _children(mi, bsdf)
        if len({id(side) for side in sides.values()}) != 1:
            raise Unsupported(f"{name}: a twosided material with two different sides")
        inner, flags, prefix = sides["brdf_0"], BOTH_SIDES, "brdf_0."
    kind, parts, matter = _kind(inner), _children(mi, inner), np.zeros(F_COLUMNS)
    one = lambda key: float(_numbers(params[prefix + key])[0])
    colour = lambda part: textures.colour(params, prefix + part, parts.get(part), f"{name}, {part}")
    matter[F_SPECULAR:F_SPECULAR + 3], specular = 1., -1
    if medium is not None:
        if kind != "Null":
            raise Unsupported(f"{name}: a medium behind a boundary of the kind {kind}")
        three = lambda x: np.broadcast_to(np.asarray(x, np.float64), 3)
        matter[F_DIFFUSE:F_DIFFUSE + 3], matter[F_N:F_N + 3], matter[F_ALPHA] = three(medium["albedo"]), three(medium["sigma"]), medium.get("offset", 1e-4)
        return (KINDS.index("body"), 0, -1, specular), matter
    if kind == "SmoothDiffuse":
        matter[F_DIFFUSE:F_DIFFUSE + 3], diffuse = colour("reflectance")
        return (KINDS.index("diffuse"), flags, diffuse, specular), matter
    if kind not in ("RoughPlastic", "RoughConductor", "RoughDielectric") or kind == "RoughDielectric" and flags:
        raise Unsupported(f"{name}: a material of the kind {kind}")
    ggx = {"beckmann": False, "ggx": True}.get(_said(inner, "distribution"))
    if ggx is None:
        raise Unsupported(f"{name}: the microfacet distribution {_said(inner, 'distribution')}")
    flags |= GGX * ggx
    if _said(inner, "sample_visible") in ("0", "false"):
        raise Unsupported(f"{name}: directions drawn from all microfacet normals (sample_visible off), not from those that are seen")
    if "specular_reflectance" in parts:
        matter[F_SPECULAR:F_SPECULAR + 3], specular = colour("specular_reflectance")
    if kind == "RoughDielectric":
        if f"{prefix}alpha.value" not in params.keys():
            raise Unsupported(f"{name}: a roughness that is not one number (anisotropic, or a texture)")
        matter[F_ALPHA], matter[F_ETA], matter[F_DIFFUSE:F_DIFFUSE + 3], through = one("alpha.value"), one("eta"), 1., -1
        matter[F_N:F_N + 3] = np.broadcast_to(np.asarray(takes, np.float64), 3)
        if "specular_transmittance" in parts:
            matter[F_DIFFUSE:F_DIFFUSE + 3], through = colour("specular_transmittance")
        return (KINDS.index("glass"), flags, through, specular), matter
    if kind == "RoughPlastic":
        matter[F_ALPHA], matter[F_ETA] = one("alpha"), one("eta")
        matter[F_DIFFUSE:F_DIFFUSE + 3], diffuse = colour("diffuse_reflectance")
        flags |= NONLINEAR * (int(_said(inner, "nonlinear")) != 0)
        eta = np.float32(matter[F_ETA])
        matter[F_INV_ETA_2] = np.float32(1) / (eta * eta)
        matter[F_THROUGH:], matter[F_INSIDE] = _rough_boundary(mi, dr, ggx, matter[F_ALPHA], matter[F_ETA])
        mean = lambda part: float(_numbers(parts[part].mean())[0]) if part in parts else 1.
        matter[F_WEIGHT] = mean("specular_reflectance") / (mean("diffuse_reflectance") + mean("specular_reflectance"))
        return (KINDS.index("plastic"), flags, diffuse, specular), matter
    if "alpha" not in parts or f"{prefix}alpha.value" not in params.keys():
        raise Unsupported(f"{name}: a roughness that is not one number (anisotropic, or a texture)")
    matter[F_ALPHA] = one("alpha.value")
    for at, part in ((F_N, "eta"), (F_K, "k")):
        if f"{prefix}{part}.value" not in params.keys():
            raise Unsupported(f"{name}: {part} is not one value")
        matter[at:at + 3] = np.broadcast_to(_numbers(params[f"{prefix}{part}.value"]), 3)
    return (KINDS.index("conductor"), flags, -1, specular), matter


def _flipped(mi, dr, scene, probes):
    """Of every shape, whether Mitsuba turns its normals over (the property flip_normals, which a loaded shape shows in no other way): the normal of
    Mitsuba's surface interaction at the largest triangle against that of its corners. probes: of every shape (triangle, its middle, its normal)."""
    prim, middle, normal = (np.array(x) for x in zip(*probes))
    pi = dr.zeros(mi.PreliminaryIntersection3f, len(probes))
    pi.t, pi.prim_uv, pi.prim_index, pi.shape = mi.Float(1.), mi.Point2f(1 / 3, 1 / 3), mi.UInt32(prim.astype(np.uint32)), scene.shapes_dr()
    f32 = lambda x: mi.Float(np.ascontiguousarray(x, dtype=np.float32))
    ray = mi.Ray3f(mi.Point3f(*(f32((middle + normal)[:, k]) for k in range(3))), mi.Vector3f(*(f32(-normal[:, k]) for k in range(3))))
    got = np.array(pi.compute_surface_interaction(ray, mi.RayFlags.All).n, dtype=np.float64).reshape(-1, 3)
    return (got * normal).sum(1) < 0


def _motion(a, b):
    """The rotation R [3, 3] of the rigid motion that takes the points a to the points b [n, 3] (least squares: Kabsch), and the largest distance that it leaves."""
    at, to = a.mean(0), b.mean(0)
    U, _, V = np.linalg.svd((b - to).T @ (a - at))
    R = U @ np.diag([1., 1., np.sign(np.linalg.det(U @ V))]) @ V
    return R, float(np.linalg.norm((a - at) @ R.T + to - b, axis=1).max())


def _as_loaded(name, flat, spec, now, faces, normals):
    """(vertices, normals) of a shape where it was loaded, in the order that Mitsuba has them. The poses of a surface of the carrier are the motions from there. spec: the
    carrier's description, the shape in a frame of its own and the matrix (to_world) from there to where it was loaded; None: no surface of the carrier, which stands. now,
    faces, normals: the triangles as Mitsuba holds them, wherever its shape stands now. The two are compared corner by corner: loading a file can bring the vertices into another
    order, the triangles stay what they are. A shape that stands where it was loaded keeps Mitsuba's numbers to the bit."""
    if spec is None:
        return now, normals
    if spec.kind != ("rect" if flat else "mesh"):
        raise Unsupported(f"{name}: a {'rectangle' if flat else 'triangle mesh'} that the carrier holds as a surface of the kind {spec.kind}")
    points, triangles = (np.array(SQUARE), faces) if flat else (np.asarray(spec.mesh.vertices, np.float64).reshape(-1, 3), np.asarray(spec.mesh.faces, np.int64).reshape(-1, 3))
    if len(triangles) != len(faces):
        raise Unsupported(f"{name}: {len(faces)} triangles that the carrier holds as {len(triangles)}")
    to_world = np.array(spec.to_world, np.float64).reshape(4, 4)
    there, here = (points @ to_world[:3, :3].T + to_world[:3, 3])[triangles.reshape(-1)], now[faces.reshape(-1)]
    size = max(np.abs(there).max(), np.abs(here).max())
    if np.abs(there - here).max() <= STANDS * size:
        return now, normals
    turn, off = _motion(there, here)
    if off > RIGID * size:
        raise Unsupported(f"{name}: the carrier's surface is not this shape at a rigid motion, triangle by triangle ({off:.1e} off)")
    if flat and np.linalg.norm(there[:, None] - here[None], axis=2).min(1).max() <= RIGID * size:
        raise Unsupported(f"{name}: a rectangle whose edges the carrier counts in another order")       # (its texture would be turned with them)
    vertices = now.copy()
    vertices[faces.reshape(-1)] = there
    return vertices, normals @ turn


def direction_pairs(n, alpha=None, seed=0, device="cuda", index=None):
    """n pairs of unit directions (wi, wo) in a shading frame, float32, for comparing materials: on both sides of the surface, uniform over the half
    spaces, and, where a lobe of the roughness alpha is given, half of them with wo near the mirror image of wi, as close as the lobe is wide. index: of glass:
    wi and wo each on either side, and of those with wo near the lobe two thirds near the direction that goes through."""
    gen = torch.Generator(device=device).manual_seed(int(seed))
    rand = lambda *shape: torch.rand(shape, generator=gen, device=device, dtype=torch.float64)

    def half_space(count):
        z, phi = rand(count), 2 * math.pi * rand(count)
        r = (1 - z * z).clamp_min(0).sqrt()
        return torch.stack((r * torch.cos(phi), r * torch.sin(phi), z.clamp_min(1e-3)), 1)
    wi, wo = half_space(n), half_space(n)
    if alpha is not None:
        slope = float(alpha) * 1.5 * torch.randn((n, 2), generator=gen, device=device, dtype=torch.float64)
        m = torch.nn.functional.normalize(torch.cat((-slope, torch.ones_like(slope[:, :1])), 1), dim=1)
        mirrored = 2 * (wi * m).sum(1, keepdim=True) * m - wi
        near = (rand(n) < .5) & (mirrored[:, 2] > 1e-3)
        wo = torch.where(near[:, None], mirrored, wo)
        if index is not None:                                                   # from above, then (a half) all turned over with the index the other way round
            below, c = rand(n) < .5, (wi * m).sum(1)
            over = torch.where(below, torch.full_like(c, float(index)), torch.full_like(c, 1 / float(index)))
            square = 1 - (1 - c * c) * over * over
            through = (c * over - square.clamp_min(0).sqrt())[:, None] * m - over[:, None] * wi
            wo = torch.where((near & (rand(n) < .67) & (square > 0) & (c > 0))[:, None], through, wo) * torch.where(~near & (rand(n) < .5), -1., 1.)[:, None]
            side = torch.where(below, -1., 1.)[:, None]
            return tuple(torch.nn.functional.normalize(x * torch.cat((side, side, side), 1), dim=1).to(torch.float32).contiguous() for x in (wi, wo))
    side = torch.ones((n, 3), dtype=torch.float64, device=device)
    side[:, 2] = torch.where(rand(n) < .25, -1., 1.)                             # a quarter from behind: both below, as a material with two sides wants them
    return tuple(torch.nn.functional.normalize(x * side, dim=1).to(torch.float32).contiguous() for x in (wi, wo))


def plugin_response(adapter, bsdf, uv, wi, wo):
    """Mitsuba's answers for a BSDF at texture coordinates uv [n, 2] and directions wi, wo [n, 3] of its frame (float32 tensors on the device):
    (bsdf.eval [n, 3], bsdf.pdf [n], eval_diffuse_reflectance [n, 3]), float64. The reference of ``KernelScene.responses``."""
    mi, dr = adapter.mi, adapter.dr
    from .interop import to_dr3, to_torch_rgb
    si = dr.zeros(mi.SurfaceInteraction3f, len(uv))
    si.uv = mi.Point2f(mi.Float(uv[:, 0].contiguous()), mi.Float(uv[:, 1].contiguous()))
    si.wi = to_dr3(wi)
    to, context = to_dr3(wo), mi.BSDFContext()
    return to_torch_rgb(bsdf.eval(context, si, to, True)), bsdf.pdf(context, si, to, True).torch().double(), to_torch_rgb(bsdf.eval_diffuse_reflectance(si, True))


def plugin_sky(adapter, emitter, d):
    """Mitsuba's answers for an environment emitter and unit directions d [n, 3] of rays that leave the scene: (radiance [n, 3], the density per solid
    angle with which the emitter draws the direction [n]), float64."""
    mi, dr = adapter.mi, adapter.dr
    from .interop import to_dr3, to_torch_rgb
    si, ds, at = dr.zeros(mi.SurfaceInteraction3f, len(d)), dr.zeros(mi.DirectionSample3f, len(d)), dr.zeros(mi.Interaction3f, len(d))
    si.wi, ds.d = -to_dr3(d), to_dr3(d)
    return to_torch_rgb(emitter.eval(si, True)), emitter.pdf_direction(at, ds, True).torch().double()


def plugin_glow(adapter, emitter, uv):
    """Mitsuba's radiance of an area light at texture coordinates uv [n, 2] (float32 on the device), towards its front: RGB [n, 3], float64."""
    mi, dr = adapter.mi, adapter.dr
    from .interop import to_torch_rgb
    si = dr.zeros(mi.SurfaceInteraction3f, len(uv))
    si.uv, si.wi = mi.Point2f(mi.Float(uv[:, 0].contiguous()), mi.Float(uv[:, 1].contiguous())), mi.Vector3f(0, 0, 1)
    return to_torch_rgb(emitter.eval(si, True))


class _Parts:
    """What the kernels are given of an adapter's scene, but for the poses: the tables on the device. Made once an adapter (``supported``)."""

    def __init__(self, adapter):
        self.adapter, self.program = adapter, Program(SOURCE)
        try:
            self._read(adapter)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError, RuntimeError) as e:
            raise Unsupported(f"the scene could not be read ({type(e).__name__}: {e})") from e
        self.measured = self._measure()

    def _read(self, adapter):
        mi, dr, scene, why = adapter.mi, adapter.dr, scene_of(adapter), []
        textures, materials, self.bsdfs, self.material_ids, self.shape_ids, shapes = _Textures(mi), [], [], [], [], []
        specs = {spec.shape_id: spec for spec in adapter.specs}
        pointer = lambda kind, x: int(dr.reinterpret_array_v(mi.UInt32, kind(x))[0])
        known, positions, normals, uvs, faces, self.registry, probes = {}, [], [], [], [], {}, []
        inside, taken = {d["shape_id"]: d.get("sigma_a", 0.) for d in getattr(adapter, "dielectrics", None) or ()}, {}
        # ------------------------------------------------ shapes and their materials
        for shape in scene.shapes():
            name = shape.id()
            self.shape_ids.append(name)
            self.registry[pointer(mi.ShapePtr, shape)] = len(self.shape_ids) - 1
            try:
                flat = _kind(shape) == "Rectangle"
                if not shape.is_mesh() and not flat:
                    raise Unsupported(f"{name}: a shape that is neither a triangle mesh nor a rectangle ({_kind(shape)})")
                medium = getattr(adapter, "medium", None)
                medium = medium if medium is not None and medium.get("shape_id") == name else None
                if (shape.interior_medium() is not None or shape.exterior_medium() is not None) and medium is None and name not in inside:
                    raise Unsupported(f"{name}: a shape with a medium that the adapter does not know")
                bsdf = shape.bsdf()
                takes = tuple(np.broadcast_to(np.asarray(inside.get(name, 0.), np.float64), 3))
                if taken.setdefault(pointer(mi.BSDFPtr, bsdf), takes) != takes:
                    raise Unsupported(f"{name}: a material of two glass objects that do not absorb alike")
                if pointer(mi.BSDFPtr, bsdf) not in known:
                    row = _material(mi, dr, bsdf, textures, medium, takes)
                    known[pointer(mi.BSDFPtr, bsdf)] = len(materials)
                    materials.append(row)
                    self.bsdfs.append(bsdf)
                    self.material_ids.append(bsdf.id())
                params = mi.traverse(shape)
                if flat:                                                            # the square [-1, 1]^2 of its frame, as two triangles with its texture coordinates
                    m = _matrix(params["to_world"], 4)
                    now = np.array(SQUARE) @ m[:3, :3].T + m[:3, 3]
                    F, N, T, smooth, mapped = np.array([(0, 1, 2), (0, 2, 3)]), np.zeros((4, 3)), np.array([(0., 0.), (1., 0.), (1., 1.), (0., 1.)]), False, True
                else:
                    now = _numbers(params["vertex_positions"]).reshape(-1, 3)
                    F = np.array(params["faces"], dtype=np.int64).reshape(-1, 3)
                    smooth, mapped = bool(shape.has_vertex_normals()), bool(shape.has_vertex_texcoords())
                    N = _numbers(params["vertex_normals"]).reshape(-1, 3) if smooth else np.zeros_like(now)
                    T = _numbers(params["vertex_texcoords"]).reshape(-1, 2) if mapped else np.zeros((len(now), 2))
                    if len(N) != len(now) or len(T) != len(now) or not len(F):
                        raise Unsupported(f"{name}: a mesh whose normals or texture coordinates are not one a vertex, or without triangles")
                V, N = _as_loaded(name, flat, specs.get(name), now, F, N)
                if name not in specs and name in adapter._loaded:                   # (an emitter that was moved with Mitsuba's scene)
                    x, n = adapter._loaded[name]
                    V, N = np.array(x, np.float64).reshape(-1, 3), N if n is None else np.array(n, np.float64).reshape(-1, 3)
                shapes.append(dict(material=known[pointer(mi.BSDFPtr, bsdf)], flags=SMOOTH * smooth | MAPPED * mapped | QUAD * flat, vertices=len(V), triangles=len(F), shape=shape))
                positions.append(V), normals.append(N), uvs.append(T), faces.append(F)
                corners = now[F]                                                    # (where the shape stands now)
                across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                largest = int(np.argmax(np.linalg.norm(across, axis=1)))
                probes.append((0 if flat else largest, corners[largest].mean(0), across[largest] / max(np.linalg.norm(across[largest]), 1e-300)))
            except Unsupported as e:
                why.append(str(e))
        # ------------------------------------------------ emitters
        if not why:
            for s, flipped in zip(shapes, _flipped(mi, dr, scene, probes)):
                s["flags"] |= FLIPPED * bool(flipped)
        lights, glow, chance, self.emitters, self.sky = [], [], [], list(scene.emitters()), None
        by_shape = {pointer(mi.EmitterPtr, s["shape"].emitter()): k for k, s in enumerate(shapes) if s["shape"].is_emitter()}
        for k, emitter in enumerate(self.emitters):
            try:
                kind, params, parts, row = _kind(emitter), mi.traverse(emitter), _children(mi, emitter), np.zeros(G_COLUMNS)
                row[G_CHANCE] = float(_numbers(scene.pdf_emitter(mi.UInt32(k)))[0])
                if kind == "AreaLight" and pointer(mi.EmitterPtr, emitter) in by_shape:
                    b = by_shape[pointer(mi.EmitterPtr, emitter)]
                    row[G_RADIANCE:G_RADIANCE + 3], texture = textures.colour(params, "radiance", parts.get("radiance"), f"{emitter.id() or kind}, radiance")
                    corners = positions[b][faces[b]]
                    areas = .5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
                    row[G_AREA] = areas.sum()
                    row[G_MEAN] = LUMINANCE @ (row[G_RADIANCE:G_RADIANCE + 3] if texture < 0 else textures.texels[texture].reshape(-1, 3).mean(0))
                    middle = np.average(corners.mean(1), axis=0, weights=areas)
                    normal = normals[b][faces[b]].mean(1) if shapes[b]["flags"] & SMOOTH else np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                    normal = (normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300) * areas[:, None]).sum(0) / areas.sum()
                    row[G_MIDDLE:G_MIDDLE + 3], row[G_FACING:G_FACING + 3] = middle, -normal if shapes[b]["flags"] & FLIPPED else normal
                    row[G_SIZE] = np.average(((corners - middle) ** 2).sum(2).mean(1), weights=areas)
                    lights.append((LIGHTS.index("area"), b, sum(map(len, chance)), len(areas), texture))
                    chance.append(np.cumsum(areas) / areas.sum())
                    shapes[b]["light"] = k
                elif kind == "ConstantBackgroundEmitter":
                    row[G_RADIANCE:G_RADIANCE + 3], texture = textures.colour(params, "radiance", parts.get("radiance"), f"{emitter.id() or kind}, radiance")
                    if texture >= 0:
                        raise Unsupported("a constant environment with a bitmap")
                    row[G_MEAN] = LUMINANCE @ row[G_RADIANCE:G_RADIANCE + 3]
                    lights.append((LIGHTS.index("constant"), -1, 0, 0, -1))
                    self.sky = k
                elif kind == "EnvironmentMapEmitter":
                    lights.append((LIGHTS.index("envmap"), -1, 0, 0, -1))
                    self.sky, self._map = k, self._environment(mi, params)
                    light = self._map["data"].astype(np.float64) @ LUMINANCE * self._map["scale"]
                    row[G_MEAN] = np.average(light, weights=np.broadcast_to(np.sin(np.arange(len(light)) * (math.pi / (len(light) - 1)))[:, None], light.shape))
                else:
                    raise Unsupported("an area light on a shape that the kernels do not have" if kind == "AreaLight" else f"an emitter of the kind {kind}")
                glow.append(row)
            except Unsupported as e:
                why.append(str(e))
        if why:
            raise Unsupported("; ".join(dict.fromkeys(why)))
        # (the material of a light is left out of the first: materials are the second's)
        self.watch = Watch(*(mi.traverse(s["shape"]) for name, s in zip(self.shape_ids, shapes) if name not in specs), *(mi.traverse(e) for k, e in enumerate(self.emitters) if k == self.sky), without="bsdf.")
        self.watch_materials = Watch(*(mi.traverse(bsdf) for bsdf in self.bsdfs))
        # ------------------------------------------------ the tables
        ints = lambda x, width: upload(np.asarray(x, dtype=np.int64).reshape(-1, width), torch.int32) if len(x) else None
        floats = lambda x: upload(np.ascontiguousarray(x, dtype=np.float32), torch.float32) if len(x) else None
        self.first_vertex = np.concatenate(([0], np.cumsum([s["vertices"] for s in shapes]))).astype(np.int64)
        self.first_face = np.concatenate(([0], np.cumsum([s["triangles"] for s in shapes]))).astype(np.int64)
        self.local = ints(np.concatenate(faces), 3)                                 # the triangles by the vertices of their own shape, as the ray tracing units take them
        self.positions = floats(np.concatenate(positions))
        self.shapes = shapes
        sizes = np.cumsum([0] + [t.shape[0] * t.shape[1] for t in textures.texels])
        sky = getattr(self, "_map", None)
        self.members = dict(
            face=ints(np.concatenate([f + v for f, v in zip(faces, self.first_vertex)]), 3), owner=ints(np.repeat(np.arange(len(shapes)), [s["triangles"] for s in shapes]), 1),
            position=self.positions, normal=floats(np.concatenate(normals)), uv=floats(np.concatenate(uvs)),
            material=ints([row for row, _ in materials], len(MATERIAL)), matter=floats(np.stack([matter for _, matter in materials])),
            texture=ints([(first, t.shape[1], t.shape[0]) for first, t in zip(sizes, textures.texels)], 3), mapping=floats(np.array(textures.mappings).reshape(-1, 6)),
            texel=floats(np.concatenate([t.reshape(-1, 3) for t in textures.texels])) if textures.texels else None,
            light=ints(lights, len(LIGHT)), glow=floats(np.array(glow).reshape(-1, G_COLUMNS)), chance=floats(np.concatenate(chance)) if chance else None,
            sky=None if sky is None else floats(sky["data"]), sky_turn=None if sky is None else floats(sky["turn"]), sky_node=None if sky is None else floats(sky["node"]),
            sky_row=None if sky is None else floats(sky["row"]), sky_cell=None if sky is None else floats(sky["cell"]),
            lights=len(lights), sky_light=-1 if self.sky is None else self.sky, sky_width=0 if sky is None else sky["data"].shape[1], sky_height=0 if sky is None else sky["data"].shape[0],
            sky_scale=1. if sky is None else sky["scale"])
        self.textures = len(textures.texels)

    @staticmethod
    def _environment(mi, params):
        """The tables of an envmap: its texels [H, W + 1, 3] as Mitsuba holds them (the last column is the first again), its turn, and the density that
        Mitsuba draws its directions with (envmap.cpp: the luminance by the sine of the polar angle at the nodes, bilinear between them)."""
        data = np.array(params["data"], dtype=np.float32)[..., :3]
        turn = _matrix(params["to_world"], 4)[:3, :3]
        if np.abs(turn.T @ turn - np.eye(3)).max() > 1e-5:
            raise Unsupported("an environment map whose to_world is more than a rotation")
        H, W = data.shape[:2]
        node = (data.astype(np.float64) @ np.array([0.212671, 0.715160, 0.072169])) * np.sin(np.arange(H) * (math.pi / (H - 1)))[:, None]
        node[:, -1] = node[:, 0]
        cell = .25 * (node[:-1, :-1] + node[:-1, 1:] + node[1:, :-1] + node[1:, 1:])
        if not cell.sum() > 0:
            raise Unsupported("an environment map without light")
        row = cell.sum(1)
        inside = np.cumsum(cell, 1) / np.where(row > 0, row, 1.)[:, None]
        inside[row <= 0] = np.arange(1, W) / (W - 1)
        return dict(data=data, turn=np.stack((turn, np.linalg.inv(turn))), node=node / cell.mean(), row=np.cumsum(row) / row.sum(), cell=inside, scale=float(_numbers(params["scale"])[0]))

    def given(self, program, world=0):
        return program.struct("Scene", world=world, pose=None, shape=None, lamp=None, **self.members)

    def _measure(self):
        """The gate's measurement: every material against its plugin at some thousand pairs of directions and texture coordinates, the radiance of every area
        light at such texture coordinates, the environment against its plugin at some thousand directions. Returns {name: largest difference by the size of the
        value}; raises Unsupported for a material or an area light above AGREES, and for an environment that is above it in more than a hundredth of the directions or
        above a tenth of it in the mean."""
        adapter, given, out, why = self.adapter, self.given(self.program), {}, []
        n = 4096
        gen = torch.Generator(device="cuda").manual_seed(11)
        off = lambda a, b, floor: float(((a - b).abs() / (b.abs() + floor)).max())
        for k, bsdf in enumerate(self.bsdfs):
            if int(self.members["material"][k, 0]) == KINDS.index("body"):                          # (no material: its numbers are the adapter's)
                continue
            matter = self.members["matter"][k]
            glossy = int(self.members["material"][k, 0]) != KINDS.index("diffuse")
            wi, wo = direction_pairs(n, float(matter[F_ALPHA]) if glossy else None, seed=k, index=float(matter[F_ETA]) if int(self.members["material"][k, 0]) == KINDS.index("glass") else None)
            uv = (3 * torch.rand((n, 2), generator=gen, device="cuda") - 1).contiguous()
            value, density, reflectance = responses(self.program, given, torch.full((n,), k, dtype=torch.int32, device="cuda"), uv, wi, wo)
            expected, pdf, colour = plugin_response(adapter, bsdf, uv, wi, wo)
            apart = max(off(value, expected, 1e-3 * float(expected.abs().mean()) + 1e-9), off(density, pdf, 1e-3 * float(pdf.abs().mean()) + 1e-9), off(reflectance, colour, 1e-3))
            out[self.material_ids[k] or f"material {k}"] = apart
            if not apart <= AGREES:
                why.append(f"{self.material_ids[k] or 'a material'}: the kernels' material is {apart:.1e} off Mitsuba's (a texture that is not bilinear and repeated, or an option of the plugin that is not read)")
        for k, (kind, shape, _, _, texture) in enumerate(self.members["light"].tolist() if self.emitters else ()):
            if LIGHTS[kind] != "area":
                continue
            uv, name = (3 * torch.rand((n, 2), generator=gen, device="cuda") - 1).contiguous(), self.shape_ids[shape]
            radiance = self.members["glow"][k, G_RADIANCE:G_RADIANCE + 3].double().expand(n, 3)
            if texture >= 0:
                radiance, = _empty(n, 3)
                self.program.texels(n, given, texture, uv, radiance)
            expected = plugin_glow(adapter, self.emitters[k], uv)
            apart = out[f"light {name}"] = off(radiance.double(), expected, 1e-3 * float(expected.abs().mean()) + 1e-9)
            if not apart <= AGREES:
                why.append(f"{name}: the radiance of the kernels' light is {apart:.1e} off Mitsuba's (a bitmap that is not bilinear and repeated)")
        if self.sky is not None:
            d = torch.nn.functional.normalize(torch.randn((n, 3), generator=gen, device="cuda"), dim=1).contiguous()
            L, _ = skies(self.program, given, d)
            expected, _ = plugin_sky(adapter, self.emitters[self.sky], d)
            each = ((L - expected).abs() / (expected.abs() + 1e-3 * float(expected.abs().mean()) + 1e-9)).max(1).values
            apart = out["environment"] = float(each.max())
            # between a bright texel and a dark neighbour the last bits of a direction's place on the map show (1e-4 of a texel, measured): a few such directions
            # are no reason to refuse a map, a difference everywhere is
            if not (float(each.mean()) <= .1 * AGREES and float((each > AGREES).double().mean()) <= .01):
                why.append(f"the environment: the kernels' radiance is {float(each.mean()):.1e} off Mitsuba's in the mean, {apart:.1e} at most")
        if why:
            raise Unsupported("; ".join(why))
        return out


def supported(adapter):
    """(True, "") where the kernels of scene_kernel.cuh answer for the adapter's scene as Mitsuba does, else (False, why not): every shape, material,
    texture and emitter that they do not know, and every material, light or environment whose answers they do not reproduce. A caller that gets False keeps
    the path through Mitsuba. The work is done once an adapter (it reads the whole scene and measures its materials: a second or two); ``renew`` before it asks again
    after an edit."""
    kept = adapter.__dict__
    if "_kernel_parts" not in kept:
        try:
            kept["_kernel_parts"] = _Parts(adapter)
        except Unsupported as e:
            kept["_kernel_parts"] = str(e)
    return (False, kept["_kernel_parts"]) if isinstance(kept["_kernel_parts"], str) else (True, "")


def forget(adapter):
    """The tables of an adapter's scene are read again by whoever asks next."""
    adapter.__dict__.pop("_kernel_parts", None)


def renew(adapter):
    """``forget`` where a value of a material, a texture or an emitter was replaced since the tables were read (no launch, some microseconds a material): for whoever makes
    something new of the scene. What has the former tables, a KernelScene, keeps them. (A scene that was refused stays refused until ``forget``: it was for the kinds of its
    plugins, which no edit of a value changes, or for an answer that the kernels do not reproduce.)"""
    parts = adapter.__dict__.get("_kernel_parts")
    if isinstance(parts, _Parts) and (parts.watch.edited() or parts.watch_materials.edited()):
        forget(adapter)


# ---------------------------------------------------------------------------------------------------- launches of the module's own kernels
def _pieces(x, most):
    """The triangles x [n, 3, 3] in at most ``most`` parts (lists of numbers), each half of another one, cut across the axis that leaves the smallest boxes: the part with the largest box first, as long as the boxes of the two halves have together less than
    three quarters of its surface."""
    low, high = x.min(1), x.max(1)

    def surface(some):
        a, b, c = high[some].max(0) - low[some].min(0)
        return a * b + b * c + c * a

    def halves(some):
        orders = (some[np.argsort(low[some, axis] + high[some, axis], kind="stable")] for axis in range(3))
        return min(((order[:len(order) // 2], order[len(order) // 2:]) for order in orders), key=lambda two: surface(two[0]) + surface(two[1]))
    open_, done = [np.arange(len(x))], []
    while open_ and len(open_) + len(done) < most:
        some = open_.pop(int(np.argmax([surface(part) for part in open_])))
        two = halves(some) if len(some) > 1 else None
        if two is None or not surface(two[0]) + surface(two[1]) < .75 * surface(some):
            done.append(some)
        else:
            open_ += two
    return open_ + done


def _empty(n, *widths, dtype=torch.float32):
    return [torch.empty((n, w) if w > 1 else n, dtype=dtype, device="cuda") for w in widths]


def responses(program, given, material, uv, wi, wo):
    """(f(wi, wo) cos(wo) [n, 3], the density of wo given wi [n], Mitsuba's diffuse reflectance [n, 3]) of material[lane] (int32) at uv, float64."""
    value, density, reflectance = _empty(len(uv), 3, 1, 3)
    program.responses(len(uv), given, material, uv, wi, wo, value, density, reflectance)
    return value.double(), density.double(), reflectance.double()


def skies(program, given, d, at=None):
    """(radiance from outside the scene against the unit directions d [n, 3], the density with which a direction towards the emitters is d [n], at the points at [n, 3] (None: the origin)), float64."""
    L, density = _empty(len(d), 3, 1)
    program.skies(len(d), given, d, at, L, density)
    return L.double(), density.double()


class KernelScene:
    """The scene of an adapter at the poses of its carrier, for kernels. See the module text.

    shape_ids, material_ids: the names of the shapes and of the materials by their numbers in the kernels; surface: of every shape the carrier's
    surface that it is, or -1 (a tensor on the device); loose: the shapes that move; bodies: these, those that move together in one list; kinds: of every shape the bit of its body."""

    def __init__(self, adapter, carrier, loose=()):
        renew(adapter)
        ok, why = supported(adapter)
        if not ok:
            raise Unsupported(why)
        parts = self.parts = adapter._kernel_parts
        self.adapter, self.carrier, self.program = adapter, carrier, parts.program
        self.shape_ids, self.material_ids, self.measured = parts.shape_ids, parts.material_ids, parts.measured
        rows, self._on_carrier = [], []
        self._stood, self._undone = (np.tile(np.eye(4), (len(self.shape_ids), 1, 1)) for _ in range(2))          # of every shape on the carrier where it was loaded, and what undoes that
        for k, (name, s) in enumerate(zip(self.shape_ids, parts.shapes)):
            i = carrier.index.get(name, -1)
            if i >= 0:
                loaded = torch.as_tensor(carrier.specs[i].to_world, dtype=torch.float64).reshape(4, 4).cpu()
                self._stood[k], self._undone[k] = loaded.numpy(), torch.linalg.inv(loaded).numpy()
                self._on_carrier.append((k, i))
            two = i >= 0 and bool(getattr(carrier.specs[i], "two_sided", False))
            rows.append((parts.first_face[k], s["flags"] | TWO_SIDED * two, s["material"], s.get("light", -1), i))
        self.surface = upload(np.array([row[4] for row in rows]), torch.int32)
        self._shape = upload(np.array(rows, dtype=np.int64), torch.int32)
        self._poses = np.tile(np.eye(4, dtype=np.float64)[:3], (len(rows), 1, 1))
        self.pose = torch.empty((len(rows), 3, 4), dtype=torch.float32, device="cuda")
        self.lamp = None                                                            # Scene.lamp (None: nothing shines)
        if parts.members["glow"] is not None:
            self._glow, self._lamps = (parts.members[k].cpu().numpy().astype(np.float64) for k in ("glow", "light"))
            self.lamp = torch.empty((len(self._glow), 8), dtype=torch.float32, device="cuda")
        self._pairs, self._taken = np.array(self._on_carrier, dtype=np.int64).reshape(-1, 2).T, -1           # (shapes, their surfaces); the last of the carrier's edits that is in the poses (SurfaceCarrier.standing)
        self._seen, self._revision, self._given, self._kernels = {}, None, {}, {}
        unknown = [name for name in loose if name not in self.shape_ids]
        if unknown:
            raise ValueError(f"no shapes of the scene: {unknown}")
        self._numbers_of = {name: k for k, name in enumerate(self.shape_ids)}
        self._patches = np.zeros(len(rows), dtype=np.int64)                         # the carrier's patches on every shape
        many = np.bincount(carrier.patch_surface.cpu().numpy(), minlength=len(carrier.specs))
        for k, i in self._on_carrier:
            self._patches[k] = many[i]
        self.loose, self.bodies, self.kinds, self._begun, self._meshes, self._still, self._group, self.structures, self.divisions = [], [], None, set(), {}, None, None, 0, 0
        self._corners = self._pieces = None                                         # (moving_boxes, body_boxes)
        self._divide([self.shape_ids.index(name) for name in loose] + self._read_poses(), small=True)
        self._place()

    # ------------------------------------------------------------------------------------------------ poses
    def _read_poses(self):
        """Takes the carrier's present poses. Returns the shapes whose pose is another one than before."""
        car, moved = self.carrier, []
        to_world, stamp = car.standing()
        shapes, surfaces = self._pairs
        new = stamp[surfaces] > self._taken
        self._taken = stamp.max(initial=0)
        if new.any():
            some = shapes[new]
            world = to_world[surfaces[new]]
            pose = (world @ self._undone[some])[:, :3]
            pose[(world == self._stood[some]).all((1, 2))] = np.eye(4)[:3]                                            # (where it was loaded: no motion, to the bit)
            other = (pose != self._poses[some]).any((1, 2))
            moved = some[other].tolist()
            self._poses[moved] = pose[other]
        for name, pose in getattr(car, "beside", {}).items():
            k = self._numbers_of[name]
            if self._seen.get(k) is not pose:
                self._seen[k] = pose
                if not np.array_equal(pose[:3], self._poses[k]):
                    self._poses[k] = pose[:3]
                    moved.append(k)
        self._revision = car.pose_revision
        return moved

    def _part(self, k):
        parts = self.parts
        return (parts.positions[parts.first_vertex[k]:parts.first_vertex[k + 1]], parts.local[parts.first_face[k]:parts.first_face[k + 1]], int(parts.first_face[k]))

    def _alike(self, shapes):
        """These shapes in lists of those whose poses are the same."""
        out, all_ = [], self._poses[shapes]
        if len(shapes) > 1 and (np.abs(all_ - all_[0]).max((1, 2)) <= TOGETHER * np.maximum(1., np.abs(all_[:, :, 3]).max(1))).all():         # (as nearly always: a body that goes on as one)
            return [list(shapes)]
        for k in shapes:
            near = TOGETHER * max(1., np.abs(self._poses[k][:, 3]).max())
            for group in out:
                if np.abs(self._poses[group[0]] - self._poses[k]).max() <= near:
                    group.append(k)
                    break
            else:
                out.append([k])
        return out

    def _divide(self, moved, small=False):
        """Takes notice of the shapes ``moved``: those that never did leave the structure of the shapes that stand, and those that do it by the same motion become one body; a body whose shapes part goes to pieces."""
        moved, bodies = sorted(set(moved)), []
        starting = [k for k in moved if k not in self._begun and not np.array_equal(self._poses[k], np.eye(4)[:3])]
        self._begun.update(starting)
        for body in ([k for k in body if k not in starting] for body in self.bodies):
            bodies += self._alike(body) if len(body) > 1 and not set(moved).isdisjoint(body) else [body] if body else []
        bodies = sorted(bodies + self._alike(starting) + [[k] for k in moved if k not in self._begun and k not in self.loose])
        if bodies == self.bodies and self.structures:
            return
        loose = sorted(k for body in bodies for k in body)
        if loose != self.loose or not self.structures:
            still = sorted(set(range(len(self.shape_ids))) - set(loose))
            self._still = Mesh(parts=[self._part(k) for k in still], small=small) if still else None
            self.structures += 1
        self._meshes = {tuple(body): self._meshes.get(tuple(body)) or Mesh(parts=[self._part(k) for k in body], small=small) for body in bodies}
        self.loose, self.bodies = loose, bodies
        self._group = Group(([self._still] if self._still is not None else []) + [self._meshes[tuple(body)] for body in bodies])
        kinds = np.where(np.isin(np.arange(len(self.shape_ids)), loose), REST, STANDING)
        large = sorted((body for body in bodies if self._patches[body].any()), key=lambda body: -self._patches[body].sum())[:BODIES]
        for b, body in enumerate(sorted(large)):
            kinds[body] = 2 << b
        if self.kinds is None or not np.array_equal(kinds, self.kinds):
            self.kinds = kinds
            self.divisions += 1

    def _place(self):
        for body in self.bodies:
            self._poses[body] = self._poses[body[0]]                                # (the same to the bit)
        self.pose.copy_(upload(self._poses, torch.float32))                         # (by way of the device: a copy from the host into a tensor waits for what runs)
        if self.lamp is not None:
            self.lamp.copy_(upload(self._choices(), torch.float32))
        still = [np.eye(4)[None, :3]] if self._still is not None else []
        rows = np.concatenate(still + [self._poses[[body[0] for body in self.bodies]]]) if self.bodies else np.concatenate(still)
        self._group.place(rows, [STANDING] * len(still) + [self.kinds[body[0]] for body in self.bodies])
        for given in self._given.values():
            given.set(world=self._group.handle)
        self.placed = torch.cuda.Event()                                            # for work of another stream: it waits for the structure of the present poses alone
        self.placed.record()

    def _choices(self):
        """[lights, 8]: Scene.lamp at the present poses (scene_kernel.cuh, pull)."""
        glow, kind, shape = self._glow, self._lamps[:, LIGHT.index("kind")].astype(int), self._lamps[:, LIGHT.index("shape")].astype(int)
        area = kind == LIGHTS.index("area")
        m = self._poses[np.where(area, shape, 0)]
        out = np.zeros((len(glow), 8))
        out[:, :3] = np.einsum("nij,nj->ni", m[:, :, :3], glow[:, G_MIDDLE:G_MIDDLE + 3]) + m[:, :, 3]
        out[:, 4:7] = np.einsum("nij,nj->ni", m[:, :, :3], glow[:, G_FACING:G_FACING + 3])
        out[:, 3], out[:, 7] = glow[:, G_MEAN] * np.where(area, glow[:, G_AREA], math.pi), np.where(area, glow[:, G_SIZE], -1.)
        return out

    def follow(self):
        """Brings the shapes to the carrier's present poses, for every ``given``. Returns whether anything moved. Without Mitsuba and Dr.Jit: the matrices
        of the moved shapes go to the device, and the boxes of the structures are sorted anew; a shape that moves for the first time and was not named
        as ``loose`` costs one new structure of everything that still stands (some milliseconds), once."""
        if self._revision == self.carrier.pose_revision:
            return False
        moved = self._read_poses()
        if not moved:
            return False
        self._divide(moved)
        self._place()
        return True

    def lights_edited(self):
        """Whether an emitter of the Mitsuba scene, or a shape that is no surface of the carrier (the emitting ones), holds other values than those that the tables were
        read from. No pose of the carrier shows such an edit. It costs some microseconds an emitter."""
        return self.parts.watch.edited()

    def moving_boxes(self, margin=2e-4):
        """[loose, 6] (float64, host): a box of the world around every shape that moves (``loose``) where it stands now, least and largest, wider by ``margin``."""
        if not self.loose:
            return np.zeros((0, 6))
        if self._corners is None or self._corners[0] != self.structures:                                    # (the corners of their boxes where they were loaded)
            self._corners = self.structures, np.array([self._corners_of(self._part(k)[0].cpu().numpy()) for k in self.loose])
        return self._around(self._corners[1], self._poses[self.loose], margin)

    @staticmethod
    def _corners_of(x):
        ends = x.min(0), x.max(0)
        return [[ends[a][0], ends[b][1], ends[c][2]] for a in (0, 1) for b in (0, 1) for c in (0, 1)]

    @staticmethod
    def _around(corners, pose, margin):
        x = np.einsum("nij,nkj->nki", pose[:, :, :3], corners) + pose[:, None, :, 3]
        return np.concatenate((x.min(1) - margin, x.max(1) + margin), 1)

    def body_boxes(self, margin=2e-4):
        """([boxes, 6], the shape of each, how many come first): as moving_boxes, around the shapes that move, and then, for whoever goes past them on a body that has a kind of its own, around those that stand. What such a shape encloses it need not
        touch (a backdrop, the walls of a room), so a shape has as many boxes as it takes until halves of its triangles do not fill much less than all of them do (PARTS at most)."""
        if self._pieces is None or self._pieces[0] != self.divisions:
            of, corners, still = [], [], [k for k in range(len(self.shape_ids)) if self.kinds[k] == STANDING]
            for k in self.loose + (still if ((self.kinds != STANDING) & (self.kinds != REST)).any() else []):
                x, faces, _ = self._part(k)
                x = x.cpu().numpy()[faces.cpu().numpy().reshape(-1, 3)]                                     # [triangles, 3, 3]
                for some in _pieces(x, PARTS):
                    of.append(k), corners.append(self._corners_of(x[some].reshape(-1, 3)))
            self._pieces = self.divisions, np.array(of, dtype=np.int64), np.array(corners).reshape(-1, 8, 3)
        _, of, corners = self._pieces
        return (self._around(corners, self._poses[of], margin) if len(of) else np.zeros((0, 6))), of, int((self.kinds[of] != STANDING).sum())

    @property
    def sides(self):
        """[shapes] uint8: from which side the triangles of a shape are met by a ray that comes out of it: 0: from behind (Hit.back), 1: from the front, by the sign of the volume that they enclose about their middle, 2:
        it is a lamp. No pose is in it."""
        if getattr(self.parts, "sides", None) is None:
            x, face, owner = self.parts.positions.double(), self.parts.members["face"].view(-1, 3).long(), self.parts.members["owner"].view(-1).long()
            corners, n = x[face], len(self.shape_ids)
            add = lambda v: torch.zeros((n, *v.shape[1:]), dtype=v.dtype, device=v.device).index_add_(0, owner, v)
            middle = add(corners.mean(1)) / add(torch.ones_like(corners[:, 0, :1])).clamp_min(1)
            a, b, c = (corners - middle[owner][:, None]).unbind(1)
            volume = add((a * torch.linalg.cross(b, c)).sum(1))
            lamp = torch.tensor([s.get("light", -1) >= 0 for s in self.parts.shapes], device=volume.device)
            self.parts.sides = torch.where(lamp, 2, (volume < 0).int()).to(torch.uint8).contiguous()
        return self.parts.sides

    @property
    def closed(self):
        """[shapes] bool: whether the triangles of a shape close it: along every edge as many go the one way as the other (corners at one place are one corner). What a ray meets first of such a shape from within has the ray's begin in it.
        No pose is in it."""
        if getattr(self.parts, "closed", None) is None:
            x, face, owner = self.parts.positions + 0., self.parts.members["face"].view(-1, 3).long(), self.parts.members["owner"].view(-1).long()     # (+ 0.: there are two zeros)
            corners = torch.cat((x[face].view(-1, 3).contiguous().view(torch.int32), owner[:, None].expand(-1, 3).reshape(-1, 1).to(torch.int32)), 1)
            corner, n = torch.unique(corners, dim=0, return_inverse=True)[1].view(-1, 3), len(corners)
            a, b = corner[:, [0, 1, 2]].reshape(-1), corner[:, [1, 2, 0]].reshape(-1)
            edge, at = torch.unique(torch.minimum(a, b) * n + torch.maximum(a, b), return_inverse=True)
            ways = torch.zeros(len(edge), dtype=torch.long, device=x.device).index_add_(0, at, (a < b).long() - (a > b).long())
            open_ = torch.zeros(len(self.shape_ids), dtype=torch.bool, device=x.device)
            open_[owner[:, None].expand(-1, 3).reshape(-1)[ways[at] != 0]] = True
            self.parts.closed = (~open_).contiguous()
        return self.parts.closed

    @property
    def moving_surfaces(self):
        """The carrier's surfaces among the shapes that move (``loose``)."""
        moving = set(self.loose)
        return [i for k, i in self._on_carrier if k in moving]

    @property
    def surface_kinds(self):
        """[surfaces of the carrier]: the kind of the body that each belongs to (``kinds``)."""
        out = np.full(len(self.carrier.specs), REST)
        for k, i in self._on_carrier:
            out[i] = self.kinds[k]
        return out

    @property
    def lights_move(self):
        """Whether an emitter is among the shapes that move."""
        return any(self.parts.shapes[k].get("light", -1) >= 0 for k in self.loose)

    @property
    def moving_lights(self):
        """[lights] bool: the emitters among the shapes that move."""
        out = np.zeros(len(self.parts.emitters), dtype=bool)
        out[[light for k in self.loose for light in (self.parts.shapes[k].get("light", -1),) if light >= 0]] = True
        return out

    # ------------------------------------------------------------------------------------------------ for kernels
    @property
    def handle(self):
        """What a ray asks (``Scene.world``): holds until the next follow() that moves anything."""
        return self._group.handle

    def given(self, program=None):
        """The kernels' ``Scene`` for a program whose source includes scene_kernel.cuh (default: the module's own). One for a program; follow() keeps it
        up to date."""
        program = self.program if program is None else program
        if program not in self._given:
            self._given[program] = program.struct("Scene", world=self._group.handle, pose=self.pose, shape=self._shape, lamp=self.lamp, **self.parts.members)
        return self._given[program]

    def _run(self, name, n, *args):
        if name not in self._kernels:
            self._kernels[name] = ray_kernel(self.program, name)
        self._kernels[name](n, self.given(), *args)

    # ------------------------------------------------------------------------------------------------ the module's own kernels (scene_kernel.cu)
    def meets(self, o, d, far=1e30, oriented=False):
        """What the rays from o along d [n, 3] (float32) meet first: which [n, 6] int32 (shape, triangle of the shape, material, light, carrier surface, flags;
        all -1: nothing) and where [n, 20] float32 (distance, point, normal of the triangle, shading normal, tangents s and t, uv, the weights of the hit).
        oriented: the surface as tracer::face leaves it for the ray (tracing.facing)."""
        which, where = torch.empty((len(o), 6), dtype=torch.int32, device="cuda"), torch.empty((len(o), 20), dtype=torch.float32, device="cuda")
        self._run("meets", len(o), o, d, far, int(oriented), which, where)
        return which, where

    def wander(self, shape, p, d, seed, steps=512, lanes=1 << 16):
        """Light inside the body of the medium that the shape of this name bounds, from the points p of its boundary along d [n, 3] (scene_kernel.cu, wander): (where it leaves [n, 3], along what [n, 3], what is left of it
        after a collision [n, 3], through which triangle [n], -1: it does not leave). lanes: of a launch; one takes as long as its longest way."""
        n, p, d = len(p), p.to(torch.float32).contiguous(), d.to(torch.float32).contiguous()
        where, to, flux = _empty(n, 3, 3, 3)
        prim, k = torch.empty(n, dtype=torch.int32, device="cuda"), self.shape_ids.index(shape)
        for first in range(0, n, lanes):
            some = slice(first, first + lanes)
            self._run("wander", min(lanes, n - first), k, p[some], d[some], steps, first, int(seed) & 0xffffffff, where[some], to[some], flux[some], prim[some])
        return where, to, flux, prim

    def free_ways(self, o, d, far):
        """Whether nothing lies on o + s d, 0 < s < far [n]."""
        free = torch.empty(len(o), dtype=torch.bool, device="cuda")
        self._run("free_ways", len(o), o, d, far, free)
        return free

    def direct(self, o, d, samples=1, seed=0):
        """The light that the rays from o along the unit directions d see at their first hit without a further bounce [n, 3] (scene_kernel.cu, ``direct``)."""
        L = torch.zeros((len(o), 3), dtype=torch.float32, device="cuda")
        self._run("direct", len(o), o, d, samples, seed, L)
        return L

    def addressed(self, o, d):
        """The carrier's address of the first hits of the rays, found in the kernel that traces them: (patch [n] (-1: no carrier surface; -2: left to
        SurfaceCarrier.address_by_charts), direction bin [n], q [n, 4], cosine [n], (carrier surface, triangle) [n, 2])."""
        from ..geometry.mesh_address import mesh_address
        n, charts = len(o), mesh_address(self.carrier)
        if charts is None:
            raise Unsupported("a carrier without atlas charts with tables")
        patch, bins = (torch.empty(n, dtype=torch.int64, device="cuda") for _ in range(2))
        q, cosine, hit = torch.empty((n, 4), dtype=torch.float64, device="cuda"), torch.empty(n, dtype=torch.float64, device="cuda"), torch.empty((n, 2), dtype=torch.int32, device="cuda")
        self._run("addressed", n, charts.given_to(self.program), o, d, patch, bins, q, cosine, hit)
        return patch, bins, q, cosine, hit

    def vertex(self, o, d, to):
        """The work of a path's vertex for every ray, for its time: the hit, its surface, its material for the direction back and ``to`` [n, 3]; the sum of the value's channels [n]."""
        out = torch.empty(len(o), dtype=torch.float32, device="cuda")
        self._run("vertex", len(o), o, d, to, out)
        return out

    def found(self, o, d):
        """What the rays from o along the unit directions d find of the emitters: (radiance towards o [n, 3], the density with which a direction drawn at o
        towards the emitters is d [n]), float64."""
        L, density = _empty(len(o), 3, 1)
        self._run("found", len(o), o, d, L, density)
        return L.double(), density.double()

    def responses(self, material, uv, wi, wo):
        """``responses`` of the module for this scene."""
        return responses(self.program, self.given(), material, uv, wi, wo)

    def scatters(self, material, uv, wi, r, light=False):
        """Directions drawn from material[lane] at uv for wi with the numbers r [n, 3]: (wo [n, 3], weight [n, 3], density [n], from the glossy part [n]). light: for flux that comes from a source (glass)."""
        wo, weight, density = _empty(len(uv), 3, 3, 1)
        shiny = torch.empty(len(uv), dtype=torch.bool, device="cuda")
        self.program.scatters(len(uv), self.given(), material, uv, wi, r, int(light), wo, weight, density, shiny)
        return wo.double(), weight.double(), density.double(), shiny

    def texels(self, texture, uv):
        """A texture of the scene at uv [n, 2]: RGB [n, 3]."""
        rgb, = _empty(len(uv), 3)
        self.program.texels(len(uv), self.given(), texture, uv, rgb)
        return rgb

    def skies(self, d, at=None):
        """``skies`` of the module for this scene."""
        return skies(self.program, self.given(), d, at)

    def choices(self, p):
        """The probabilities with which the emitters are drawn at the points p [n, 3] (float32): [n, lights] (scene_kernel.cuh, Choice: among several by what each can bring to the point)."""
        by, = _empty(len(p), int(len(self.parts.members["light"])))
        self.program.choices(len(p), self.given(), p, by)
        return by.double()

    def glows(self, p, r):
        """Directions drawn from the points p towards the emitters with the numbers r [n, 3]: (d [n, 3], radiance [n, 3], density [n], distance [n], light [n])."""
        d, L, both = _empty(len(p), 3, 3, 2)
        light = torch.empty(len(p), dtype=torch.int32, device="cuda")
        self.program.glows(len(p), self.given(), p, r, d, L, both, light)
        return d, L.double(), both[:, 0].double(), both[:, 1].double(), light

    def numbers(self, n, dimension, seed, first=0):
        """The random numbers of the lanes first .. first + n in a dimension, for a seed [n]."""
        out, = _empty(n, 1)
        self.program.numbers(n, first, dimension, seed, out)
        return out

    # ------------------------------------------------------------------------------------------------ against Mitsuba
    def shape_of(self, si):
        """The number that the kernels give the shape of every hit of Mitsuba (a tensor; -1 for a miss)."""
        mi, dr = self.adapter.mi, self.adapter.dr
        if getattr(self, "_table", None) is None:
            table = torch.full((max(self.parts.registry) + 1,), -1, dtype=torch.int64)
            for registry, k in self.parts.registry.items():
                table[registry] = k
            self._table = table.cuda()
        registry = dr.reinterpret_array_v(mi.UInt32, si.shape).torch().long()
        return torch.where(si.is_valid().torch().bool(), self._table[registry.clamp(0, len(self._table) - 1)], -1)
