"""Carrier surfaces of a loaded Mitsuba scene.

``surface_specs`` turns the shapes of an unchanged scene into carrier surfaces: triangle meshes become 'mesh'
surfaces with their own vertices, faces and (where the scene shades smoothly) vertex normals; rectangles and
spheres stay analytic primitives. The scene is not modified. Mitsuba keeps mesh vertices in world space, so
the reference transform of a mesh surface is the identity and a later rigid edit is expressed relative to it
(``MeshSceneAdapter.place``).

Which shapes are carrier surfaces is decided by what they do physically, not by their names:
  * a shape whose BSDF transmits (dielectrics) is not a reflecting carrier surface (reported as 'transmissive');
  * an emitter shape absorbs in the packet transport of this package (reported as 'emitter');
  * every other shape is a carrier surface. It is two-sided when its BSDF scatters on the back side. The back
    side of a two-sided mesh gets patches when ``back`` is 'two_sided', or, with 'open', only when the mesh is
    not closed (the back of a closed surface cannot be reached from outside it).
"""

import weakref
from dataclasses import dataclass

import numpy as np

from ..geometry.mesh import MeshData, closed
from ..geometry.surfaces import SurfaceSpec

IDENTITY = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
_stands = weakref.WeakKeyDictionary()           # a loaded scene -> where its meshes stand (_Stands): of the scene, so that every adapter of it knows


class _Stands:
    """Where the meshes of a loaded Mitsuba scene stand. loaded: {shape id: its vertices and normals as loaded}, of those that were moved; behind: {shape id: the
    pose that an edit gave the carrier and Mitsuba's scene does not have}."""

    def __init__(self):
        self.loaded, self.behind = {}, {}


@dataclass(frozen=True)
class ShapeRecord:
    """What became of one scene shape: its id, class ('mesh', 'rect', 'sphere'), role and a few facts."""

    shape_id: str
    kind: str
    role: str                 # 'surface', 'emitter', 'transmissive' or 'unsupported'
    two_sided: bool
    closed: object
    triangles: int
    smooth: bool
    bsdf: str


def _array(value, dtype, width):
    return np.array(value, dtype=dtype).reshape(-1, width)


def _matrix(transform):
    return tuple(tuple(float(x) for x in row) for row in np.array(transform.matrix, np.float64).reshape(4, 4))


def _kind(shape):
    if shape.is_mesh():
        return "mesh"
    name = type(shape).__name__ + " " + str(shape)[:24]
    for key, kind in (("Rectangle", "rect"), ("Sphere", "sphere")):
        if key in name:
            return kind
    return "unsupported"


def budget_sizes(scene, patch_size, per_surface):
    """{shape id: patch size} for the shapes whose area holds more than ``per_surface`` patches of the scene's patch
    size: their patch size grows to sqrt(area / per_surface). One declared number for every surface of a scene: no
    surface takes more than about that many patches per side (a mesh may exceed it by its normal classes and its
    partly filled cells)."""
    out = {}
    for shape in scene.shapes():
        area = float(np.array(shape.surface_area()).reshape(-1)[0])
        if area > per_surface * patch_size * patch_size:
            out[shape.id()] = float(np.sqrt(area / per_surface))
    return out


def _texcoords(params, vertices):
    """[V, 2] texture coordinates of a mesh, or None when it has none."""
    if "vertex_texcoords" not in params.keys():
        return None
    try:
        uv = np.asarray(params["vertex_texcoords"], np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    return uv.reshape(-1, 2) if uv.size == 2 * vertices and vertices else None


def surface_specs(scene, mi, patch_size, *, back="open", sizes=None, mesh=None, domains=()):
    """(specs, records) for a loaded Mitsuba scene. ``mi`` is the mitsuba module with its variant set.

    patch_size: world edge length of a patch. sizes: optional {shape id: patch size} overrides, a declared
    per-surface budget. back: 'open' or 'two_sided' (see the module text). mesh: optional chart options of the mesh
    surfaces (SurfaceSpec fields chart, frame, sweep, partition, atlas). A loaded mesh has its vertices in the world,
    so its object frame is the world at load, and a later pose is relative to that. The texture coordinates of a mesh
    that has them are passed on with it (MeshData.uv); only the atlas partition reads them. domains: ids of transmissive
    shapes that are optical domains; their boundaries are carrier surfaces (role 'domain')."""
    if back not in ("open", "two_sided"):
        raise ValueError("back must be 'open' or 'two_sided'")
    specs, records = [], []
    for shape in scene.shapes():
        sid, kind = shape.id(), _kind(shape)
        bsdf = shape.bsdf()
        flags = int(bsdf.flags())
        transmits = bool(flags & int(mi.BSDFFlags.Transmission))
        two = bool(flags & int(mi.BSDFFlags.BackSide)) and not transmits
        role = "emitter" if shape.is_emitter() else "transmissive" if transmits else "surface"
        if role == "transmissive" and sid in domains:
            role = "domain"
        if kind == "unsupported":
            role = "unsupported"
        size = float((sizes or {}).get(sid, patch_size))
        params = mi.traverse(shape)
        triangles, smooth, is_closed = 0, False, None
        if kind == "mesh":
            V = _array(params["vertex_positions"], np.float64, 3)
            F = _array(params["faces"], np.int64, 3)
            triangles = len(F)
            smooth = bool(shape.has_vertex_normals())
            is_closed = closed(V, F)
            if role in ("surface", "domain"):
                N = _array(params["vertex_normals"], np.float64, 3) if smooth else None
                specs.append(SurfaceSpec(sid, "mesh", IDENTITY, size, MeshData(V, F, N, _texcoords(params, len(V))),
                                         two and (back == "two_sided" or not is_closed), **(mesh or {})))
        elif role in ("surface", "domain"):
            specs.append(SurfaceSpec(sid, kind, _matrix(params["to_world"]), size, None, two and kind == "rect"))
        records.append(ShapeRecord(sid, kind, role, two, is_closed, triangles, smooth, str(bsdf).split("[")[0].strip() + ":" + bsdf.id()))
    return specs, records


def emitter_specs(scene, mi):
    """[(SurfaceSpec, RGB radiance)] of the area emitters on analytic shapes with a constant emitted radiance: one
    patch each, for relations that hold the emitting surfaces after the carrier's (coflo.transport.link_coupling).
    Other emitters (meshes, textured radiance, the environment) are not listed."""
    out = []
    for shape in scene.shapes():
        kind = _kind(shape)
        if not shape.is_emitter() or kind in ("mesh", "unsupported"):
            continue
        params = mi.traverse(shape.emitter())
        if "radiance.value" not in params.keys():
            continue
        m = _matrix(mi.traverse(shape)["to_world"])
        size = 2 * max(float(np.linalg.norm(np.asarray(m, np.float64).reshape(4, 4)[:3, k])) for k in range(3))
        out.append((SurfaceSpec(shape.id(), kind, m, size), tuple(float(v) for v in np.asarray(params["radiance.value"], np.float64).reshape(-1)[:3])))
    return out


class BsdfResponse:
    """Physical response of the scene's own Mitsuba BSDF in the local shading frame of oriented hits.

    Light-side (importance) use samples the plugin in importance mode and evaluates f(w_light, w_out) cos with
    si.wi on the light side (the adjoint, for the reciprocal reflective BSDFs handled here). Reflection only: a
    sampled direction below the surface is not a valid response. This is a reference operator, not a learned one.
    """

    def __init__(self, si, mi):
        self.si, self.mi = si, mi
        self.bsdf = si.bsdf()

    def sample(self, wi, u1, u2, active, importance=False):
        mi = self.mi
        si = mi.SurfaceInteraction3f(self.si)
        si.wi = wi
        mode = mi.TransportMode.Importance if importance else mi.TransportMode.Radiance
        bs, weight = self.bsdf.sample(mi.BSDFContext(mode), si, u1, u2, active)
        valid = active & (bs.pdf > 0) & (bs.wo.z > 1e-7)
        return bs.wo, bs.pdf, mi.Color3f(weight), valid

    def eval(self, wi, wo, active, importance=False):
        mi = self.mi
        si = mi.SurfaceInteraction3f(self.si)
        si.wi = wi
        mode = mi.TransportMode.Importance if importance else mi.TransportMode.Radiance
        return mi.Color3f(self.bsdf.eval(mi.BSDFContext(mode), si, wo, active))

    def sample_density(self, wi, u1, u2, active, importance=False):
        """sample() with the density of the drawn direction per solid angle: infinite for a delta event."""
        import drjit as dr
        mi = self.mi
        si = mi.SurfaceInteraction3f(self.si)
        si.wi = wi
        mode = mi.TransportMode.Importance if importance else mi.TransportMode.Radiance
        bs, weight = self.bsdf.sample(mi.BSDFContext(mode), si, u1, u2, active)
        valid = active & (bs.pdf > 0) & (bs.wo.z > 1e-7)
        pdf = dr.select(mi.has_flag(bs.sampled_type, mi.BSDFFlags.Delta), dr.inf, bs.pdf)
        return bs.wo, pdf, mi.Color3f(weight), valid

    def eval_pdf(self, wi, wo, active, importance=False):
        """(f cos(wo), density of drawing wo per solid angle) of the response without its delta events."""
        mi = self.mi
        si = mi.SurfaceInteraction3f(self.si)
        si.wi = wi
        mode = mi.TransportMode.Importance if importance else mi.TransportMode.Radiance
        value, pdf = self.bsdf.eval_pdf(mi.BSDFContext(mode), si, wo, active)
        return mi.Color3f(value), pdf

    def delta(self, active):
        """Hits whose whole response is a delta distribution in direction (no diffuse or glossy component)."""
        mi = self.mi
        flags = self.bsdf.flags()
        return active & mi.has_flag(flags, mi.BSDFFlags.Delta) & ~mi.has_flag(flags, mi.BSDFFlags.Smooth)


class MeshSceneAdapter:
    """Scene adapter (coflo.scene contract) of an unchanged, loaded Mitsuba scene with its own sensor.

    Every reflecting shape is a carrier surface (``surface_specs``); the physical response is the scene's own
    BSDF; the camera is the scene's sensor with a box pixel filter (rays are drawn uniformly inside each pixel)
    at the film's resolution, which need not be square.

    ``scene`` is the Mitsuba scene, at the poses of the carrier. A rigid edit (``place``) can leave it behind, for a renderer whose passes run on the
    scene for kernels (coflo.physical.scene_kernel) and need nothing of Mitsuba's; whatever asks for ``scene`` then gets an error in place of
    a picture of the former poses, until ``catch_up``. ``mitsuba_scene`` is the same object wherever it stands: for its plugins, not for its rays.
    """

    medium = None
    spots = ()

    def __init__(self, scene, patch_size, *, back="open", sizes=None, sensor=0, budget=None, mesh=None, dielectric=None):
        """budget: optional largest number of patches per surface by area (budget_sizes); sizes: explicit
        {shape id: patch size}, which take precedence. mesh: chart options of the mesh surfaces (surface_specs).
        dielectric: None, or dict(shape_id, max_internal) naming the closed transmissive shape that is the dielectric
        domain (coflo.physical.tracing.dielectric_walk); its boundary is then a carrier surface."""
        import drjit as dr
        import mitsuba as mi
        import torch
        self.mi, self.dr = mi, dr
        self.scene = scene
        self.sizes = dict(budget_sizes(scene, patch_size, budget) if budget else {})
        self.sizes.update(sizes or {})
        if dielectric is not None:
            self.dielectric = dict(dielectric)
        self.specs, self.records = surface_specs(scene, mi, patch_size, back=back, sizes=self.sizes, mesh=mesh,
                                                 domains=(dielectric["shape_id"],) if dielectric is not None else ())
        self.emitters = emitter_specs(scene, mi)
        self.sensor = scene.sensors()[sensor]
        size = self.sensor.film().crop_size()
        self.resolution = (int(size[0]), int(size[1]))
        index = {s.shape_id: i for i, s in enumerate(self.specs)}
        ids = [(int(dr.reinterpret_array_v(mi.UInt32, mi.ShapePtr(shape))[0]), index.get(shape.id(), len(self.specs)))
               for shape in scene.shapes()]
        table = torch.full((max(i for i, _ in ids) + 1,), len(self.specs), dtype=torch.int32, device="cuda")
        for registry, spec in ids:
            table[registry] = spec
        self._table = mi.UInt32(mi.Int32(table))

    @property
    def scene(self):
        if self.behind:
            raise RuntimeError(f"Mitsuba's scene does not stand at the carrier's poses: the last edits left it where it was (place(.., mitsuba=False) of {', '.join(sorted(self._stands.behind))}). "
                               "What asks it for rays needs catch_up() first, or an edit with mitsuba=True")
        return self.mitsuba_scene

    @scene.setter
    def scene(self, scene):
        self.mitsuba_scene, self._params, self._stands = scene, None, _stands.setdefault(scene, _Stands())

    @property
    def behind(self):
        """Whether Mitsuba's scene was left behind the carrier by an edit (place)."""
        return bool(self._stands.behind)

    @property
    def _loaded(self):
        return self._stands.loaded

    def shape_index(self, si):
        """Spec index of each hit (len(specs) for a miss and for shapes outside the carrier)."""
        mi, dr = self.mi, self.dr
        registry = dr.reinterpret_array_v(mi.UInt32, si.shape)
        return dr.select(si.is_valid(), dr.gather(mi.UInt32, self._table, registry, si.is_valid()), mi.UInt32(len(self.specs)))

    def bind(self, si, active):
        return BsdfResponse(si, self.mi)

    def reseed(self, value):
        """No stochastic material plugin."""

    def place(self, carrier, poses, mitsuba=True):
        """A rigid edit of the loaded scene and of its carrier in place. poses: {id of a mesh shape: [4, 4], the map from where the shape was loaded to where it
        is to stand}. A shape that is no surface of the carrier, an emitter, goes along with the carrier's poses (``carrier.beside``: {id: its pose}). The vertices are moved on the device, from their loaded positions, so that no error adds up over a series of edits.
        mitsuba: False moves the carrier alone. Mitsuba's scene then DOES NOT STAND AT THE CARRIER'S POSES: it stays where it was, and ``scene`` raises an error, until
        catch_up() or an edit with mitsuba=True. For passes that run on the scene for kernels, which follows the carrier (FirstHitRenderer.on_kernels says
        whether all of a renderer's do): moving the vertices, making the ray tracing structures of Mitsuba and its emitters' bounds anew took 8 ms of a frame of the Dining Room
        (WL150B). A Mitsuba scene that the caller holds himself (to path trace it) is not guarded: ask ``behind``."""
        if not poses:
            return self.catch_up() if mitsuba else None
        names, matrices = list(poses), np.stack([np.asarray(pose, np.float64).reshape(4, 4) for pose in poses.values()])
        poses = dict(zip(names, matrices))
        if "_meshes_beside" not in self.__dict__:
            self._meshes_beside = {s.id() for s in self.mitsuba_scene.shapes() if s.is_mesh() and s.is_emitter()} - set(carrier.index)
        kept = self.__dict__.get("_placing")                                    # (nearly always the same shapes as at the last edit)
        if kept is None or kept[0] is not carrier or kept[1] is not carrier.specs or kept[2] != names:
            for name in names:
                if name not in self._meshes_beside and (name not in carrier.index or carrier.specs[carrier.index[name]].kind != "mesh"):
                    raise KeyError(f"{name}: no mesh among the carrier's surfaces, and no emitter")
            rows = [k for k, name in enumerate(names) if name in carrier.index]
            on = [carrier.index[names[k]] for k in rows]
            frames = np.array([np.asarray(carrier.specs[i].to_world, np.float64).reshape(4, 4) for i in on]).reshape(-1, 4, 4)     # (a surface can be described in a frame of its own)
            kept = self._placing = carrier, carrier.specs, names, np.array(rows, dtype=np.int64), np.array(on, dtype=np.int64), frames
        self._stands.behind.update(poses)
        if mitsuba:
            self.catch_up()
        rows, on, frames = kept[3:]
        if len(rows):
            carrier.move(on, matrices[rows] @ frames)
        beside = carrier.__dict__.setdefault("beside", {})
        for name in poses.keys() & self._meshes_beside:
            if not np.array_equal(beside.get(name, IDENTITY), poses[name]):
                beside[name] = poses[name]
                carrier.pose_revision += 1

    def _called(self, name):
        """What a mesh is called among the parameters of Mitsuba's scene: its id, or, where the file gave it none, something else, found by its vertices."""
        names = self.__dict__.setdefault("_names", {})
        if name not in names:
            end, params = ".vertex_positions", self._params
            names[name] = name
            if name + end not in params:
                own = self.mi.traverse(next(s for s in self.mitsuba_scene.shapes() if s.id() == name))[end[1:]].index
                names[name] = next(key[:-len(end)] for key in params.keys() if key.endswith(end) and params[key].index == own)
        return names[name]

    def catch_up(self):
        """Brings Mitsuba's scene to the poses that edits with mitsuba=False gave the carrier. Returns whether it was behind."""
        mi, dr, poses = self.mi, self.dr, self._stands.behind
        if not poses:
            return False
        if self._params is None:
            self._params = mi.traverse(self.mitsuba_scene)
        params, normals = self._params, {}
        for name, pose in poses.items():
            keys = tuple(f"{self._called(name)}.{what}" for what in ("vertex_positions", "vertex_normals"))
            if name not in self._loaded:
                shaded = keys[1] in params and dr.width(params[keys[1]]) > 0
                self._loaded[name] = (dr.unravel(mi.Point3f, mi.Float(params[keys[0]])), dr.unravel(mi.Normal3f, mi.Float(params[keys[1]])) if shaded else None)
            at, n = self._loaded[name]
            m = mi.Transform4f(pose)
            params[keys[0]] = dr.ravel(m @ at)
            if n is not None:
                normals[keys[1]] = dr.ravel(m @ n)
        params.update()
        if normals:                                     # Mitsuba makes new normals for a mesh whose vertices moved: the asset's own ones go in after that
            for key, n in normals.items():
                params[key] = n
            params.update()
        poses.clear()
        return True

    def rays(self, seed, spp):
        mi, dr = self.mi, self.dr
        width, height = self.resolution
        count = width * height * spp
        pixel = dr.arange(mi.UInt32, count) // spp
        v0, v1 = mi.sample_tea_32(dr.opaque(mi.UInt32, seed & 0xffffffff), dr.arange(mi.UInt32, count))
        gen = mi.PCG32(size=count, initstate=mi.UInt64(v0) | (mi.UInt64(v1) << 32), initseq=mi.UInt64(v1))
        uv = mi.Point2f((mi.Float(pixel % width) + gen.next_float32()) / width,
                        (mi.Float(pixel // width) + gen.next_float32()) / height)
        ray, _ = self.sensor.sample_ray(0., .5, uv, mi.Point2f(.5))
        return mi.Ray3f(ray), pixel

    def pinhole(self):
        """(origin, forward, right * sx, up * sy): direction ~ forward + x right + y up, x = 2u - 1, y = 1 - 2v."""
        mi = self.mi
        d = lambda u, v: np.array(self.sensor.sample_ray(0., .5, mi.Point2f(u, v), mi.Point2f(.5))[0].d, np.float64).reshape(3)
        origin = np.array(self.sensor.world_transform().matrix, np.float64).reshape(4, 4)[:3, 3]
        f = d(.5, .5)
        r, u = d(1., .5), d(.5, 0.)
        return origin, f, r / r.dot(f) - f, u / u.dot(f) - f


def _bsdf_signature(mi, bsdf):
    """Hash of a BSDF's plugin structure and parameter values (texture data included), without its id."""
    import hashlib
    h = hashlib.sha1()
    text = str(bsdf)
    if bsdf.id():
        text = text.replace(bsdf.id(), "")
    h.update(text.encode("utf8"))
    params = mi.traverse(bsdf)
    for name in sorted(params.keys()):
        h.update(name.encode("utf8"))
        try:
            h.update(np.ascontiguousarray(np.array(params[name])).tobytes())
        except Exception:
            h.update(str(params[name]).encode("utf8"))
    return h.hexdigest()


class MaterialGroups:
    """Material groups of a mesh-scene adapter on its carrier: one group per distinct BSDF of the carrier surfaces.

    group_scale(patch, q) -> (group, RGB scale) is the material-group contract of the spatial weights. A shape has one
    BSDF, so the group of a point is that of its surface. The scale is 1, except for a BSDF with a textured diffuse
    reflectance: there it is the BSDF's diffuse reflectance at the point (``eval_diffuse_reflectance``), so the group's
    operator is compiled once, divided by the scale at its representative point, and the texture enters through the
    scale. For a textured BSDF that also has an untextured lobe (a plastic coat) the scale multiplies that lobe too:
    this is a stated limit of the (group, scale) contract, not corrected here.
    """

    def __init__(self, adapter, carrier):
        import torch
        mi, dr = adapter.mi, adapter.dr
        self.adapter, self.carrier = adapter, carrier
        shapes = {sh.id(): sh for sh in adapter.scene.shapes()}
        keys, self.info, of_spec, self.bsdfs, seen = {}, [], [], {}, {}
        for spec in adapter.specs:
            bsdf = shapes[spec.shape_id].bsdf()
            pointer = int(dr.reinterpret_array_v(mi.UInt32, mi.BSDFPtr(bsdf))[0])
            if pointer not in seen:
                seen[pointer] = _bsdf_signature(mi, bsdf)
            key = seen[pointer]                 # BSDF objects with the same plugins and parameter values are one group
            if key not in keys:
                keys[key] = len(self.info)
                names = list(mi.traverse(bsdf).keys())
                textured = any(k.endswith("reflectance.data") and "specular" not in k for k in names)
                self.info.append(dict(group=len(self.info), bsdf=str(bsdf).split("[")[0].strip(), id=bsdf.id(), textured=textured,
                                      surfaces=[], ids=[], text=str(bsdf)))
                self.bsdfs[keys[key]] = bsdf
            info = self.info[keys[key]]
            info["surfaces"].append(spec.shape_id)
            if bsdf.id() not in info["ids"]:
                info["ids"].append(bsdf.id())
            of_spec.append(keys[key])
        self.of_spec = torch.tensor(of_spec, dtype=torch.long, device=carrier.device)
        self.textured = torch.tensor([g["textured"] for g in self.info], dtype=torch.bool, device=carrier.device)
        self.patch_group = self.of_spec[carrier.patch_surface]
        self.missed = [0, 0]                 # texture lookups that did not land on the patch's surface, of all lookups

    def __len__(self):
        return len(self.info)

    def group_scale(self, patch, q):
        import torch
        from .interop import bool_torch, index_torch, to_dr3, to_torch_rgb
        mi = self.adapter.mi
        car = self.carrier
        group = self.patch_group[patch]
        scale = torch.ones(len(patch), 3, dtype=torch.float64, device=car.device)
        rows = torch.nonzero(self.textured[group])[:, 0]
        if len(rows):
            p, n, _ = car.rays(patch[rows], torch.zeros_like(patch[rows]), q[rows])
            ray = mi.Ray3f(to_dr3(p + n * 1e-3, mi.Point3f), to_dr3(-n))
            si = self.adapter.scene.ray_intersect(ray)
            same = bool_torch(si.is_valid()) & (index_torch(self.adapter.shape_index(si)) == car.patch_surface[patch[rows]])
            value = to_torch_rgb(mi.Color3f(si.bsdf().eval_diffuse_reflectance(si, si.is_valid())))
            self.missed[0] += int((~same).sum())
            self.missed[1] += len(rows)
            if (~same).any():               # a lookup that left the surface takes the mean of its group's valid lookups
                g = group[rows]
                total = torch.zeros(len(self.info), 3, dtype=torch.float64, device=car.device).index_add_(0, g[same], value[same])
                count = torch.zeros(len(self.info), dtype=torch.float64, device=car.device).index_add_(0, g[same], torch.ones_like(value[same][:, 0]))
                mean = total / count.clamp_min(1)[:, None]
                value = torch.where(same[:, None], value, mean[g])
            scale[rows] = value.clamp_min(1e-4)
        return group, scale

    def at_hit(self, si, index, active):
        """group_scale at a surface interaction of the adapter's scene (a camera's hit on carrier surface ``index``):
        (group mi.Int32, scale mi.Color3f), without the lookup of the point from its address."""
        mi, dr = self.adapter.mi, self.adapter.dr
        if getattr(self, "_hit_tables", None) is None:
            table = lambda t: mi.UInt32([int(v) for v in t.tolist()] + [0])                 # one more: indices past the specs
            self._hit_tables = (table(self.of_spec), table(self.textured[self.of_spec]))
        groups, textured = self._hit_tables
        i = dr.minimum(index, len(self.of_spec))
        group = mi.Int32(dr.gather(mi.UInt32, groups, i, active))
        scale = mi.Color3f(1.)
        if bool(self.textured.any()):
            own = active & dr.neq(dr.gather(mi.UInt32, textured, i, active), 0)
            value = dr.maximum(mi.Color3f(si.bsdf().eval_diffuse_reflectance(si, own)), 1e-4)
            scale = dr.select(own, value, scale)
        return group, scale

    def coverage(self):
        """[(group, patches)]: the patches of every group."""
        import torch
        return [(g, torch.nonzero(self.patch_group == g)[:, 0]) for g in range(len(self.info))]

    def _lands(self, patch, q):
        """Whether the probe ray of operator compilation (from 1e-3 above the point, along -n) hits the patch's own
        surface: it does not where another surface lies within that distance."""
        import torch
        from .interop import bool_torch, index_torch, to_dr3
        mi, car = self.adapter.mi, self.carrier
        p, n, _ = car.rays(patch, torch.zeros_like(patch), q)
        si = self.adapter.scene.ray_intersect(mi.Ray3f(to_dr3(p + n * 1e-3, mi.Point3f), to_dr3(-n)))
        return bool_torch(si.is_valid()) & (index_torch(self.adapter.shape_index(si)) == car.patch_surface[patch])

    def _answers(self, patch, q, directions=64):
        """Whether the response that operator compilation asks at these points gives any light: the hit of the probe
        ray as coflo.physical.response_sampling.point_response makes it (from 1e-3 above the point along -n, oriented
        by ``facing``), the adapter's own response in importance mode, asked for ``directions`` directions of the
        patch's side (a fixed lattice, by projected solid angle; no number of a generator is used). False where all
        of them are refused or weigh nothing: a patch of a one-sided material whose surface shows its back to the
        patch's side (the shading normal against the patch's normal) refuses every one of them."""
        import math
        import torch
        from .interop import bool_torch, rng, to_dr3, to_torch_rgb
        from .tracing import facing, sided
        mi, car, a = self.adapter.mi, self.carrier, self.adapter
        N, D = len(patch), int(directions)
        if not N:
            return torch.zeros(0, dtype=torch.bool, device=car.device)
        p, _, _ = car.rays(patch, torch.zeros_like(patch), q)
        _, _, _, t, b, nn = car.locate(car.patch_surface[patch], p, patch=patch)
        k = torch.arange(D, dtype=torch.float64, device=car.device)
        r, phi = torch.sqrt((k + .5) / D), 2 * math.pi * torch.frac(k * (math.sqrt(5.) - 1) / 2)
        local = torch.stack((r * torch.cos(phi), r * torch.sin(phi), torch.sqrt(1 - r * r)), 1)           # [D, 3]
        world = (local[None, :, 0, None] * t[:, None] + local[None, :, 1, None] * b[:, None] + local[None, :, 2, None] * nn[:, None]).reshape(N * D, 3)
        origin, down = (p + nn * 1e-3)[:, None].expand(N, D, 3).reshape(N * D, 3), (-nn)[:, None].expand(N, D, 3).reshape(N * D, 3)
        ray = mi.Ray3f(to_dr3(origin, mi.Point3f), to_dr3(down))
        si = a.scene.ray_intersect(ray)
        active = si.is_valid()
        if sided(a):
            si = facing(a, si, a.shape_index(si), ray.d)
        wi = si.to_local(to_dr3(world))
        gen = rng(N * D, 179)
        _, _, weight, valid = a.bind(si, active).sample(wi, gen.next_float32(), mi.Point2f(gen.next_float32(), gen.next_float32()), active & (wi.z > 1e-7), importance=True)
        lit = bool_torch(valid & active) & (to_torch_rgb(weight).sum(1) > 0)
        return lit.view(N, D).any(1)

    def representatives(self, per_group=1, seed=0, candidates=16, answering=True):
        """{group: [(patch, q, scale)]}: patch-centre points among the group's largest patches (seeded order), taking
        the first candidates whose probe ray lands on the group's own surface and whose response answers there
        (``_answers``), then those that land and answer nothing, then the rest. Groups for which none of the candidates
        lands are listed in ``unverified`` (their first candidates are used); groups whose first representative
        answers nothing (a material that gives no light back: a null surface, a black one; or no candidate that lands
        shows its front) in ``silent``.

        A candidate that lands and answers keeps its place among those that do: where the representatives of a group
        all answered, they are the same as with ``answering=False``, which is the order of before worklog 179 (the
        first candidates that land, whether they answer or not)."""
        import torch
        car = self.carrier
        gen = torch.Generator(device=car.device).manual_seed(int(seed))
        out, self.unverified, self.silent = {}, [], []
        for g, patches in self.coverage():
            if not len(patches):
                continue
            area = car.patch_area[patches]
            big = patches[area >= .5 * area.max()]
            pick = big[torch.randperm(len(big), generator=gen, device=car.device)[:max(candidates, per_group)]]
            q = torch.full((len(pick), 4), .5, dtype=torch.float64, device=car.device)
            good = self._lands(pick, q)
            if int(good.sum()) < min(per_group, len(pick)):
                self.unverified.append(g)
            order = torch.cat((torch.nonzero(good)[:, 0], torch.nonzero(~good)[:, 0]))
            if answering:
                lit = torch.zeros_like(good)
                lit[good] = self._answers(pick[good], q[good])
                order = torch.cat((torch.nonzero(lit)[:, 0], torch.nonzero(good & ~lit)[:, 0], torch.nonzero(~good)[:, 0]))
                if not bool(lit[order[0]]):
                    self.silent.append(g)
            order = order[:per_group]
            pick, q = pick[order], q[order]
            _, scale = self.group_scale(pick, q)
            out[g] = [(int(p), [.5, .5, .5, .5], s.tolist()) for p, s in zip(pick, scale)]
        return out
