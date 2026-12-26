"""CoFLO backend of the playground: the canonical transport path of WL139 Phase D, driven interactively.

Per camera frame (TransportCamera, unchanged), by the readout in force (`readout`, default: the scene's):
  first     trace   EMIT, L1 (emitters and the physical n = 1) and the read records at the first hit whose response
                    is not a delta distribution (TransportCamera.trace_first, the default readout of CoFLO). In a
                    scene with delta events (glass, a mirror, a lobe narrower than a direction bin) L1 also holds the
                    source's light that comes through them, from ray records traced once after every edit
                    (_delta_chains)
            read    the resident outgoing state at those records (n >= 2)
  second    trace   EMIT, L1, L2 (physical n = 1, 2) and the x2 query records (glass scene: the same integrals through
                    glass_camera.GlassCamera)
            read    the resident outgoing state at those records (n >= 3)

Per state build: patch relations and patch geometry, medium operator, then the state the viewport reads,
T = single + explicit + learned:

  first     as one state, coflo.transport.compose.coflo_total:
            s -> q = S s -> E1 = C q -> E = generator(geometry, s) -> G = S (E1 + E) -> T = S (E1 + C G)
            on split states (coflo.transport.split_states): a patch with a diffuse response holds no direction. The
            responses, the read response and the generator's response features belong to the surfaces and not to their
            poses: made once per scene and kept through every edit (_surfaces). The generator's factors are kept as well;
            after an edit those are made again that no longer hold (coflo.transport.kept_factors, `factors`)
            The last response is the read response of coflo.transport.material_readout: the camera reads T at the
            surface point itself, so the material group and scale of that point are applied at the read.
            C comes from the link relation of the carrier (`coupling`, _linked), else from traced packets. With a
            medium kernel the camera follows the unscattered crossing of the medium itself and reads the scattered
            term alone on its boundary (_through). The glass takes and gives its light on the boundary's lattices
            (state interface); the source's light through delta events is left to the camera (_delta_chains)
  second    coflo.transport.compose.coflo_response, summed as its states arrive:
            s -> q = S s -> E1 = C q -> single = S E1 -> E = generator(geometry, s) -> learned = S C S E -> explicit = S C single

With a medium the rows of q on the medium boundary are kept as well. A scene without a trained generator (cushion)
has T = b_2 + b_3 + ... instead: every order explicitly from the one before it (first: explicit_total, summed on the
incident side; second: explicit_orders, the diagnostic arm the WL141 batches use). Depending on the free device
memory the state is formed on the device or on the host (`state_memory`); the stage timings say which.
"""

import traceback

import numpy as np

from . import scenes
from .camera import PinholeRays
from .engine import Aborted

OUTGOING_PER_BIN = 5 * 5 * 11 * 11      # hat nodes of an outgoing (5, 11) state per (patch, bin)
# the link relation of the coupling C (coflo.transport.links.LinkRelation; the "level 1" settings of WL145A)
LINKS = dict(eps=1., max_level=6, vis_level=1, r0=1, eps_r=4., max_r=1)
# with the link coupling: leave the parts of patches that objects rest on out of the states (coflo.transport.exposure)
EXPOSURE = True
# The camera keeps the material (group, scale) of its read points in the records, so the read state does not look
# every point up again (TransportCamera ``material``).
HIT_MATERIAL = True
# How far the token of a patch may be, relative, from the one that its generator factors were made from, or its frame turned
# (radians), before they are made again (coflo.transport.kept_factors.KeptFactors, tolerance).
FACTOR_TOLERANCE = .1
# The device memory that torch leaves to Dr.Jit (source packets, chains, the camera's frames). With less left, both
# allocators give the memory they hold unused back to the driver.
ROOM = 3 << 30


class SubsetField:
    """Rows of an outgoing state on a subset of patches, read like a FunctionalField (reads elsewhere give zero)."""

    def __init__(self, like, patches, rows):
        """like: an outgoing state of these lattices, or the readout of a read state."""
        import torch
        from coflo.transport.field import _node_volume
        car = like.carrier
        self.carrier, self.lattice, self._node_volume = car, like.lattice, _node_volume(like.lattice, rows.device)
        self.values = rows
        self.row = torch.full((car.NP,), -1, dtype=torch.long, device=rows.device)
        self.row[patches] = torch.arange(len(patches), device=rows.device)

    def radiance(self, patch, bins, q):
        import torch
        node, weight = self.lattice.stencil(q)
        row = self.row[patch]
        ok = row >= 0
        cell = row.clamp_min(0) * self.carrier.NB + bins
        local = self.values[cell[:, None] * self.lattice.per + node].to(torch.float64)
        density = (local / self._node_volume[node][:, :, None] * weight[:, :, None]).sum(1)
        measure = self.carrier.patch_area[patch] * self.carrier.bin_projected[bins]
        return (density / measure[:, None] * ok[:, None]).to(self.values.dtype)


class ZeroOnPatches:
    """A Global generator whose incident state is zero on the given patches (the glass boundary of the glass scene:
    its generator was trained with the targets there removed, so its output there is unconstrained)."""

    def __init__(self, generator, patches):
        self._g, self._zero = generator, patches
        self.zero_patches = patches             # as coflo.transport.split_states.SplitResponse.global_incident asks it

    def __getattr__(self, name):
        return getattr(self._g, name)

    def decode(self, t, geo, z, patches):
        e = self._g.decode(t, geo, z, patches)
        return e * (~self._zero[patches]).to(e.dtype).view(-1, 1, 1, 1)


class CofloBackend:
    def __init__(self, scene="near", resolution=256, checkpoints=None, edit_mode="inplace", state_memory="auto",
                 generator=True, components=True, partition="atlas", readout=None, coupling=None, factors="kept"):
        """coupling: how the state build applies C. "links": from the link relation of the carrier (closed form, no
        sampling noise; kept between builds and brought up to date after edits); "traced": packets traced off the
        outgoing state. Default: links where the build can use them (see _linked), else traced.
        factors: "kept": the generator's factors of the direction bins are kept between the builds, and after an edit made again
        on the patches whose inputs have changed by more than FACTOR_TOLERANCE (first-hit readout with the link coupling);
        "new": all factors are made at every build."""
        if state_memory not in ("auto", "device", "host"):
            raise ValueError(state_memory)
        if readout not in (None, "first", "second"):
            raise ValueError(readout)
        if coupling not in (None, "links", "traced"):
            raise ValueError(coupling)
        if factors not in ("kept", "new"):
            raise ValueError(factors)
        self.factors = factors
        self.coupling, self.link, self._link_revision = coupling, None, None
        self.chains, self._edits, self._chains_of = None, 0, None
        self._kept = None                       # what belongs to the scene's surfaces and not to their poses (_surfaces)
        self._source = None                     # the source state's points on them (_source_points)
        self.scene = scenes.make(scene, resolution, edit_mode, partition)      # sets the Mitsuba variant
        self.readout = readout or self.scene.readout
        import torch
        self.torch = torch
        self.state_memory = state_memory
        self.comp = self._prepare(scenes.load_components(self.scene.family, checkpoints, generator)) if components else None
        self.cam = PinholeRays(resolution, self.scene.up)
        self.cam.set(self.scene.default_camera())
        self._attach()
        self.T_dev = None           # resident state T = single + explicit + learned, on the device
        self.read = None            # MaterialReadout of the resident state when it is a read state (first-hit readout)
        self.T_host = None          # host copy of the state that was resident before the running build
        self.q_rows = self.s_rows = self.q_patches = None       # q and Single-flight rows on the medium boundary
        self.last_mode = None
        self._describe = dict(self.scene.describe(), edit_mode=self.scene.edit_mode, readout=self.readout,
                              coupling="links" if self._linked() else "traced", factors=self.factors,
                              components=None if self.comp is None else self.comp["files"],
                              patches=int(self.scene.car.NP), patch_surfaces=self._patch_surfaces(),
                              state_bytes=int(self._field_bytes()))

    # ------------------------------------------------------------------------------------------ description
    def _attach(self):
        """The viewport camera replaces the adapter's own camera rays (the adapter may have been rebuilt)."""
        fx = self.scene.fx
        fx.rays, fx.pinhole, fx.resolution = self.cam.rays, self.cam.pinhole, self.cam.resolution

    def _prepare(self, comp):
        """The learned components as the builds use them: the angular operators by azimuth offset
        (coflo.transport.operator.RotationOperator, a fifteenth of the memory; every response of these scenes is
        invariant under a turn about the normal) and the generator's descriptors of them."""
        from coflo.transport.generator import response_features
        from coflo.transport.operator import rotation_operators
        with self.torch.no_grad():
            if comp["generator"] is not None:
                comp["features"] = {g: response_features(K) for g, K in comp["operators"].items()}
            comp["operators"] = rotation_operators(comp["operators"], self.scene.car)
        return comp

    def _surfaces(self, settings, progress=lambda stage: None):
        """What belongs to the surfaces and objects of the scene's carrier and not to their poses (first-hit readout):
        the split responses with the spatial weights, the read response, the generator's response features per patch,
        the response of a medium or of a glass object from boundary to boundary. Made once per carrier: an edit moves
        surfaces, it does not change them. The spatial weights are therefore the same in every round of the running mean, and take four times
        the samples per node of the setting."""
        from coflo.training import global_training as GT
        from coflo.transport.delta_chains import chain_surfaces
        from coflo.transport.operator import SpatialWeights
        from coflo.transport.split_states import SplitResponse
        car, comp, per_node = self.scene.car, self.comp, 4 * int(settings.spatial_per_node)
        scale = self.scene.group_scale()
        kept = self._kept
        if kept is None or kept["car"] is not car or kept["per_node"] != per_node:
            with self.torch.no_grad():
                medium = None if kept is None or kept["car"] is not car else kept["medium"]
                if medium is None and comp["kernel"] is not None:
                    progress("medium response")
                    medium = self._medium(compiled=True)
                elif medium is None and comp.get("boundary_net") is not None:
                    from coflo.transport.domain_factor import CompiledDomain
                    progress("glass response")
                    medium = CompiledDomain(self.scene.dielectric(comp["boundary_net"], "state"))
                states = SplitResponse(car, comp["operators"], SpatialWeights(car, 7, 5, scale, per_node=per_node, seed=2), domains=(medium,))
                unread = chain_surfaces(self.scene.fx, car)[car.patch_surface]     # the camera continues its paths there
                kept = dict(car=car, per_node=per_node, states=states, read=states.readout(unread), features=None, medium=medium)
                if comp["generator"] is not None:
                    kept["features"] = GT.patch_response_features(car, scale, comp["operators"], comp["features"])
            self._kept = kept
        kept["read"].group_scale = scale        # the function is bound to the scene's current objects
        return kept

    def _source_points(self):
        """The points of the current carrier at which the source state is asked (first-hit readout), made once."""
        from coflo.transport.direct_source import DirectSource
        if self._source is None or self._source.car is not self.scene.car:
            self._source = DirectSource(self.scene.car)
        return self._source

    def _with_kept_factors(self, kept, generator):
        """The generator of a first-hit build with its factors kept from build to build (``factors``), or the generator itself where
        they are not kept. Its factors belong to the surfaces in ``kept`` (_surfaces()), which hold them."""
        from coflo.transport.kept_factors import KeptFactors, keeps_factors
        if generator is None or self.factors != "kept" or not self._linked() or not keeps_factors(generator):
            return generator
        if kept.get("factors") is None:
            kept["factors"] = KeptFactors(generator, kept["states"], FACTOR_TOLERANCE)
        return kept["factors"]

    def _medium(self, compiled=False):
        """The operator of the scene's medium for the current pose; compiled: with its scattered response made once,
        for every pose."""
        from coflo.transport import medium as MD
        fx = self.scene.fx
        spec, to_object = self.scene.medium_parts()
        operator = MD.medium_operator(self.scene.car, spec, self.comp["kernel"], to_object, fx.medium["sigma"])
        if compiled:
            from coflo.transport.medium_factor import compiled_medium
            operator = compiled_medium(operator, fx)
        return operator

    def _field_bytes(self):
        read = self.read if self.read is not None else None if self._kept is None else self._kept["read"]
        return self.scene.car.NP * self.scene.car.NB * OUTGOING_PER_BIN * 3 * 4 if read is None else read.nbytes()

    def describe(self):
        return dict(self._describe, edit_mode=self.scene.edit_mode, edit_fallback=self.scene.fallback)

    def config(self):
        return self.scene.config()

    def default_config(self):
        return self.scene.default_config()

    def default_camera(self):
        return self.scene.default_camera()

    def camera(self):
        return dict(self.cam.camera)

    def validate(self, config):
        return self.scene.validate(config)

    # ------------------------------------------------------------------------------------------ edits
    def apply_scene(self, config):
        t = self.scene.apply(config)
        self._edits += 1
        self._attach()
        if self.read is not None:           # the resident read state is read through the current scene and carrier
            self.read.carrier, self.read.group_scale = self.scene.car, self.scene.group_scale()
        return t

    def set_camera(self, camera):
        self.cam.set(camera)

    def set_resolution(self, resolution):
        self.cam.resolution = int(resolution)
        self.scene.set_resolution(resolution)
        self._attach()

    def ids(self):
        import drjit as dr
        fx, res = self.scene.fx, self.cam.resolution
        ray, _ = self.cam.rays(0, 1, jitter=False)
        si = fx.scene.ray_intersect(ray)
        index = dr.select(si.is_valid(), fx.shape_index(si), len(fx.specs))
        spec = np.array(index).astype(np.int64).reshape(res, res)
        out = np.full((res, res), 255, np.uint8)
        for s, o in self.scene.spec_object.items():
            out[spec == s] = o
        return out

    def _patch_surfaces(self):
        """[surface id, first patch, patch count] of every carrier surface (its patches are numbered consecutively)."""
        car = self.scene.car
        count = np.bincount(car.patch_surface.cpu().numpy(), minlength=len(car.specs))
        first = np.concatenate(([0], np.cumsum(count)[:-1]))
        return [[s.shape_id, int(a), int(n)] for s, a, n in zip(car.specs, first, count)]

    def patches(self):
        """int32 [res, res]: carrier patch seen at each pixel centre, by the lookup the state is read with (-1: no
        carrier surface, i.e. an emitter or nothing)."""
        import drjit as dr
        import mitsuba as mi
        from coflo.physical.interop import bool_torch, index_torch, to_torch3
        from coflo.physical.tracing import facing
        fx, car, res = self.scene.fx, self.scene.car, self.cam.resolution
        ray, pixel = self.cam.rays(0, 1, jitter=False)
        si = fx.scene.ray_intersect(ray)
        index = fx.shape_index(si)
        facing(fx, si, index, ray.d)
        ok = si.is_valid() & (index < len(fx.specs)) & dr.eq(si.emitter(fx.scene, si.is_valid()), None)
        rows = self.torch.nonzero(bool_torch(ok))[:, 0]
        out = self.torch.full((res * res,), -1, dtype=self.torch.int32, device="cuda")
        if len(rows):
            pick = lambda x: x[rows]
            patch = car.locate(pick(index_torch(index)), pick(to_torch3(si.p)), pick(to_torch3(si.to_world(si.wi))),
                               pick(index_torch(si.prim_index)))[0]
            out[pick(index_torch(pixel))] = patch.to(self.torch.int32)
        return out.reshape(res, res).cpu().numpy()

    # ------------------------------------------------------------------------------------------ frames
    sequenced = True        # trace() takes sequence=(key, samples so far): frames that are added up share one key

    def trace(self, spp, seed, sequence=None):
        from coflo.physical.stages import Stages
        stages = Stages()
        chains = self._delta_chains(stages)
        stages.start()
        cam = self.scene.transport_camera(self.cam, spp, seed, min(spp, 16), readout=self.readout,
                                          **(dict(medium_through=True) if self._through() else {}),
                                          **(dict(sequence=sequence) if sequence is not None else {}),
                                          **(dict(chains=chains) if chains is not None else {}))
        if self.readout == "first" and HIT_MATERIAL:
            cam.material = self._hit_material()
        if self.readout == "first":
            # the pass runs as one recorded loop, also where the fixture's own code (the area and the glass room) has
            # switched Dr.Jit's loop recording off for its tracers: the responses of these scenes stay in the kernel
            import drjit as dr
            with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
                base, samples = cam.trace_first()
        else:
            base, samples = cam.trace()
        stages.lap("camera_trace")
        return dict(cam=cam, base=base, samples=samples, stages=stages), {}         # (shade() tells the times of both)

    def _delta_chains(self, stages=None):
        """First-hit readout: the source's light through the scene's delta events at the current configuration
        (coflo.transport.delta_chains), read by the camera and left out of the state (coflo_total, chains=). Traced
        once after every edit, of an object or of a light: for a frame here (``stages``), else by the build, which can do it while the
        device works on other things. None in a scene without such events."""
        if self.readout != "first":
            return None
        from coflo.transport.compose import GLOBAL_CHAIN
        from coflo.transport.delta_chains import DeltaChains
        fx, car = self.scene.fx, self.scene.car
        of, kept = (fx, car, self._edits), self._chains_of
        if kept is None or kept[0] is not fx or kept[1] is not car:
            learned = (self.comp or {}).get("generator") is not None
            chains = DeltaChains(fx, car, **(dict(events=GLOBAL_CHAIN) if learned else {}))
            self.chains = None if chains.empty else chains
        elif self.chains is not None and kept[2] != self._edits:
            self.chains.revision = None                         # (an edit of a light does not show in the carrier's poses)
        self._chains_of = of
        if self.chains is not None and stages is not None and self.chains.revision != car.pose_revision:
            stages.start()
            self.chains.trace()
            stages.lap("delta_chains")
        return self.chains

    def _hit_material(self):
        """The scene's material function for the camera's hits (scenes.Scene.hit_material), made once per fixture."""
        kept = getattr(self, "_material", None)
        if kept is None or kept[0] is not self.scene.fx:
            kept = self._material = (self.scene.fx, self.scene.hit_material())
        return kept[1]

    def _linked(self):
        """Whether the state build takes C from the link relation: the first-hit build as one state (coflo_total /
        explicit_total, which take a coupling object) on a carrier of analytic surfaces and meshes."""
        able = self.readout == "first" and all(s.kind in ("rect", "box", "sphere", "mesh") for s in self.scene.car.specs)
        if self.coupling == "links" and not able:
            raise ValueError("the link coupling needs the first-hit readout on a carrier of analytic surfaces and meshes")
        return able and self.coupling != "traced"

    def _link_coupling(self, stages, progress):
        """The link coupling of the current carrier at its current poses (built once, then updated after edits)."""
        car, fx = self.scene.car, self.scene.fx
        if self.link is None or self.link.car is not car:
            from coflo.physical.interop import release_device_memory
            from coflo.physical.response_sampling import scene_lobes
            from coflo.transport.exposure import scene_exposure
            from coflo.transport.link_coupling import scene_coupling
            progress("link relation")
            self.link = None
            release_device_memory()
            # the parts of the surfaces that objects rest on take no flux and send none (domain boundaries keep
            # their own operators' conventions and are left out)
            skip, comp = None, self.comp or {}
            if comp.get("kernel") is not None:
                skip = car.patch_surface == self.scene.medium_parts()[0]
            elif comp.get("boundary_net") is not None:
                skip = self.scene.glass_patches()
            with stages("exposure"):
                exposure = scene_exposure(fx, car, skip=skip) if EXPOSURE else None
            with stages("link_relation"):
                self.link = scene_coupling(fx, car, source=False, lobes=scene_lobes(fx, car), exposure=exposure, **LINKS)
        elif self._link_revision != (car.pose_revision, self._edits):
            progress("link relation update")
            with stages("link_update"):
                self.link.update(getattr(fx, "emitters", ()))
        self._link_revision = (car.pose_revision, self._edits)
        return self.link

    def _through(self):
        """First-hit readout of a scene with a medium: the camera crosses the medium without scattering itself, and
        the states it reads on the boundary hold the scattered term alone (coflo_total(continued=True))."""
        comp = self.comp or {}
        return self.readout == "first" and comp.get("kernel") is not None and comp.get("boundary_net") is None

    def shade(self, sample):
        from coflo.transport.field import FunctionalField
        torch = self.torch
        res = self.cam.resolution
        cam, base, samples = sample["cam"], sample["base"], sample["samples"]
        image = lambda x: x.reshape(res, res, 3).to(torch.float32).cpu().numpy()
        from coflo.physical.stages import Stages
        stages = Stages()
        stages.take(sample["stages"])
        stages.start()
        first = self.readout == "first"
        direct = image(base["EMIT"] + base["L1"] if first else base["EMIT"] + base["L1"] + base["L2"])
        state = None
        if self.T_dev is not None:
            car = self.scene.car
            T = FunctionalField(car, 5, 11, values=self.T_dev) if self.read is None else self.read.field(self.T_dev)
            high = cam.read(samples, T)         # first hit: T(y, w), n >= 2; second hit: W1 T(x2, -w_i), n >= 3
            state = image(high)
            if self.q_rows is not None and first:
                # medium boundary: a read on it takes every order from the state, so n = 1 is the medium's q there
                low = cam.read(samples, SubsetField(T if self.read is None else self.read, self.q_patches, self.q_rows), medium_only=True)
                state = np.stack([image(low), image(high)])
            elif self.q_rows is not None:
                # medium boundary (transport_camera docstring; the bands of Phase D camera_bands): L2 reads q at x2
                # on the boundary; a first hit on the boundary reads the outgoing states there directly
                # (q: n = 1, single: n = 2, Global: n >= 3)
                Q = SubsetField(T, self.q_patches, self.q_rows)
                single = cam.read(samples, SubsetField(T, self.q_patches, self.s_rows), where="x1")
                low = cam.read(samples, Q, medium_only=True) + cam.read(samples, Q, where="x1") + single
                high = high + cam.read(samples, T, where="x1") - single
                state = np.stack([image(low), image(high)])
        stages.lap("state_read")
        return direct, state, _ms_of(stages)

    # ------------------------------------------------------------------------------------------ state
    def has_state(self):
        return self.T_dev is not None

    def drop_state(self):
        from coflo.physical.interop import release_device_memory
        self.T_dev = self.T_host = self.q_rows = self.s_rows = self.q_patches = self.read = None
        release_device_memory()

    def _free_bytes(self, need):
        """Device memory for a build that needs ``need`` bytes: what the driver has left and what torch holds unused.
        Both allocators give their caches back first when that is not enough, or when Dr.Jit would have too little."""
        from coflo.physical.interop import make_room, release_device_memory
        cuda = self.torch.cuda
        free = lambda: int(cuda.mem_get_info()[0]) + cuda.memory_reserved() - cuda.memory_allocated()
        make_room(ROOM)
        if free() < need:
            release_device_memory()
        return free()

    def build(self, settings, seed, round_index, abort, progress):
        if self.comp is None:
            raise RuntimeError("the backend was created without learned components")
        from coflo.physical.interop import make_room, release_device_memory
        from coflo.physical.stages import Stages
        torch = self.torch
        dev = self.scene.car.device
        stages = Stages()
        if self.readout == "first":
            with stages("surfaces"):
                self._surfaces(settings, progress)
        if self._linked():                  # before the memory plan below: the relation stays on the device
            with torch.no_grad():
                self._link_coupling(stages, progress)
        self._delta_chains()
        field = self._field_bytes()
        # one accumulated state and up to two states inside coflo_response, plus the temporaries of a launch
        need = 3 * field + int(1.5e9) + 400 * int(settings.packets)
        free = self._free_bytes(need)
        evict = False
        if self.state_memory == "device" or (self.state_memory == "auto" and free >= need):
            mode = "device"
        elif self.state_memory == "auto" and self.T_dev is not None and free + field >= need:
            mode, evict = "device", True
        else:
            mode, evict = "host", self.T_dev is not None
        averaging = round_index > 0 and self.T_dev is not None and (self.readout == "first") == (self.read is not None)
        if evict:                           # the previous state waits on the host
            progress("moving the resident state to the host")
            with stages("state_to_host"):
                self.T_host = self.T_dev.cpu()
                self.T_dev = None
                release_device_memory()
        failure = None
        try:
            with torch.no_grad():
                new, q_rows, s_rows, q_patches, read = self._compose(settings, seed, round_index, mode, abort, progress, stages)
        except Aborted as e:
            failure = Aborted(*e.args)
        except Exception as e:
            # a fresh exception without the traceback: the traceback's frames hold the partial states on the device
            failure = RuntimeError(f"state build failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        if failure is not None:
            release_device_memory()
            if evict:                       # the previous state stays the resident one
                self.T_dev = self.T_host.to(dev)
                self.T_host = None
            raise failure
        stages.start()
        make_room(ROOM)
        if mode == "host":
            new = new.to(dev)
        # canonical readout (WL139D fix D): the kept moments are the assembled ones, so every later lumped read is the
        # assembled reconstruction. Assembly is linear and idempotent, so the running mean below stays assembled.
        from coflo.transport.readout import assemble_values
        car = self.scene.car
        # the edge reconstruction is asked for only where it is used: branches without the WL141 readout lack the option
        poles = dict(poles=True) if self.scene.pole_join else {}
        if read is not None:
            field = new if hasattr(new, "assemble") else read.field(new)
            if self._linked() and self.link.exposure is not None:
                field.expose(self.link.exposure)
            new = field.assemble(reconstruct=self.scene.reconstruct, **poles).values
        else:
            assemble_values(new, car, (5, 5, 11, 11), **(dict(reconstruct=True) if self.scene.reconstruct else {}), **poles)
        if q_rows is not None and read is None:             # (else _compose_total has done it)
            assemble_values(q_rows, car, (5, 5, 11, 11), patches=q_patches, **poles)
        if s_rows is not None:
            assemble_values(s_rows, car, (5, 5, 11, 11), patches=q_patches, **poles)
        stages.lap("state_assemble")
        if averaging:                       # running mean over state rounds (independent seeds)
            k = float(round_index)
            old = self.T_host.to(dev) if evict else self.T_dev
            new.mul_(1 / (k + 1)).add_(old, alpha=k / (k + 1))
            del old
            if q_rows is not None and self.q_rows is not None:
                q_rows = q_rows / (k + 1) + self.q_rows * (k / (k + 1))
            if s_rows is not None and self.s_rows is not None:
                s_rows = s_rows / (k + 1) + self.s_rows * (k / (k + 1))
        self.T_dev, self.T_host, self.read = new, None, read
        self.q_rows, self.s_rows, self.q_patches = q_rows, s_rows, q_patches
        make_room(ROOM)
        stages.lap("state_finalize")
        self.last_mode = mode
        return dict(memory_mode=mode + (" (old to host)" if evict else ""), **_ms_of(stages))

    def _compose(self, settings, seed, round_index, mode, abort, progress, stages):
        """The Phase D configuration rebuild and the composition for the current scene. Returns (T, q rows and
        Single-flight rows on the medium boundary or None, medium patches or None, the MaterialReadout of T or None);
        T is on the device (mode 'device'; a read state as its response left it, not assembled) or on the host."""
        from coflo.training import global_training as GT
        from coflo.transport.compose import coflo_response
        from coflo.transport.generator import PatchGeometry
        from coflo.transport.operator import SpatialWeights
        from coflo.transport.relations import form_factors
        torch = self.torch
        sc, comp = self.scene, self.comp
        fx, car, ops = sc.fx, sc.car, comp["operators"]

        def check(stage):
            progress(stage)
            if abort():
                raise Aborted(stage)

        first = self.readout == "first"
        stages.start()
        if first:
            kept = self._surfaces(settings)
        else:
            gs = sc.group_scale()
            spatial = SpatialWeights(car, 7, 5, gs, per_node=settings.spatial_per_node, seed=seed + 2)
        stages.lap("spatial_weights")
        medium = q_patches = None
        if comp["kernel"] is not None:
            medium = kept["medium"] if first else self._medium()
            q_patches = medium.patches
            stages.lap("medium_operator")
        geo, gen = None, comp["generator"]
        if comp.get("boundary_net") is not None:
            # glass: its light on the boundary's lattices for the one state of the first-hit readout, as rays else
            medium = kept["medium"] if first else sc.dielectric(comp["boundary_net"])
            if gen is not None:
                gen = ZeroOnPatches(gen, sc.glass_patches())
            stages.lap("dielectric_operator")
        check("configuration")
        if gen is not None:
            features = kept["features"] if first else GT.patch_response_features(car, gs, ops, comp["features"])
            frame = comp["frame"] or self._frame_of(car)
            if self._linked():
                geo = self.link.patch_geometry(features, frame)
            else:
                geo = PatchGeometry(car, *form_factors(fx, car, settings.relation_rays, seed + 1), features, frame)
            stages.lap("patch_geometry")
            check("relations")
        # no generator: T = b_2 .. b_orders, physically. The second-hit camera reads b_k as path order n = k + 1, the
        # first-hit camera as n = k, so the first-hit state holds one order more for the same orders in the image.
        orders = comp.get("explicit_orders") or 0
        if first:
            return self._compose_total(settings, seed, round_index, mode, check, stages, kept, gen, geo, medium, q_patches,
                                       orders + 1 if orders > 2 else orders)
        last = "explicit" if gen is not None else f"order {orders + 1}" if orders > 2 else "single"
        acc = {"T": None, "q": None, "s": None}
        rows = lambda field: field.values.view(car.NP, -1, 3)[q_patches].reshape(-1, 3).clone()

        def emit(name, field):
            with stages("state_accumulate"):
                if name == "q":
                    if q_patches is not None:
                        acc["q"] = rows(field)
                elif name in ("single", "learned", "explicit") or name.startswith("order"):
                    v = field.values
                    if name == "single" and orders > 2:
                        acc["start"] = v.clone()
                    if name == "single" and q_patches is not None:
                        acc["s"] = rows(field)      # n = 2 at a first hit on the boundary; the rest of T is n >= 3
                    if mode == "device":
                        acc["T"] = v.clone() if acc["T"] is None else acc["T"].add_(v)
                    else:
                        acc["T"] = v.to("cpu", copy=True) if acc["T"] is None else acc["T"].add_(v.cpu())
            if name != last:                 # the last state completes the build: no abort after it
                check(f"state {name}")
            else:
                progress(f"state {name}")

        progress("source")
        timing = coflo_response(fx, car, ops, spatial, emit, launches=settings.launches, packets=settings.packets,
                                seed=seed + 50, generator=gen, geometry=geo, medium=medium)
        for k, v in timing.items():
            stages.told(f"state_{k}", v)
        if orders > 2:
            from coflo.transport.compose import explicit_orders
            from coflo.transport.field import FunctionalField
            with stages("state_orders"):
                start = FunctionalField(car, 5, 11, values=acc.pop("start"))
                run = explicit_orders(fx, car, ops, spatial, start, 2, orders, launches=settings.launches,
                                      packets=settings.packets, seed=seed + 100, medium=medium)
                del start
                for k, field_k in run:                  # b_k is read by the camera as path order n = k + 1
                    emit(f"order {k + 1}", field_k)
                    del field_k
        return acc["T"], acc["q"], acc["s"], q_patches, None

    def _compose_total(self, settings, seed, round_index, mode, check, stages, kept, gen, geo, medium, q_patches, orders):
        """The state of the first-hit readout as one read state (coflo_total; explicit_total without a generator), on
        split states. kept: _surfaces(). The source state takes the round's number in place of the seed: a new build for
        an edited scene asks the same points of the emitters, a further round of the running mean others."""
        from coflo.transport.compose import coflo_total, explicit_total
        from coflo.transport.readout import assemble_values
        fx, car = self.scene.fx, self.scene.car
        states, read, boundary, points, poles = kept["states"], kept["read"], {}, self._source_points(), bool(self.scene.pole_join)
        gen = self._with_kept_factors(kept, gen)

        def emit_q(q):                          # the reader's q on the medium's boundary: the light that the medium scatters, assembled
            if q_patches is not None and states.holds(medium):
                boundary["q"] = read.boundary(q, medium, poles)
            elif q_patches is not None:
                view, rows, _ = q.rows(q_patches)
                boundary["q"] = assemble_values(view[rows].reshape(-1, 3), car, (5, 5, 11, 11), patches=q_patches, **(dict(poles=True) if poles else {}))

        common = dict(launches=settings.launches, packets=settings.packets, seed=seed + 50, medium=medium, emit_q=emit_q,
                      read=read, step=lambda name: check(f"state {name}"), continued=self._through(),
                      coupling=self.link if self._linked() else None, chains=self._delta_chains(), states=states,
                      source=lambda adapter, incident, unread: points.add(adapter, incident, round_index, unread))
        if gen is None and orders > 2:
            R, timing = explicit_total(fx, car, None, None, orders=orders, **common)
        else:
            R, timing = coflo_total(fx, car, None, None, generator=gen, geometry=geo, **common)
        stages.take(timing, "state_")
        return (R if mode == "device" else R.values.cpu()), boundary.get("q"), None, q_patches, read

    def _frame_of(self, car):
        """Centre and half extent of the patch centres (experiments/coflo139/phase_c.frame_of); used only when the
        generator checkpoint does not record its training frame."""
        torch = self.torch
        n = car.NP
        pts, _, _ = car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"),
                             torch.full((n, 4), .5, dtype=torch.float64, device="cuda"))
        lo, hi = pts.min(0).values, pts.max(0).values
        return ((lo + hi) / 2).tolist(), float((hi - lo).max() / 2)

    def memory(self):
        torch = self.torch
        free, total = torch.cuda.mem_get_info()
        return dict(torch_allocated=int(torch.cuda.memory_allocated()), torch_reserved=int(torch.cuda.memory_reserved()),
                    device_free=int(free), device_total=int(total), state_bytes=int(self._field_bytes()),
                    state_memory=self.last_mode, scene_builds=self.scene.scene_builds,
                    scene_build_budget=scenes.SCENE_BUILD_BUDGET, edit_mode=self.scene.edit_mode,
                    edit_fallback=self.scene.fallback)


def _ms_of(stages):
    return {name: round(1000 * seconds, 2) for name, seconds in stages.items()}


def selfcheck(scene="near", resolution=128, spp=8, partition="atlas"):
    """Compares in-place editing with a full rebuild after every movable object was moved once: first-hit object ids,
    the direct image (same camera seed) and the carrier's patch centres. Needs the GPU; loads no learned component."""
    import torch
    out = {}
    backends = {m: CofloBackend(scene, resolution, edit_mode=m, components=False, partition=partition) for m in ("inplace", "rebuild")}
    cfg = backends["inplace"].default_config()
    moved = {}
    for name in cfg:
        for step in (0.12, -0.12, 0.05, -0.05):
            trial = {k: dict(v, pos=list(v["pos"])) for k, v in cfg.items()}
            trial[name]["pos"][0] += step
            if backends["inplace"].validate(trial)[0]:
                cfg, moved[name] = trial, trial[name]
                break
    if not moved:
        raise RuntimeError("no admissible test move found")
    res = {}
    for mode, b in backends.items():
        b.apply_scene(cfg)
        sample, _ = b.trace(spp, 5)
        direct, _, _ = b.shade(sample)
        car = b.scene.car
        n = car.NP
        centres, normals, _ = car.rays(torch.arange(n, device="cuda"), torch.zeros(n, dtype=torch.long, device="cuda"),
                                       torch.full((n, 4), .5, dtype=torch.float64, device="cuda"))
        res[mode] = dict(ids=b.ids(), patches=b.patches(), direct=direct, centres=centres.cpu().numpy(), normals=normals.cpu().numpy(),
                         mode=b.scene.edit_mode, fallback=b.scene.fallback)
    a, r = res["inplace"], res["rebuild"]
    out["moved"] = moved
    out["inplace_mode_in_force"] = a["mode"]
    out["inplace_fallback"] = a["fallback"]
    out["ids_differing_pixels"] = int((a["ids"] != r["ids"]).sum())
    out["patches_differing_pixels"] = int((a["patches"] != r["patches"]).sum())
    den = float(np.linalg.norm(r["direct"])) or 1.0
    out["direct_relative_l2"] = float(np.linalg.norm(a["direct"] - r["direct"])) / den
    out["patch_centre_max_abs"] = float(np.abs(a["centres"] - r["centres"]).max())
    out["patch_normal_max_abs"] = float(np.abs(a["normals"] - r["normals"]).max())
    out["ok"] = (a["mode"] == "inplace" and out["ids_differing_pixels"] == 0 and out["patches_differing_pixels"] == 0 and out["direct_relative_l2"] < 1e-3
                 and out["patch_centre_max_abs"] < 1e-9 and out["patch_normal_max_abs"] < 1e-9)
    return out
