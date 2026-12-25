"""First-hit renderer: the first-hit execution order of CoFLO behind one entry point.

Status: the default execution order of Canonical CoFLO (WL146A; owner decision of 2026-12-25). A scene this entry
point cannot hold (see Limits) takes the same order through coflo.transport.scene_state.SceneState: the composition
coflo_response with the traced coupling, and SceneState.image() for the first-hit read.

A FirstHitRenderer holds what the order needs for one scene and runs it:

  FirstHitRenderer(...)   what belongs to the surfaces and not to their poses, made once: the responses on split states
                          (coflo.transport.split_states: a patch with a diffuse response keeps no direction), the points
                          at which the source state is asked (coflo.transport.direct_source); and the link relation among
                          the carrier's surfaces (coflo.transport.link_coupling.scene_coupling), geometry only
  update()                after rigid edits of the carrier (SurfaceCarrier.set_pose, coflo.transport.links.move) and of
                          the adapter's Mitsuba scene, whose rays must meet the objects at the same poses: the
                          relation at the new poses, then the remaining outgoing state as one state,

                              q = S s,   E1 = C q,   E = generator(geometry, s),   G = S (E1 + E),   R = S (E1 + C G)

                          (coflo.transport.compose.coflo_total), with the assembled readout moments in place
                          (coflo.transport.readout.assembled). s comes from the points of the surfaces that receive
                          it: the camera's next-event estimate, asked there. The last response is the read response of
                          coflo.transport.material_readout: R is read at the surface point itself, so the material
                          group and the scale of that point are applied at the read, not on the state's lattice
  image()                 the camera-side first-hit pass (TransportCamera.trace_first: EMIT and L1, hits with a delta
                          response continued physically) and the read of R at its records: image = EMIT + L1 + H

In a scene with delta events (a mirror, a dielectric object, a lobe narrower than a direction bin) the source's light
that comes through them is kept as ray records (coflo.transport.delta_chains, ``chains``): traced with every state,
read by the camera as direct light, and left out of the state's source.

Ownership of the light paths is that of the camera's first-hit readout (see transport_camera): emitters seen
directly or through a delta chain and the direct scattering at the read point, of light that comes straight from the
source or through a delta chain, belong to the camera, every order from n = 2 on to the state. The state is the
production composition (Single-flight and Global states with the learned generator); nothing replaces its spatial and
angular lattices.

The state stays on the device between images: any number of images (views, resolutions, sample counts) read it. After an
edit the parts of the relation that it changed are found again, the source state asks its shadow rays, the chains are traced
in a scene that has some, and the states are composed; the responses are reused as they are.

Where an object rests on a surface, the covered part of the surface is left out of the relation and of the states
(coflo.transport.exposure, ``exposure``): the surface beside the object would otherwise be read, and would send,
too dark over one node spacing. Finding the covered parts is the one place where this entry point asks the scene's
ray test: a short ray per sample point of the patches, at the constructor and after an edit.

Limits. Those of coflo_total (states on the device, domains on the state interface only) and of the link relation (analytic
surfaces and meshes). A scene with a medium boundary (adapter.medium) is refused: the camera reads the order n = 1 there
from the state q, which this entry point does not keep.
"""

import time

import torch

from ..physical.response_sampling import scene_lobes
from ..transport.compose import GLOBAL_CHAIN, coflo_total
from ..transport.delta_chains import DeltaChains
from ..transport.direct_source import DirectSource
from ..transport.link_coupling import scene_coupling
from ..transport.material_readout import MaterialReadout
from ..transport.operator import rotation_operators
from ..transport.readout import assembled
from ..transport.split_states import SplitResponse
from .transport_camera import TransportCamera, pixel_count

SAMPLES = 1 << 24               # camera samples of one kernel pass, at most


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def relation_holds_emitters(adapter):
    """Whether every emitter of the adapter's scene is one the link relation can hold (adapter.emitters)."""
    scene = getattr(adapter, "scene", None)
    listed = len(getattr(adapter, "emitters", ()))
    return listed > 0 and (scene is None or len(scene.emitters()) == listed)


class FirstHitRenderer:
    def __init__(self, adapter, carrier, operators, spatial, generator, local, *, links=None, lobes="measured", source=None,
                 coupling=None, rotation=True, medium=None, launches=None, packets=None, seed=0, material=True,
                 exposure=True, chains=True, split=None):
        """operators, spatial: the surface responses S = K x W. rotation: K is applied in its rotation form
        (coflo.transport.operator.rotation_operators; for responses that are invariant under a turn about the normal).
        generator, local: the Global generator and the pose-free inputs of its factors
        (coflo.transport.persistent_generator.LocalGeometry); the relation it reads is the coupling's.
        links: settings of the link relation (coflo.transport.links.LinkRelation: eps, max_level, vis_level, r0,
        eps_r, max_r; its defaults when absent). lobes: per carrier surface the half-angle of its response lobe, by
        which scene_coupling refines the sender elements of surfaces with lobes narrower than a direction bin;
        "measured" (default): coflo.physical.response_sampling.scene_lobes; None: every surface counts as wide.
        source: "points" (default: the source state from points of the receiving surfaces, for every emitter the camera's
        next-event estimate knows), "relation" (from the links that leave the emitters; the relation must hold every
        emitter of the scene) or "traced" (from packets traced off the emitters).
        coupling: a link coupling of this carrier at its current poses, ordered for the generator, in place of
        links and lobes (and of exposure: the coupling's own is used). One that holds the emitters is a source as well.
        exposure: leave the covered parts of the patches out (see the module text); it needs the read state
        (material) and an adapter with a Mitsuba scene, and is skipped without them.
        medium: domain operators on the state interface. launches, packets: the draws of a traced source and of the
        domain operators; they must be given for those, and nothing else is drawn. seed: also the points on the area
        emitters that a source state from points asks.
        material: the state is the read state (coflo.transport.material_readout: group and scale of the read point
        applied at the read); False keeps the composition's outgoing state, which holds the material pattern of a
        surface at the resolution of its spatial lattice.
        chains: ray records of the source's light through delta events (see the module text), where the scene has such
        events: True, a dict of DeltaChains settings (count, threshold, ..), or False (that light is then part of
        the state, at the resolution of its lattice).
        split: states that keep the direction only where a response uses it (default: where they can be used: with
        rotation and material, and a generator that starts from s); False: dense states."""
        self.adapter, self.carrier, self.spatial = adapter, carrier, spatial
        self.generator, self.local, self.medium = generator, local, medium
        able = rotation and material and getattr(generator, "start", "s") == "s"
        if split and not able:
            raise ValueError("split states need responses in rotation form, the read state and a generator that starts from s")
        self.operators = rotation_operators(operators, carrier) if rotation else operators
        self.states = SplitResponse(carrier, self.operators, spatial) if able and split is not False else None
        self.chains = None
        if chains is not False and getattr(adapter, "scene", None) is not None:
            settings = dict(events=GLOBAL_CHAIN) if generator is not None else {}
            self.chains = DeltaChains(adapter, carrier, **dict(settings, seed=seed, **(chains if isinstance(chains, dict) else {})))
            if self.chains.empty:
                self.chains = None
        self._with_chains = False                       # whether the held state leaves the chains' light to the camera
        if self.states is not None:                     # the camera continues its paths on the chain surfaces: no rows there
            self.read = self.states.readout(None if self.chains is None else self.chains.surfaces[carrier.patch_surface])
        else:
            self.read = MaterialReadout(carrier, spatial) if material else None
        if source is None:
            source = "relation" if getattr(coupling, "has_sources", False) else "points"
        if source not in ("points", "relation", "traced"):
            raise ValueError("source must be 'points', 'relation' or 'traced'")
        self.points = DirectSource(carrier) if source == "points" else None
        if coupling is None:
            if source == "relation" and not relation_holds_emitters(adapter):
                raise ValueError("the link relation does not hold every emitter of this scene")
            if isinstance(lobes, str):
                lobes = scene_lobes(adapter, carrier)
            cover = None
            if exposure and self.read is not None and getattr(adapter, "scene", None) is not None:
                from ..physical.tracing import surface_cover
                from ..transport.exposure import Exposure
                cover = Exposure(carrier, surface_cover(adapter), skip=self.read.primary < 0)     # not on domain boundaries
            coupling = scene_coupling(adapter, carrier, source=source == "relation", ordered=True, lobes=lobes, exposure=cover,
                                      **(links or {}))
        self.coupling = coupling
        if (medium is not None or source == "traced") and (launches is None or packets is None):
            raise ValueError("a traced source and domain operators need launches and packets")
        self.launches, self.packets, self.seed = launches or 1, packets or 1, seed
        self.state, self.seconds = None, None
        self._relation_revision, self._state_revision = carrier.pose_revision, None

    @property
    def stale(self):
        """Whether the carrier was edited after the state was built (the state is then the stale-transport arm)."""
        return self.state is not None and self._state_revision != self.carrier.pose_revision

    def update(self):
        """Bring the relation to the carrier's current poses (when they changed) and rebuild the state. Returns the
        seconds per kind of step: update (relation), chains, source, response, coupling, generator, assemble."""
        t0 = _sync()
        if self._relation_revision != self.carrier.pose_revision:
            self.coupling.update()
            self._relation_revision = self.carrier.pose_revision
        t1 = _sync()
        if self.chains is not None:                     # also after an edit of a light, which the poses do not show
            self.chains.trace()
        tc = _sync()
        self.state = None
        points = None if self.points is None else (lambda adapter, incident, unread: self.points.add(adapter, incident, self.seed, unread))
        R, seconds = coflo_total(self.adapter, self.carrier, self.operators, self.spatial, launches=self.launches,
                                 packets=self.packets, seed=self.seed, generator=self.generator,
                                 geometry=(self.local, self.coupling.rel), medium=self.medium, coupling=self.coupling,
                                 read=self.read, chains=self.chains, states=self.states, source=points)
        t2 = _sync()
        if self.read is not None and getattr(self.coupling, "exposure", None) is not None:
            R.expose(self.coupling.exposure)
        assembled(R)
        self.state, self._state_revision, self._with_chains = R, self.carrier.pose_revision, self.chains is not None
        self.seconds = dict(update=t1 - t0, chains=tc - t1, **seconds, assemble=_sync() - t2)
        return self.seconds

    def hold(self, state, chains=False):
        """Hold an outgoing state built by other means (a diagnostic composition), with its readout moments in place,
        for image(). chains: whether that state was composed with this renderer's chains (``self.chains``)."""
        self.state, self._state_revision, self._with_chains = state, self.carrier.pose_revision, bool(chains) and self.chains is not None

    def image(self, spp, seed, *, adapter=None, reads=None, batch=None, max_delta=8, min_lobe="bin"):
        """One image of the held state: ([pixels, 3] float64 on the device, in the adapter's pixel order; its parts
        EMIT, L1 and H, the mask open, the number of read records and the seconds of the camera pass and of the read).
        adapter: the camera's adapter (default: the renderer's own): any view or resolution of the same scene, whose
        Mitsuba scene is at the carrier's poses. reads: samples a pixel that read the state (default: all of them),
        max_delta, min_lobe: see TransportCamera.trace_first. batch: samples a pixel in one kernel pass."""
        if self.state is None:
            raise RuntimeError("no state: call update() first")
        adapter = self.adapter if adapter is None else adapter
        if getattr(adapter, "medium", None) is not None:
            raise NotImplementedError("the first-hit renderer on a scene with a medium boundary")
        if batch is None:
            batch = max(1, min(spp, SAMPLES // pixel_count(adapter.resolution)))
        # the material at the camera's hits, where the group_scale function of the spatial weights offers it
        scale = getattr(self.spatial, "group_scale", None)
        material = getattr(getattr(scale, "__self__", scale), "at_hit", None) if self.read is not None else None
        if self._with_chains and self.chains.revision != self.carrier.pose_revision:
            self.chains.trace()                         # a state from before an edit: the camera's part is up to date
        camera = TransportCamera(adapter, self.carrier, spp, seed, batch=batch, material=material,
                                 chains=self.chains if self._with_chains else None)
        t0 = _sync()
        base, records = camera.trace_first(max_delta=max_delta, min_lobe=min_lobe, reads=reads)
        t1 = _sync()
        H = camera.read(records, self.state)
        image = base["EMIT"] + base["L1"] + H
        t2 = _sync()
        count = 0 if records["pixel"] is None else len(records["pixel"])
        return image, dict(EMIT=base["EMIT"], L1=base["L1"], H=H, open=base["open"], records=count,
                           seconds=dict(trace=t1 - t0, read=t2 - t1))
