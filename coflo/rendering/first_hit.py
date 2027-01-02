"""First-hit renderer: the first-hit execution order of CoFLO behind one entry point.

Status: the default execution order of Canonical CoFLO (WL146A; owner decision of 2026-12-25). A scene this entry
point cannot hold (see Limits) takes the same order through coflo.transport.scene_state.SceneState: the composition
coflo_response with the traced coupling, and SceneState.image() for the first-hit read.

A FirstHitRenderer holds what the order needs for one scene and runs it:

  FirstHitRenderer(...)   what belongs to the surfaces and not to their poses, made once: the responses on split states
                          (coflo.transport.split_states: a patch with a diffuse response keeps no direction), the points
                          at which the source state is asked (coflo.transport.direct_source); and the link relation among
                          the carrier's surfaces (coflo.transport.link_coupling.scene_coupling), geometry only
  update()                after rigid edits of the carrier (SurfaceCarrier.set_pose, coflo.transport.links.move) and, where
                          Mitsuba traces the rays (see below), of the adapter's Mitsuba scene, whose rays must meet the
                          objects at the same poses: the relation at the new poses, then the remaining outgoing state as one state,

                              q = S s,   E1 = C q,   E = generator(geometry, s),   G = S (E1 + E),   R = S (E1 + C G)

                          (coflo.transport.compose.coflo_total), with the assembled readout moments in place
                          (coflo.transport.readout.assembled). s comes from the points of the surfaces that receive
                          it: the camera's next-event estimate, asked there. The last response is the read response of
                          coflo.transport.material_readout: R is read at the surface point itself, so the material
                          group and the scale of that point are applied at the read, not on the state's lattice
  image()                 the camera-side first-hit pass (trace_first of a KernelCamera or a TransportCamera: EMIT and L1, hits
                          with a delta response continued physically) and the read of R at its records: image = EMIT + L1 + H,
                          and in a scene that a Reconstructor was trained on this sum without its noise (``reconstructor``)

Who traces the rays through the scene (``tracer``). Three passes of a frame do: the camera, the delta chains and the source
state. In a scene that the kernels of this package know entirely (coflo.physical.scene_kernel.supported: triangle meshes and
rectangles, diffuse, rough plastic and rough conductor, area lights and an environment) all three run on one KernelScene, which
update() brings to the carrier's poses once, and so does the exposure's ray test where it needs one (a scene with lights on
meshes): nothing of Mitsuba runs in a frame, nor of Dr.Jit (but for the start points of the chains on chain surfaces that are no
meshes in atlas charts, which the carrier's own charts place), and an edit may leave Mitsuba's scene where it is
(``on_kernels``; MeshSceneAdapter.place, mitsuba=False). Every other scene goes the former way: Mitsuba traces, in kernels that
Dr.Jit records at every launch, through the adapter's scene, which must stand at the carrier's poses. The renderer finds out by
itself (``tracer="auto"``; ``untraced`` says why the kernels are not used). Both ways estimate the same numbers with other random
draws: a state or an image of one is not the other's sample by sample. An emitter that is edited in the Mitsuba scene is seen by
the next update() on either way (scene_kernel reads its tables again then, some tenths of a second), and so is another sensor of
the adapter by the next image(); materials belong to the renderer (its responses are made of them), whose edit needs a new one,
which reads them anew.

The sky (``sky``). One light sample a pixel is what an image of one sample is noisy by: it asks an environment, of which a point in a room sees a few hundredths. So
the camera's sample asks the sun alone, the environment's brightest spots (coflo.physical.sky_light), and the light of the sky at the read point is read from the map
that the points of the source state leave on every patch (coflo.transport.sky_map); the rays of these points then go where their patch sees the sky. Who owns which light path does not
change. The maps are smoothed, so the image has a small error that more samples do not take away; the images of a camera that Mitsuba traces are as without. That is the default where the scene has an
environment, the kernels trace it and the source state comes from points; ``unmapped`` says why a renderer has no maps. Then the camera's light sample asks every emitter of the scene.

The noise of the image (``reconstructor``). An image of few samples goes through the Reconstructor by default (coflo.rendering.reconstructor: a filter that a small network draws for every pixel from the image's own
first hits), where the kernels trace the camera and a network was trained on the scene: its weights hold for no other one. ``unreconstructed`` says why a renderer has none; then the image is the sum of its parts. The parts
that image() returns beside it are always those that were traced: what a state lacks is measured on them, or on an image that was asked for without it (image(reconstructor=None)).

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
too dark over one node spacing.

Curved surfaces (``curved``). A patch of a jug goes round half of its body, and the light that a link brings is one number for the patch or a quarter of it. Spread evenly, it leaves the patch without
shape, and the next patch begins with another light: the image showed the patches of a lamp, a jug, a chair (WL153). So the last coupling, whose result the camera looks at, lays the light of a link
on a curved receiver where the segments of the link start (coflo.transport.links_kernels, ``fans``; no ray and no link more), and the read state joins the patches at every border at which the surface is
smooth (coflo.transport.borders). Both follow from the surfaces and the links alone. On split states and links of the kernels; elsewhere it is as without.

Limits. Those of coflo_total (states on the device, domains on the state interface only) and of the link relation (analytic
surfaces and meshes).

Media (adapter.medium, a body that scatters light inside). On its boundary the camera has no light of its own: what the medium sends is all in the state, from the light that it scattered once on. So the
read state holds there what the first response sent as well (n = 1), beside the orders that it holds everywhere. The light that crosses the medium without a collision keeps its direction; the camera follows
it itself, with the transmittance of the way, to what lies behind, and the read state leaves it out (coflo_total, ``continued``). It needs split states and the medium's operator among ``medium``.
"""

import contextlib
import math

import numpy as np
import torch

from ..geometry.mesh_address import mesh_address
from ..physical import scene_kernel
from ..physical.mesh_scene import MeshSceneAdapter
from ..physical.response_sampling import scene_lobes
from ..physical.sky_light import SkyLight
from ..physical.stages import Stages
from ..physical.tracing import medium_spec_index
from ..transport.compose import GLOBAL_CHAIN, coflo_total
from ..transport.delta_chains import DeltaChains
from ..transport.direct_source import DirectSource
from ..transport.kept_factors import KeptFactors, keeps_factors
from ..transport.cluster_relation import unclustered
from ..transport.link_coupling import cluster_coupling, scene_coupling
from ..transport.links import rest_poses
from ..transport.material_readout import MaterialReadout
from ..transport.operator import rotation_operators
from ..transport.readout import assembled
from ..transport.sky_map import SkyMap
from ..transport.standing_light import StandingLight
from ..transport.split_states import PRICE, SplitResponse
from .kernel_camera import KernelCamera
from .kernel_camera import supported as camera_supported
from .reconstructor import Reconstructor, of_scene
from .transport_camera import TransportCamera, pixel_count

SAMPLES = 1 << 24               # camera samples of one kernel pass, at most


def relation_holds_emitters(adapter):
    """Whether every emitter of the adapter's scene is one the link relation can hold (adapter.emitters)."""
    scene = getattr(adapter, "scene", None)
    listed = len(getattr(adapter, "emitters", ()))
    return listed > 0 and (scene is None or len(scene.emitters()) == listed)


def kernels_trace(adapter, carrier):
    """(True, "") where the kernels can trace this adapter's scene for the renderer, else (False, why not): a MeshSceneAdapter whose responses are the scene's own
    materials, no point lights of the adapter, a carrier on the GPU, and scene_kernel.supported for the scene as it is now."""
    if not isinstance(adapter, MeshSceneAdapter) or getattr(adapter.bind, "__func__", None) is not MeshSceneAdapter.bind:
        return False, "an adapter whose responses are not those of a loaded Mitsuba scene"
    if len(adapter.spots) or getattr(adapter, "dielectric", None) is not None:
        return False, "a dielectric domain or point lights"
    if torch.device(carrier.device).type != "cuda":
        return False, "a carrier that is not on the GPU"
    scene_kernel.renew(adapter)
    return scene_kernel.supported(adapter)


class _Lines:
    """The streams of the device that the steps of an update go to beside each other (see FirstHitRenderer._stand_there). ``with lines``: the caller's stream waits at the end for all of them, and all of them wait first for what it was told
    before: the last image, which read what the build before has made. Those of the build go before the camera's."""

    def __init__(self):
        self.of = {name: torch.cuda.Stream(priority=0 if name == "camera" else -1) for name in ("build", "chains", "source", "camera")}
        self.begun, self.mixed, self.once = None, True, True    # when the poses are there; mixed: a step has made something in another line than its own, and in the next update (once) the build waits for it at once: the memory of what it
                                                                # drops then can be the build's

    def __enter__(self):
        self.caller = torch.cuda.current_stream()
        self.of["build"].wait_stream(self.caller)
        self.begun = self.of["build"].record_event()
        self._now = torch.cuda.stream(self.of["build"])
        self._now.__enter__()
        self.once, self.mixed = self.mixed, False
        return self

    def __exit__(self, *error):
        self._now.__exit__(*error)
        self.mixed = self.mixed or error[0] is not None
        for line in self.of.values():
            self.caller.wait_stream(line)

    @contextlib.contextmanager
    def go(self, name, stages, stage, after):
        line = self.of[name]
        if after is None:
            line.wait_event(self.begun)
        else:
            for other in after:
                line.wait_stream(self.of[other])
        with torch.cuda.stream(line), contextlib.nullcontext() if stage is None else stages(stage):
            yield
        if self.once and name in ("chains", "source"):
            self.join(name)

    def join(self, *names):
        """The build goes on when these have done what they were told."""
        for name in names:
            self.of["build"].wait_stream(self.of[name])


class FirstHitRenderer:
    def __init__(self, adapter, carrier, operators, spatial, generator, local, *, links=None, lobes="measured", source=None,
                 coupling=None, rotation=True, medium=None, launches=None, packets=None, seed=0, material=True,
                 exposure=True, chains=True, split=None, factors=.1, rays=16, tracer="auto", sky="auto", curved=True, clusters="auto", reconstructor="auto", price=PRICE, paths=1, unread="flux", budget=None, holds=None):
        """operators, spatial: the surface responses S = K x W. rotation: K is applied in its rotation form
        (coflo.transport.operator.rotation_operators; for responses that are invariant under a turn about the normal).
        generator, local: the Global generator and the pose-free inputs of its factors: the response features [NP, 16] of the patches and the frame of the
        positions, a tuple, for a GlobalGenerator (coflo.training.global_training.patch_response_features; LinkCoupling.patch_geometry), a LocalGeometry
        (coflo.transport.persistent_generator) for a PersistentGenerator; the relation it reads is the coupling's. generator None: the Single-flight state alone.
        factors: the tolerance within which the factors of a GlobalGenerator are kept through an edit (coflo.transport.kept_factors; split states);
        None: all are made at every build.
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
        emitters that a source state from points asks. rays: how many of them a point sees on patches that hold more than the flux (DirectSource).
        material: the state is the read state (coflo.transport.material_readout: group and scale of the read point
        applied at the read); False keeps the composition's outgoing state, which holds the material pattern of a
        surface at the resolution of its spatial lattice.
        chains: ray records of the source's light through delta events (see the module text), where the scene has such
        events: True, a dict of DeltaChains settings (count, threshold, ..), or False (that light is then part of
        the state, at the resolution of its lattice).
        split: states that keep the direction only where a response uses it (default: where they can be used: with
        rotation and material, and a generator that starts from s); False: dense states.
        price: how many directions the states hold (split states): a patch holds those that are worth it to its own area and material (coflo.transport.split_states.worth), and not one that puts right less than this
        share of the light that falls on a nominal patch. The links of a surface whose patches all hold their flux alone are no finer than those of a diffuse one. The camera and the chains go on as the responses
        themselves say. The chain surfaces hold the flux alone: no camera reads their state. None: every direction that the responses tell apart, for a comparison: a frame of the Dining Room then takes 120 ms in place of 46.
        budget: in place of a price that somebody chose, the floats that an incident and an outgoing state may hold together (StateSplit.held): the price is then the least one that keeps them within it, and what is
        left is dealt out (coflo.transport.split_states.within; ``states.budgeted`` says what was found). holds: what holding directions at all costs beside them under a budget (None: HOLDS; 0: the memory alone).
        None (default): the price as given. All that depends on "a price" (the chain surfaces, the links) is as with one; price=None with a budget is a ValueError.
        unread: what the states hold on the chain surfaces, whose rows no camera reads (with a price). "flux" (default): the flux alone, and the boundary of a compiled dielectric answers flux with flux.
        For comparisons (worklog 165): "rule": what the price says, as on every other patch; "all": every direction that their responses tell apart. The links to these surfaces: ``clusters`` (unseen, coarse).
        tracer: who traces the rays of the camera, the chains and the source state (see the module text): "auto" (this package's kernels where they know the
        scene, else Mitsuba), "mitsuba" (always the former way), "kernels" (scene_kernel.Unsupported with the reason where they do not), or a KernelScene of this
        adapter and carrier that the caller has (with the shapes that will move named: the first edit is then as cheap as the later ones).
        sky: who finds the light that arrives straight from an environment at the camera's read points (see the module text). "auto" (default): "points" where that can be had, else None (``unmapped``: why).
        None: the camera's light sample. "points", or a dict of settings (share, fields: coflo.physical.sky_light.SkyLight; rays, fine, look, again, open, suns: coflo.transport.sky_map.SkyMap; passes, first:
        coflo.transport.standing_light.StandingLight, passes=0 for none): that sample asks the sun alone, and the sky is read from what the points of the source state find of it, on the patches that
        stand over many builds; ValueError where Mitsuba traces, without an environment or without such points.
        clusters: the relation among the surfaces by links between patches and clusters of patches for what is far, and by rays from the patches for what is near (coflo.transport.cluster_relation), in place of links between
        every two patches; ``links`` is then not used. "auto" (default): where that can be had, else links between every two patches (``unclustered``: why). True, or a dict of its settings (eps, eps_r): ValueError where it
        cannot be: it needs the scene for kernels (``tracer``) with surfaces that are meshes in atlas charts, or rectangles, a source that is not the relation's, and a generator that reads form factors (local: a pair).
        False: links between every two patches.
        curved: the light on curved patches as the camera sees it (see the module text): a link's light lies where its segments start, and patches are joined at all smooth borders. False: the light of a
        link lies evenly on its element, and the read state joins what the dense one does.
        paths: along how many directions a camera path goes on from the first narrow lobe that it meets, where the kernels trace (KernelCamera).
        reconstructor: what takes the noise out of the images (see the module text): "auto" (the network that was trained on this scene, coflo.rendering.reconstructor.of_scene, where there is one), a Reconstructor of
        this scene or the file of one (ValueError where Mitsuba traces), or None: the images as they are."""
        self.adapter, self.carrier, self.spatial = adapter, carrier, spatial
        self._take_tracer(tracer)
        self._take_reconstructor(reconstructor)
        self.paths = max(1, int(paths))
        self.generator, self.local, self.medium = generator, local, medium
        self._through = self._medium_operator()
        self._passes = "ballistic" in getattr(self._through, "continued", ())       # whether the camera looks through the medium
        able = rotation and material and getattr(generator, "start", "s") == "s"
        if split and not able:
            raise ValueError("split states need responses in rotation form, the read state and a generator that starts from s")
        if self._through is not None and (not able or split is False):
            raise ValueError("the boundary of a medium is read from split states: they need responses in rotation form, the read state and a generator that starts from s")
        self.operators = rotation_operators(operators, carrier) if rotation else operators
        self.chains = None
        if chains is not False and getattr(adapter, "scene", None) is not None:
            settings = dict(events=GLOBAL_CHAIN, scene=self.tracer) if generator is not None else dict(scene=self.tracer)
            self.chains = DeltaChains(adapter, carrier, **dict(settings, seed=seed, stand=True, **(chains if isinstance(chains, dict) else {})))
            if self.chains.empty:
                self.chains = None
        self.states = None
        if able and split is not False:
            if unread not in ("flux", "rule", "all"):
                raise ValueError("unread must be 'flux', 'rule' or 'all'")
            if budget is not None and price is None:
                raise ValueError("a budget finds the price: price=None asks for every direction")
            dull = None if self.chains is None else self.chains.unread
            self.states = SplitResponse(carrier, self.operators, spatial, domains=medium if isinstance(medium, (list, tuple)) else (medium,),
                                        price=price, unseen=dull if unread == "flux" else None, every=dull if unread == "all" and price is not None else None,
                                        **({} if budget is None else dict(budget=budget, holds=holds)))
        self._with_chains = False                       # whether the held state leaves the chains' light to the camera
        if self.states is not None:                     # the camera continues its paths on the chain surfaces: no rows there
            self.read = self.states.readout(None if self.chains is None else self.chains.unread, borders=curved)
        else:
            self.read = MaterialReadout(carrier, spatial) if material else None
        if source is None:
            source = "relation" if getattr(coupling, "has_sources", False) else "points"
        if source not in ("points", "relation", "traced"):
            raise ValueError("source must be 'points', 'relation' or 'traced'")
        self.points = DirectSource(carrier, rays=rays, scene=self.tracer) if source == "points" else None
        if not isinstance(sky, dict) and sky not in (None, "auto", "points"):
            raise ValueError("sky must be 'auto', None, 'points' or a dict of settings")
        self._sky = sky
        self._take_sky()
        drawn = any(getattr(d, "interface", "rays") != "state" for d in (medium if isinstance(medium, (list, tuple)) else (medium,)) if d is not None)     # (one that was compiled asks for no rays)
        self._packets = source == "traced" or drawn                    # .. are drawn through Mitsuba's scene
        self.factors = KeptFactors(generator, self.states, factors) if factors and self.states is not None and generator is not None and keeps_factors(generator) else generator
        self._couple, self._clusters, self.unclustered = None, clusters, ""
        if coupling is None:
            if source == "relation" and not relation_holds_emitters(adapter):
                raise ValueError("the link relation does not hold every emitter of this scene")
            if isinstance(lobes, str):
                lobes = scene_lobes(adapter, carrier)
                if price is not None and self.states is not None:           # a surface whose states hold no direction anywhere passes none on
                    keeps = torch.zeros(len(carrier.specs), dtype=torch.bool, device=carrier.device)
                    keeps[carrier.patch_surface[torch.cat((self.states.split.full_patches, self.states.split.lobed_patches))]] = True
                    lobes = torch.where(keeps, lobes, torch.full_like(lobes, math.inf))
            fans = bool(curved) and self.states is not None

            def couple():
                cover = None
                if exposure and self.read is not None and getattr(adapter, "scene", None) is not None:
                    from ..transport.exposure import ShapeCover, scene_exposure
                    cover = scene_exposure(adapter, carrier, scene=self.tracer, skip=self.read.primary < 0)              # not on domain boundaries
                    if self.tracer is not None and isinstance(cover.sampler, ShapeCover) and cover.sampler.scene is None:
                        cover.sampler.take(self.tracer)
                    self._ask_by_kernels(cover)
                if self._takes_clusters(source, local):
                    unseen = None if price is None or self.chains is None else self.chains.surfaces
                    return cluster_coupling(self.tracer, carrier, lobes=lobes, exposure=cover, **dict(dict(unseen=unseen), **(clusters if isinstance(clusters, dict) else {})))
                settings = dict(links or {})
                settings.setdefault("fans", fans and settings.get("segments", 4) == 4)
                return scene_coupling(adapter, carrier, source=source == "relation", ordered=not isinstance(local, tuple), lobes=lobes, exposure=cover, **settings)
            self._couple = couple
            coupling = couple()
        else:
            self.unclustered = "the caller gave a coupling"
        self.coupling = coupling
        if self._packets and (launches is None or packets is None):
            raise ValueError("a traced source and domain operators need launches and packets")
        self.launches, self.packets, self.seed = launches or 1, packets or 1, seed
        self.state, self.seconds = None, None
        self._relation_revision, self._state_revision, self._drawn = carrier.pose_revision, None, None

    def _medium_operator(self):
        """The operator of the scene's medium, whose boundary the camera reads from the state and passes, or None."""
        spec = medium_spec_index(self.adapter) if getattr(self.adapter, "medium", None) is not None else None
        if spec is None:
            return None
        mine = [d for d in (self.medium if isinstance(self.medium, (list, tuple)) else (self.medium,)) if d is not None and d.spec == spec]
        if not mine:
            raise ValueError("the scene has a medium: its operator is missing (medium=)")
        return mine[0]

    def _take_tracer(self, asked):
        """``tracer`` (the KernelScene, or None where Mitsuba traces) and ``untraced`` (then: why)."""
        self.tracer, self.untraced, self._asked_by_kernels = None, "", None
        if isinstance(asked, scene_kernel.KernelScene):
            if asked.adapter is not self.adapter or asked.carrier is not self.carrier:
                raise ValueError("the kernel scene belongs to another adapter or carrier")
            self.tracer = asked
        elif asked == "mitsuba":
            self.untraced = "Mitsuba was asked for"
        elif asked in ("auto", "kernels"):
            ok, self.untraced = kernels_trace(self.adapter, self.carrier)
            if ok:
                self.tracer = scene_kernel.KernelScene(self.adapter, self.carrier)
            elif asked == "kernels":
                raise scene_kernel.Unsupported(self.untraced)
        else:
            raise ValueError("tracer must be 'auto', 'kernels', 'mitsuba' or a KernelScene")

    def _takes_clusters(self, source, local):
        """Whether the relation joins what is far by links between clusters of patches (``clusters``), and ``unclustered`` (if not: why)."""
        asked, self.unclustered = self._clusters, ""
        if asked is None or asked is False:
            self.unclustered = "they were not asked for"
            return False
        if self.tracer is None:
            self.unclustered = f"Mitsuba traces ({self.untraced})"
        elif source == "relation":
            self.unclustered = "the relation holds the emitters"
        elif not isinstance(local, tuple):
            self.unclustered = "the generator does not read form factors"
        else:
            self.unclustered = unclustered(self.carrier)
        if self.unclustered and asked != "auto":
            raise ValueError(f"links between clusters need the scene for kernels, a source that is not the relation's, a generator that reads form factors, and meshes in atlas charts or rectangles: {self.unclustered}")
        return not self.unclustered

    def _take_reconstructor(self, asked):
        """``reconstructor`` (what image() takes the noise out by, or None) and ``unreconstructed`` (then: why there is none)."""
        self.reconstructor, self.unreconstructed = None, ""
        if asked is None or asked is False:
            self.unreconstructed = "it was not asked for"
        elif self.tracer is None:
            self.unreconstructed = f"the camera through Mitsuba does not keep what the Reconstructor asks ({self.untraced})"
            if asked != "auto":
                raise ValueError(self.unreconstructed)
        elif asked != "auto" or (asked := of_scene(self.carrier)) is not None:
            self.reconstructor = asked if isinstance(asked, Reconstructor) else Reconstructor(asked)
        else:
            self.unreconstructed = "no network was trained on this scene"

    def _take_sky(self):
        """The maps of the sky for the present scene for kernels (``sky``), or none, and ``unmapped`` (then: why there are none)."""
        self.unmapped = ""
        if self.points is not None:
            self.points.sky = self.points.standing = None
        if self._sky is None:
            self.unmapped = "they were not asked for"
            return
        if self.tracer is None:
            self.unmapped = f"Mitsuba traces ({self.untraced})"
        elif self.points is None:
            self.unmapped = "the source state does not come from points"
        elif self.tracer.parts.sky is None and not len(self.tracer.parts.emitters):
            self.unmapped = "the scene has no light"
        if self.unmapped:
            if self._sky != "auto":
                raise ValueError(f"the light from the points of the source state in two parts needs the scene for kernels and a source state from points: {self.unmapped}")
            return
        settings = dict(self._sky) if isinstance(self._sky, dict) else {}
        taken = lambda *names: {k: settings.pop(k) for k in names if k in settings}
        light, kept = SkyLight(self.tracer, **taken("share", "fields")), taken("passes", "first")
        self.points.sky = SkyMap(self.points, light, **settings)
        self.points.standing = StandingLight(self.points, **kept) if kept.get("passes", 1) else None

    def _follow(self):
        """Brings the scene for kernels to the carrier's present poses, and to the emitters as they are."""
        old = self.tracer
        if old is None:
            return
        if old.lights_edited():
            scene_kernel.forget(self.adapter)
            ok, self.untraced = scene_kernel.supported(self.adapter)
            self.tracer = scene_kernel.KernelScene(self.adapter, self.carrier, loose=[old.shape_ids[k] for k in old.loose]) if ok else None
            for part in (self.chains, self.points):
                if part is not None and part.scene is old:
                    part.scene = self.tracer
            if self.tracer is None and self._clusters == "auto" and not self.unclustered:                           # (there are no links between clusters without the kernels)
                self.coupling, self._relation_revision = self._couple(), None
            elif getattr(self.coupling.rel, "scene", None) is old:
                self.coupling.rel.scene, self._relation_revision = self.tracer, None
            sampler = getattr(getattr(self.coupling, "exposure", None), "sampler", None)
            if getattr(sampler, "scene", None) is old:
                sampler.take(self.tracer)
            self._take_sky()
        else:
            old.follow()

    def _ask_by_kernels(self, cover):
        """The ray test of an Exposure that asks the scene (coflo.transport.exposure, SceneCover: for scenes with shapes that are neither surfaces of the carrier nor
        emitters that it knows) goes to the scene for kernels while there is one."""
        from ..transport.exposure import SceneCover
        if self.tracer is None or not isinstance(cover.sampler, SceneCover):
            return
        asked, real = cover.sampler.cover, lambda x: x.to(torch.float32).contiguous()

        def test(point, direction, reach):
            if self.tracer is None or not len(point):
                return asked(point, direction, reach)
            self.tracer.follow()
            return ~self.tracer.free_ways(real(point), real(direction), real(reach))
        cover.sampler.cover, self._asked_by_kernels = test, cover.sampler

    @property
    def on_kernels(self):
        """Whether everything in a frame that traces rays through the scene runs on the kernels: an edit of the poses may then leave Mitsuba's scene behind
        (MeshSceneAdapter.place, mitsuba=False). The camera is that of the renderer's own adapter."""
        from ..transport.exposure import SceneCover
        cover = getattr(getattr(self.coupling, "exposure", None), "sampler", None)
        return (self.tracer is not None and not self._packets and (self.points is None or self.points.on_kernels(self.adapter)) and (self.chains is None or self.chains.on_kernels)
                and (not isinstance(cover, SceneCover) or cover is self._asked_by_kernels) and self._by_kernels(self.adapter, self._material()))

    def _by_kernels(self, adapter, material):
        """Whether the camera's pass of this adapter runs on the kernels: of the renderer's adapter, or of another one of the same Mitsuba scene."""
        return (self.tracer is not None and isinstance(adapter, MeshSceneAdapter) and adapter.mitsuba_scene is self.adapter.mitsuba_scene
                and camera_supported(adapter, self.carrier, material, self.tracer)[0])

    def _material(self):
        """The material at the camera's hits, where the group_scale function of the spatial weights offers it."""
        scale = getattr(self.spatial, "group_scale", None)
        return getattr(getattr(scale, "__self__", scale), "at_hit", None) if self.read is not None else None

    @property
    def stale(self):
        """Whether the carrier was edited after the state was built (the state is then the stale-transport arm)."""
        return self.state is not None and self._state_revision != self.carrier.pose_revision

    def update(self, view=None):
        """Bring the relation (and the scene for kernels) to the carrier's current poses (when they changed) and rebuild the state. Returns the
        seconds per kind of step: update (relation), geometry (the generator's inputs), source, response, coupling, generator, chains, assemble. The device
        may still be at work then; reading the times waits for it (coflo.physical.stages.Stages).
        view: the arguments of the image() that comes next, as a dict (spp, seed, ..), where they are known: the camera's rays ask no state. Where all runs on the kernels they are then traced
        beside the build, whose steps go beside each other as far as they do not need each other, each in a line (stream) of its own (``beside``: False puts all in one line): a build is made of many small launches, some of which wait for the
        host, and leaves much of the device to a long one. (Without the camera the steps take as long beside each other as one after the other.)"""
        domains, other = self.medium if isinstance(self.medium, (list, tuple)) else (self.medium,), None if view is None else view.get("adapter")
        if (view is None or not self.beside or not self.on_kernels or not all(d is None or getattr(d, "on_kernels", False) for d in domains)
                or not (other is None or other is self.adapter or self._by_kernels(other, self._material()))):
            return self._update(view)
        self._made_lines = self._lines = self._made_lines or _Lines()
        try:
            with self._lines:
                return self._update(view)
        finally:
            self._lines = None

    beside, _lines, _made_lines = True, None, None

    def _update(self, view):
        stages, self._drawn = Stages(), None
        ahead = getattr(self.coupling, "ahead", None) if self._relation_revision != self.carrier.pose_revision else None
        if ahead is not None:                           # the rays of the relation ask nothing but the poses, of the lights not even whether they are the same: the device has work while the host prepares the rest
            ahead(poses=False)
            self._stand_there()
            ahead()
            stages.lap("update")
        scene = self.tracer
        self._follow()
        if self._lines is not None and self.tracer is not scene:
            self._lines.begun = torch.cuda.current_stream().record_event()
        if self.chains is not None:                     # an edit of a light, which the poses do not show, changes them too
            self.chains.revision = None
            with self._in("chains", stages, "chains"):
                if self.chains.standing is not None and self.chains.standing.follow(self.chains.seed):
                    self.chains.trace(wait=False)       # .. and so do the chains
        points = None if self.points is None else (lambda adapter, incident, unread: self.points.add(adapter, incident, self.seed, unread))
        if points is not None and self.states is not None and self.points.sky is not None:           # .. and the source state
            learned = self.factors is not None
            with self._in("source", stages, "source"):
                blank = self.points.blank(lambda: self.states.incident(moments=learned), self.states.split, learned)
                ready, held = self.points.ahead(self.adapter, blank, self.seed, None if self.chains is None else self.chains.patches, apart=True), []

            def points(adapter, incident, unread):
                if not held:
                    held.append(ready())
                return held[0]
            points.own = True
            stages.start()
            if view is not None and self.points.sky.revision == self.carrier.pose_revision and (self.chains is None or self.chains.revision == self.carrier.pose_revision):
                view, cover = self._view(**view), getattr(self.coupling, "exposure", None)

                def covered(send=lambda: None):         # (the host waits for the covered points: their small launches go before the long one of the camera, which is sent off when the last of them is)
                    with self._in("build", stages, "update", ()):
                        sent(send)() if cover is None else cover.update(sent(send))

                def sent(send):
                    def off():
                        with self._in("camera", stages, "trace", ()):
                            send()
                    return off
                if self._by_kernels(view["adapter"], self._material()):
                    with self._in("camera", stages, None, ("chains", "source")):
                        camera = self._camera(view, self.chains)
                        self._drawn = view, self._read_by_camera(), camera, camera.start(view["max_delta"], view["min_lobe"], view["reads"], points=False, before=covered)
                        reader = None if self._lines is None else torch.cuda.current_stream().record_event()
                    for part in (self.chains, self.points):     # (what the camera reads is not written to again before it has been read; that happens only where a launch had too few lanes)
                        if part is not None:
                            part.reader = reader
                    stages.start()
                else:
                    covered()
        if self._relation_revision != self.carrier.pose_revision:
            self.coupling.update(wait=False)
            self._relation_revision = self.carrier.pose_revision
        stages.lap("update")
        if self._lines is not None:
            self._lines.join("chains", "source")
        self.state, made = None, self._read_by_camera()
        R = self._composed(points, stages)
        for _ in range(4):                              # a relation for which the launches had too few lanes (as many as at the last build, and an eighth more) is there now: once more with it
            if self.coupling.settle():
                break
            R = self._composed(points, stages)
        if self.chains is not None:                     # (the camera reads their maps, also where no state took their light)
            self.chains.settle()
        if self._lines is not None and self._read_by_camera() != made:       # (chains or light of the sources were made once more, in the line of the build)
            self._lines.mixed = True
        self.state, self._state_revision, self._with_chains = R, self.carrier.pose_revision, self.chains is not None
        self.seconds = stages
        return stages

    # The lines (streams) of an update(view=). The relation, the chains and the source state ask the poses and nothing of each other: each has a line. The camera, in a fourth, comes after the last two. Then the relation's line waits for these
    # and composes the state. The memory of a tensor that is dropped goes back to the line that made it, which may use it anew at once, whoever still reads it. So every line waits, before it does anything, for all of the frame before, and what
    # a line makes is dropped by who comes after all that read it, or by itself.
    def _stand_there(self):
        """The poses go to the device, for all lines (each of them would do it by itself, and the others would find what is not there yet)."""
        if self._lines is not None and self.tracer is not None:
            self.tracer.follow()
            rest_poses(self.carrier)
            address = mesh_address(self.carrier)
            if address is not None:
                address.follow()
            self._lines.begun = torch.cuda.current_stream().record_event()

    def _in(self, name, stages, stage, after=None):
        """The line ``name`` for a while (the present one where an update has no other), for a stage; after: begins when these lines have done what they were told so far (default: when the poses are there)."""
        if self._lines is None:
            return contextlib.nullcontext() if stage is None else stages(stage)
        return self._lines.go(name, stages, stage, after)
    def _composed(self, points, stages):
        """The state at the present poses. points: the source state for coflo_total (its ``source``)."""
        geometry = None                                 # (nobody but the generator asks it)
        if self.factors is not None:
            geometry = self.coupling.patch_geometry(*self.local) if isinstance(self.local, tuple) else (self.local, self.coupling.rel)
        stages.lap("geometry")
        first, body = [], self._through
        numbers = body is not None and self.states.holds(body)

        def sent(state):
            """What the medium's boundary holds of a state: the numbers of the light that it scattered, or the rows by direction."""
            if numbers:
                return state.of(body.forms[0]), slice(None)
            return state.rows(body.patches)[:2]
        R, seconds = coflo_total(self.adapter, self.carrier, self.operators, self.spatial, launches=self.launches,
                                 packets=self.packets, seed=self.seed, generator=self.factors, geometry=geometry, medium=self.medium, coupling=self.coupling,
                                 read=self.read, chains=self.chains, states=self.states, source=points, continued=body is not None,
                                 emit_q=None if body is None else lambda q: first.append((lambda x, rows: x[rows].clone())(*sent(q))))
        stages.take(seconds)
        stages.start()
        if first:                                       # the order n = 1 on the boundary of the medium, which no camera ray brings
            x, rows = sent(R)
            x[rows] += first[0].to(x.dtype)
        if self.read is not None and getattr(self.coupling, "exposure", None) is not None:
            R.expose(self.coupling.exposure)
        assembled(R)
        stages.lap("assemble")
        return R

    def hold(self, state, chains=False):
        """Hold an outgoing state built by other means (a diagnostic composition), with its readout moments in place,
        for image(). chains: whether that state was composed with this renderer's chains (``self.chains``)."""
        self.state, self._state_revision, self._with_chains = state, self.carrier.pose_revision, bool(chains) and self.chains is not None

    def _view(self, spp, seed=0, *, adapter=None, reads=None, batch=None, max_delta=8, min_lobe="bin", middle=False, reconstructor=True):
        """The arguments of image(), those that were not given filled in."""
        adapter = self.adapter if adapter is None else adapter
        if reconstructor is True:
            size = adapter.resolution if isinstance(adapter.resolution, (tuple, list)) else (adapter.resolution,) * 2
            reconstructor = self.reconstructor if self.reconstructor is not None and self.reconstructor.fits(size, spp) else None
        batch = max(1, min(spp, SAMPLES // pixel_count(adapter.resolution))) if batch is None else batch
        return dict(spp=spp, seed=seed, adapter=adapter, reads=reads, batch=batch, max_delta=max_delta, min_lobe=min_lobe, middle=middle, reconstructor=reconstructor)

    def _camera(self, view, chains):
        """The camera of a view, by kernels."""
        return KernelCamera(view["adapter"], self.carrier, view["spp"], view["seed"], scene=self.tracer, sky=None if self.points is None or self.points.sky is None or not self.points.sky.has_sky else self.points.sky, middle=view["middle"], batch=view["batch"],
                            material=self._material(), chains=chains, shots=bool(view["reconstructor"]), apart=getattr(view["reconstructor"], "by_samples", False), through=self._passes, paths=self.paths)

    def _read_by_camera(self):
        """What the camera's rays read besides the scene, by numbers that are others when it was made anew: the light of the chains and the maps of the sky."""
        return (self.carrier.pose_revision, None if self.chains is None or self.chains.standing is None else self.chains.standing.now, None if self.points is None or self.points.sky is None else self.points.builds)

    def image(self, spp, seed=0, *, adapter=None, reads=None, batch=None, max_delta=8, min_lobe="bin", middle=False, reconstructor=True):
        """One image of the held state: ([pixels, 3] float64 on the device, in the adapter's pixel order; its parts
        EMIT, L1 and H as they were traced, whether the image is reconstructed or their sum, the mask open, the number of read records and the seconds of the camera pass and of the read).
        seed: of the camera's random numbers. In a film they are the same at every frame (the default): what stands still then does not flicker (owner's decision of 2026-12-30). Another seed at every frame is for who takes the mean
        of several images.
        adapter: the camera's adapter (default: the renderer's own): any view or resolution of the same scene. One of the same
        Mitsuba scene object is traced as the renderer's own is; of another object, that scene must stand at the carrier's poses. reads: samples a pixel that read the state (default: all of them),
        max_delta, min_lobe: see TransportCamera.trace_first. batch: samples a pixel in one kernel pass. middle: the one sample of a pixel (spp=1) goes through its middle
        and not through a random point of it (KernelCamera; ValueError where Mitsuba traces). Rays that update(view=) sent off for these arguments are not sent again.
        reconstructor: True (default): the renderer's own, where it has one, the kernels trace this camera and the image is one for it (Reconstructor.fits: neither tiny nor of very many samples); another Reconstructor of this
        scene (ValueError where Mitsuba traces); None: the image as it is, the sum of its parts."""
        if self.state is None:
            raise RuntimeError("no state: call update() first")
        own = reconstructor is True
        view, (drawn, self._drawn), stages = self._view(spp, seed, adapter=adapter, reads=reads, batch=batch, max_delta=max_delta, min_lobe=min_lobe, middle=middle, reconstructor=reconstructor), (self._drawn, None), Stages()
        kernels = passed = None
        if drawn is not None and drawn[0] == view and drawn[1] == self._read_by_camera() and not self.stale and self._with_chains == (self.chains is not None):
            kernels, (*_, camera, passed) = True, drawn
        else:
            material = self._material()
            self._follow()
            if self._with_chains and self.chains.revision != self.carrier.pose_revision:
                self.chains.trace()                     # a state from before an edit: the camera's part is up to date
            kernels = self._by_kernels(view["adapter"], material)
            if kernels:
                if self.points is not None and self.points.sky is not None:
                    self.points.sky.follow(self.seed)   # (as the chains: the camera's part is up to date also with a state from before an edit)
                camera = self._camera(view, self.chains if self._with_chains else None)
            else:
                if middle or view["reconstructor"] and not own:
                    raise ValueError("the camera through Mitsuba draws its place in the pixel, and does not keep what the Reconstructor asks")
                view["reconstructor"] = None
                camera = TransportCamera(view["adapter"], self.carrier, spp, seed, batch=view["batch"], material=material, chains=self.chains if self._with_chains else None,
                                         medium_through=self._passes)
        together, reconstructor = lambda base, H: base["EMIT"] + base["L1"] + H, view["reconstructor"]
        if kernels:
            made = together if not reconstructor else lambda base, H: reconstructor(base["EMIT"], base["L1"], H, camera.shots, spp, (camera.width, camera.height), camera.samples)
            base, H, count, image = camera.whole(self.state, max_delta=max_delta, min_lobe=min_lobe, reads=reads, passed=passed, made=made)
            stages.lap("trace")
        else:
            base, records = camera.trace_first(max_delta=max_delta, min_lobe=min_lobe, reads=reads)
            stages.lap("trace")
            H, count = camera.read(records, self.state), 0 if records["pixel"] is None else len(records["pixel"])
            image = together(base, H)
        stages.lap("read")
        return image, dict(EMIT=base["EMIT"], L1=base["L1"], H=H, reconstructed=bool(reconstructor), open=base["open"], records=count, seconds=stages)
