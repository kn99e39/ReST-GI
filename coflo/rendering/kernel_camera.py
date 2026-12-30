"""The camera's first-hit pass as a kernel of this package, on the scene for kernels (coflo.physical.scene_kernel).

TransportCamera (transport_camera.py) runs the camera-side pass of the first-hit readout through Mitsuba, in kernels that Dr.Jit records in Python at every
launch: 40 ms of a frame of the Dining Room for 512 x 512 pixels with one sample each, of which the rays and the materials are a fraction of a millisecond
(WL150A, WL150B). KernelCamera is the same pass as one kernel in CUDA C++ (kernel_camera.cu), compiled once: nothing of Mitsuba or Dr.Jit runs in a frame. There
the pass takes 2 ms, and 13 ms for 16 samples a pixel (TransportCamera: 40 and 53 ms).

    scene = KernelScene(adapter, carrier, loose=movers)         # once (coflo.physical.scene_kernel); scene.follow() after an edit of the poses
    ok, why = supported(adapter, carrier, material, scene)      # the gate; False: keep TransportCamera
    camera = KernelCamera(adapter, carrier, spp, seed, scene=scene, material=material, chains=chains)
    base, records = camera.trace_first(max_delta=8, min_lobe="bin", reads=None)     # base: EMIT, L1, open (and medium_first, which is empty)
    H = camera.read(records, state)                                                 # image = EMIT + L1 + H

The estimator is that of TransportCamera's first-hit pass, whose module text says who owns which light path; the expectation of every buffer is the same, the
random numbers are not. What a scene that the kernels support leaves of it (no response is a delta distribution there, and there is no medium):

  EMIT  the emitter that the camera's ray meets, or the environment where it meets nothing: counted once, here.
  L1    at every hit of the path on the carrier, the next-event estimate of the direct scattering. On a chain surface (below) and on every other surface whose
        material has a glossy part it shares the emitters' light with the direction drawn from the material, by the power heuristic: the emitter that this
        direction meets is counted in L1 with its share. With ``chains``, also the light that the delta chains bring to the read point, read from their maps
        (DeltaChains.tables, the arithmetic of look_up): the irradiance there times the response without its cosine, for one of the kept directions of arrival.
  H     read(): the state at the read point, state.radiance(patch, bin, q, material), times the throughput of the path.

The sky from the points of the source state (``sky``, coflo.transport.sky_map). One light sample of an environment is mostly noise: in a room it asks the sun or a sky of
which the point sees a few hundredths. With the maps of the sky the sample at the read point is left to the sun and to the emitters that are no environment, and the light
of the sky comes from the map of the patch, times the diffuse part of the response; what the glossy part mirrors of the sky is found by the direction drawn from the
material, whose ray is traced anyway. The camera owns the same paths as without. L1 is then no longer free of error in the mean: the maps are smoothed. No ray is added.

The path is continued at chain surfaces: with ``chains`` their surfaces (DeltaChains.surfaces), else the surfaces whose lobe is narrower than min_lobe
(coflo.physical.response_sampling.scene_lobes, measured once an adapter). It is read at its first hit on any other carrier surface. A path that is still on
a chain surface after max_delta continuations, or after DEPTHS - 1 = 63 of them, is given up and counted in ``open``.

Which surfaces share their direct light with a drawn direction. TransportCamera marks the surfaces whose probe sends more than 2 % of the reflected flux near
the mirror direction (scene_coats). Here it is every hit whose material has a part that is not diffuse (roughplastic, roughconductor): the weights of the two
estimates sum to one for any choice, so the expectation is the same; no probe of the scene is needed, and a rough glossy surface costs one ray more.

The samples of a pixel. All numbers of a path follow (0, 2)-sequences, at every hit those of its own: the point of the pixel that the ray goes through (TransportCamera draws it at random), the point on the emitters
(its first number also chooses the emitter, as Mitsuba's sample_emitter_direction does), the direction drawn from the material, and which part of the material it is. Each takes the points of its sequence in an order
of its own, or they would go together sample by sample and a pixel would settle at a wrong value (kernel_camera.cu, ``shuffled``; the error of a pixel of one key falls as one over the root of the samples:
tests/test_coflo_kernel_camera.py). For an image by itself the samples of all pixels are the points of one such sequence, along a curve that fills square after square (View.index): in every square of pixels they
are dealt out as evenly as in a pixel, so that the noise cancels between neighbours, which a filter such as the Reconstructor mixes. With ``sequence`` every pixel has its own, which goes on over several cameras,
as in TransportCamera.

What is followed more than once. A path that meets glass first goes both ways, at either wall of a pane, and from the first narrow lobe that it meets a path can go on along several directions (``paths``): lamps that
are mirrored in polished things make most of the noise of an image that shows them, and few pixels do.

One lane is one sample, the lanes of a pixel side by side; a launch takes LAUNCH samples at most. A lane adds what it found to the sums of its pixel atomically:
float terms in double sums, so the order of the lanes shows in the last bits at most. (Not one lane a pixel that takes its samples in turn: the time of a launch
is that of its slowest lane, and the carrier's address of a few read points costs many times what it does for the others (atlas::address, where the sums in the
tables of the chart do not answer: 13 of 250,651 points in the Dining Room). Side by side they cost a launch the time of one, in turn their sum.)

The records. A sample below ``reads`` that reaches a read point leaves one record: surface, primitive, point, direction (towards the camera), weight (the
throughput), pixel, the material group and scale of the point (``material``), and the carrier's address (patch, bin, q), found in the kernel that traces, in single precision (coflo.geometry.hit_address), and
where that does not answer by the charts' own arithmetic (coflo.geometry.mesh_address: meshes in atlas charts with tables, and rectangles). A hit that the kernel cannot address (a triangle that lies in no
chart, a mesh with another partition or without tables) is addressed by the carrier after the pass and gets its chains' light from a second kernel. The records are returned as rows of
tensors in the format of TransportCamera.trace_first, the integers and q as int64 and float64; points, directions, weights and scales are float32. A lane
takes the row of a record from a counter on the device, so the rows are in the order in which the lanes got there: the records of a pass are the same set at
every run, their order is not (a sum over them, as read() makes, differs by its rounding).

Waiting for the device: once in trace_first, where the number of the records is read from the counter (the host must know it: the rows are tensors of that
length), and with it whether any was left to the carrier. Nothing is recorded or compiled per frame, and a new KernelCamera costs no work on the device: what belongs to the adapter (the lens), to the material
groups and to the program is kept with them.

Limits: those of the scene for kernels (scene_kernel.supported), a carrier with at least one mesh in an atlas chart, the camera rays of MeshSceneAdapter (an
adapter whose ``rays`` are its own is refused), a sensor that is a pinhole
camera (measured against the sensor's own rays, once an adapter and again when the adapter has another sensor or a value of it was replaced: a camera that moves
by an edit of the sensor pays that measurement, through Mitsuba, at every place), no point lights, no medium boundary, and material groups that come as tables
(MaterialGroups.at_hit of coflo.physical.mesh_scene, or none).
"""

import math
from pathlib import Path

import numpy as np
import torch

from ..geometry.hit_address import hit_address
from ..geometry.mesh_address import mesh_address
from ..physical.cuda_kernel import Program, upload
from ..physical.mesh_scene import MeshSceneAdapter
from ..physical.ray_kernel import ray_kernel
from ..physical.scene_kernel import Unsupported, Watch, scene_of
from ..physical.scene_kernel import supported as scene_supported
from ..transport.delta_chains import THROUGH

SOURCE = Path(__file__).with_suffix(".cu")
LAUNCH = 1 << 21                # samples of one launch, at most (a launch must not hold the device long, and its light samples wait in a list of 44 bytes each)
CHUNK = 1 << 20                 # records that a state is asked for at once
LEFT = -2                       # kernel_camera.cu: the patch of a record whose address is left to the carrier
NO_SKY = dict(dict.fromkeys(("chance", "sun", "sun_share", "marked", "node", "cell", "row", "mass", "turn")), suns=0, across=0, down=0, tall=0, width=0, height=0, sun_total=1., level=0.)        # (a kernel without SKY)
NO_MAP = dict(dict.fromkeys(("node", "block", "cosine", "parted", "apart", "view", "taken")), side=0, fields=0)
DT = torch.float64
APART = 1 << 24                 # samples of an image whose light is left sample by sample, at most (three sums of 24 bytes each)
_more_rays = [2.]               # room for the light samples of a camera sample beyond those of its read point (kernel_camera.cu, Waiting); it grows where that does not do


_more_records = [0]            # read points of a sample behind those it is sure to have room for: a path that crosses a medium leaves one at every crossing; it grows where that does not do


def _held(struct):
    """The tensors that a structure for kernels points to now, as long as somebody has this list."""
    return [_held(x) if hasattr(x, "_given") else x for x in struct._given.values()]


def pixel_count(resolution):
    """Pixels of a film: resolution is the edge of a square film or (width, height)."""
    if isinstance(resolution, (tuple, list)):
        return int(resolution[0]) * int(resolution[1])
    return int(resolution) * int(resolution)


def _lens(adapter):
    """[14] float32 on the device: the eye, the unit direction through the middle of the film, the steps to its right and its upper edge (a ray's direction is
    ahead + x right + y up, x = 2u - 1, y = 1 - 2v), the near and the far distance. Kept with the adapter for as long as it has the same sensor (and ``pinhole``, where
    that was replaced) and no value of the sensor is replaced. The sensor's own rays are compared with it once: a sensor that is no pinhole camera of this form (a thin lens,
    a film that is not centred) is refused."""
    kept, sensor, own = adapter.__dict__, adapter.sensor, adapter.__dict__.get("pinhole")
    if "_kernel_lens" not in kept or kept["_kernel_sensor"][0] is not sensor or kept["_kernel_sensor"][1] is not own or kept["_kernel_sensor"][2].edited():
        mi = adapter.mi
        params = mi.traverse(sensor)
        kept["_kernel_sensor"] = sensor, own, Watch(params)
        try:
            near, far = float(np.array(params["near_clip"]).reshape(-1)[0]), float(np.array(params["far_clip"]).reshape(-1)[0])
            eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in adapter.pinhole())
            u, v = (x.reshape(-1) for x in np.meshgrid(np.linspace(.01, .99, 9), np.linspace(.01, .99, 9)))
            ray = sensor.sample_ray(0., .5, mi.Point2f(mi.Float(u.astype(np.float32)), mi.Float(v.astype(np.float32))), mi.Point2f(.5))[0]
            o, d = (np.stack([np.array(x[k], np.float64).reshape(-1) for k in range(3)], 1) for x in (ray.o, ray.d))
            reach = np.broadcast_to(np.array(ray.maxt, np.float64).reshape(-1), (len(u),))
            way = ahead + (2 * u - 1)[:, None] * right + (1 - 2 * v)[:, None] * up
            way /= np.linalg.norm(way, axis=1, keepdims=True)
            cosine = way @ ahead
            off = max(np.abs(way - d).max(), np.abs(eye + way * (near / cosine)[:, None] - o).max() / (1 + np.abs(eye).max()), np.abs((far - near) / cosine / reach - 1).max())
            kept["_kernel_lens"] = upload(np.concatenate((eye, ahead, right, up, (near, far))), torch.float32) if off < 1e-4 else f"the sensor's rays are {off:.1e} off those of a pinhole camera with a centred film"
        except (KeyError, TypeError, ValueError, RuntimeError) as e:
            kept["_kernel_lens"] = f"the sensor does not say what a pinhole camera says ({type(e).__name__}: {e})"
    if isinstance(kept["_kernel_lens"], str):
        raise Unsupported(kept["_kernel_lens"])
    return kept["_kernel_lens"]


def _groups(material):
    """[surfaces, 2] int32 on the device for the ``material`` of a camera: of every carrier surface its material group, and whether the scale of the group is
    the diffuse reflectance at the point (else 1). None without materials. Kept with the object that the function belongs to."""
    if material is None:
        return None
    owner = getattr(material, "__self__", None)
    if owner is None or not hasattr(owner, "of_spec") or not hasattr(owner, "textured"):
        raise Unsupported("material groups that are no tables (wanted: the at_hit of an object with of_spec and textured, as coflo.physical.mesh_scene.MaterialGroups)")
    kept = owner.__dict__
    if "_kernel_groups" not in kept:
        kept["_kernel_groups"] = torch.stack((owner.of_spec, owner.textured[owner.of_spec].to(owner.of_spec.dtype)), 1).to(torch.int32).contiguous()
    return kept["_kernel_groups"]


def _maps(chains):
    """The maps of the chains' last trace (DeltaChains.tables; None where there are none)."""
    return None if chains is None else getattr(chains, "tables", None)


def supported(adapter, carrier, material=None, scene=None):
    """(True, "") where KernelCamera can take the place of TransportCamera's first-hit pass for this adapter, carrier and material function (see Limits in
    the module text), else (False, why not). The work is done once and kept. scene: the KernelScene that the camera is to trace; where it is one of the adapter's Mitsuba
    scene, that scene is known to be one for kernels, and no tables are made for the adapter (another view of the scene would hold them a second time)."""
    if scene is None or scene_of(scene.adapter) is not scene_of(adapter):
        ok, why = scene_supported(adapter)
        if not ok:
            return False, why
    if getattr(getattr(adapter, "rays", None), "__func__", None) is not MeshSceneAdapter.rays:
        return False, "an adapter with camera rays of its own"
    if getattr(adapter, "spots", None) or getattr(adapter, "dielectric", None) is not None:
        return False, "a dielectric domain or point lights"
    if mesh_address(carrier) is None:
        return False, "a carrier without a mesh in an atlas chart with tables"
    try:
        _lens(adapter), _groups(material)
    except Unsupported as e:
        return False, str(e)
    return True, ""


class KernelCamera:
    """Buffers are [pixels, 3] float64 in the adapter's pixel order (row-major: pixel = y * width + x), as TransportCamera's."""

    def __init__(self, adapter, carrier, spp, seed, *, scene, batch=None, material=None, chains=None, sequence=None, sky=None, middle=False, shots=False, apart=False, through=False, paths=1):
        """As TransportCamera(adapter, carrier, spp, seed, batch=, material=, chains=, sequence=), with the scene for kernels.
        scene: the KernelScene of this carrier (coflo.physical.scene_kernel), of this adapter or of another adapter of the same Mitsuba scene (another view).
        batch: samples a pixel in one launch, at most (default: all of them; a launch takes LAUNCH samples at most whatever it is).
        material: the group_scale function of the scene's spatial weights at a hit (MaterialGroups.at_hit); its tables are read, it is not called. None: the
        records hold no material and a read state finds it from the addresses.
        chains: the DeltaChains of the scene at its current poses; the states that are read must be composed with the same chains.
        sequence: (key, first), as in TransportCamera: this camera's samples are the points first, first + 1, .. of the sequences that ``key`` scrambles, of every pixel's own. None: an image by itself; the samples of all
        its pixels are one set then (kernel_camera.cu, View.index), whose noise cancels between neighbours: less of it is left behind a filter.
        sky: None, or the coflo.transport.sky_map.SkyMap of this carrier at its current poses: the light of the sky at the read points is then read from it (see the module text).
        middle: the ray of an image of one sample goes through the middle of its pixel, not through a random point of it. Edges are then steps, and they stand still from image to image.
        shots: also keep what the rays of the image meet first (``shots`` after a pass: key [pixels x spp], shade [pixels x spp, 8]; kernel_camera.cu), for coflo.rendering.reconstructor.
        apart: whole() also leaves the light sample by sample (``samples``: EMIT, L1, H [pixels x spp, 3], and place [pixels x spp, 2], where in the pixel each ray goes through), for who puts them together otherwise than by
        pixels; of images of so few samples that this takes no more than APART rows (else ``samples`` is None).
        through: rays go on through a medium without a collision, as with TransportCamera's medium_through; a path without it ends at the medium's boundary, where it has read the state.
        paths: along how many directions a path goes on from the first narrow lobe that it meets (kernel_camera.cu, WAYS); as many ask the emitters there. The other hits cost no more."""
        ok, why = supported(adapter, carrier, material, scene)
        if not ok:
            raise Unsupported(why)
        if scene.carrier is not carrier or scene_of(scene.adapter) is not scene_of(adapter):
            raise ValueError("the scene for kernels belongs to another carrier or to another Mitsuba scene")
        self.a, self.car, self.spp, self.seed, self.scene, self.lens = adapter, carrier, int(spp), int(seed), scene, adapter._kernel_lens       # (looked at by supported)
        self.material = material
        self.chains = None if chains is None or chains.empty else chains
        self.sequence = (int(seed), 0) if sequence is None else (int(sequence[0]), int(sequence[1]))
        self.res = adapter.resolution
        self.first = self.sequence[1]
        side = 1 << max(int(v) - 1 for v in (adapter.resolution if isinstance(adapter.resolution, (tuple, list)) else (adapter.resolution,) * 2)).bit_length()
        if sequence is None and side * side * self.spp <= 1 << 28:                             # (what the kernel counts with holds 16 times as many: paths that go on along several directions)
            self.first = -1
        self.pixels = pixel_count(adapter.resolution)
        self.width, self.height = (int(adapter.resolution[0]), int(adapter.resolution[1])) if isinstance(adapter.resolution, (tuple, list)) else (int(adapter.resolution),) * 2
        self.batch = max(1, min(int(batch) if batch else self.spp, LAUNCH))
        if sky is not None and sky.light.scene is not scene:
            raise ValueError("the sky's maps belong to another scene for kernels")
        if middle and int(spp) != 1:
            raise ValueError("only the one sample of a pixel can go through its middle")
        self.sky, self.middle, self.shots, self._wants_shots = sky, bool(middle), None, bool(shots)
        self.samples, self.apart = None, bool(apart) and self.pixels * self.spp <= APART
        self.slots = self.pixels * self.spp if self.apart else self.pixels      # rows of the sums
        self.program = Program(SOURCE, **({} if sky is None else dict(SKY=1)), **({} if int(paths) == 1 else dict(WAYS=max(1, int(paths)))))
        self.left = 0                                   # records of the last pass whose address the carrier gave
        self.through = bool(through) and getattr(adapter, "medium", None) is not None
        self.ways = (2 if getattr(adapter, "dielectrics", None) else 1) + (1 + _more_records[0] if self.through else 0)

    def _narrow(self, min_lobe):
        """[surfaces] int32: where the path goes on (see the module text); None: nowhere."""
        car = self.car
        if self.chains is not None:
            marks = self.chains.surfaces
        elif min_lobe is not None:
            from ..physical.response_sampling import scene_lobes
            marks = scene_lobes(self.a, car) < (2 * math.pi / car.nphi if isinstance(min_lobe, str) else float(min_lobe))
        else:
            return None
        return marks.to(torch.int32).contiguous()

    def trace_first(self, max_delta=8, min_lobe="bin", reads=None, passed=None):
        """The camera-side pass, without any state: ({EMIT, L1, medium_first, open: [pixels, 3] sample means}, the read records). As
        TransportCamera.trace_first: max_delta continuations of a path at most; min_lobe (radians, "bin" for one direction bin of the carrier, None for no
        continuation) is not used with ``chains``; reads: the samples a pixel that leave a record (default: all; 0: the camera's own part alone). The device
        is waited for where the records are gathered. passed: what start() with these settings gave."""
        out, rec, reads, count, left, late = self.start(max_delta, min_lobe, reads) if passed is None else passed
        if self._missed(rows=int(count)):
            return self.trace_first(max_delta, min_lobe, reads)
        samples = self._gather(rec, reads, count, left, late)                   # (a record that gets its address there adds to the sums)
        return self._means(out), samples

    def _means(self, out):
        """The means over the samples of a pixel of the sums of a pass; those of each sample are kept (``samples``)."""
        if self.apart:
            self.samples = dict(self.samples or {}, **{k: out[k] for k in ("EMIT", "L1") if k in out}, place=self.shots["place"])
            out = {k: v.view(self.pixels, self.spp, 3).sum(1) if len(v) == self.slots else v for k, v in out.items()}
        return {k: v if self.spp == 1 else v / self.spp for k, v in out.items()}

    def whole(self, field, max_delta=8, min_lobe="bin", reads=None, passed=None, made=None):
        """trace_first() and read() of a state in one go: ({EMIT, L1, medium_first, open}, H, the number of read records). A state that can (SplitReadField.sees) answers the records by a launch of
        its own, and the device is waited for once, at the end. passed: what start() with these settings gave.
        made: a function of the two, whose launches then stand in line behind these before the device is waited for: its answer comes fourth. (It is asked again where the carrier had to answer records.)"""
        reads = self.spp if reads is None else max(0, min(int(reads), self.spp))
        if not reads or self.material is None or not hasattr(field, "sees") or not getattr(field, "reads_material", False) or not field.sees():
            base, samples = self.trace_first(max_delta, min_lobe, reads, passed)
            H = self._of_state(self.read(samples, field) * samples.get("count", self.spp), reads)
            return (base, H, 0 if samples["pixel"] is None else len(samples["pixel"]), *(() if made is None else (made(base, H),)))
        out, rec, reads, count, left, late = self.start(max_delta, min_lobe, reads, points=False) if passed is None else passed
        H, bad = torch.zeros((self.slots, 3), dtype=DT, device="cuda"), torch.zeros(1, dtype=torch.int32, device="cuda")
        field.seen(rec, self.pixels * reads * self.ways, count, H, bad)

        def answer():
            base, seen = self._means(out), self._of_state(H, reads)
            return base, seen, *(() if made is None else (made(base, seen),))
        base, seen, *more = answer()
        rows, missing, wrong, *asked = torch.cat((count, left, bad, *(many for many, _, _ in self._waits))).tolist()           # (waits for the device)
        if self._missed(asked, rows):
            return self.whole(field, max_delta, min_lobe, reads, made=made)
        self.left = 0
        if wrong:
            raise ValueError("a read on a patch the state was made without (SplitReadout, unread)")
        if missing:                                                             # records without an address: by the carrier, and read by themselves
            rec = {k: None if v is None else v[:rows] for k, v in rec.items()}
            rest = torch.nonzero(rec["patch"] == LEFT)[:, 0]
            self._address(rec, rest, count, late)
            H.index_add_(0, rec["pixel"][rest], field.radiance(rec["patch"][rest].long(), rec["bin"][rest].long(), rec["q"][rest].to(DT), material=(rec["group"][rest].long(), rec["scale"][rest])).to(DT) * rec["weight"][rest])
            base, seen, *more = answer()
        return base, seen, rows, *more

    def _of_state(self, H, reads):
        """The mean over the samples of a pixel of what they read of the state, from the sums; that of each sample is kept."""
        if self.apart:
            self.samples = dict(self.samples or {}, H=H if reads == self.spp else H * (self.spp / reads))
            H = H.view(self.pixels, self.spp, 3).sum(1)
        return H if reads == 1 else H / reads

    def start(self, max_delta=8, min_lobe="bin", reads=None, points=True, before=None):
        """Sends off the rays of trace_first (or of ``whole``), which ask no state: a caller that knows its view before the state is there gives the device this work while it prepares the state, and hands the
        answer over later (``passed``). It is (sums, the records' tensors, reads, how many records there are and how many of them have no address, [1] each on the device, late: see _gather).
        points: whether the records say which points of the scene they are; whole() asks their addresses alone. before: a function to call when all is ready, which is given the one that sends the launches off, and has to call it."""
        car, n, program = self.car, self.pixels, self.program
        reads = self.spp if reads is None else max(0, min(int(reads), self.spp))
        chains, sky = self.chains, self.sky
        if sky is not None:
            if reads == 0:
                raise ValueError("the sky's light at the read points is taken with their records: reads must not be 0")
            if sky.revision != car.pose_revision:
                raise RuntimeError("the sky's maps belong to other poses of the carrier: follow() makes them anew")
        if chains is not None:
            if reads == 0:
                raise ValueError("the chains' light at the read points is taken with their records: reads must not be 0")
            if chains.revision != car.pose_revision:
                raise RuntimeError("the chains belong to other poses of the carrier: trace() them again")
        self.scene.follow()
        zeros = lambda rows=n: torch.zeros((rows, 3), dtype=DT, device="cuda")
        out = dict(EMIT=zeros(self.slots), L1=zeros(self.slots), medium_first=zeros(), open=zeros())
        left, count = (torch.zeros(1, dtype=torch.int32, device="cuda") for _ in range(2))
        suns, waits = 1 if sky is None else sky.suns, []
        groups, rows = _groups(self.material), n * reads * self.ways             # a sample leaves one record at most, one that meets glass first two
        empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device="cuda") if rows else None
        rec = dict({k: empty(rows, dtype=torch.int32) for k in ("surface", "prim", "pixel", "patch", "bin")}, group=empty(rows, dtype=torch.int32) if groups is not None else None,
                   point=empty(rows, 3), direction=empty(rows, 3), weight=empty(rows, 3), scale=empty(rows, 3) if groups is not None else None, q=empty(rows, 4))
        tables = _maps(chains)
        glints = program.struct("Glints", **({k: tables[k] for k in ("has", "offset", "cells", "n", "irradiance", "way")} if tables else dict.fromkeys(("has", "offset", "cells", "n", "irradiance", "way"))),
                                picks=chains.picks if tables else 1)
        view = program.struct("View", lens=self.lens, narrow=self._narrow(min_lobe), group=groups, width=self.width, height=self.height, offset=0, first=0, per=0, spp=self.spp, reads=reads,
                              depths=int(max_delta) + (THROUGH if getattr(self.a, "dielectrics", None) else 0), index=self.first, seed=(self.seed * 7919 + 104729) & 0xffffffff, key=self.sequence[0] & 0xffffffff, suns=1 if sky is None else sky.suns, middle=int(self.middle), through=int(self.through), share=self.spp / reads if reads else 0., apart=int(self.apart), points=int(points))
        light, map_ = (program.struct("SkyLight", **NO_SKY), program.struct("SkyMap", **NO_MAP)) if sky is None else (sky.light.given(program), sky.given(program))
        sums = program.struct("Sums", emit=out["EMIT"], direct=out["L1"], open=out["open"], left=left)
        records, self._room = program.struct("Records", count=count, room=rows, **rec), rows
        many = n * self.spp
        self.shots = dict(key=torch.empty(many, dtype=torch.int32, device="cuda"), shade=torch.empty((many, 8), dtype=torch.float16, device="cuda"),
                          place=torch.empty((many, 2), dtype=torch.float32, device="cuda") if self.apart else None) if self._wants_shots or self.apart else None
        shots = program.struct("Shots", **(self.shots or dict(key=None, shade=None, place=None)))
        given, hits, charts, run = self.scene.given(program), hit_address(self.scene, car).given_to(program), mesh_address(car).given_to(program), ray_kernel(program, "first_hit")
        ask = ray_kernel(program, "unhidden")

        def send(done=0):
            self._holds = [_held(x) for x in (given, hits, charts, view, glints, light, map_, sums, records, shots)], getattr(getattr(self.scene, "_group", None), "memory", None)       # (whoever launched this can be beside others, who go on)
            while done < self.spp:
                per = min(self.batch, self.spp - done)
                view.set(first=done, per=per)
                step = max(1, LAUNCH // per)                                    # pixels of a launch
                for offset in range(0, n, step):
                    view.set(offset=offset)
                    lanes = min(step, n - offset) * per
                    room = math.ceil(lanes * (suns + _more_rays[0]))
                    waiting = program.struct("Waiting", **{k: torch.empty(room * m, dtype=torch.float32, device="cuda") for k, m in (("from", 4), ("along", 4), ("light", 3))}, count=torch.zeros(1, dtype=torch.int32, device="cuda"),
                                             room=room)
                    run(lanes, given, hits, charts, view, glints, light, map_, sums, records, shots, waiting)
                    ask(room, given, waiting, sums)
                    waits.append((waiting._given["count"], lanes, room))
                done += per
        send() if before is None else before(send)
        self._waits = waits
        return out, rec, reads, count, left, lambda rows, records: ray_kernel(program, "late_glints")(len(rows), given, view, glints, light, map_, sums, records, rows) if tables or sky is not None else None

    def _missed(self, asked=None, rows=0):
        """Whether a launch of the last pass had more light samples than room for them, or the pass more records; the next pass has enough. asked: how many each had (default: asks the device); rows: the records."""
        asked = [] if not self._waits else torch.cat([many for many, _, _ in self._waits]).tolist() if asked is None else asked
        full = rows > self._room
        if full:
            more = math.ceil(1.1 * rows / (self._room / self.ways)) - self.ways
            _more_records[0] += more
            self.ways += more
        if all(many <= room for many, (_, _, room) in zip(asked, self._waits)):
            return full
        suns = 1 if self.sky is None else self.sky.suns
        _more_rays[0] = max(_more_rays[0], max(1.1 * many / lanes for many, (_, lanes, _) in zip(asked, self._waits)) - suns)
        return True

    def _address(self, rec, rest, count, late):
        """The address of the records ``rest``, by the carrier, and the light that the camera's kernel would have read there."""
        self.left = len(rest)
        patch, bins, q, _ = self.car.address(rec["surface"][rest].long(), rec["point"][rest].to(DT), rec["direction"][rest].to(DT), rec["prim"][rest].long())
        rec["patch"][rest], rec["bin"][rest], rec["q"][rest] = patch.to(torch.int32), bins.to(torch.int32), q.to(torch.float32)
        late(rest.contiguous(), self.program.struct("Records", count=count, room=len(rec["pixel"]), **rec))

    def _gather(self, rec, reads, count, left, late):
        """The records of a pass (the format of TransportCamera.trace_first): the rows that the kernel filled. Waits for the device. A record that the kernel could
        not address gets its address from the carrier, and its chains' light from ``late``(rows, the records as the kernel's structure)."""
        nothing = dict(surface=None, point=None, direction=None, weight=None, pixel=None)
        self.left = 0
        if not reads:
            return dict(nothing, on_medium=None, prim=None, count=reads, material=None, address=None, x1=dict(nothing))
        rows, left = torch.cat((count, left)).tolist()                          # here the number of records must be known on the host
        rec = {k: None if v is None else v[:rows] for k, v in rec.items()}
        if left:
            self._address(rec, torch.nonzero(rec["patch"] == LEFT)[:, 0], count, late)
        rec = {k: v if v is None or v.dtype != torch.int32 else v.long() for k, v in rec.items()}
        yes, no = torch.ones(rows, dtype=torch.bool, device="cuda"), torch.zeros(rows, dtype=torch.bool, device="cuda")
        return dict(surface=rec["surface"], point=rec["point"], direction=rec["direction"], weight=rec["weight"], pixel=rec["pixel"], on_medium=no, prim=rec["prim"], count=reads,
                    material=None if rec["group"] is None else (rec["group"], rec["scale"]), address=(yes, rec["patch"], rec["bin"], rec["q"].to(DT)), x1=dict(nothing))

    def read(self, samples, field, where="x2", medium_only=False):
        """Sample means [pixels, 3] of a state read at the records: H = T B(y, w). As TransportCamera.read; the readings of a medium boundary (where="x1",
        medium_only) are empty, since a scene for kernels has none."""
        out = torch.zeros((self.slots, 3), dtype=DT, device="cuda")
        if where == "x1" or medium_only or samples["surface"] is None or not len(samples["surface"]):
            return out
        _, patch, bins, q = samples["address"]
        material = samples.get("material") if getattr(field, "reads_material", False) else None
        for s in range(0, len(patch), CHUNK):
            sl = slice(s, s + CHUNK)
            known = {} if material is None else dict(material=(material[0][sl], material[1][sl]))
            out.index_add_(0, samples["pixel"][sl], field.radiance(patch[sl], bins[sl], q[sl], **known).to(DT) * samples["weight"][sl])
        return out / samples.get("count", self.spp)
