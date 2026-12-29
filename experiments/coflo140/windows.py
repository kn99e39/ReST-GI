"""States of a scene a window of patches at a time: no state is held in full, neither on the device nor in host memory.

S acts inside a patch: the outgoing rows of some patches follow from their own incident rows, and these from the packets that reached the patches.
What is kept of a state is therefore its packets (address, place and direction in it, flux: 32 bytes each, on the device). The rows of a window of patches are
encoded, responded, read by the camera, drawn from for the next coupling, and dropped. The steps are the package's own (FunctionalField, apply_response,
MaterialReadout, GlobalGenerator.decode, the coupling's rays) on fields that hold the rows of the window alone.

The states of BMW27 (13.5 and 17.7 GB) filled the memory of a desktop computer: torch 2.8 on Windows (its allocator is mimalloc 2.2.3) neither gives back
nor reuses a freed host block of 2 GB, so that every state built stayed with the process (139 GB after six states). memory_cap() bounds what the process may
commit at all, so that a mistake of that kind ends the program and not the computer.

Differences from coflo.transport.compose.coflo_response with host states: the draws of a coupling are shared out over the windows in proportion to their
outgoing flux (at least one for a window that sends light) and jittered in equal steps of it inside a window (FunctionalField.draw stratified=True): the same
expectation, less counting noise.
"""

import ctypes
import math
import os

import torch

from coflo.physical.interop import release_device_memory
from coflo.physical.tracing import depart, incidence, intersect
from coflo.transport import coupling
from coflo.transport.coupling import BoundaryRays, encode_incidence, new_generator
from coflo.transport.field import FunctionalField, PatchLattices
from coflo.transport.generator import field_bin_moments
from coflo.transport.material_readout import MaterialField, _PlainBlocks, plain_weights
from coflo.transport.medium_nodes import ANG, S_IN, S_OUT, NodeMediumOperator
from coflo.transport.operator import apply_response

RAYS = 1 << 22                  # rays traced and addressed at once: addressing costs some 10 ms a surface on top of its rays
coupling.CHUNK = RAYS


# ------------------------------------------------------------------------------------------------ memory of the process
def memory():
    """(committed, in RAM) of this process in GB; None where the system does not tell."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]

    kernel, c = ctypes.WinDLL("kernel32"), Counters()
    c.cb = ctypes.sizeof(c)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.private / 1e9, c.ws / 1e9


def memory_cap(gb):
    """The process may commit at most gb GB (Windows job object): an allocation beyond it fails in this process."""
    if os.name != "nt" or not gb:
        return
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
                    ("max_ws", ctypes.c_size_t), ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job, limit = kernel.CreateJobObjectW(None, None), Extended()
    limit.basic.flags, limit.process_memory = 0x100, int(gb * 1e9)               # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    if not (job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limit), ctypes.sizeof(limit))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise OSError(ctypes.get_last_error(), "the memory of this process cannot be bounded")
    memory_cap.job = job                                                         # the limit lasts as long as the handle


def known_sizes(P, folder):
    """The protocol with the patch sizes that its kept carrier was built with, in place of the surface budget they follow from: the budget needs the areas of
    the meshes, and Dr.Jit 0.4.6 never returns from such a sum on an RTX 5080 for some meshes (7,168 triangles in Spaceship)."""
    file = folder / P["out"] / f"{P['scene']}_carrier.pt"
    if P.get("surface_budget") and file.exists():
        what = torch.load(file, map_location="cpu", weights_only=False)["what"]
        P = dict(P, surface_budget=None, sizes=dict(zip(what["shapes"], what["sizes"])))
    return P


# ------------------------------------------------------------------------------------------------ windows
class SomeLattices(PatchLattices):
    """The lattices of some patches alone: a field on them holds the rows of these patches only (other patches have no class)."""

    def __init__(self, full, patches):
        self.carrier, self.spatial, self.angular = full.carrier, full.spatial, full.angular
        self.sizes, self.members = [], []
        self.cls, self.local = torch.full_like(full.cls, -1), torch.zeros_like(full.local)
        kind = full.cls[patches]
        for k in torch.unique(kind).tolist():
            m = patches[kind == k]
            self.cls[m], self.local[m] = len(self.sizes), torch.arange(len(m), device=m.device)
            self.sizes.append(full.sizes[k])
            self.members.append(m)


class Windows:
    """The patches of a scene in windows of at most `gb` GB of incident and outgoing rows, patches of one material group side by side. apart (bool per
    patch): these patches share no window with others. prepare, leaves and rest are where a scene with domains adds their operators (DomainWindows)."""

    def __init__(self, adapter, carrier, layout, spatial, operators, readout, gb=1.0, apart=None):
        self.adapter, self.car, self.layout, self.ops, self.readout = adapter, carrier, layout, operators, readout
        z = layout.sizes()
        size = ((z[:, 0] * z[:, 1]) ** 2 + (z[:, 2] * z[:, 3]) ** 2) * carrier.NB * 12
        apart = torch.zeros(carrier.NP, dtype=torch.bool, device=z.device) if apart is None else apart
        kind = torch.unique(torch.cat([apart[:, None].long(), readout.primary[:, None], z], 1), dim=0, return_inverse=True)[1]
        order = torch.argsort(kind, stable=True)
        total, other = torch.cumsum(size[order], 0), ~apart[order]
        before = total[other][-1] if bool(other.any()) else 0
        window = torch.where(other, (total - 1) // int(gb * 1e9), carrier.NP + (total - before - 1) // int(gb * 1e9))
        window = torch.unique(window, return_inverse=True)[1]
        self.n, self.window_of = int(window[-1]) + 1, torch.empty_like(window)
        self.window_of[order] = window
        self.members = [torch.nonzero(self.window_of == w)[:, 0] for w in range(self.n)]
        self.own = list(spatial.blocks)
        plain = []
        for s_in, s_out, patches in layout.spatial_classes():
            for g in torch.unique(readout.primary[patches]).tolist():
                if g >= 0:
                    p = patches[readout.primary[patches] == g]
                    plain.append((g, p, plain_weights(s_in, s_out, carrier.device).expand(len(p), 3, -1, -1), s_in, s_out))
        self.plain, self._blocks = plain, {}
        self.share = torch.full((self.n,), .5, dtype=torch.float64)              # outgoing over incident flux of a window, as last seen
        self.flux_in, self.flux_out = None, None

    def blocks(self, w, plain):
        """The response blocks of spatial weights (plain: without the material scale) that touch window w."""
        if (w, plain) not in self._blocks:
            found = []
            for g, patches, W, s_in, s_out in self.plain if plain else self.own:
                sel = torch.nonzero(self.window_of[patches] == w)[:, 0]
                if g >= 0 and len(sel):
                    found.append((g, patches[sel], W[sel], s_in, s_out))
            self._blocks[w, plain] = _PlainBlocks(found)
        return self._blocks[w, plain]

    def incident(self, w):
        return FunctionalField(self.car, lattices=SomeLattices(self.layout.incident, self.members[w]))

    def outgoing(self, w):
        return FunctionalField(self.car, lattices=SomeLattices(self.layout.outgoing, self.members[w]))

    def respond(self, w, x, plain=False):
        """The outgoing rows of window w; plain: as a read state, whose material is applied where it is read."""
        y = apply_response(x, self.ops, self.blocks(w, plain), out=self.outgoing(w))
        return MaterialField(self.readout, base=y) if plain else y

    def capture(self):
        """A BoundaryRays for the domains that take their incidence as rays."""

    def prepare(self, light, seed, seen):
        """Called before the windows of a response are gone through."""

    def lit(self, w, coming):
        """Whether window w sends light."""
        return float(coming[w]) > 0

    def leaves(self, w, y):
        """The part of the outgoing rows that the draws of the coupling stand for."""
        return y

    def rest(self, nxt):
        """Couples what `leaves` left out."""

    # -------------------------------------------------------------------------------------------- one response over all windows
    def sweep(self, light, rays=0, seed=0, read=(), seen=None, batch=RAYS):
        """S on the light that arrives (Packets or Generated), window by window. rays: packets drawn from the outgoing rows and coupled; returned as
        Packets. read: pairs (Records, image) that take the outgoing rows (Records.plain: the read state). seen(w, x): called with the incident rows."""
        nxt, gen = Packets(self) if rays else None, new_generator(seed) if rays else None
        if rays:
            nxt.boundary = self.capture()
        coming = light.flux.sum(1).cpu()
        unit = float((coming * self.share).sum()) / max(rays, 1)
        self.flux_in, self.flux_out, held = light.flux.sum(0).tolist(), torch.zeros(3, dtype=torch.float64), []

        def trace():
            patch, bins, q, flux = (torch.cat([h[i] for h in held]) for i in range(4))
            held.clear()
            point, _, w = self.car.rays(patch, bins, q)
            packets = depart(point, w, flux)
            si, index, valid = intersect(self.adapter, packets)
            nxt.arrive(incidence(si, index, packets, valid))

        self.prepare(light, seed, seen)
        for w in range(self.n):
            if not self.lit(w, coming):
                continue
            x = light.rows(w)
            if seen is not None:
                seen(w, x)
            for records, image in read:
                if records.plain:
                    records.read(w, self.respond(w, x, plain=True), image)
            if not rays and all(r.plain for r, _ in read):
                continue
            y = self.respond(w, x)
            del x
            for records, image in read:
                if not records.plain:
                    records.read(w, y, image)
            self.flux_out += y.total().double().cpu()
            if rays:
                y = self.leaves(w, y)
                mass = sum(float(p.values.sum(1).clamp_min(0).sum(dtype=torch.float64)) for p in y.parts)
                self.share[w] = mass / max(float(coming[w]), 1e-30)
                n = math.ceil(mass / unit)
                for part in [batch] * (n // batch) + [n % batch] * (n % batch > 0):
                    patch, bins, q, flux = y.draw(part, gen, stratified=True)
                    held.append((patch, bins, q, flux * (part / n)))
                    if sum(len(h[0]) for h in held) >= batch:
                        trace()
                        release_device_memory()
            del y
        if held:
            trace()
        if rays:
            self.rest(nxt)
            if nxt.boundary is not None:
                nxt.boundary.launches = 1       # every ray carries its share of all launches
        release_device_memory()
        return nxt


class Rows:
    """What a dielectric operator uses of an incident state: rays on its boundary, or the rows of its patches."""

    def __init__(self, boundary, fields):
        self.boundary, self.fields = boundary, fields

    def compact(self, patches):
        return self.fields


class DomainWindows(Windows):
    """Windows of a scene with a medium (NodeMediumOperator; or None) and dielectrics (DielectricOperator), whose patches share no window with others.

    Before the windows of a response are gone through, prepare() goes through the incident rows of the boundary windows once and takes from them what the
    operators need: the medium's entry node totals (its scattered response is a matrix product from entry to exit nodes) and packets for its unscattered part, the
    glass's rows. Exits are kept as packets by window. respond() then gives the outgoing rows of a boundary window: the medium's exit nodes spread over the
    directions, and the packets of the exits. The glass takes and gives rays (interface "rays"), which are traced as they are."""

    def __init__(self, *args, medium=None, glass=(), launches, packets, **kw):
        assert medium is None or type(medium) is NodeMediumOperator
        self.medium, self.glass, self.launches, self.packets = medium, list(glass), launches, packets
        car = args[1]
        apart = torch.zeros(car.NP, dtype=torch.bool, device=car.device)
        for d in self.glass + ([] if medium is None else [medium]):
            apart[d.patches] = True
        super().__init__(*args, apart=apart, **kw)
        self.border = [bool(apart[m[0]]) for m in self.members]
        self.at = torch.full((car.NP,), -1, dtype=torch.long, device=car.device)        # place of a patch of the medium among them
        if medium is not None:
            self.at[medium.patches] = torch.arange(len(medium.patches), device=car.device)
        self.rays = [d.spec for d in self.glass if d.interface == "rays"]

    def capture(self):
        return BoundaryRays(self.rays) if self.rays else None

    @torch.no_grad()
    def prepare(self, light, seed, seen):
        car, NB = self.car, self.car.NB
        k = None if self.medium is None else self.medium.kernel
        gen = new_generator(seed)
        self.out, self.exits, self.by_bin = Packets(self), None, None
        entry, glass = None if k is None else torch.zeros(len(self.medium.patches), S_IN ** 2, 3, device=car.device), {}
        unit = sum(float(light.flux[w].sum()) for w in range(self.n) if self.border[w]) / (self.launches * self.packets)
        for w in range(self.n):
            if not (self.border[w] and float(light.flux[w].sum()) > 0):
                continue
            x = light.rows(w)
            if seen is not None:
                seen(w, x)
            patches = self.members[w][self.at[self.members[w]] >= 0]
            if len(patches):
                self._enter(x, patches, entry, unit, gen)
            for d in self.glass:                                        # the patches of a glass can lie in two windows
                here = torch.nonzero(self.window_of[d.patches] == w)[:, 0]
                if len(here):
                    view, rows, lattice = x.rows(d.patches[here])
                    if d.spec not in glass:
                        glass[d.spec] = bare = FunctionalField.__new__(FunctionalField)
                        bare.carrier, bare.lattice = car, lattice
                        bare.values = torch.zeros(len(d.patches) * NB * lattice.per, 3, dtype=view.dtype, device=view.device)
                    glass[d.spec].values.view(len(d.patches), NB, lattice.per, 3)[here] = view[rows]
            del x
        if k is not None:
            n = len(entry)
            exit_nodes = k.positions(entry.view(-1, 3) * k.albedo).view(n, S_OUT ** 2, 1, 3)
            self.by_bin = (exit_nodes * k.exit_bin.view(n, S_OUT ** 2, NB, 3)).permute(0, 2, 1, 3)          # [n, NB, exit node, 3]
        for j, d in enumerate(self.glass):
            boundary = getattr(light, "boundary", None)
            on_rays = boundary is not None and boundary.get(d.spec) is not None
            if on_rays or d.spec in glass:          # an operator that does not say with how many atoms it samples a state: 2^18
                d(Rows(boundary, glass.get(d.spec)), self.out_of(), adapter=self.adapter, launches=1, packets=self.packets if on_rays or d.state_atoms else 1 << 18,
                  seed=seed + 31 * (j + 1))
        release_device_memory()

    def _enter(self, x, patches, entry, unit, gen):
        """The medium's part of the incident rows x: entry node totals, and packets for the unscattered crossing."""
        m, k, car, NB = self.medium, self.medium.kernel, self.car, self.car.NB
        view, rows, _ = x.rows(patches)
        v = view.view(len(view), NB, S_IN ** 2, -1, 3)
        for s in range(0, len(patches), 32):
            i = self.at[patches[s:s + 32]]
            entry[i] = (v[rows[s:s + 32]].float().sum(3) * k.direction[i, :, None]).sum(1)
        local = x.compact(patches)
        count = math.ceil(float(view[rows].clamp_min(0).sum(dtype=torch.float64)) / unit)
        for part in [RAYS] * (count // RAYS) + [count % RAYS] * (count % RAYS > 0):
            patch, bins, q, flux = local.draw(part, gen, stratified=True)
            if len(patch):
                point, _, d = car.rays(patches[patch], bins, q)
                m._ballistic(self.adapter, patches[patch], bins, q, flux * (part / count), point, d, self.out, 1)

    def out_of(self):
        """Where a dielectric operator adds its exits: the packets of the boundary windows, and exit rays (kept over the operators)."""
        windows = self

        class Out:
            add = staticmethod(windows.out.add)

            @property
            def exits(self):
                return windows.exits

            @exits.setter
            def exits(self, value):
                windows.exits = value

        return Out()

    def lit(self, w, coming):
        return super().lit(w, coming) or (self.border[w] and (bool(self.out.kept[w]) or (self.by_bin is not None and float(self.by_bin.sum()) > 0)))

    @torch.no_grad()
    def respond(self, w, x, plain=False):
        if not self.border[w]:
            return super().respond(w, x, plain)
        y, NB = self.outgoing(w), self.car.NB
        patches = self.members[w][self.at[self.members[w]] >= 0]
        if len(patches):
            view, rows, _ = y.rows(patches)
            o = view.view(len(view), NB, S_OUT ** 2, ANG ** 2, 3)
            for s in range(0, len(patches), 32):
                i = self.at[patches[s:s + 32]]
                o.index_add_(0, rows[s:s + 32], (self.by_bin[i][:, :, :, None] * self.medium.kernel.exit_node[i][:, :, None]).to(o.dtype))
        kept, chunk = self.out.kept[w], 1 << 19
        for cell, q, flux in kept:
            for s in range(0, len(cell), chunk):
                c = cell[s:s + chunk].long()
                y.add(c // NB, c % NB, q[s:s + chunk].double(), flux[s:s + chunk])
        if not plain:                           # the read state of a window is asked for before its outgoing rows (sweep)
            self.out.kept[w] = []
        return y

    def leaves(self, w, y):
        """Without the rows whose exits are kept as rays (coflo.transport.compose._couple)."""
        for s in self.exits.specs() if self.border[w] and self.exits is not None else []:
            patches = self.members[w][self.car.patch_surface[self.members[w]] == s]
            if len(patches):
                view, rows, _ = y.rows(patches)
                view[rows] = 0
        return y

    def rest(self, nxt):
        for s in self.exits.specs() if self.exits is not None else []:
            point, direction, flux = self.exits.get(s)
            for c in range(0, len(point), RAYS):
                packets = depart(*(x[c:c + RAYS] for x in (point, direction, flux)))
                si, index, valid = intersect(self.adapter, packets)
                nxt.arrive(incidence(si, index, packets, valid))


class Packets:
    """The packets that reached the patches, by window; stands where an incident state takes packets (encode, divide_field)."""

    def __init__(self, windows):
        self.w, self.flux = windows, torch.zeros(windows.n, 3, dtype=torch.float64, device=windows.car.device)
        self.kept, self.scale = [[] for _ in range(windows.n)], 1.
        self.boundary = None                    # a BoundaryRays that also takes the rays themselves (domains with ray-level incidence)

    def arrive(self, inc):
        """Takes the hits of coupled rays."""
        encode_incidence(self, self.w.car, inc)
        if self.boundary is not None:
            self.boundary.add(inc)

    def add(self, patch, bins, q, flux):
        window = self.w.window_of[patch]
        order, counts = torch.argsort(window), torch.bincount(window, minlength=self.w.n).tolist()
        self.flux.index_add_(0, window, flux.double())
        rows = [x[order].split(counts) for x in ((patch * self.w.car.NB + bins).to(torch.int32), q.to(torch.float32), flux.to(torch.float32))]
        for w, n in enumerate(counts):
            if n:
                self.kept[w].append(tuple(x[w].clone() for x in rows))

    def divide_(self, value):
        self.scale /= value
        self.flux /= value

    def rows(self, w, chunk=1 << 19):
        """The incident rows of window w; its packets are used up."""
        x, NB = self.w.incident(w), self.w.car.NB
        for cell, q, flux in self.kept[w]:
            for s in range(0, len(cell), chunk):
                c = cell[s:s + chunk].long()
                x.add(c // NB, c % NB, q[s:s + chunk].double(), flux[s:s + chunk] * self.scale)
        self.kept[w] = []
        return x


class Generated:
    """The incident Global state E of a trained generator (coflo.training.global_training.global_incident), decoded window by window."""

    @torch.no_grad()
    def __init__(self, windows, model, geometry, moments, chunk=64):
        self.w, self.model, self.geo, self.chunk = windows, model, geometry, chunk
        self.t = model.tokens(geometry)
        self.z = model.receiver_latent(self.t, model.sender_latent(self.t, geometry, moments))
        per_patch = torch.cat([model.coefficients(self.t, geometry, self.z, p).sum((1, 3)).double()
                               for p in torch.arange(windows.car.NP, device=windows.car.device).split(chunk)])        # every node mode sums to 1
        self.flux = torch.zeros(windows.n, 3, dtype=torch.float64, device=per_patch.device).index_add_(0, windows.window_of, per_patch)

    @torch.no_grad()
    def rows(self, w):
        x = self.w.incident(w)
        for part in x.parts:
            s, a = part.lattice.sizes[0], part.lattice.sizes[2]
            view = part.values.view(part.count, self.w.car.NB, part.lattice.per, 3)
            step = max(1, self.chunk * self.model.per // part.lattice.per)
            for p in range(0, part.count, step):
                view[p:p + step] = self.model.decode(self.t, self.geo, self.z, part.patches[p:p + step], lattice=(s, a)).to(view.dtype)
        return x


class Moments:
    """The bin moments of a state, the generator's input, collected window by window (sweep(seen=))."""

    def __init__(self, windows):
        self.values = torch.zeros(windows.car.NP, windows.car.NB, 5, 3, dtype=torch.float32, device=windows.car.device)

    def __call__(self, w, x):
        self.values += field_bin_moments(x)


class SomePixels:
    """An adapter whose camera rays are those of some pixels alone: more samples where a picture needs them."""

    def __init__(self, adapter, pixels):
        self._adapter, self.pixels = adapter, pixels

    def __getattr__(self, name):
        return getattr(self._adapter, name)

    def rays(self, seed, spp):
        import drjit as dr
        import mitsuba as mi
        (width, height), count = self._adapter.resolution, len(self.pixels) * spp
        lane = dr.arange(mi.UInt32, count)
        pixel = dr.gather(mi.UInt32, mi.UInt32(mi.Int32(self.pixels.to(torch.int32))), lane // spp)
        v0, v1 = mi.sample_tea_32(dr.opaque(mi.UInt32, seed & 0xffffffff), lane)
        gen = mi.PCG32(size=count, initstate=mi.UInt64(v0) | (mi.UInt64(v1) << 32), initseq=mi.UInt64(v1))
        uv = mi.Point2f((mi.Float(pixel % width) + gen.next_float32()) / width, (mi.Float(pixel // width) + gen.next_float32()) / height)
        ray, _ = self._adapter.sensor.sample_ray(0., .5, uv, mi.Point2f(.5))
        return mi.Ray3f(ray), pixel


class Records:
    """Read records of camera passes, addressed once and kept in host memory by window. plain: they take the read state (first-hit readout)."""

    def __init__(self, windows, pixels, plain=False, rows=1 << 21):
        self.w, self.pixels, self.plain, self.size = windows, pixels, plain, rows
        self.count = torch.zeros(pixels, dtype=torch.float64, device=windows.car.device)        # samples of a pixel so far
        self.kept = [[] for _ in range(windows.n)]

    def add(self, cam, samples):
        """Takes the records of a camera pass over all pixels, or over those of its adapter (SomePixels)."""
        car, NB = self.w.car, self.w.car.NB
        for s in range(0, len(samples["surface"]), self.size):
            x = lambda key: samples[key][s:s + self.size]
            patch, bins, q, _ = car.address(x("surface"), x("point"), x("direction"), x("prim"))
            window = self.w.window_of[patch]
            order, counts = torch.argsort(window), torch.bincount(window, minlength=self.w.n).tolist()
            columns = [(patch * NB + bins).to(torch.int32), q.to(torch.float32), x("weight").to(torch.float32), x("pixel").to(torch.int32)]
            if self.plain:
                group, scale = (m[s:s + self.size] for m in samples["material"])
                columns += [group.to(torch.int32), scale.to(torch.float32)]
            columns = [c[order].cpu().split(counts) for c in columns]
            for w, n in enumerate(counts):
                if n:
                    self.kept[w].append([c[w] for c in columns])
        self.count[getattr(cam.a, "pixels", slice(None))] += cam.spp

    def image(self):
        return torch.zeros(self.pixels, 3, dtype=torch.float64, device=self.w.car.device)

    def read(self, w, field, image):
        """image += the sample means of the outgoing rows of window w at its records."""
        NB = self.w.car.NB
        for row in self.kept[w]:
            cell, q, weight, pixel, *material = (v.to(image.device) for v in row)
            cell = cell.long()
            more = dict(material=(material[0].long(), material[1].double())) if self.plain else {}
            pixel = pixel.long()
            image.index_add_(0, pixel, field.radiance(cell // NB, cell % NB, q.double(), **more).double() * weight / self.count[pixel, None])
