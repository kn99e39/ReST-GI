"""What the delta chains (coflo.transport.delta_chains) bring past the shapes that stand, kept from build to build.

After a rigid edit the light of the sources takes nearly every one of its ways through the chains as before: the start points on chain surfaces that stand are the same points, and
the way from the source to a start point, from there to the next event and on to the arrival is the same wherever no shape that moves gets into it. So the chains are walked once as if
the shapes that move were away (the kernel scene's division: coflo.physical.scene_kernel, ``loose``), and every way of the light is kept as a segment. A build then

  asks which segments meet a box of a moving shape (``review``: the boxes of coflo.physical.movers), and walks their start points again, through the whole scene, with the same numbers;
  puts beside each other what such a start point brought and what it brings now (``renew``): the same, something else, nothing;
  walks the start points on chain surfaces that move, all of them;
  makes the maps of the patches anew that lost or gained an arrival; the maps of all others stay;
  gives a split state (coflo.transport.split_states) the numbers that its lobed patches hold of the light that stands, and brings to them the arrivals alone in which the build differs
  from it (coflo.transport.single_rays): a patch that keeps the direction takes 1.8 MB for its light by direction, and the numbers of all of them made anew were a third of the response stage.

What comes out is what a walk of all start points through the scene as it stands brings (tests/test_coflo_standing_chains.py), but for the order in which a sum adds up. It depends on
the present poses and on which shapes have moved so far, not on the poses in between.

The start points are dealt out once: over the chain patches that stand by the flux that they receive past the standing shapes. The patches that move get as many at every build as brings
them the same flux a start point (at most ``count``), by what they receive then.

Where every chain surface moves there is nothing to keep; the chains are still walked here, since they then ask nothing but the poses and wait for nobody.

Nothing is kept, and trace() answers False, where an emitter is among the moving shapes (unless all chain surfaces are too), where the chain patches are not held as pieces of triangles, and where a surface off the chains
has no address on kernels (coflo.geometry.mesh_address)."""

import numpy as np
import torch

from ..geometry.mesh_address import mesh_address
from ..physical.cuda_kernel import Told, on_host, upload
from ..physical.ray_kernel import ray_kernel
from ..physical.scene_kernel import ALL, STANDING
from .single_rays import Singles

DT = torch.float64
MOST = 1 << 15                                      # changed records on lobed patches up to which they are brought to the numbers one by one
MARGIN = 1.2e-3                                     # the boxes of the moving shapes are wider by this: what lies on a start point (delta_chains.PROBE) takes its light too
INTS = "patch", "bin", "events", "at"
REALS = "u", "v", "zz", "pp", "wx", "wy", "wz", "red", "green", "blue"


class StandingChains:
    def __init__(self, chains, room=1 << 17):
        """chains: a DeltaChains. room: rows for the arrivals of start points that are walked again; it grows with them."""
        self.chains, self.room, self.now, self._of, self._able, self._split, self._numbers = chains, int(room), 0, None, None, None, {}
        self._changes, self._rays, self._told, self._answer, self.lanes = None, None, None, None, 1 << 16

    # ------------------------------------------------------------------------------------------------ what stands
    def able(self):
        """Whether anything can be kept (see the module text)."""
        c = self.chains
        if not c.on_kernels or c.scene.lights_move and not np.isin(c.specs, c.scene.moving_surfaces).all():
            return False
        if self._able is None:
            fast = mesh_address(c.carrier)
            known = set() if fast is None else (set(fast.surfaces) - set(fast.untabled)) | set(fast.flats)
            self._able = c._pieces() is not None and all(i in known for i in range(len(c.carrier.specs)) if i not in c.specs)
        return self._able

    def follow(self, seed):
        """Brings what stands to the present division of the scene. Returns whether anything is kept: the chains then ask nothing but the poses (no ``received``)."""
        c = self.chains
        if c.scene is not None:
            c.scene.follow()
        of = c.scene, None if c.scene is None else c.scene.structures, seed
        if self._of is None or self._of[0] is not of[0] or self._of[1:] != of[1:]:
            self._of = self.held = None
            self._numbers = {}
            if self.able():
                self._stand(seed)
            self._of = of
        return self.held is not None

    def trace(self, seed):
        """The chains at the carrier's present poses, for DeltaChains.trace. Returns whether they were traced here."""
        if not self.follow(seed):
            return False
        self._move(seed)
        return True

    def settle(self):
        """Waits until the device has come to the end of the last trace, and where more start points were to be walked again than it had lanes for (twice as many as at the trace before), traces
        once more with as many as it takes."""
        while self._told is not None:
            (lanes, seed), self._told = self._told, None
            self.again = int(self._answer.numbers()[0])
            self.lanes = 2 * self.again + 4096                                  # (a lane without a start point costs next to nothing)
            if self.again > lanes:
                if self.chains.reader is not None:
                    torch.cuda.current_stream().wait_event(self.chains.reader)
                self._move(seed)

    def _stand(self, seed):
        c = self.chains
        car, run, scene, NP, dev = c.carrier, c.program, c.scene, int(c.carrier.NP), c.carrier.device
        moves = np.isin(on_host(car.patch_surface)[on_host(c.patches)], scene.moving_surfaces)
        rows, others = (upload(np.flatnonzero(x), torch.int32) for x in (~moves, moves))
        self.others = others if len(others) else None                          # the chain patches that move
        self.seen, self.now = torch.zeros(c.count, dtype=torch.int32, device=dev), 0
        self.list, self.place = torch.empty(c.count, dtype=torch.int32, device=dev), torch.full((c.count,), -1, dtype=torch.int32, device=dev)
        self.left, self.per_flux, room = torch.zeros(1, dtype=torch.int32, device=dev), None, 2 * c.count
        self.dealt = self.dealt_more = None                                     # of the start points: every patch's first number, the area of one, the chain patches
        parts, self.ways, self._segments, self.segments = None, None, {}, 0
        if len(rows):
            power = c._pilot(seed * 1000003 + 17, rows, STANDING).to(DT) * c.areas[rows]
            first, weight = c._dealt(power, c.areas[rows], c.count)
            self.dealt = first, weight, rows
            self.per_flux = float(c.count / power.sum().clamp_min(1e-300))
            size = -(-c.count // max(1, round(c.count / c.batch)))
            while True:                                                       # (a second time where the ways are more than the room for them)
                used = torch.zeros(1, dtype=torch.int32, device=dev)
                ways = {k: torch.empty((room, 4), dtype=torch.float32, device=dev) for k in ("start", "along")}
                rec = c._walk(first, weight, size, seed, rows, STANDING, run.struct("Ways", used=used, room=room, **ways))
                self.segments = int(used)
                if self.segments <= room:
                    break
                room = self.segments
            self._segments = {k: x[:self.segments].clone() for k, x in ways.items()}
            self.ways, self.course = run.struct("Ways", used=used, room=self.segments, **self._segments), c._way(seed, first=first, area=weight, rows=rows, patches=len(first), list=self.list)
            del ways
            kept = torch.nonzero(rec["patch"] < NP)[:, 0]
            kept = kept[torch.argsort(rec["patch"][kept], stable=True)]         # those of a patch together
            self.place[kept] = torch.arange(len(kept), dtype=torch.int32, device=dev)
            parts = dict({k: x[kept] for k, x in rec.items()}, at=kept.to(torch.int32))
            del rec
        self.held = 0 if parts is None else len(parts["at"])
        kinds = {**dict.fromkeys(INTS, torch.int32), **dict.fromkeys(REALS, torch.float32)}
        self.rows = parts if parts is not None else {k: torch.empty(0, dtype=kind, device=dev) for k, kind in kinds.items()}
        self.gone = torch.zeros(max(self.held, 1), dtype=torch.int32, device=dev)
        self.number = torch.bincount(self.rows["patch"], minlength=NP).to(torch.int32)
        self.arrivals = run.struct("Arrivals", NP=NP, gone=self.gone, stood=self.held, now=-1, **self.rows)
        level, guide, light, way, onto = c._reconstruct(self.arrivals, self.held, self.number, seed)
        # the maps, those of the patches that an edit touches behind them
        tops = np.bincount(level.cpu().numpy() + 1, minlength=9)[1:]
        self.sizes = tuple(int(sum(n * f(l) for l, n in enumerate(tops) if n)) for f in (c._grid_nodes, c._grid_cells))
        self.stood = dict(level=level, guide=guide, onto=onto, room=(light[:self.sizes[0]], way[:self.sizes[1]]), sizes=self.sizes)
        # the records: those of every k-th start point (DeltaChains._keep)
        self.step = max(1, round(c.count / c.keep))
        self.kept = torch.nonzero(self.rows["at"] % self.step == 0)[:, 0].to(torch.int32)
        r, k = self.rows, self.kept.long()
        self.records = dict(patch=r["patch"][k], bin=r["bin"][k], events=r["events"][k], place=torch.stack([r[x][k] for x in ("u", "v", "zz", "pp")], 1),
                            flux=self.step * torch.stack([r[x][k] for x in ("red", "green", "blue")], 1))
        self._widen(self.room)

    def _widen(self, room):
        """Room for ``room`` rows behind those that stand, in everything that has some."""
        c, run = self.chains, self.chains.program
        longer = lambda x, n, more: torch.cat((x[:n], torch.empty((more, *x.shape[1:]), dtype=x.dtype, device=x.device)))
        self.room = int(room)
        self.rows = {k: longer(x, self.held, self.room) for k, x in self.rows.items()}
        self.records = {k: longer(x, len(self.kept), self.room) for k, x in self.records.items()}
        self.arrivals.set(**self.rows)
        nodes, cells = c._rooms(self.held + self.room)
        self.stood["room"] = tuple(longer(x, n, more) for x, n, more in zip(self.stood["room"], self.sizes, (nodes, cells)))
        self.tail = {k: x[self.held:] for k, x in self.rows.items()}
        self._ends = run.struct("Ends", NP=int(c.carrier.NP), left=self.left, **self.tail)
        self._records = run.struct("Records", **self.records)

    # ------------------------------------------------------------------------------------------------ what an edit changes
    def _move(self, seed):
        c = self.chains
        car, run, scene, NP, dev = c.carrier, c.program, c.scene, int(c.carrier.NP), c.carrier.device
        self.now += 1
        boxes = scene.moving_boxes(MARGIN)
        tally, again, more = None, 0, 0
        if len(boxes) and self.segments:
            tally, again = torch.zeros(1, dtype=torch.int32, device=dev), min(self.lanes, c.count)
            run.review(self.segments, self.ways, run.struct("Movers", boxes=upload(boxes, torch.float32), count=len(boxes)), self.now, self.seen, self.list, tally)
        if self.others is not None:
            area = c.areas[self.others]
            power = c._pilot(seed * 1000003 + 17, self.others, ALL).to(DT) * area
            more = c.count if self.per_flux is None else int(min(max(float(power.sum()) * self.per_flux, 16 * len(area)), c.count))
            first, weight = c._dealt(power, area, more)
            self.dealt_more = first, weight, self.others, more
        if again + more > self.room:
            self._widen(again + more + (again + more) // 4)
        pieces, walk, scene_, none = c._placed(), ray_kernel(run, "walk"), scene.given(run), c._blank("Ways")
        if again:
            walk(again, scene_, c._hits(), pieces, self.course.set(listed=tally), none, self._ends)
        if more:                                                               # their numbers go on behind those that stand
            walk(more, scene_, c._hits(), pieces, c._way(seed, first=first + c.count, area=weight, rows=self.others, patches=len(first), offset=c.count), none,
                 self._ends if not again else run.struct("Ends", NP=NP, left=self.left, **{k: x[again:] for k, x in self.tail.items()}))
        n = again + more
        number, touched = self.number.clone(), torch.zeros(NP, dtype=torch.bool, device=dev)
        arrivals = self.arrivals.set(now=self.now)
        waiting, many = torch.empty(max(n, 1), dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
        run.renew(n, arrivals, run.struct("Stood", place=self.place, surface=c._patch_surface, gone=self.gone, points=c.count, now=self.now), self.held,
                  self._ends, number, touched, waiting, many)
        run.place_new(n, mesh_address(car).given_to(run), waiting, many, self._ends, number, touched)
        c._number = number
        c._hold(*c._reconstruct(arrivals, self.held + n, number, seed, touched, self.held + self.room, self.stood))
        run.record(len(self.kept) + n, arrivals, self.kept, len(self.kept), self.held, self.step, self._records)
        c._kept = {k: x[:len(self.kept) + n] for k, x in self.records.items()}
        self.again, self.more, self.touched, self.behind = again, more, touched, n          # of the last build (again: as many as there were lanes for, until settle() knows)
        if tally is not None:
            self._answer = Told(tally, self._answer)
            self._told = again, seed
        self._changes = None
        if self._split is not None:
            self._compare(*self._split)

    # ------------------------------------------------------------------------------------------------ what a state holds of it
    def _compare(self, split, events):
        """The records on the lobed patches of this split in which the build differs from what stands; their number is on its way to the host."""
        c, n = self.chains, len(self.chains._kept["patch"])
        self._rays = Singles(MOST) if self._rays is None else self._rays.empty()
        c.program.changed(n, self.arrivals, self._records, self.kept, len(self.kept), events, split.slots, len(split.full_patches), self._rays.given_to(c.program))
        self._rays.told()
        self._changes = split, events

    def bring(self, field, events):
        """field (an incident split state) += the projection of the records on its lobed patches, for DeltaChains.incident: chains of at most ``events`` events. Returns whether it was done here."""
        split = field.split
        if self.held is None or not Singles.serves(split) or self.chains._kept is None or not split.keeps(field.nodes):
            return False
        if self._changes is None or self._changes[0] is not split or self._changes[1] != events:
            self._split = split, events
            self._compare(split, events)
        many = self._rays.many()
        if many > MOST:
            return False
        key = id(split), events, field.nodes
        if key not in self._numbers or self._numbers[key][0] is not split:
            self._numbers[key] = split, self._stands_on(field, events)
        for z, rows, numbers in ((field.held[k], *x) for k, x in enumerate(self._numbers[key][1]) if x is not None):
            z[rows].add_(numbers) if isinstance(rows, slice) else z.index_add_(0, rows, numbers)
        self._rays.onto(field, many)
        return True

    def _stands_on(self, field, events):
        """For every part of the split state: None, or which of its patches the light that stands arrives on (a slice or indices), and the numbers they hold of it."""
        c, split, out = self.chains, field.split, []
        whole = type(field)(split, *field.nodes)
        c._project(whole, {k: x[:len(self.kept)] if k != "patch" else self.rows["patch"][self.kept.long()] for k, x in self.records.items()}, events)
        for part, z in zip(split.parts, whole.held):
            on = np.flatnonzero((z.abs().amax((1, 2, 3)) > 0).cpu().numpy())
            out.append((slice(int(on[0]), int(on[-1]) + 1) if on[-1] - on[0] == len(on) - 1 else upload(on, torch.long), z[upload(on, torch.long)].clone()) if len(on) else None)
        return out

    def nbytes(self):
        held = [] if self.held is None else [*self.rows.values(), *self.records.values(), *self.stood["room"], self.stood["onto"], self.seen, self.list, self.place, self.gone, *self._segments.values(),
                                             *(x[1] for _, kept in self._numbers.values() for x in kept if x is not None)]
        return sum(x.numel() * x.element_size() for x in held)
