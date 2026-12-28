"""The rays of the source state on the patches that stand, kept with what they bring.

The light past the shapes that stand is kept (coflo.transport.standing_light); a build takes from it what the moving shapes stop, asked by the same rays at every build
(coflo.transport.direct_source, ``light now = light past the shapes that stand - what the moving shapes take of it``). Most of those rays bring nothing whatever moves: they go into the ceiling, or to a
part of the sky that a wall hides. Of 6.1 million in the Dining Room 1.26 million bring light past the shapes that stand. Those are kept as segments, each with its flux and its place on the patch and
among the directions. A build then

  asks which segments meet a box of a moving shape (rays_near), and whether the shape itself stops them (rays_stopped: the rays ask the moving shapes alone);
  puts what these rays brought onto the state with the opposite sign, one by one (deposit): the flux of the patch, the nodes of a flat one, the bin moments, the sums of the sky's map; the few on lobed
  patches go to their numbers directly (coflo.transport.single_rays);
  asks the light on the patches of the moving shapes themselves anew, and puts the rays that found any down in the same way (tens of thousands on their lobed patches: ``crowd``);
  makes the maps of the sky of the patches that got any of it (settled), each by one block of lanes.

The host lists no patch for it and waits once, for how many rays were found (``start`` sends all off, and the wait can come later). The state is that of the former way (DirectSource._take_away) but for the order in which sums add up."""

import torch

from ..physical.cuda_kernel import GROUP, Told, on_host, upload
from ..physical.ray_kernel import ray_kernel
from .lobes import program as lobe_program
from .single_rays import Singles
from .sky_map import BOX, FAR, NODES
from .split_states import INCIDENT, OUTGOING, Stood

STOOD, NOW = 1, 0                                           # direct_source.cu
LANES = 1 << 22                                             # rays of a launch
FINE = 512                                                  # patches of moving shapes that keep the direction (their light by direction takes 1.8 MB each); with more the former way does it
SINGLES, CROWD = 1 << 15, 1 << 17                           # rays on lobed patches: those that a build takes away, and those that it finds on moving shapes (more room is made where it takes more)


class KeptRays:
    def __init__(self, points):
        """points: a coflo.transport.direct_source.DirectSource with a kernel scene, a SkyMap and a StandingLight."""
        self.points, self._of, self.wide = points, None, None
        self.singles, self.crowd, self._told, self.field = None, None, None, None        # field: the state of the differences (_apart)
        self.near, self.stopped, self.made = 0, 0, 0        # rays of the last build that met a box, and that were stopped; how often the light was made

    def serves(self, incident, unread):
        """Whether this way knows all that the state is made of."""
        points = self.points
        split = incident.split
        if points.sky is None or points.standing is None or len(split.full_patches) or incident.dtype != torch.float32 or not Singles.serves(split) or (points.side % (incident.nodes[0] - 1)):
            return False
        return sum(len(some) for some, per in self._kinds(split, unread, points.standing.moves) if per > 1) <= FINE

    def _kinds(self, split, unread, among):
        return self.points._kinds(split, unread, among, one=self.points.rays == 1)

    def _rays(self, room, ways):
        """(Rays with that much room, its tensors)."""
        new = lambda *size, dtype=torch.float32: torch.empty(size, dtype=dtype, device=self.points.car.device)
        held = dict(start=new(room, 4) if ways else None, along=new(room, 4) if ways else None, place=new(room, 2), flux=new(room, 3), tally=torch.zeros(1, dtype=torch.int32, device=self.points.car.device),
                    **{k: new(room, dtype=torch.int32) for k in ("patch", "cell", "bin")})
        return self.points.program.struct("Rays", room=room, **held), held

    def _find(self, kinds, seed, light, rays):
        points, run = self.points, self.points.program
        for some, per in kinds:
            suns, skies = points._ways(per)
            for part in some.split(max(1, LANES // (points.cells * (suns + skies)))):
                part = part.contiguous()
                ray_kernel(run, "found_rays")(len(part) * points.cells * (suns + skies), points.scene.given(run), points.sky.light.given(run), points.asked(part, suns + skies, seed), light,
                                              points._halves(part, suns), rays)

    def follow(self, incident, unread, seed):
        """Brings the kept rays to the present division of the scene."""
        points, split = self.points, incident.split
        scene, standing, sky, car = points.scene, points.standing, points.sky, points.car
        of = scene, sky, standing.stands, unread, split, scene.structures, seed
        if self._of is not None and all(a is b for a, b in zip(self._of[:5], of)) and self._of[5:] == of[5:]:
            return
        self._of = of
        kinds, moving = (self._kinds(split, unread, among) for among in (standing.stands, standing.moves))
        room = LANES // 2
        while True:
            rays, held = self._rays(room, True)
            self._find(kinds, seed, STOOD, rays)
            self.count = int(held["tally"])
            if self.count <= room:
                break
            room = self.count
        self.held = {k: x if k == "tally" else x[:self.count].clone() for k, x in held.items()}
        self.rays, self.wide = points.program.struct("Rays", room=self.count, **self.held), self.count
        new = lambda n: torch.empty(max(n, 1), dtype=torch.int32, device=car.device)
        self._near, self._stopped, self.moving = new(self.count), new(self.count), moving
        self.fresh, self._fresh = self._rays(max(1, sum(len(some) * points.cells * sum(points._ways(per)) for some, per in moving)), False)
        self.skies = torch.zeros(int(car.NP), dtype=torch.int32, device=car.device)
        for some, per in [*kinds, *moving]:
            self.skies[some.long()] = points._ways(per)[1]
        self._which = 2 * standing.moves.to(torch.uint8)
        if self.singles is None:
            self.singles, self.crowd = Singles(SINGLES), Singles(CROWD)

    # ------------------------------------------------------------------------------------------------ a build
    def start(self, incident, unread, seed, apart=False):
        """Sends off all that makes incident (zeros) the light now, on all patches, and the maps of the sky; waits for nothing (but at the first build of a division of the scene). The scene, the light that
        stands and the shares of the sky's fields are those of the present poses. Returns a function to call before the state is read: it waits for how many rays were found, and gives the state.
        apart: once the light that stands is gathered the state holds on its lobed patches what is different from it (split_states.Stood); it is then one that is kept here, and not ``incident``. Not where
        the states are too large to be kept (StateSplit.keeps)."""
        self.follow(incident, unread, seed)
        apart = apart and self.points.standing.whole and self.points.standing.sum.dtype == torch.float32 and incident.split.keeps(INCIDENT, OUTGOING)
        if apart:
            incident = self._apart(incident)
        self._put(incident, unread, seed)

        def finish():
            while not self._enough(incident):               # (again where more rays met a box than there were lanes for: as many as at the last build, and an eighth more)
                self._put(incident, unread, seed)
            return incident
        return finish

    def _apart(self, like):
        """The state of the differences: the one of the build before, without them."""
        if self.field is not like:
            standing = self.points.standing
            self.field, none = like, torch.zeros(int(self.points.car.NP), dtype=torch.uint8, device=self.points.car.device)
            self._rows = [upload(on_host(part.patches), torch.int32) for part in like.split.parts]
            like.stood = Stood(standing.sum, standing.light, none, on_host(standing.moves))
        return like

    def blank(self, make, split, moments):
        """An incident state to start from: the one of the differences where it is still that of the light that stands, else a new one (make())."""
        f = self.field
        return f if f is not None and f.stood.key is self.points.standing.sum and f.split is split and (f.moments is not None) == moments else make()

    def _put(self, incident, unread, seed):
        points, split, (S, A) = self.points, incident.split, incident.nodes
        run, scene, standing, sky, car = points.program, points.scene, points.standing, points.sky, points.car
        P, dev = int(car.NP), car.device
        self.made += 1
        standing.give(incident, lobed=incident.stood is None)
        for rows, z in zip(self._rows, incident.held) if incident.stood is not None else ():               # (nothing on the patches that had a difference at the build before)
            lobe_program(car.nphi).emptied(len(rows) * GROUP, rows, incident.stood.marks, z[0].numel(), z)
        boxes, zeros = scene.moving_boxes(), lambda *size, dtype=torch.float32: torch.zeros(size, dtype=dtype, device=dev)
        tally, wide = zeros(2, dtype=torch.int32), min(self.count, self.wide)
        near, stopped = tally[:1], tally[1:]
        if len(boxes):
            run.rays_near(self.count, self.rays, run.struct("Movers", boxes=upload(boxes, torch.float32), count=len(boxes)), self._near, near)
            ray_kernel(run, "rays_stopped")(wide, scene.given(run), self.rays, self._near, near, 0, self._stopped, stopped)
        self._fresh["tally"].zero_()
        self._find(self.moving, seed, NOW, self.fresh)
        state = run.struct("State", NB=car.NB, S=S, A=A, row=split.slots, wholes=0, lands=None, flat=incident.flat if len(incident.flat) else None, full=None, apart=None, moments=incident.moments)
        box, which, singles, crowd, parts, asked = zeros(P * (NODES - 1) ** 2, BOX), self._which.clone(), self.singles.empty(), self.crowd.empty(), sky._parts(None), points.asked(None, 1)
        run.deposit(wide, self.rays, self._stopped, stopped, 0, -1., asked, parts, state, incident.received, self.skies, box, which, 1, singles.given_to(run))
        run.deposit(self.fresh._given["patch"].numel(), self.fresh, None, self._fresh["tally"], 0, 1., asked, parts, state, incident.received, self.skies, box, which, 2, crowd.given_to(run))
        run.settled(P * GROUP, None, points.side, box, 0, parts, self.skies, 1, which, sky.layers(*standing.maps), *FAR, sky.layers(sky.node, sky.block, sky.cosine))
        if incident.stood is not None:
            incident.stood.marks = which
        self._told = Told(tally, self._told)
        singles.told(), crowd.told()
        self._lanes = wide

    def _enough(self, incident):
        """Brings the single rays to the numbers, if none was missed; waits until the device has come to the end of ``_put``."""
        rays = self.singles, self.crowd
        many = [x.many() for x in rays]
        self.near, self.stopped = self._told.numbers().tolist()
        self.wide = self.near + self.near // 8 + 4096
        if self.near > self._lanes or any(k > x.room for x, k in zip(rays, many)):
            for x, k in zip(rays, many):
                x.widen(k + k // 8)
            return False
        for x, k in zip(rays, many):
            x.onto(incident, k)
        return True

    def nbytes(self):
        return 0 if self._of is None else sum(x.numel() * x.element_size() for part in (self.held, self._fresh) for x in part.values() if x is not None)
