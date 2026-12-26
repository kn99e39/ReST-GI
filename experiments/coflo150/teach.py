"""teach.py: training records of the Dining Room, one placement of its moving parts each.

The answer of a record is the explicit composition of the same responses S and the same coupling C that the runtime uses, order by order: e_1 = s, e_(k+1) = C S e_k.
The learned Global state E stands for e_3 + .. + e_(D-2) (coflo.transport.compose), so the training compares S E with S (e_3 + .. + e_(D-2)): the flux per direction bin
and per place node of every patch (coflo.training.global_training, every_patch and places). A packet tracer would send nearly all of its light past this room, whose only
source is an environment map behind the blinds; here the source state asks the light at the receiving patches, and a record takes some tens of milliseconds a order.

What this teaches is the light of this composition, with the resolution of its states and its link relation, not a path tracer's: the images are compared with path
tracing afterwards."""

import torch

from coflo.training.global_training import Record
from dining import placement                                            # noqa: F401  (the experiments that use this module place by it)


def fluxes(state):
    """(flux per direction bin [NP, NB, 3], flux per place node [NP, s^2, 3]) of an outgoing split state."""
    split, car, (s, a) = state.split, state.carrier, state.nodes
    from coflo.transport.lobes import node_shares
    share = node_shares(car.nz, car.nphi, a, car.device).view(car.nz, 1, -1).sum(2).expand(-1, car.nphi).reshape(-1).float()
    bins, places = torch.zeros((car.NP, car.NB, 3), device=car.device), torch.zeros((car.NP, s * s, 3), device=car.device)
    total = state.flat.float()
    places[split.flat_patches] = total
    bins[split.flat_patches] = total.sum(1, keepdim=True) * share[None, :, None]
    if state.full is not None:
        raise NotImplementedError("full patches")
    for part, z in zip(split.parts, state.held):
        for k in torch.arange(len(part), device=car.device).split(128):
            x = part.op.table(z[k].contiguous(), torch.empty((len(k), car.NB, s * s, a * a, 3), dtype=torch.float32, device=car.device))
            bins.index_add_(0, part.patches[k], x.sum((2, 3)))
            places.index_add_(0, part.patches[k], x.sum((1, 3)))
    return bins, places


@torch.no_grad()
def taught(renderer, s, depth, keep=True):
    """E* = e_3 + .. + e_(D-2) from the source state s = e_1, whose place the orders take one after the other: a state of this room holds 1.6 GB. s is put back
    from the host at the end (keep), its moments stay."""
    total, kept = renderer.states.incident(), s.values.cpu() if keep else None
    for k in range(2, depth - 1):                                       # s becomes e_2 .. e_(D-2)
        out = renderer.states.respond(s)
        renderer.coupling.apply(out, s, over=True)
        del out
        if k >= 3:
            total.values.add_(s.values)
    if keep:
        s.values.copy_(kept)
    return total


class Taught:
    """In the generator's place: the taught state itself, composed anew at every build. What an image with it is off by is not the generator's."""

    start = "s"

    def __init__(self, depth):
        self.depth, self.renderer = depth, None

    def incident(self, geometry, source):
        return taught(self.renderer, source, self.depth)


class PlacementRecord(Record):
    """What train(every_patch=True, places=True, chunk=0) asks of a record, on the device."""

    def __init__(self, geometry, spatial, moments, bins, places, floor, info):
        self.geo, self.spatial, self.moments, self.info = geometry, spatial, moments, dict(info, floor=floor)
        self.layout = self.boundary = self.path = None
        rest = lambda x: floor * x.mean((0, 1), keepdim=True).expand(len(x), 1, 3)
        entry = lambda x: (x, x.mean(1, keepdim=True) + rest(x), rest(x))
        self._sums = (*entry(bins), *entry(places))
        self.den, self.base = self._sums[1], self._sums[2]

    def pool(self, pools, configuration, sample):
        """Every record is a placement of its own: there is nothing to take the mean of."""


class Placements:
    """The record source: placement ``index`` is drawn from the seed, once and for all."""

    def __init__(self, room, renderer, depth, count, seed, floor=.05, source_seed=0):
        self.room, self.renderer, self.depth, self.count, self.floor, self.source_seed = room, renderer, int(depth), int(count), float(floor), int(source_seed)
        self.v = torch.rand((self.count, 5), generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64).tolist()

    def __len__(self):
        return self.count

    def load(self, index, visit, device="cuda"):
        return self.record(self.v[index])

    @torch.no_grad()
    def states(self, v):
        """(geometry, the source state's moments, E* = e_3 + .. + e_(D-2)) at the placement v."""
        r = self.renderer
        self.room.place(v)
        r.coupling.update()
        geometry = r.coupling.patch_geometry(*r.local)
        s = r.points.add(r.adapter, r.states.incident(moments=True), self.source_seed)
        return geometry, s.moments, taught(r, s, self.depth, keep=False)

    @torch.no_grad()
    def record(self, v):
        geometry, moments, total = self.states(v)
        bins, places = fluxes(self.renderer.states.respond(total))
        car = self.room.carrier
        return PlacementRecord(geometry, self.room.spatial, moments.view(car.NP, car.NB, 5, 3).float(), bins, places, self.floor, dict(v=list(v), depth=self.depth))
