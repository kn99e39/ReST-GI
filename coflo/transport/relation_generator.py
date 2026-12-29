"""Global generator that carries light over a relation between patch cells (a candidate beside ``coflo.transport.generator``,
which it does not replace).

The canonical generator hands the light of the whole scene to its receivers through one common latent vector (24 numbers per
colour channel); its relation between the patches enters the features only. On a scene with a few bright patches among many dark
ones it learns the average and not the bright patches (worklog 140, 5.27). Here the light itself moves over the relation:

  b_1        = R' e_1                   flux leaving every cell after the first event, e_1: the source state, R': learned local response
  b_(n+1)    = R' K (b_n / m)           K: exchange between the cells (coflo.transport.cell_relation), m: their exposed measure
  G          = (b_2 + ... + b_(D-3)) / m               the outgoing states behind the incident Global state E = C (b_2 + ...)
  E          = the rays behind K carry G to their ends, deposited on the incident lattice of the patch there

  R'[o, i]   = a'(i) softmax_o( log s[o, i] + n_s(o, i) )

a' is the share of the arriving light that a material returns, the softmax says where it goes; both come from networks that read
the response descriptors of the material and the two directions, nothing else: no position, no patch, no light. Two forms:

  prior="descriptor"   a' = sigmoid n_a, s = the cosine distribution: the response is learned from the light alone. An untrained
                       generator holds one grey diffuse material (a' = 1/2) everywhere.
  prior="compiled"     a' = 1 - (1 - a)^exp(reach tanh n_a), s = the compiled response, n_s bounded by reach: the learned part is a
                       bounded correction. An untrained generator applies the compiled response; it is the control that shows
                       what learning adds.

start="s" begins with the source state as above. start="E1" begins one event later, with b_2 = R' e_2: the composition has the
incident Single-flight state e_2 = E1 = C S s at full resolution before it calls the generator (coflo.transport.compose), and the
light of small sources and narrow lobes is spread most in the first flight.

What follows by construction in both forms: a patch that receives no light predicts none; the output is linear in the source and not
negative; no material returns more light than it receives (a' < 1); and light is carried from patch to patch by the relation,
not by a common latent vector, so a bright patch does not have to be told apart from the average by a few numbers.
"""

import torch
import torch.nn as nn

from .cell_relation import CellRelation, Cells, trace_rays
from .cell_response import CellResponse, cell_flux
from .generator import mlp
from .operator import bin_directions

DT = torch.float64


class CellGeometry:
    """What the generator reads of a configuration: relation, rays, compiled responses on cells."""

    def __init__(self, carrier, relation, rays, response):
        self.carrier, self.relation, self.rays, self.response = carrier, relation, rays, response
        self.cells = relation.cells
        self.P, self.NB = carrier.NP, carrier.NB
        self.share = self.cells.share(carrier.bin_projected).to(torch.float32)
        self.features = direction_features(carrier, self.cells.angle)
        self.descriptors = cell_descriptors(response.R, self.share, carrier)

    @classmethod
    def build(cls, adapter, carrier, operators, spatial, layout, cells, *, rays=4096, seed=0):
        """The geometry of the adapter's current configuration at the resolution ``cells``."""
        traced = trace_rays(adapter, carrier, rays, seed)
        return cls(carrier, CellRelation(traced, cells, carrier), traced,
                   CellResponse(operators, spatial, layout, cells))


DESCRIPTORS = 16


def cell_descriptors(R, share, carrier):
    """[units, 16] descriptors of the responses R [units, 3, D, D] on cells, the quantities of
    coflo.transport.generator.response_features: per arriving zenith ring the share of light returned per colour channel and how
    concentrated it leaves (0: like a diffuse surface, 1: all into one cell)."""
    U, _, D, _ = R.shape
    ring = torch.arange(D, device=R.device) * carrier.NB // D // carrier.nphi
    mass = R.sum(1)                                                                         # [U, D, D]
    peak = (mass / mass.sum(1, keepdim=True).clamp_min(1e-12) - share[None, :, None]).max(1).values / (1 - share.max())
    out = []
    for r in range(carrier.nz):
        sel = ring == r
        out += [R.sum(2)[:, :, sel].mean(2), peak[:, sel].mean(1, keepdim=True)]
    out = torch.cat(out, 1)
    if out.shape[1] != DESCRIPTORS:
        raise ValueError(f"{carrier.nz} zenith rings do not give {DESCRIPTORS} descriptors")
    return out


def direction_features(carrier, angle):
    """[D, D, 4] for (leaving cell o, arriving cell i): cosines of both, cosine between o and the mirror direction of i, and
    between o and i (the response sees no absolute azimuth)."""
    dev, NB = carrier.device, carrier.NB
    mid = (torch.arange(angle, dtype=DT, device=dev) + .5) / angle
    z, p = (x.reshape(-1).repeat(NB) for x in torch.meshgrid(mid, mid, indexing="ij"))
    w = bin_directions(carrier.nz, carrier.nphi, torch.arange(NB, device=dev).repeat_interleave(angle ** 2), z, p).float()
    mirror = w * torch.tensor([-1., -1., 1.], device=dev)
    D = len(w)
    return torch.stack((w[:, None, 2].expand(D, D), w[None, :, 2].expand(D, D), w @ mirror.T, w @ w.T), -1)


class RelationGenerator(nn.Module):
    """See the module text. space, angle: cells per axis of a patch and of a direction bin; depth: the path length D whose
    orders the state holds; reach: bound of the learned exponents (prior="compiled"); start: the state it reads."""

    PRIORS = ("descriptor", "compiled")
    STARTS = {"s": 1, "E1": 2}              # number of the event that the incident state it reads arrives at
    scale_ready = True                      # no output scale: light is only lost where the response absorbs it

    def __init__(self, depth=16, space=4, angle=1, token=64, prior="descriptor", reach=1., start="s"):
        super().__init__()
        if prior not in self.PRIORS or start not in self.STARTS:
            raise ValueError(f"prior is one of {self.PRIORS}, start one of {tuple(self.STARTS)}")
        self.config = dict(depth=depth, space=space, angle=angle, token=token, prior=prior, reach=reach, start=start)
        self.depth, self.space, self.angle, self.prior, self.reach, self.start = depth, space, angle, prior, reach, start
        extra = 6 if prior == "compiled" else DESCRIPTORS               # what the networks read of the material
        self.shape = mlp(4 + extra, token, 3, 2)
        self.keep = mlp(1 + extra, token, 3, 2)
        for net in (self.shape, self.keep):
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def cells(self, carrier):
        return Cells(carrier.NB, self.space, self.angle)

    def local(self, geo):
        """R' [units, 3, D, D]: flux into a leaving cell per flux in an arriving cell."""
        return self._compiled(geo) if self.prior == "compiled" else self._described(geo)

    def _described(self, geo):
        d, share = geo.descriptors, geo.share
        U, D = len(d), len(share)
        x = torch.cat((geo.features[None].expand(U, -1, -1, -1), d[:, None, None].expand(U, D, D, -1)), -1)
        s = torch.softmax(torch.log(share)[None, None, :, None] + self.shape(x).permute(0, 3, 1, 2), 2)
        a = torch.sigmoid(self.keep(torch.cat((geo.features[0, :, 1][None, :, None].expand(U, D, 1), d[:, None].expand(U, D, -1)), -1)))
        return s * a.permute(0, 2, 1)[:, :, None]

    def _compiled(self, geo, floor=1e-4):
        R, share = geo.response.R, geo.share
        a = R.sum(2).clamp(max=1 - 1e-4)                                                    # [U, 3, D]
        s = (R / R.sum(2, keepdim=True).clamp_min(1e-12)) * (1 - floor) + floor * share[None, None, :, None]
        ratio = torch.log(s / share[None, None, :, None]).permute(0, 2, 3, 1)               # [U, D, D, 3]: 0 for a diffuse response
        U, D = R.shape[0], R.shape[2]
        x = torch.cat((geo.features[None].expand(U, -1, -1, -1), ratio / 5, a.permute(0, 2, 1)[:, None].expand(U, D, D, 3)), -1)
        bend = self.reach * torch.tanh(self.shape(x)).permute(0, 3, 1, 2)
        s = torch.softmax(torch.log(s) + bend, 2)
        peak = ratio.max(1).values / 5                                                      # [U, D, 3]: how directed the response is
        y = self.keep(torch.cat((geo.features[0, :, 1][None, :, None].expand(U, D, 1), a.permute(0, 2, 1), peak), -1)).permute(0, 2, 1)
        a = 1 - (1 - a) ** torch.exp(self.reach * torch.tanh(y))
        return s * a[:, :, None]

    @staticmethod
    def respond(geo, local, E):
        """Leaving flux [P, places, D, 3] for arriving flux E of the same shape."""
        out = torch.zeros_like(E)
        for unit, patches, w in geo.response.blocks:
            x = E[patches].permute(3, 0, 1, 2).flatten(1, 2)                                # [3, n places, D]
            y = torch.bmm(x, local[unit].transpose(1, 2)).view(3, len(patches), geo.cells.places, -1)
            out = out.index_add(0, patches, y.permute(1, 2, 3, 0) * w[:, :, None])
        return out

    def outgoing(self, geo, source, per_order=False):
        """(G [P, cells, 3] radiance, flux of b_3 + ... + b_(D-2) [P, D, 3]) from the flux [P, cells, 3] of the state it
        starts from."""
        c, relation = geo.cells, geo.relation
        local = self.local(geo)
        shape, flat = (geo.P, c.places, c.directions, 3), (geo.P, c.count, 3)
        first = self.STARTS[self.start]
        b = self.respond(geo, local, source.view(shape))                                    # b_1 or b_2
        total, target = 0., 0.
        orders = [] if per_order else None
        for n in range(2, self.depth - 1):                                                  # b_n of n = 2 .. D - 2
            if n > first:
                b = self.respond(geo, local, relation.exchange(relation.radiance(b.view(flat))).view(shape))
            if n <= self.depth - 3:
                total = total + b
            if n >= 3:
                target = target + b.sum(1)
            if per_order:
                orders.append(b.detach().sum((1, 2)))
        G = relation.radiance(total.view(flat))
        return (G, target, orders) if per_order else (G, target)

    # ------------------------------------------------------------------ the interface of a Global generator
    def source(self, field, geo):
        """What the generator reads of the state it starts from (incident field s or E1): its flux in every cell."""
        return cell_flux(field, geo.cells)

    def aggregate(self, geo, source):
        return self.outgoing(geo, source)[0]

    def deposit(self, geo, G, field, batch=1 << 22):
        """Adds the incident Global state to an incident field: every ray behind the relation carries light both ways, each
        end's to the place and direction of the other end."""
        rays, count, density = geo.rays, geo.cells.count, geo.relation.density
        order, G = rays.bin_in.long(), G.reshape(-1, 3)
        for i in range(0, len(rays.patch), batch):
            index = i + torch.nonzero(rays.patch[i:i + batch] >= 0)[:, 0]
            a, bin_a, q_a = index // rays.rays, order[index % rays.rays], rays.coordinates(rays.q_in[index])
            b, bin_b, q_b = rays.patch[index].long(), rays.bin_out[index].long(), rays.coordinates(rays.q_out[index])
            weight = 1 / (density[a] + density[b])[:, None]
            field.add(a, bin_a, q_a, G[b * count + geo.cells.index(bin_b, q_b)] * weight)
            field.add(b, bin_b, q_b, G[a * count + geo.cells.index(bin_a, q_a)] * weight)
        return field
