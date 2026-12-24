"""Global generator with pose-independent factors (WL145; a candidate beside ``coflo.transport.generator``, which it does
not replace).

The canonical generator puts the geometry into its tokens (world position and frame, relation-weighted messages, a mean
over all patches), so a rigid edit of any object changes every token and every factor. Here the two are separated:

  factors    of a patch depend on what the patch carries with it: its area, its intrinsic response features and its own
             direction bins. They hold no pose, no neighbour and no global quantity, so a rigid edit leaves the factors
             of every patch, moved or not, exactly as they were.
  relation   the joint endpoint records of ``coflo.transport.records``: rays with object-local sender endpoints and the
             address (patch, bin, q) where each arrives. This is the only place the geometry enters. An edit changes
             some records, which their validity rule finds; the others stay.

Applied to a source state s, with X a latent exitance per patch [3, K] and T the relation's average over records:

  X_0(j)      = sum_b c(j, b) m_b(s) / area                     c: bin moments -> latent
  O(j, b', n) = sum_k d(j, b')[k, n] X(j)[k]                    d: latent -> radiance leaving into bin b' at spatial node n
  I(p, b, n)  = T O                                             read at the arrival address of the records that leave (p, b)
  X_l+1(p)    = sum_b,n w_b r(p, b)[k, n] I(p, b, n)            r: arriving radiance -> latent (w_b: projected bin share)
  E(p, b)     = area w_b gamma  B a(p, b) I*(p, b)              I* = T d (X_1 + ... + X_L), on the 2^4 nodes of a bin

A record leaves the receiver patch and reads the radiance of the patch it reaches, so a relation row belongs to its
receiver. X_0 stands for the first response b_1, whose coupling is explicit in the composition (E_1 = C q); the learned
state starts with X_1. L = depth - 4 rounds cover b_2 .. b_(depth - 3), the outgoing states behind the incident Global
state of ``coflo.transport.compose``. Everything is linear in s with non-negative factors.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..geometry.surfaces import _stretch
from ..transport.operator import bin_directions
from .generator import bin_moment_basis, mlp
from .lattice import HatLattice

DT = torch.float64


def _inverse_softplus(y):
    return math.log(math.expm1(y))


class SenderEndpoints:
    """The part of the relation no edit changes: bin and node weights of the records of a patch."""

    def __init__(self, records):
        car, n = records.carrier, records.count
        self.P, self.NB, self.block = int(car.NP), int(car.NB), records.block
        index = torch.arange(n, device=car.device)
        _, bins, q = records.sender(index)
        su, sv, az, ap = q.to(torch.float32).unbind(-1)
        pair = lambda x: torch.stack((1 - x, x), -1)
        self.bins = bins[:self.block]                                             # the same for every patch
        self.spatial = (pair(su)[:, :, None] * pair(sv)[:, None, :]).reshape(n, 4)
        self.angular = (pair(az)[:, :, None] * pair(ap)[:, None, :]).reshape(n, 4)
        self.mass = torch.zeros(self.P * self.NB, 4, device=car.device).index_add_(0, self._row(index), self.spatial)
        full = (self.spatial[:, :, None] * self.angular[:, None, :]).reshape(n, 16)
        self.full_mass = torch.zeros(self.P * self.NB, 16, device=car.device).index_add_(0, self._row(index), full)

    def _row(self, index):
        return (index // self.block) * self.NB + self.bins[index % self.block]


class Relation:
    """The records of one geometry as the generator reads them: arrival row (patch * NB + bin) and spatial node weights."""

    def __init__(self, sender, patch, bins, q, device="cuda"):
        """patch [N] (-1: none), bins [N], q [N, >= 2]: the record table's arrival addresses."""
        self.sender = sender
        patch = patch.to(device)
        self.rows = torch.nonzero(patch >= 0)[:, 0]
        self.arrival = patch[self.rows].long() * sender.NB + bins.to(device)[self.rows].long()
        su, sv = q.to(device)[self.rows, 0].float(), q.to(device)[self.rows, 1].float()
        pair = lambda x: torch.stack((1 - x, x), -1)
        self.weight = (pair(su)[:, :, None] * pair(sv)[:, None, :]).reshape(-1, 4)
        self.start = sender._row(self.rows)
        self.first = torch.searchsorted(self.rows, torch.arange(sender.P + 1, device=device) * sender.block)

    @classmethod
    def of(cls, sender, records):
        return cls(sender, records.patch, records.bin, records.q, records.patch.device)

    def radiance(self, O, sel=None):
        """Radiance [records, 3] arriving along the valid records (rows sel of them) from O [P * NB, 3, 4]."""
        a, w = (self.arrival, self.weight) if sel is None else (self.arrival[sel], self.weight[sel])
        return torch.einsum("rcn,rn->rc", O[a], w)

    def gather(self, O):
        """I [P * NB, 3, 4]: mean arriving radiance on the spatial nodes of every (patch, bin)."""
        s = self.sender
        v = self.radiance(O)[:, :, None] * s.spatial[self.rows][:, None, :]
        out = torch.zeros((s.P * s.NB, 3, 4), device=v.device, dtype=v.dtype).index_add(0, self.start, v)
        return out / s.mass[:, None, :].clamp_min(1e-6)

    def gather_full(self, O, patches):
        """I* [len(patches), NB, 3, 16] on the 2^4 nodes (spatial x angular) of the bins of some patches."""
        s = self.sender
        a, b = self.first[patches], self.first[patches + 1]
        count = b - a
        which = torch.repeat_interleave(torch.arange(len(patches), device=a.device), count)
        sel = torch.arange(len(which), device=a.device) - (torch.cumsum(count, 0) - count)[which] + a[which]
        rec = self.rows[sel]
        full = (s.spatial[rec][:, :, None] * s.angular[rec][:, None, :]).reshape(-1, 1, 16)
        row = which * s.NB + s.bins[rec % s.block]
        out = torch.zeros((len(patches) * s.NB, 3, 16), device=full.device).index_add(0, row, self.radiance(O, sel)[:, :, None] * full)
        out = out.view(len(patches), s.NB, 3, 16)
        return out / s.full_mass.view(s.P, s.NB, 1, 16)[patches].clamp_min(1e-6)


def rest_areas(carrier):
    """Patch areas [P] (float32) measured in the rest frames of the surfaces. ``carrier.patch_area`` of an analytic
    primitive is measured through its world matrix and so carries the round-off of the pose."""
    area = carrier.patch_area.clone()
    for f, (i, kind, _, eu, ev, nu, nv) in enumerate(carrier._faces):
        if kind == "mesh":
            continue                                             # charts are measured in the rest frame already
        linear = _stretch(carrier.specs[i].to_world).to(area)[:3, :3]
        if kind == "rect":
            total = float(torch.linalg.norm(torch.linalg.cross(linear @ eu, linear @ ev)))
        else:
            total = 4 * math.pi * float(torch.linalg.norm(linear[:, 0])) ** 2
        area[carrier.face_base[f]:carrier.face_base[f + 1]] = total / (nu * nv)
    return area.to(torch.float32)


class LocalGeometry:
    """Inputs of the factors: what every patch carries with it. Nothing here depends on a pose."""

    def __init__(self, carrier, response):
        dev = carrier.device
        self.P, self.NB = int(carrier.NP), int(carrier.NB)
        self.area = rest_areas(carrier)
        self.x = torch.cat([(torch.log(self.area) + 3).view(-1, 1), response.to(torch.float32)], 1)
        bins = torch.arange(self.NB, device=dev)
        half = torch.full((self.NB,), .5, dtype=DT, device=dev)
        self.bin_local = bin_directions(carrier.nz, carrier.nphi, bins, half, half).to(torch.float32)
        share = carrier.bin_projected.to(DT)
        self.share = (share / share.sum()).to(torch.float32)


class PersistentGenerator(nn.Module):
    """See the module text. K latent channels, R_out = 16 node modes started at the 2^4 hats of a bin."""

    FEATURES = 1 + 16

    def __init__(self, spatial_nodes=7, angular_nodes=7, token=128, rounds=4, K=16, bin_embed=13):
        super().__init__()
        self.s, self.a, self.per = spatial_nodes, angular_nodes, spatial_nodes ** 2 * angular_nodes ** 2
        self.K, self.rounds = K, rounds
        self.config = dict(spatial_nodes=spatial_nodes, angular_nodes=angular_nodes, token=token, rounds=rounds, K=K, bin_embed=bin_embed)
        self.inp = mlp(self.FEATURES, token, token, 2)
        self.bin_emb = nn.Parameter(torch.randn(64, bin_embed) * .1)
        tb = token + 3 + bin_embed
        self.head_c = mlp(tb, token, 3 * K * 5, 2)
        self.head_d = mlp(tb, token, 3 * K * 4, 2)
        self.head_r = mlp(tb, token, 3 * K * 4, 2)
        self.head_a = mlp(tb, token, 3 * 16 * 16, 2)
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.register_buffer("scale_ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("moment_basis", bin_moment_basis(spatial_nodes, angular_nodes, "cpu"))
        # node modes: the 2^4 hats of a bin on the state's lattice, times the lattice's node volumes
        lattice = HatLattice(spatial_nodes, angular_nodes)
        x = lattice.node_coordinates()
        hats = torch.ones(16, self.per, dtype=DT)
        for axis in range(4):
            bit = (torch.arange(16) >> (3 - axis)) & 1
            hats *= torch.where(bit[:, None].bool(), x[None, :, axis], 1 - x[None, :, axis])
        volume = torch.ones(self.per, dtype=DT)
        for axis, size in enumerate(lattice.sizes):
            edge = (x[:, axis] == 0) | (x[:, axis] == 1)
            volume *= torch.where(edge, .5, 1.) / (size - 1)
        modes = hats * volume
        self.node_modes = nn.Parameter(torch.log((modes / modes.sum(1, keepdim=True)).clamp_min(1e-7)).float())
        with torch.no_grad():
            for head, value in ((self.head_c, 1.), (self.head_d, 1. / K), (self.head_r, .15)):
                head[-1].weight.mul_(.3)
                head[-1].bias.fill_(_inverse_softplus(value))
            self.head_a[-1].weight.mul_(.3)
            self.head_a[-1].bias.copy_(torch.where(torch.eye(16, dtype=torch.bool), _inverse_softplus(1.), _inverse_softplus(.01))
                                       .expand(3, 16, 16).reshape(-1))

    def factors(self, geo):
        """The learned factors of every patch: a function of LocalGeometry only."""
        t = self.inp(geo.x)
        be = torch.cat([geo.bin_local, self.bin_emb], 1)
        tb = torch.cat([t[:, None].expand(-1, geo.NB, -1), be[None].expand(geo.P, -1, -1)], 2)
        shape = lambda head, *n: Fn.softplus(head(tb)).view(geo.P * geo.NB, 3, *n)
        return dict(c=shape(self.head_c, self.K, 5), d=shape(self.head_d, self.K, 4), r=shape(self.head_r, self.K, 4),
                    a=shape(self.head_a, 16, 16))

    def modes(self):
        return torch.softmax(self.node_modes, 1)

    def moments(self, values, P, NB):
        return torch.einsum("rn,pbnc->pbrc", self.moment_basis, values.view(P, NB, self.per, 3).to(torch.float32))

    def outgoing(self, f, geo, relation, moments):
        """O* [P * NB, 3, 4]: the radiance d (X_1 + ... + X_L) behind the incident Global state."""
        P, NB = geo.P, geo.NB
        w = geo.share.repeat(P)[:, None, None]
        X = torch.einsum("qckr,qrc->qck", f["c"], moments.reshape(P * NB, 5, 3)).view(P, NB, 3, self.K).sum(1) / geo.area[:, None, None]
        total = 0.
        for _ in range(self.rounds):
            O = torch.einsum("qckn,qck->qcn", f["d"], X.repeat_interleave(NB, 0))
            I = relation.gather(O)
            X = (w * torch.einsum("qckn,qcn->qck", f["r"], I)).view(P, NB, 3, self.K).sum(1)
            total = total + X
        return torch.einsum("qckn,qck->qcn", f["d"], total.repeat_interleave(NB, 0))

    def decode(self, f, geo, relation, O, patches):
        """Incident Global state of the given patches: [len(patches), NB, per, 3] (flux moments)."""
        I = relation.gather_full(O, patches)
        a = f["a"].view(geo.P, geo.NB, 3, 16, 16)[patches]
        coef = torch.einsum("pbcrn,pbcn->pbcr", a, I) * torch.exp(self.log_scale)
        coef = coef * (geo.area[patches][:, None] * geo.share[None])[:, :, None, None]
        return torch.einsum("pbcr,rn->pbnc", coef, self.modes())

    def forward(self, geo, relation, moments, patches):
        f = self.factors(geo)
        return self.decode(f, geo, relation, self.outgoing(f, geo, relation, moments), patches)
