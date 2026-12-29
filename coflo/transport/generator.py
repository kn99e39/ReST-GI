"""Geometry- and material-conditioned Global generator (manuscript Eqs. 14, 15, 21, 22; WL139 decision 3, B2b).

The generator builds source-independent factors from the current geometry and the intrinsic responses:

  tokens   h0_p = MLP(position, normal, tangent, log area, response features, open fraction)
  layers   m_p = sum_j F_pj M(h_j),  g = mean_j G(h_j),  h_p <- h_p + U(h_p, m_p, g)          (Eq. 22, F of Eq. 21)
  factors  c_(p, b)  incident bin moments -> sender latent      [3, K, R_in]   (>= 0)
           Q_p       sender latent -> common Global latent      [3, RHO, K]    (>= 0)
           P_p       common Global latent -> receiver latent    [3, K, RHO]    (>= 0)
           a_(p, b)  receiver latent -> incident node modes     [3, R_out, K]  (>= 0)
           B         node modes -> incident lattice nodes       [R_out, per]   (>= 0, shared, each sums to 1)
           gamma     one output scale (exp of a learned log scale, initialised from data)

Applied to a source state s (incident functional state, never a generator input):

  u_j = sum_b c_(j, b) m_(j, b)(s)           m: flux moments (1, su, sv, az, ap) of the incident lattice per bin
  z_p = P_p sum_j Q_j u_j                     (s is a flux state, so the patch area of Eq. 14 is already inside u_j)
  E_p[b, node] = gamma sum_r B[r, node] (a_(p, b) z_p)[r]

E is the learned incident Global state on the (patch, bin, node) addresses. With the explicit first incident state
E1 = C q, the remaining field one order shorter is G = S[E1 + E] and the Global outgoing contribution is S C G.
Everything is linear in s with non-negative factors: zero source -> zero state, superposition exact, non-negative
output for non-negative s.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.checkpoint import checkpoint

from ..transport.layout import restrict_positive_1d
from ..transport.operator import bin_directions

DT = torch.float64


def mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def response_features(K):
    """Generic descriptors of a compiled angular operator K [3, n_out, n_in] (nz = 4 rings, 64 bins):
    per incident zenith ring, the mean RGB albedo and the mean output concentration (largest output-bin mass over the
    total). Returns [16] float32. Computed from the intrinsic response itself, not from a material descriptor."""
    nb = 64
    n_in, n_out = K.shape[2], K.shape[1]
    ai, ao = n_in // nb, n_out // nb
    col = K.sum(1)                                                  # [3, n_in] albedo per incident node
    mass = K.sum(0).view(nb, ao, n_in).sum(1)                       # [nb_out, n_in]
    conc = mass.max(0).values / mass.sum(0).clamp_min(1e-12)        # [n_in]
    ring = (torch.arange(n_in, device=K.device) // ai) // 16
    out = []
    for r in range(4):
        sel = ring == r
        out += [col[:, sel].mean(1), conc[sel].mean().view(1)]
    return torch.cat(out).to(torch.float32)


def bin_moment_basis(spatial_nodes, angular_nodes, device):
    """[5, per] node coordinates (1, su, sv, az, ap) of the hat lattice: projecting the moments of an incident state on
    them gives its flux and first spatial / angular moments per bin."""
    s, a = spatial_nodes, angular_nodes
    axes = [torch.linspace(0, 1, n, device=device) for n in (s, s, a, a)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), 0).reshape(4, -1)
    return torch.cat([torch.ones(1, grid.shape[1], device=device), grid], 0).to(torch.float32)


def field_bin_moments(field):
    """Bin moments [P, NB, 5, 3] (flux and first su, sv, az, ap moments) of an incident state, lattice class by class."""
    car = field.carrier
    out = torch.zeros(car.NP, car.NB, 5, 3, dtype=torch.float32, device=car.device)
    field.flush()
    for part in field.parts:
        s, a = part.lattice.sizes[0], part.lattice.sizes[2]
        basis = bin_moment_basis(s, a, car.device)
        view = part.values.view(part.count, car.NB, part.lattice.per, 3)
        if view.device == basis.device:
            m = torch.einsum("rn,pbnc->pbrc", basis, view.to(torch.float32))
        else:                               # host-resident state: a window of patches on the device at a time
            step = max(1, field.window // (car.NB * part.lattice.per * 3 * view.element_size()))
            m = torch.cat([torch.einsum("rn,pbnc->pbrc", basis, view[p0:p0 + step].to(basis.device, torch.float32))
                           for p0 in range(0, part.count, step)])
        if part.patches is None:
            return m
        out[part.patches] = m
    return out


def rows_of(x, index):
    """The rows x[index], which may repeat. The backward pass adds up the gradients of a row in float64: a GPU adds in no fixed order, and float32 would
    show that in the last digits of two equal calls (equal trainings would then drift apart)."""
    return x.to(DT).index_select(0, index).to(x.dtype)


def log_softplus(x, low=-20.):
    """log(softplus(x)), also where softplus(x) is no longer a number of its own in float32 (x under about -90). Under `low` it is x up to 1e-9."""
    return torch.where(x > low, torch.log(Fn.softplus(x.clamp_min(low))), x)


def place_modes(count, spatial_nodes, angular_nodes, samples=4096):
    """[count, per] node modes that tell the places of a patch apart: light in one of k x k places of it (k^2 = count), falling off
    linearly to the neighbouring ones, even over the directions of a bin, as flux at the nodes of the (s, a) hat lattice. All carry the same
    flux, and equal parts of all are even light."""
    k = round(math.sqrt(count))
    if k * k != count:
        raise ValueError("Node modes by place need a square number of modes")
    x = (torch.arange(samples, dtype=DT) + .5) / samples
    tent = lambda x, n: (1. - (x[None] - torch.arange(n, dtype=DT)[:, None]).abs()).clamp_min(0.)
    place = tent((x * k - .5).clamp(0., k - 1.), k) @ tent(x * (spatial_nodes - 1), spatial_nodes).T / samples        # [k, s]
    even = tent(x * (angular_nodes - 1), angular_nodes).mean(1)
    return k * k * torch.einsum("iu,jv,z,p->ijuvzp", place, place, even, even).reshape(count, -1)


class PatchGeometry:
    """Source-independent inputs of one geometry: patch features [P, 26], form factors F [P, P], world bin directions
    [P, NB, 3]. Built from the carrier, the relations and the per-patch response features. reach [P, 16, NB] (optional, for a generator with
    sight): what is seen from each of 4 x 4 places of a patch in each direction bin, the number of a patch, or P and P + 1 where a ray leaves
    the carrier and where it is dark (cell_relation.places_seen)."""

    FIELDS = ("x", "bin_world", "bin_local", "F", "reach", "bin_share")

    def __init__(self, carrier, F, open_fraction, response, frame, reach=None):
        dev = carrier.device
        P = carrier.NP
        patch = torch.arange(P, device=dev)
        q = torch.full((P, 4), .5, dtype=DT, device=dev)
        point, _, _ = carrier.rays(patch, torch.zeros_like(patch), q)
        _, _, _, t, b, n = carrier.locate(carrier.patch_surface, point, patch=patch)
        centre, scale = frame
        pos = (point - torch.as_tensor(centre, dtype=DT, device=dev)) / float(scale)
        area = carrier.patch_area.to(DT)
        self.x = torch.cat([pos, n, t, (torch.log(area) + 3).view(P, 1), response.to(DT),
                            open_fraction.to(DT).view(P, 1)], 1).to(torch.float32)
        nb = carrier.NB
        bins = torch.arange(nb, device=dev)
        local = bin_directions(carrier.nz, carrier.nphi, bins, torch.full((nb,), .5, dtype=DT, device=dev),
                               torch.full((nb,), .5, dtype=DT, device=dev))                   # [NB, 3]
        world = t[:, None, :] * local[None, :, 0:1] + b[:, None, :] * local[None, :, 1:2] + n[:, None, :] * local[None, :, 2:3]
        self.bin_world = world.to(torch.float32)
        self.bin_local = local.to(torch.float32)
        self.F = F.to(torch.float32)
        self.P, self.NB = P, nb
        self.reach = self.bin_share = None
        if reach is not None:
            self.with_reach(reach, carrier)

    def with_reach(self, reach, carrier):
        """The same inputs with what the places of the patches see (see the class)."""
        dev = self.x.device
        self.reach = reach.to(dev, torch.int32)
        self.bin_share = (carrier.bin_projected / carrier.bin_projected.sum()).to(dev, torch.float32)       # share of every bin in a cosine lobe
        return self

    def raw(self):
        """The inputs where they are, for a record in the same process."""
        return {k: getattr(self, k) for k in self.FIELDS if getattr(self, k) is not None}

    def to_dict(self):
        return {k: v.cpu() for k, v in self.raw().items()}

    @classmethod
    def from_dict(cls, d, device="cuda"):
        g = cls.__new__(cls)
        for k in cls.FIELDS:
            setattr(g, k, d[k].to(device) if d.get(k) is not None else None)
        g.P, g.NB = g.x.shape[0], g.bin_local.shape[0]
        return g


class GlobalGenerator(nn.Module):
    """f_theta of Eq. 15 for the Global term. Sizes follow the prior scalar ECRO recipe (token 128, 3 rounds, 16
    channels, rank 24); R_in = 5 bin moments; R_out node modes over the (s, a) incident lattice."""

    FEATURES = 3 + 3 + 3 + 1 + 16 + 1

    def __init__(self, spatial_nodes=7, angular_nodes=7, token=128, rounds=3, K=16, RHO=24, R_out=16, bin_embed=13, octaves=0, by_place=False,
                 sight=0):
        """octaves: the patch position is also read as sin and cos of 2^k pi x for k < octaves. Positions are given in units of the
        scene's half extent; from those numbers alone a network of this size cannot tell patches apart that lie a thousandth of
        it from each other, as the parts of a small object in a large scene do. 10 octaves resolve such steps.
        by_place: the node modes start as place_modes. Without it all of them start even over the patch and over a bin's directions, up to
        random parts of a tenth; they get nearly the same gradient, stay alike (worklog 140A), and every patch is given its light evenly.
        sight: numbers in which a patch tells others what it is when they see it (0: off). The tokens know a patch as a whole and F who
        sees whom on average. With sight a receiver reads what lies in each of its direction bins, and each of its 4 x 4 places what is
        seen from there (PatchGeometry.reach), so that light can differ between the parts of a patch that see different things or are covered.
        Needs by_place and 16 node modes: mode r is place r."""
        super().__init__()
        self.s, self.a = spatial_nodes, angular_nodes
        self.per = spatial_nodes ** 2 * angular_nodes ** 2
        self.K, self.RHO, self.R_out, self.rounds = K, RHO, R_out, rounds
        self.config = dict(spatial_nodes=spatial_nodes, angular_nodes=angular_nodes, token=token, rounds=rounds, K=K,
                           RHO=RHO, R_out=R_out, bin_embed=bin_embed, octaves=octaves, by_place=by_place, sight=sight)
        d, self.octaves, self.sight = token, octaves, sight
        if sight and not (by_place and R_out == 16):
            raise ValueError("sight tells 4 x 4 places apart: it needs by_place and 16 node modes")
        self.inp = mlp(self.FEATURES + 6 * octaves, d, d, 1)
        self.msg = nn.ModuleList([nn.Linear(d, d) for _ in range(rounds)])
        self.glb = nn.ModuleList([nn.Linear(d, d) for _ in range(rounds)])
        self.upd = nn.ModuleList([mlp(3 * d, d, d, 1) for _ in range(rounds)])
        self.bin_emb = nn.Parameter(torch.randn(64, bin_embed) * .1)
        tb = d + 3 + 3 + bin_embed
        self.head_c = mlp(tb, d, 3 * K * 5, 2)
        self.head_a = mlp(tb + sight, d, 3 * R_out * K, 2)
        self.head_Q = mlp(d, d, 3 * RHO * K, 1)
        self.head_P = mlp(d, d, 3 * K * RHO, 1)
        if sight:
            self.look = nn.Linear(d, sight)
            self.nothing = nn.Parameter(torch.randn(2, sight) * .1)     # what is seen where a ray leaves the carrier, and where it is dark
            self.head_w = mlp(d + sight, d, 3 * K, 1)
        self.node_modes = nn.Parameter(torch.randn(R_out, self.per) * .1)
        self.log_scale = nn.Parameter(torch.zeros(()))                  # output scale (set from data before training)
        self.register_buffer("scale_ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("moment_basis", bin_moment_basis(spatial_nodes, angular_nodes, "cpu"))
        with torch.no_grad():
            for head, bias in ((self.head_c, -2.), (self.head_a, -2.), (self.head_Q, -4.), (self.head_P, -4.)):
                head[-1].bias.fill_(bias)
            if sight:                                                   # at first every place takes the same part
                self.head_w[-1].weight.zero_()
                self.head_w[-1].bias.fill_(math.log(math.e - 1.))
            if by_place:                                                # the inverse of softplus, at the mean value of the even modes
                start = place_modes(R_out, spatial_nodes, angular_nodes) * self.per * math.log(2.)
                self.node_modes.copy_(torch.log(torch.expm1(start.clamp_min(1e-3))))

    # ------------------------------------------------------------------ factors (source independent)
    def features(self, geo):
        """[P, FEATURES + 6 octaves] inputs of the patch tokens."""
        if not self.octaves:
            return geo.x
        angle = geo.x[:, :3, None] * (math.pi * 2. ** torch.arange(self.octaves, device=geo.x.device))
        return torch.cat([geo.x, angle.sin().flatten(1), angle.cos().flatten(1)], 1)

    def tokens(self, geo):
        t = self.inp(self.features(geo))
        for l in range(self.rounds):
            m = geo.F @ self.msg[l](t)
            g = self.glb[l](t).mean(0, keepdim=True).expand_as(t)
            t = t + self.upd[l](torch.cat([t, m, g], 1))
        return t

    def _tb(self, t, geo, patches=None):
        if patches is not None:
            t, world = t[patches], geo.bin_world[patches]
        else:
            world = geo.bin_world
        n = t.shape[0]
        nb = geo.NB
        be = torch.cat([geo.bin_local, self.bin_emb], 1)                       # [NB, 3 + e]
        return torch.cat([t[:, None, :].expand(n, nb, -1), world, be[None].expand(n, nb, -1)], 2)

    SENDER_PATCHES = 2048       # patches per part of the sender summary (memory only, see sender_latent)

    def sender_latent(self, t, geo, moments):
        """moments [P, NB, 5, 3] -> u [P, 3, K]. Only the (patch, bin) pairs that hold light are evaluated: the others add zero, and they are
        most (light that comes straight from an emitter fills 2 % of the pairs of a living room; none are left out when the moments themselves are
        to be differentiated). More than SENDER_PATCHES * NB pairs are summarised part by part; under gradients a part keeps its input only
        and is evaluated again in the backward pass. The function is the same (a pair's summary depends on that pair alone); the memory no
        longer grows by the activations of all patches (18 thousand patches: 12.8 GB before, 6.6 GB with parts). The pairs of a patch are added
        up in float64, for the reason given in rows_of."""
        lit = torch.ones(geo.P, geo.NB, dtype=torch.bool, device=t.device) if moments.requires_grad else (moments != 0).flatten(2).any(2)
        patch, bins = torch.nonzero(lit, as_tuple=True)

        def part(t, p, b):
            n = len(p)
            x = torch.cat([rows_of(t, p), geo.bin_world[p, b], geo.bin_local[b], rows_of(self.bin_emb, b)], 1)                 # the rows of _tb
            u = torch.einsum("nckr,nrc->nck", Fn.softplus(self.head_c(x)).view(n, 3, self.K, 5), moments[p, b])
            return u.new_zeros((geo.P, 3, self.K), dtype=DT).index_add(0, p, u.to(DT)).to(u.dtype)

        size = self.SENDER_PATCHES * geo.NB
        if len(patch) <= size:
            return part(t, patch, bins)
        rows = zip(patch.split(size), bins.split(size))
        if not torch.is_grad_enabled():
            return sum(part(t, p, b) for p, b in rows)
        return sum(checkpoint(part, t, p, b, use_reentrant=False) for p, b in rows)

    def receiver_latent(self, t, u):
        """u [P, 3, K] -> z [P, 3, K] through the common Global latent."""
        P = t.shape[0]
        Q = Fn.softplus(self.head_Q(t)).view(P, 3, self.RHO, self.K)
        Pm = Fn.softplus(self.head_P(t)).view(P, 3, self.K, self.RHO)
        g = torch.einsum("pcrk,pck->cr", Q, u)
        return torch.einsum("pckr,cr->pck", Pm, g)

    def coefficients(self, t, geo, z, patches):
        """[len(patches), NB, 3, R_out] flux of every node mode of the given patches' incident Global state."""
        tb, z = self._tb(t, geo, patches), z[patches]
        if self.sight:
            by_bin, part = self.seen(t, geo, patches)
            tb, z = torch.cat([tb, by_bin], 2), z[:, None] * part
        a = Fn.softplus(self.head_a(tb)).view(len(patches), geo.NB, 3, self.R_out, self.K)
        return torch.einsum("pbcrk,prck->pbcr" if self.sight else "pbcrk,pck->pbcr", a, z) * torch.exp(self.log_scale)

    def seen(self, t, geo, patches):
        """([n, NB, sight] what lies in every direction bin of the patches, [n, R_out, 3, K] the part of each receiver latent that every place
        takes, 1 on average over the places)."""
        by_bin, by_place = self.sights(t, geo, patches)
        return by_bin, self.parts(t[patches], by_place)

    def sights(self, t, geo, patches):
        """([n, NB, sight] what lies in every direction bin of the patches, [n, R_out, sight] what each of their places sees, all bins together)."""
        if geo.reach is None:
            raise ValueError("A generator with sight needs what the places of a patch see (PatchGeometry reach)")
        reach, table = geo.reach[patches], torch.cat([self.look(t), self.nothing])
        there = rows_of(table, reach.reshape(-1)).view(*reach.shape, self.sight)                       # [n, places, NB, sight]
        return there.mean(1), torch.einsum("prbe,b->pre", there, geo.bin_share)

    def parts(self, own, by_place):
        """[n, R_out, 3, K] the part of each receiver latent that every place takes. own: the tokens of the patches, by_place: see sights."""
        raw = self.head_w(torch.cat([own[:, None, :].expand(-1, self.R_out, -1), by_place], 2)).view(len(own), self.R_out, 3, self.K)
        # softplus(raw) over its mean over the places, from logarithms: a common level of the places changes nothing, so no gradient holds it, and a
        # training may carry it to where softplus is 0 for all 16 of them
        return self.R_out * torch.softmax(log_softplus(raw), 1)

    def decode(self, t, geo, z, patches, lattice=None):
        """Incident Global state of the given patches: [len(patches), NB, per, 3] (flux moments). lattice: the
        (spatial, angular) nodes of these patches' incident lattice when it is not the generator's own."""
        return torch.einsum("pbcr,rn->pbnc", self.coefficients(t, geo, z, patches), self.modes(lattice))

    def modes(self, lattice=None):
        """Node modes [R_out, per], each a non-negative distribution over the lattice nodes (sums to 1). For a patch
        lattice other than the generator's own (s, a), the same modes are encoded on that lattice: each node's mass
        goes to the nodes of the other lattice by their hat weights at the node (exact where the generator's lattice
        refines the patch's, flux-conserving always), so one set of weights serves every lattice class."""
        B = Fn.softplus(self.node_modes)
        B = B / B.sum(1, keepdim=True)
        if lattice is None or tuple(lattice) == (self.s, self.a):
            return B
        return B @ self._restriction(*lattice).T

    def _restriction(self, s, a):
        key = (int(s), int(a))
        cache = self.__dict__.setdefault("_restrictions", {})
        if key not in cache or cache[key].device != self.node_modes.device:
            rs, ra = restrict_positive_1d(self.s, key[0]), restrict_positive_1d(self.a, key[1])
            full = torch.as_tensor(rs, dtype=torch.float64)
            for m in (rs, ra, ra):
                full = torch.kron(full, torch.as_tensor(m, dtype=torch.float64))
            cache[key] = full.to(torch.float32).to(self.node_modes.device)          # [per of (s, a), self.per]
        return cache[key]

    def moments(self, values, P, NB):
        """Incident functional state values [P * NB * per, 3] -> bin moments [P, NB, 5, 3]."""
        v = values.view(P, NB, self.per, 3).to(torch.float32)
        return torch.einsum("rn,pbnc->pbrc", self.moment_basis, v)

    def field_moments(self, field):
        """Bin moments [P, NB, 5, 3] of an incident state on any lattices (the generator's source input)."""
        if field.lattices is None and not getattr(field, "streamed", False):
            return self.moments(field.values, field.carrier.NP, field.carrier.NB)
        return field_bin_moments(field)

    # ------------------------------------------------------------------ the factors by themselves: a state that is built again after an edit keeps
    # those of the patches whose inputs are as they were
    @torch.no_grad()
    def factor_inputs(self, geo, chunk=1024):
        """Everything besides the weights that the factors of a patch are functions of: {name: [P, ...]}. token; pose, its position, normal and
        tangent (the world directions of its bins follow from them); with sight by_bin, what lies in each of its direction bins, and by_place, what each
        of its places sees: they change with the tokens of the patches it sees, also where its own token does not."""
        t = self.tokens(geo)
        inputs = dict(token=t, pose=geo.x[:, :9])
        if self.sight:
            rows = torch.arange(geo.P, device=t.device).split(chunk)
            inputs["by_bin"], inputs["by_place"] = (torch.cat(x) for x in zip(*(self.sights(t, geo, p) for p in rows)))
        return inputs

    @torch.no_grad()
    def factors(self, inputs, geo, patches):
        """(c [n, NB, 3, K, 5], Q [n, 3, RHO, K], P [n, 3, K, RHO], a [n, NB, 3, R_out, K]) of the given patches, made from their rows of inputs
        (factor_inputs) alone; geo gives the directions of their bins. With the bin moments m [P, NB, 5, 3] of the source state: u = sum_b c m,
        g = sum_p Q u, z = P g, and the incident Global state is the node modes times a z. The scale and the parts of the places are in a."""
        t, n = inputs["token"], len(patches)
        own, tb = t[patches], self._tb(t, geo, patches)
        c = Fn.softplus(self.head_c(tb)).view(n, geo.NB, 3, self.K, 5)
        Q = Fn.softplus(self.head_Q(own)).view(n, 3, self.RHO, self.K)
        P = Fn.softplus(self.head_P(own)).view(n, 3, self.K, self.RHO)
        if self.sight:
            tb = torch.cat([tb, inputs["by_bin"][patches]], 2)
        a = Fn.softplus(self.head_a(tb)).view(n, geo.NB, 3, self.R_out, self.K) * torch.exp(self.log_scale)
        if self.sight:
            a = a * self.parts(own, inputs["by_place"][patches]).transpose(1, 2)[:, None]
        return c, Q, P, a

    def forward(self, geo, moments, patches):
        t = self.tokens(geo)
        z = self.receiver_latent(t, self.sender_latent(t, geo, moments))
        return self.decode(t, geo, z, patches)


def normalised_loss(pred, target, floor=0.05):
    """Eq. 20 on functional states [P, NB, per, 3]: squared error over d_(p, c), the target's mean over the patch's bins
    and nodes plus floor x the field mean (prior scalar ECRO recipe: 5 %)."""
    den = target.mean(dim=(1, 2), keepdim=True) + floor * target.mean(dim=(0, 1, 2), keepdim=True)
    return (((pred - target) / den.clamp_min(1e-30)) ** 2).mean()
