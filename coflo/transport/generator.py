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


import torch
import torch.nn as nn
import torch.nn.functional as Fn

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


class PatchGeometry:
    """Source-independent inputs of one geometry: patch features [P, 26], form factors F [P, P], world bin directions
    [P, NB, 3]. Built from the carrier, the relations and the per-patch response features."""

    def __init__(self, carrier, F, open_fraction, response, frame):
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

    def to_dict(self):
        return dict(x=self.x.cpu(), bin_world=self.bin_world.cpu(), bin_local=self.bin_local.cpu(), F=self.F.cpu())

    @classmethod
    def from_dict(cls, d, device="cuda"):
        g = cls.__new__(cls)
        g.x, g.bin_world, g.bin_local, g.F = (d[k].to(device) for k in ("x", "bin_world", "bin_local", "F"))
        g.P, g.NB = g.x.shape[0], g.bin_local.shape[0]
        return g


class GlobalGenerator(nn.Module):
    """f_theta of Eq. 15 for the Global term. Sizes follow the prior scalar ECRO recipe (token 128, 3 rounds, 16
    channels, rank 24); R_in = 5 bin moments; R_out node modes over the (s, a) incident lattice."""

    FEATURES = 3 + 3 + 3 + 1 + 16 + 1

    def __init__(self, spatial_nodes=7, angular_nodes=7, token=128, rounds=3, K=16, RHO=24, R_out=16, bin_embed=13):
        super().__init__()
        self.s, self.a = spatial_nodes, angular_nodes
        self.per = spatial_nodes ** 2 * angular_nodes ** 2
        self.K, self.RHO, self.R_out, self.rounds = K, RHO, R_out, rounds
        self.config = dict(spatial_nodes=spatial_nodes, angular_nodes=angular_nodes, token=token, rounds=rounds, K=K,
                           RHO=RHO, R_out=R_out, bin_embed=bin_embed)
        d = token
        self.inp = mlp(self.FEATURES, d, d, 1)
        self.msg = nn.ModuleList([nn.Linear(d, d) for _ in range(rounds)])
        self.glb = nn.ModuleList([nn.Linear(d, d) for _ in range(rounds)])
        self.upd = nn.ModuleList([mlp(3 * d, d, d, 1) for _ in range(rounds)])
        self.bin_emb = nn.Parameter(torch.randn(64, bin_embed) * .1)
        tb = d + 3 + 3 + bin_embed
        self.head_c = mlp(tb, d, 3 * K * 5, 2)
        self.head_a = mlp(tb, d, 3 * R_out * K, 2)
        self.head_Q = mlp(d, d, 3 * RHO * K, 1)
        self.head_P = mlp(d, d, 3 * K * RHO, 1)
        self.node_modes = nn.Parameter(torch.randn(R_out, self.per) * .1)
        self.log_scale = nn.Parameter(torch.zeros(()))                  # output scale (set from data before training)
        self.register_buffer("scale_ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("moment_basis", bin_moment_basis(spatial_nodes, angular_nodes, "cpu"))
        with torch.no_grad():
            for head, bias in ((self.head_c, -2.), (self.head_a, -2.), (self.head_Q, -4.), (self.head_P, -4.)):
                head[-1].bias.fill_(bias)

    # ------------------------------------------------------------------ factors (source independent)
    def tokens(self, geo):
        t = self.inp(geo.x)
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

    def sender_latent(self, t, geo, moments):
        """moments [P, NB, 5, 3] -> u [P, 3, K]."""
        c = Fn.softplus(self.head_c(self._tb(t, geo))).view(geo.P, geo.NB, 3, self.K, 5)
        return torch.einsum("pbckr,pbrc->pck", c, moments)

    def receiver_latent(self, t, u):
        """u [P, 3, K] -> z [P, 3, K] through the common Global latent."""
        P = t.shape[0]
        Q = Fn.softplus(self.head_Q(t)).view(P, 3, self.RHO, self.K)
        Pm = Fn.softplus(self.head_P(t)).view(P, 3, self.K, self.RHO)
        g = torch.einsum("pcrk,pck->cr", Q, u)
        return torch.einsum("pckr,cr->pck", Pm, g)

    def decode(self, t, geo, z, patches, lattice=None):
        """Incident Global state of the given patches: [len(patches), NB, per, 3] (flux moments). lattice: the
        (spatial, angular) nodes of these patches' incident lattice when it is not the generator's own."""
        a = Fn.softplus(self.head_a(self._tb(t, geo, patches))).view(len(patches), geo.NB, 3, self.R_out, self.K)
        coef = torch.einsum("pbcrk,pck->pbcr", a, z[patches]) * torch.exp(self.log_scale)
        return torch.einsum("pbcr,rn->pbnc", coef, self.modes(lattice))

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

    def forward(self, geo, moments, patches):
        t = self.tokens(geo)
        z = self.receiver_latent(t, self.sender_latent(t, geo, moments))
        return self.decode(t, geo, z, patches)


def normalised_loss(pred, target, floor=0.05):
    """Eq. 20 on functional states [P, NB, per, 3]: squared error over d_(p, c), the target's mean over the patch's bins
    and nodes plus floor x the field mean (prior scalar ECRO recipe: 5 %)."""
    den = target.mean(dim=(1, 2), keepdim=True) + floor * target.mean(dim=(0, 1, 2), keepdim=True)
    return (((pred - target) / den.clamp_min(1e-30)) ** 2).mean()
