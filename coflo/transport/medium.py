"""Entry-to-exit response of a homogeneous medium domain on its boundary addresses (WL139 decision 6, B2c).

The medium's intrinsic response M maps the incident state on the boundary addresses (patch, bin; 7 x 7 lattice) to
the outgoing state on the same boundary (5 x 11 lattice), one interaction per excursion (WL101 event counting):

  M = M_scat + M_ball

  M_ball  ballistic crossing: the incident state is sampled into entering rays, each ray crosses the domain to its
          exit (a physical ray query, explicit internal coupling) and keeps exp(-sigma_t L) of its flux; the exits are
          encoded at the exit addresses. This is the internal optical execution of the manuscript (Sec. 4.3, Eq. 23).
  M_scat  multiply scattered exits: a learned kernel on boundary address pairs, trained per asset on physical walks:
            out_addr[a', c] = sum_a K0[a, a', c] (e0[a, c] + sum_i g_i[a, a', c] (e_i[a, c] - e0[a, c] / 2))
          e0 / e_i: flux and first within-address moments (u, v, zz, pp) of the incident state at address a; g_i in
          (-1/2, 1/2) keeps the kernel non-negative over the address. The outgoing within-address distribution at a'
          is a mixture of shared node modes with weights of the exit address: out[a', node, c] = P[a', node, c]
          out_addr[a', c].
          K0[a, a', c] = alpha[a, c] p[a, a', c]: the scattered albedo of the entry address times its exit
          distribution over all boundary addresses (a softmax over a' of pair logits).
          alpha, p, g and P come from networks of object-local address features (positions, normals and bin
          directions in the asset frame), so the operator is attached to the asset and follows it under rigid edits.

Restricted geometry qualification: a kernel is trained for one asset and is valid for that asset only.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..physical.interop import index_torch, release_device_memory, to_dr3, to_torch3
from ..physical.tracing import EPS
from .field import area_uniform
from .generator import bin_moment_basis
from .operator import bin_directions

DT = torch.float64


def _mlp(i, h, o, layers=3):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


def boundary_addresses(carrier, spec_index, to_object):
    """Object-local address features of the medium boundary: patches [P_m], features [P_m * NB, 9] (centre, normal,
    bin centre direction, all in the asset frame). to_object: 4 x 4 world -> asset matrix (numpy or torch)."""
    dev = carrier.device
    patches = torch.nonzero(carrier.patch_surface == spec_index)[:, 0]
    P, NB = len(patches), carrier.NB
    q = torch.full((P, 4), .5, dtype=DT, device=dev)
    point, _, _ = carrier.rays(patches, torch.zeros_like(patches), q)
    _, _, _, t, b, n = carrier.locate(carrier.patch_surface[patches], point)
    M = torch.as_tensor(to_object, dtype=DT, device=dev)
    R, T = M[:3, :3], M[:3, 3]
    x = point @ R.T + T
    nrm = Fn.normalize(n @ R.T, dim=-1)
    bins = torch.arange(NB, device=dev)
    half = torch.full((NB,), .5, dtype=DT, device=dev)
    local = bin_directions(carrier.nz, carrier.nphi, bins, half, half)
    w = t[:, None] * local[None, :, 0:1] + b[:, None] * local[None, :, 1:2] + n[:, None] * local[None, :, 2:3]
    w = Fn.normalize(w @ R.T, dim=-1)
    feats = torch.cat([x[:, None].expand(P, NB, 3), nrm[:, None].expand(P, NB, 3), w], -1).reshape(P * NB, 9)
    return patches, feats.to(torch.float32)


class ScatterKernel(nn.Module):
    """Learned multiply scattered entry-to-exit kernel of one medium asset on its boundary addresses."""

    def __init__(self, hidden=128, modes=16, per_out=5 * 5 * 11 * 11):
        super().__init__()
        self.config = dict(hidden=hidden, modes=modes, per_out=per_out)
        self.pair = _mlp(9 + 9 + 4, hidden, 3 * 5)                  # exit logits (3), g raw (3 x 4)
        self.entry = _mlp(9, hidden, 3, 2)                          # scattered albedo (3)
        self.exit = _mlp(9, hidden, 3 * modes, 2)
        self.node_modes = nn.Parameter(torch.randn(modes, per_out) * .1)
        with torch.no_grad():
            self.pair[-1].weight[:3].zero_()
            self.pair[-1].bias[:3].zero_()

    def pair_features(self, fa, fb):
        d = fb[:, :3] - fa[:, :3]
        dist = d.norm(dim=-1, keepdim=True)
        cos_n = (fa[:, 3:6] * fb[:, 3:6]).sum(-1, keepdim=True)
        cos_w = (fa[:, 6:9] * fb[:, 6:9]).sum(-1, keepdim=True)
        along = (fa[:, 6:9] * d).sum(-1, keepdim=True)
        return torch.cat([fa, fb, dist, cos_n, cos_w, along], -1)

    def albedo(self, fa):
        return Fn.softplus(self.entry(fa))

    def rows(self, fa, fb):
        """Entry addresses fa [n, 9] against all exit addresses fb [A, 9]: K0 [n, A, 3] (> 0, rows summing to the
        scattered albedo), log exit distribution [n, A, 3] and g [n, A, 3, 4] in (-1/2, 1/2)."""
        n, A = len(fa), len(fb)
        y = self.pair(self.pair_features(fa[:, None].expand(n, A, 9).reshape(-1, 9),
                                         fb[None].expand(n, A, 9).reshape(-1, 9))).view(n, A, 15)
        logp = torch.log_softmax(y[..., :3], dim=1)
        K0 = self.albedo(fa)[:, None] * logp.exp()
        return K0, logp, .5 * torch.tanh(y[..., 3:].reshape(n, A, 3, 4))

    def profiles(self, fb):
        """Exit within-address distributions [n, 3, per_out], each summing to 1."""
        w = Fn.softplus(self.exit(fb)).view(-1, 3, self.config["modes"])
        B = Fn.softplus(self.node_modes)
        B = B / B.sum(1, keepdim=True)
        p = torch.einsum("ncm,mk->nck", w, B)
        return p / p.sum(-1, keepdim=True).clamp_min(1e-30)


ADD_CHUNK = 1 << 20     # packets per lattice deposit in the sampled ballistic term


class MediumOperator:
    """M = M_scat + M_ball for one medium asset in its current pose (callable as the medium term of apply_response)."""

    def __init__(self, carrier, spec_index, kernel, to_object, sigma_t, chunk=512):
        self.car, self.spec, self.sigma = carrier, spec_index, float(sigma_t)
        self.patches, feats = boundary_addresses(carrier, spec_index, to_object)
        A = len(feats)
        self.A = A
        dev = carrier.device
        K0 = torch.empty(A, A, 3, dtype=torch.float32, device=dev)
        G = torch.empty(A, A, 3, 4, dtype=torch.float32, device=dev)
        with torch.no_grad():
            for a0 in range(0, A, chunk):
                fa = feats[a0:a0 + chunk]
                n = len(fa)
                k, _, g = kernel.rows(fa, feats)
                K0[a0:a0 + n], G[a0:a0 + n] = k, g
            self.profile = torch.cat([kernel.profiles(feats[b0:b0 + chunk]) for b0 in range(0, A, chunk)])   # [A, 3, per]
        self.K0, self.KG = K0, K0[..., None] * G                     # [A, A, 3], [A, A, 3, 4]
        self.basis = bin_moment_basis(7, 7, dev)

    def scattered(self, incident, out):
        """out += M_scat[incident] (deterministic)."""
        car, NB = self.car, self.car.NB
        view, local, lattice = incident.rows(self.patches)
        v = view[local].reshape(self.A, lattice.per, 3).to(torch.float32)
        m = torch.einsum("rn,anc->arc", self.basis, v)                 # [A, 5, 3]
        e0, ei = m[:, 0], m[:, 1:] - .5 * m[:, :1]
        addr = torch.einsum("abc,ac->bc", self.K0, e0) + torch.einsum("abci,aic->bc", self.KG, ei)
        o = (self.profile * addr[:, :, None]).permute(0, 2, 1)       # [A, per_out, 3]
        ov, rows, _ = out.rows(self.patches)
        ov[rows] += o.reshape(len(self.patches), NB, -1, 3).to(ov.dtype)
        return out

    def ballistic(self, adapter, incident, out, *, launches, packets, seed):
        """out += M_ball[incident], sampled: entering rays from the incident state on the boundary, crossing to the exit
        (ray query against the scene from inside the domain), flux x exp(-sigma_t L)."""
        car = self.car
        # the boundary rows alone (a full-size masked copy of the incident state would hold GBs); drawn compact cells
        # map back through self.patches
        local = incident.compact(self.patches)
        gen = torch.Generator(device=car.device).manual_seed(int(seed))
        import mitsuba as mi
        for _ in range(launches):
            patch, bins, q, flux = local.draw(packets, gen)
            if len(patch) == 0:
                break
            patch = self.patches[patch]
            point, _, w = car.rays(patch, bins, q)
            d = -w
            ray = mi.Ray3f(to_dr3(point + d * EPS, mi.Point3f), to_dr3(d))
            si = adapter.scene.ray_intersect(ray)
            index = index_torch(adapter.shape_index(si))
            hit = si.is_valid().torch().bool() & (index == self.spec)
            L = si.t.torch().to(DT) + EPS
            p_exit = to_torch3(si.p)
            atten = torch.exp(-self.sigma * L)[:, None]
            sel = torch.nonzero(hit)[:, 0]
            if len(sel) == 0:
                continue
            # deposit in chunks: the lattice stencil of a whole launch would hold several GB of temporaries
            for c0 in range(0, len(sel), ADD_CHUNK):
                sc = sel[c0:c0 + ADD_CHUNK]
                surface = torch.full((len(sc),), self.spec, dtype=torch.long, device=car.device)
                pa, ba, qa, _ = car.address(surface, p_exit[sc], d[sc])
                out.add(pa, ba, qa, (flux[sc].to(DT) * atten[sc]) / launches)
                del surface, pa, ba, qa
            del patch, bins, q, flux, point, w, d, ray, si, index, hit, L, p_exit, atten, sel
        del local
        return out

    def __call__(self, incident, out, *, adapter, launches, packets, seed):
        self.scattered(incident, out)
        self.ballistic(adapter, incident, out, launches=launches, packets=packets, seed=seed)
        return out


def ballistic_matrix(adapter, op, per_address, seed):
    """Address-level expected ballistic crossing [A, A] (fraction of a uniform unit entry at address a that leaves
    unscattered through address a'), estimated with fixed rays. Used only by the differentiable training path; the
    production operator samples the crossing at full lattice resolution."""
    import mitsuba as mi
    car, NB = op.car, op.car.NB
    dev = car.device
    addresses = (op.patches[:, None] * NB + torch.arange(NB, device=dev)[None]).reshape(-1)
    index_of = torch.full((car.NP * NB,), -1, dtype=torch.long, device=dev)
    index_of[addresses] = torch.arange(op.A, device=dev)
    Bm = torch.zeros(op.A * op.A, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    for a0 in range(0, op.A, 512):
        rows = torch.arange(a0, min(a0 + 512, op.A), device=dev)
        cell = addresses[rows].repeat_interleave(per_address)
        row = rows.repeat_interleave(per_address)
        q = area_uniform(car, cell // NB, torch.rand((len(cell), 4), generator=gen, dtype=DT, device=dev))
        point, _, w = car.rays(cell // NB, cell % NB, q)
        d = -w
        si = adapter.scene.ray_intersect(mi.Ray3f(to_dr3(point + d * EPS, mi.Point3f), to_dr3(d)))
        index = index_torch(adapter.shape_index(si))
        hit = si.is_valid().torch().bool() & (index == op.spec)
        sel = torch.nonzero(hit)[:, 0]
        surface = torch.full((len(sel),), op.spec, dtype=torch.long, device=dev)
        pa, ba, _, _ = car.address(surface, to_torch3(si.p)[sel], d[sel])
        out = index_of[pa * NB + ba]
        good = out >= 0
        L = si.t.torch().to(DT)[sel][good] + EPS
        Bm.index_add_(0, row[sel][good] * op.A + out[good], (torch.exp(-op.sigma * L) / per_address).to(torch.float32))
    return Bm.view(op.A, op.A)


def scattered_rows(op, Bm, incident_rows):
    """Differentiable address-level M on the medium boundary for training: incident_rows [P_m, NB, per_in, 3] (incident
    state of all medium patches, in op.patches order) -> outgoing [P_m, NB, per_out, 3]. Uses the scatter kernel at
    address level with entry moments and the expected ballistic matrix Bm with the exit profile of the kernel."""
    A = op.A
    v = incident_rows.reshape(A, -1, 3)
    m = torch.einsum("rn,anc->arc", op.basis, v)
    e0, ei = m[:, 0], m[:, 1:] - .5 * m[:, :1]
    addr = torch.einsum("abc,ac->bc", op.K0, e0) + torch.einsum("abci,aic->bc", op.KG, ei) + Bm.T @ e0
    o = (op.profile * addr[:, :, None]).permute(0, 2, 1)
    return o.reshape(len(op.patches), op.car.NB, -1, 3)


# ------------------------------------------------------------------------------------------------ atom-level M_scat
# WL139A design decision 2. The address-level kernel above reads the incident state through the address flux and four
# first moments; the medium response at the boundary depends on the joint within-address distribution (entry position
# and in-bin direction, and their correlation), so M_scat is evaluated per atom drawn from the incident state at full
# lattice resolution, like M_ball, and both use the same atoms.

def boundary_patch_table(carrier, spec_index, to_object):
    """Object-local frames of the medium's boundary patches at their centres: patches [P_m], table [P_m, 12]
    (centre, tangent, bitangent, normal; asset frame)."""
    dev = carrier.device
    patches = torch.nonzero(carrier.patch_surface == spec_index)[:, 0]
    q = torch.full((len(patches), 4), .5, dtype=DT, device=dev)
    point, _, _ = carrier.rays(patches, torch.zeros_like(patches), q)
    _, _, _, t, b, n = carrier.locate(carrier.patch_surface[patches], point)
    M = torch.as_tensor(to_object, dtype=DT, device=dev)
    R, T = M[:3, :3], M[:3, 3]
    return patches, torch.cat([point @ R.T + T, t @ R.T, b @ R.T, n @ R.T], -1).to(torch.float32)


def atom_features(point, normal, w, to_object):
    """Atoms (world point, world normal, direction away from the surface) -> asset-frame features [n, 9]."""
    M = torch.as_tensor(to_object, dtype=point.dtype, device=point.device)
    R, T = M[:3, :3], M[:3, 3]
    return torch.cat([point @ R.T + T, normal @ R.T, w @ R.T], -1).to(torch.float32)


class AtomScatterKernel(nn.Module):
    """Learned multiply scattered response of one medium asset per entry atom (continuous entry point, normal and
    direction in the asset frame): scattered albedo, exit patch, exit bin given the patch, and exit spatial (5 x 5) and
    angular (11 x 11) node distributions given the exit address (product within the address). Pair features are
    expressed in the exit patch's frame, so the operator is attached to the asset and follows it under rigid edits."""

    PAIR = 16

    def __init__(self, nb=64, hidden=128, patch_hidden=64, node_hidden=None, node_layers=2, fourier=0, scale=1.0,
                 angular_given_spatial=False, spatial_fine=0):
        """fourier > 0 adds sin / cos features of the atom's position in the exit patch frame at frequencies
        2^k / scale, k < fourier (scale: a length of the asset, e.g. its patch size), to the bin and node heads.
        angular_given_spatial: True conditions the exit angular node distribution on the exit spatial position in
        the patch (autoregressive within the address), instead of a product with the spatial distribution per atom;
        "exit" conditions it on the exit address and the exit spatial position only (no atom features); "exit_pair"
        conditions it on the same exit features plus the atom's pair features (entry relative to the exit patch). The
        carrier's frame turns across a curved patch, so one atom's exit direction coordinates depend on where it
        leaves; a per-atom product mixed over atoms builds a within-address correlation the physical response does
        not have (WL139A Stage 2 diagnosis).
        spatial_fine = F > 0 (with angular_given_spatial): the exit position in the patch is a categorical over F x F
        cells, uniform within a cell, so the angular head is conditioned at application on continuous exit positions
        distributed as in training; the sampled position deposits on the 5 x 5 spatial nodes by its hat weights."""
        super().__init__()
        node_hidden = node_hidden or hidden
        self.config = dict(nb=nb, hidden=hidden, patch_hidden=patch_hidden, node_hidden=node_hidden,
                           node_layers=node_layers, fourier=fourier, scale=scale,
                           angular_given_spatial=angular_given_spatial, spatial_fine=spatial_fine)
        extra = 6 * fourier
        self.entry = _mlp(9, hidden, 3, 2)                                  # scattered albedo (3)
        self.patch = _mlp(self.PAIR, patch_hidden, 3, 2)                    # exit patch logit (3)
        self.bin = _mlp(self.PAIR + extra, node_hidden, 3 * nb, node_layers)        # exit bin logits given the patch
        if angular_given_spatial:
            ns = spatial_fine * spatial_fine if spatial_fine else 25
            self.node = _mlp(self.PAIR + extra + 3, node_hidden, 3 * ns, node_layers)       # spatial | address
            n_in = {"exit": 12 + 3 + 2 + 16, "exit_pair": 12 + 3 + 2 + 16 + self.PAIR + extra}.get(
                angular_given_spatial, self.PAIR + extra + 5)
            self.ang = _mlp(n_in, node_hidden, 3 * 121, node_layers)                        # angular | address, uv
        else:
            self.node = _mlp(self.PAIR + extra + 3, node_hidden, 3 * (25 + 121), node_layers)   # exit nodes | address
        self.register_buffer("freq", (2. ** torch.arange(fourier, dtype=torch.float32)) * (math.pi / scale), persistent=False)
        with torch.no_grad():
            for head in (self.patch, self.bin, self.node) + ((self.ang,) if angular_given_spatial else ()):
                head[-1].weight.zero_()
                head[-1].bias.zero_()

    def _enc(self, pf):
        if len(self.freq) == 0:
            return pf
        x = pf[..., :3, None] * self.freq                                   # position in the exit patch frame
        return torch.cat([pf, torch.sin(x).flatten(-2), torch.cos(x).flatten(-2)], -1)

    @staticmethod
    def pair_features(fa, table):
        """Atoms fa [n, 9] against exit patches table [m, 12] (broadcast: n x m pairs or n == m rows) -> [.., 16]."""
        x, nrm, w = fa[..., 0:3], fa[..., 3:6], fa[..., 6:9]
        c, t, b, n = table[..., 0:3], table[..., 3:6], table[..., 6:9], table[..., 9:12]
        d = x - c
        loc = lambda v: torch.stack([(v * t).sum(-1), (v * b).sum(-1), (v * n).sum(-1)], -1)
        return torch.cat([loc(d), d.norm(dim=-1, keepdim=True), loc(w), loc(nrm), c, n], -1)

    def albedo(self, fa):
        return Fn.softplus(self.entry(fa))

    def patch_logp(self, fa, table):
        """[n, m, 3] log exit patch distribution of each atom over all m boundary patches."""
        # the first layer straight from the atoms: every pair feature but the distance is linear in the atom's
        # features with a matrix of the patch, so W pair_features(atom, patch) + b is one product per atom and patch
        # (the same numbers as self.patch(self.pair_features(...)), without the n x m x 16 features)
        c, frame = table[:, 0:3], table[:, 3:12].view(len(table), 3, 3)                  # rows t, b, n
        W, b = self.patch[0].weight, self.patch[0].bias
        local = lambda k: W[:, k:k + 3] @ frame                                          # [m, h, 3]
        G = torch.cat([local(0), local(7), local(4)], -1)                                # atom features: x, normal, w
        const = b + c @ W[:, 10:13].T + table[:, 9:12] @ W[:, 13:16].T - (local(0) @ c[:, :, None])[..., 0]
        h = (fa @ G.reshape(-1, 9).T).view(len(fa), len(table), -1) + const
        h = h + torch.cdist(fa[:, 0:3], c)[..., None] * W[:, 3]
        return torch.log_softmax(self.patch[1:](h), dim=1)

    def bin_logp(self, pf):
        """pf [n, 16] pair features of the exit patch -> [n, 3, nb] log exit bin distribution."""
        return torch.log_softmax(self.bin(self._enc(pf)).view(len(pf), 3, -1), dim=-1)

    def node_logp(self, pf, wb):
        """pf [n, 16], wb [n, 3] exit bin centre direction (exit patch frame) -> log spatial [n, 3, 25] and angular
        [n, 3, 121] node distributions (product form; angular_given_spatial=False)."""
        y = self.node(torch.cat([self._enc(pf), wb], -1)).view(len(pf), 3, 146)
        return torch.log_softmax(y[..., :25], -1), torch.log_softmax(y[..., 25:], -1)

    def spatial_logp(self, pf, wb):
        """angular_given_spatial: log spatial node distribution [n, 3, 25] (or, with spatial_fine F, cell distribution
        [n, 3, F * F], cell index iu * F + iv) given the exit address."""
        return torch.log_softmax(self.node(torch.cat([self._enc(pf), wb], -1)).view(len(pf), 3, -1), -1)

    def angular_logp(self, pf, wb, uv, tab=None):
        """angular_given_spatial: log angular node distribution [n, 3, 121] given the exit address (pair features pf,
        or for "exit" the exit patch's table row tab [n, 12]), its bin centre direction wb and the exit spatial
        position uv [n, 2] in the patch."""
        mode = self.config.get("angular_given_spatial")
        if mode in ("exit", "exit_pair"):
            f = uv[..., None] * (math.pi * 2. ** torch.arange(4, device=uv.device, dtype=uv.dtype))
            x = [tab, wb, uv, torch.sin(f).flatten(-2), torch.cos(f).flatten(-2)]
            if mode == "exit_pair":
                x.append(self._enc(pf))
            y = self.ang(torch.cat(x, -1))
            return torch.log_softmax(y.view(len(uv), 3, 121), -1)
        y = self.ang(torch.cat([self._enc(pf), wb, uv], -1)).view(len(pf), 3, 121)
        return torch.log_softmax(y, -1)


def hat2(uv, n):
    """Bilinear hat stencil of points uv [m, 2] in [0, 1]^2 on an n x n node grid: (node indices [m, 4], weights)."""
    x = uv.clamp(0, 1) * (n - 1)
    lo = torch.minimum(x.floor().long(), torch.full_like(x, n - 2, dtype=torch.long))
    f = x - lo
    idx, wts = [], []
    for du in (0, 1):
        for dv in (0, 1):
            idx.append((lo[:, 0] + du) * n + lo[:, 1] + dv)
            wts.append((f[:, 0] if du else 1 - f[:, 0]) * (f[:, 1] if dv else 1 - f[:, 1]))
    return torch.stack(idx, 1), torch.stack(wts, 1)


def _tent(node, intervals, gen):
    """Positions in [0, 1] drawn from the 1D hat functions of nodes [n, d] on a grid of `intervals` intervals
    (half hats at the ends)."""
    u = torch.rand(node.shape + (2,), generator=gen, device=node.device).sum(-1) - 1.          # triangular on (-1, 1)
    c = node.float() / intervals
    x = c + u / intervals
    x = torch.where(node == 0, u.abs() / intervals, x)
    x = torch.where(node == intervals, 1. - u.abs() / intervals, x)
    return x


class AtomMediumOperator:
    """M = M_scat + M_ball for one medium asset in its current pose, with the atom-level learned M_scat (WL139A design
    decision 2). Both terms are sampled from the same atoms of the incident state (callable as the medium term of
    apply_response). Deposits go to the outgoing nodes directly (lattice coefficients, no extra stencil)."""

    # the terms that are delta events: a ray crosses the domain without scattering and keeps its direction. A reader
    # that continues delta events itself (the first-hit camera, medium_through) takes only the other terms from the
    # state on this boundary (response_options)
    continued = ("ballistic",)

    def __init__(self, carrier, spec_index, kernel, to_object, sigma_t, chunk=65536, address_product=False,
                 expected_exit=False, exit_samples=1, half=False):
        """address_product (product-form kernels only): instead of one sampled exit node per atom, each atom adds its
        weight and its expected exit spatial and angular distributions to its sampled exit address; after all launches
        each address deposits totals x spatial marginal x angular marginal, all mixed over the atoms (the per-address
        product form; a per-atom product mixed over atoms builds a within-address correlation the physical response
        does not have, WL139A Stage 2).
        expected_exit (with address_product): the total of an exit address is no longer the sum of the atoms that
        happened to sample it. Every atom adds its whole exit-patch distribution to the patch totals (the kernel
        gives it for all patches at once), and its whole bin distribution to the bin shares of its sampled patch;
        an address deposits patch total x bin share x spatial marginal x angular marginal. The expectation over the
        exit patch is exact and the one over the bin is taken per atom, so the count of atoms per exit address no
        longer shows as noise between neighbouring addresses (at 2^20 atoms about 230 per address on the WL101
        sphere). The bin share is a ratio of two sums over the same atoms: consistent, not unbiased at small counts.
        Bins of a patch that no atom sampled have no node distributions; their share goes to the patch's other bins.
        exit_samples (with address_product): exit patches drawn per atom. The kernel's exit-patch head is evaluated
        for all patches of every atom and is most of an atom's cost; the bin and node heads run once per drawn exit
        patch, so several exits per atom lower the noise of the node distributions inside the addresses at a small
        cost (each exit carries 1 / exit_samples of the atom's weight).
        half (with address_product, on a CUDA device): the kernel's exit heads run in float16 (their logits; the
        distributions are normalised in float32, so every atom still deposits its whole scattered albedo)."""
        self.half = bool(half) and bool(address_product) and torch.device(carrier.device).type == "cuda"
        self.address_product = bool(address_product)
        self.expected_exit = bool(expected_exit) and self.address_product
        self.exit_samples = max(1, int(exit_samples)) if self.address_product else 1
        self.car, self.spec = carrier, spec_index
        # one extinction, or one per channel (a tensor that broadcasts against path lengths [n, 1])
        self.sigma = (torch.as_tensor(sigma_t, dtype=DT, device=carrier.device) if isinstance(sigma_t, (list, tuple))
                      else float(sigma_t))
        self.kernel, self.to_object, self.chunk = kernel.eval(), to_object, int(chunk)
        self.patches, self.table = boundary_patch_table(carrier, spec_index, to_object)
        self.A = len(self.patches) * carrier.NB
        nb = torch.arange(carrier.NB, device=carrier.device)
        half = torch.full((carrier.NB,), .5, dtype=DT, device=carrier.device)
        self.bin_dir = bin_directions(carrier.nz, carrier.nphi, nb, half, half).to(torch.float32)   # [NB, 3] local

    def _ballistic(self, adapter, patch, bins, q, flux, point, w, out, launches):
        import mitsuba as mi
        car = self.car
        d = -w
        step = (getattr(adapter, "medium", None) or {}).get("offset", EPS)
        si = adapter.scene.ray_intersect(mi.Ray3f(to_dr3(point + d * step, mi.Point3f), to_dr3(d)))
        index = index_torch(adapter.shape_index(si))
        hit = si.is_valid().torch().bool() & (index == self.spec)
        prim = index_torch(si.prim_index) if self.car.specs[self.spec].kind == "mesh" else None
        L = si.t.torch().to(DT) + step
        p_exit = to_torch3(si.p)
        atten = torch.exp(-self.sigma * L[:, None])
        sel = torch.nonzero(hit)[:, 0]
        for c0 in range(0, len(sel), ADD_CHUNK):
            sc = sel[c0:c0 + ADD_CHUNK]
            surface = torch.full((len(sc),), self.spec, dtype=torch.long, device=car.device)
            pa, ba, qa, _ = car.address(surface, p_exit[sc], d[sc], None if prim is None else prim[sc])
            out.add(pa, ba, qa, (flux[sc].to(DT) * atten[sc]) / launches)

    @torch.no_grad()
    def _scattered(self, fa, flux, out, launches, gen, acc=None):
        """Sample one exit node per atom from the channel-mean distribution; per-channel weights p_c / p_mean. With
        acc (see address_product) the exit address is sampled and the node distributions are accumulated."""
        car, k, NB = self.car, self.kernel, self.car.NB
        view, rows, lattice = out.rows(self.patches)
        per, ov = lattice.per, view.reshape(-1, 3)
        for c0 in range(0, len(fa), self.chunk):
            f = fa[c0:c0 + self.chunk]
            n = len(f)
            wgt = flux[c0:c0 + self.chunk].to(torch.float32) * k.albedo(f) / launches          # [n, 3]
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.half and acc is not None):
                lp = k.patch_logp(f, self.table)                                               # [n, m, 3]
            lp = lp.float()
            p = lp.exp()
            if acc is not None and "P" in acc:
                acc["P"] += (p * wgt[:, None, :]).sum(0)                                       # float32 sum of one chunk
            pbar = p.mean(-1)
            pick = lambda logp, pb, idx: (logp.gather(-1, idx[:, None, None].expand(n, 3, 1))[..., 0].exp()
                                          / pb.gather(-1, idx[:, None])[..., 0:1].clamp_min(1e-30))
            F = k.config.get("spatial_fine", 0)
            if acc is not None and not F and not k.config.get("angular_given_spatial"):
                K = acc["K"]                                                                   # exits per atom
                jj = torch.multinomial(pbar, K, replacement=True, generator=gen)               # [n, K]
                ratio = p.gather(1, jj[:, :, None].expand(n, K, 3)) / pbar.gather(1, jj)[..., None].clamp_min(1e-30)
                wgt, jj = (wgt[:, None, :] * ratio / K).reshape(-1, 3), jj.reshape(-1)
                del lp, p, pbar, ratio
                rows_ = 4 * self.chunk                                                         # the heads, per exit
                for r0 in range(0, n * K, rows_):
                    r = torch.arange(r0, min(r0 + rows_, n * K), device=f.device)
                    self._accumulate(f[r // K], jj[r], wgt[r], acc, gen)
                del f, jj, wgt
                continue
            j = torch.multinomial(pbar, 1, generator=gen)[:, 0]
            wgt = wgt * pick(lp.permute(0, 2, 1), pbar, j)
            tab = self.table[j]
            pf = k.pair_features(f, tab)
            lb = k.bin_logp(pf)                                                                # [n, 3, NB]
            bbar = lb.exp().mean(1)
            bsel = torch.multinomial(bbar, 1, generator=gen)[:, 0]
            wgt = wgt * pick(lb, bbar, bsel)
            wb = self.bin_dir[bsel]
            if F:
                ls = k.spatial_logp(pf, wb)                                                    # [n, 3, F * F]
                sbar = ls.exp().mean(1)
                t = torch.multinomial(sbar, 1, generator=gen)[:, 0]
                uv = (torch.stack([t // F, t % F], -1).float()
                      + torch.rand((n, 2), generator=gen, device=t.device)) / F
                la = k.angular_logp(pf, wb, uv, tab)
            elif k.config.get("angular_given_spatial"):
                ls = k.spatial_logp(pf, wb)
                sbar = ls.exp().mean(1)
                t = torch.multinomial(sbar, 1, generator=gen)[:, 0]
                # the deposit stays at node t (its lattice coefficient); the angular head is conditioned on an exit
                # position drawn from node t's hat (the exits a node coefficient stands for, under a locally flat
                # density), matching the continuous exit positions it is trained on
                uv = _tent(torch.stack([t // 5, t % 5], -1), 4, gen)
                la = k.angular_logp(pf, wb, uv, tab)
            else:
                ls, la = k.node_logp(pf, wb)
                sbar = ls.exp().mean(1)
                t = torch.multinomial(sbar, 1, generator=gen)[:, 0]
            abar = la.exp().mean(1)
            u = torch.multinomial(abar, 1, generator=gen)[:, 0]
            wgt = wgt * pick(ls, sbar, t) * pick(la, abar, u)
            cell = rows[j] * NB + bsel
            if F:
                si, sw = hat2(uv, 5)                                                           # [n, 4]
                ov.index_add_(0, ((cell * per + u)[:, None] + si * 121).reshape(-1),
                              (wgt[:, None] * sw[..., None]).reshape(-1, 3).to(ov.dtype))
            else:
                ov.index_add_(0, cell * per + t * 121 + u, wgt.to(ov.dtype))
            del f, lp, pbar, j, tab, pf, lb, bbar, bsel, wb, ls, la, sbar, abar, t, u, cell, wgt

    def _accumulate(self, f, j, wgt, acc, gen):
        """The bin and node heads of atoms f that leave through patches j with weights wgt [n, 3]: sample the exit
        bin, add the weight and the expected spatial and angular node distributions to the exit address."""
        k, NB, n = self.kernel, self.car.NB, len(f)
        pf = k.pair_features(f, self.table[j])
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            pb = k.bin_logp(pf)
        pb = pb.float().exp()                                                                  # [n, 3, NB]
        # each call adds into float32 buffers of its own and those go to the float64 accumulators: a float32 slot that
        # has taken millions of terms drops the small ones (bin shares off by 8 % at 2^29 exits, 2026-12-25)
        part = lambda key: torch.zeros(acc[key].shape, dtype=torch.float32, device=acc[key].device)
        if "B" in acc:
            acc["B"] += part("B").index_add_(0, j, pb.permute(0, 2, 1) * wgt[:, None, :])
        bbar = pb.mean(1)
        bsel = torch.multinomial(bbar, 1, generator=gen)[:, 0]
        wgt = wgt * (pb.gather(-1, bsel[:, None, None].expand(n, 3, 1))[..., 0]
                     / bbar.gather(-1, bsel[:, None]).clamp_min(1e-30))
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            ls, la = k.node_logp(pf, self.bin_dir[bsel])
        ls, la = ls.float(), la.float()
        a = j * NB + bsel                                                                      # local exit address
        acc["T"] += part("T").index_add_(0, a, wgt)
        acc["S"] += part("S").index_add_(0, a, wgt[..., None] * ls.exp())
        acc["A"] += part("A").index_add_(0, a, wgt[..., None] * la.exp())

    def response_options(self, seen=True, part=None):
        """Call options of one application inside a composition (coflo.transport.compose).
        seen=False: the outgoing state is only carried on by the coupling, never read at a point; the exits of an
        address are then summed by its receivers and one exit per atom is enough.
        part: "read", the terms a reader that continues delta events takes from the state; "continued", the terms
        that reader continues itself (they still belong to the state that is coupled); None, all terms. The two
        parts of one seed are drawn from the same atoms and add up to the whole application."""
        terms = ("scattered", "ballistic")
        if part is not None:
            terms = tuple(t for t in terms if (t in self.continued) == (part == "continued"))
        return dict(terms=terms, exits=None if seen else 1)

    def __call__(self, incident, out, *, adapter, launches, packets, seed, terms=("scattered", "ballistic"), exits=None):
        """exits: exit patches per atom of this application (default: exit_samples)."""
        assert out.rows(self.patches)[2].sizes == (5, 5, 11, 11)
        car = self.car
        local = incident.compact(self.patches)
        gen = torch.Generator(device=car.device).manual_seed(int(seed))
        gen_s = torch.Generator(device=car.device).manual_seed(int(seed) * 7919 + 17)
        acc = self.new_accumulator() if self.address_product and "scattered" in terms else None
        if acc is not None and exits is not None:
            acc["K"] = max(1, int(exits))
        for _ in range(launches):
            patch, bins, q, flux = local.draw(packets, gen, stratified=self.expected_exit and not local.streamed)
            if len(patch) == 0:
                break
            patch = self.patches[patch]
            point, nrm, w = car.rays(patch, bins, q)
            if "ballistic" in terms:
                self._ballistic(adapter, patch, bins, q, flux, point, w, out, launches)
            if "scattered" in terms:
                self._scattered(atom_features(point, nrm, w, self.to_object), flux, out, launches, gen_s, acc)
            del patch, bins, q, flux, point, nrm, w
        del local
        if acc is not None:
            self.flush(acc, out)
        # the walks leave their ray buffers in Dr.Jit's malloc cache, which torch cannot reuse; without this the next
        # torch stage of a 16 GB build can fail with a CUDA runtime out-of-memory (local 5080, sss draft, 2026-12-23)
        release_device_memory()
        return out

    def new_accumulator(self):
        assert "angular_given_spatial" not in self.kernel.config or not self.kernel.config["angular_given_spatial"]
        z = lambda *s: torch.zeros(s, dtype=torch.float64, device=self.car.device)
        acc = dict(T=z(self.A, 3), S=z(self.A, 3, 25), A=z(self.A, 3, 121))
        if self.expected_exit:
            acc.update(P=z(len(self.patches), 3), B=z(len(self.patches), self.car.NB, 3))
        acc["K"] = self.exit_samples                                                           # exits per atom
        return acc

    def flush(self, acc, out):
        """Deposit totals x spatial marginal x angular marginal per exit address: S[t] A[u] / T; with expected_exit
        the total is the patch total x the bin share in place of T."""
        view, rows, lattice = out.rows(self.patches)
        NB, per = self.car.NB, lattice.per
        cells = (rows[:, None] * NB + torch.arange(NB, device=self.car.device)).reshape(-1)
        ov = view.reshape(-1, per, 3)
        T = torch.where(acc["T"] > 0, acc["T"], torch.ones_like(acc["T"]))                     # no atom: S = A = 0
        scale = 1 / T                                                                          # total / T^2 per address
        if "P" in acc:
            share = acc["B"] * (acc["T"].view(-1, NB, 3) > 0)
            total = acc["P"][:, None, :] * share / share.sum(1, keepdim=True).clamp_min(1e-30)
            scale = total.reshape(-1, 3) / (T * T)
        for c0 in range(0, self.A, 512):
            sl = slice(c0, c0 + 512)
            v = acc["S"][sl, :, :, None] * acc["A"][sl, :, None, :] * scale[sl, :, None, None]
            ov.index_add_(0, cells[sl], v.permute(0, 2, 3, 1).reshape(-1, per, 3).to(ov.dtype))


def medium_operator(carrier, spec_index, kernel, to_object, sigma_t, **kw):
    """The canonical medium operator for a learned scatter kernel.

    A product-form atom kernel (AtomScatterKernel, WL139A v2) gives AtomMediumOperator with address-product
    accumulation (WL139D fix A): each atom samples its exit address and accumulates its spatial and angular exit
    distributions there, so the exit profile within an address follows the atoms that reach it. The address-level
    kernel of WL139 (MediumOperator) writes every exit address as a total times a profile mixed from the address's own
    features alone, independent of its neighbours; its within-address spatial profile steps at every patch boundary
    (WL139D attribution). It stays available for its own kernels.

    Defaults of the atom operator since WL146B (2026-12-25, the noise of one application at 2^20 atoms on the WL101
    sphere): expected_exit (address totals 7.2 % -> 0.6 %), exit_samples=16 where the result is read at a point and
    1 where it is only coupled on (node noise 9.8 % -> 2.5 %), and half (the exit heads in float16; patch totals
    differ by 0.1 %, an application with 16 exits takes 1.2 s in place of 1.9 s)."""
    if type(kernel).__name__ == "NodeScatterKernel":
        from .medium_nodes import NodeMediumOperator
        return NodeMediumOperator(carrier, spec_index, kernel, to_object, sigma_t, **kw)
    if type(kernel).__name__ == "AtomScatterKernel":
        kw.setdefault("address_product", True)
        kw.setdefault("expected_exit", True)
        kw.setdefault("exit_samples", 16)
        kw.setdefault("half", True)
        kw.setdefault("chunk", 16384)
        return AtomMediumOperator(carrier, spec_index, kernel, to_object, sigma_t, **kw)
    return MediumOperator(carrier, spec_index, kernel, to_object, sigma_t, **kw)
