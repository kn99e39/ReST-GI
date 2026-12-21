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

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from ..physical.interop import index_torch, to_dr3, to_torch3
from ..physical.tracing import EPS
from .field import FunctionalField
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
        per_in = incident.lattice.per
        v = incident.values.view(car.NP, NB, per_in, 3)[self.patches].reshape(self.A, per_in, 3).to(torch.float32)
        m = torch.einsum("rn,anc->arc", self.basis, v)                 # [A, 5, 3]
        e0, ei = m[:, 0], m[:, 1:] - .5 * m[:, :1]
        addr = torch.einsum("abc,ac->bc", self.K0, e0) + torch.einsum("abci,aic->bc", self.KG, ei)
        o = (self.profile * addr[:, :, None]).permute(0, 2, 1)       # [A, per_out, 3]
        ov = out.values.view(car.NP, NB, -1, 3)
        ov[self.patches] += o.reshape(len(self.patches), NB, -1, 3).to(ov.dtype)
        return out

    def ballistic(self, adapter, incident, out, *, launches, packets, seed):
        """out += M_ball[incident], sampled: entering rays from the incident state on the boundary, crossing to the exit
        (ray query against the scene from inside the domain), flux x exp(-sigma_t L)."""
        car, NB = self.car, self.car.NB
        per_in = incident.lattice.per
        # the boundary rows alone, compacted: a full-size masked copy of the incident state would hold GBs. The draw
        # is the same (zero-mass cells change neither the cumulative masses nor the random stream; self.patches is
        # sorted), so drawn compact cells map back through self.patches.
        local = FunctionalField.__new__(FunctionalField)
        local.carrier, local.lattice = car, incident.lattice
        local.values = incident.values.view(car.NP, NB, per_in, 3)[self.patches].reshape(-1, 3)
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
        q = torch.rand((len(cell), 4), generator=gen, dtype=DT, device=dev)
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
