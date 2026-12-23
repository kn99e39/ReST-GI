"""WL139D candidate fix B: continuous within-address exit reconstruction for the address-level medium operator.

The WL139 MediumOperator (M0) writes each exit address of the medium boundary as address total x a learned
within-address profile (16 shared node modes mixed from the exit address features). That profile does not depend on
the neighbouring addresses, so the exit radiance steps at every patch, ring and sector boundary.

SmoothExitMedium keeps M0's address totals (same scattered kernel, same sampled ballistic term). It replaces the
learned profile by a reconstruction of the exit radiance from the neighbouring address averages:
- Gaussian partition-of-unity interpolation in world exit position (patch spacing) and world exit direction
  (bin spacing), evaluated at every lattice node;
- then rescaled per address, so each address total is exactly M0's.

General for any medium boundary on the carrier: the neighbours come from world positions and directions, not from
grid indices. Nothing is shape-specific.
"""
import math

import torch

DT = torch.float64


class SmoothExitMedium:
    def __init__(self, op, kp=9, sigma=0.6, chunk=8):
        car = op.car
        self.op, self.car, self.chunk = op, car, int(chunk)
        P = op.patches                                   # [Pm] sorted medium patches
        Pm, NB = len(P), car.NB
        dev = car.device
        self.sizes = (5, 5, 11, 11)
        ns, na = 5, 11
        half = lambda n: torch.full((n,), .5, dtype=DT, device=dev)
        # patch centres and bin-centre directions (world)
        q = torch.stack([half(Pm)] * 4, -1)
        Xp, _, _ = car.rays(P, torch.zeros_like(P), q)
        pb_p = P.repeat_interleave(NB)
        pb_b = torch.arange(NB, device=dev).repeat(Pm)
        _, _, Wb = car.rays(pb_p, pb_b, torch.stack([half(Pm * NB)] * 4, -1))
        Wb = Wb.view(Pm, NB, 3)
        # spatial node points [Pm, 25, 3]; angular node directions [Pm, NB, 121, 3]
        g = torch.linspace(0, 1, ns, dtype=DT, device=dev)
        uu, vv = torch.meshgrid(g, g, indexing="ij")
        uv = torch.stack([uu.reshape(-1), vv.reshape(-1)], -1)                       # [25, 2]
        qs = torch.cat([uv.repeat(Pm, 1), torch.full((Pm * ns * ns, 2), .5, dtype=DT, device=dev)], -1)
        Xs, _, _ = car.rays(P.repeat_interleave(ns * ns), torch.zeros(Pm * ns * ns, dtype=torch.long, device=dev), qs)
        Xs = Xs.view(Pm, ns * ns, 3)
        ga = torch.linspace(0, 1, na, dtype=DT, device=dev)
        zz, pp = torch.meshgrid(ga, ga, indexing="ij")
        za = torch.stack([zz.reshape(-1), pp.reshape(-1)], -1)                       # [121, 2]
        Wn = torch.empty(Pm, NB, na * na, 3, dtype=DT, device=dev)
        for p0 in range(0, Pm, 8):
            pc = P[p0:p0 + 8]
            n = len(pc)
            cp = pc.repeat_interleave(NB * na * na)
            cb = torch.arange(NB, device=dev).repeat_interleave(na * na).repeat(n)
            qa = torch.cat([torch.full((len(cp), 2), .5, dtype=DT, device=dev), za.repeat(n * NB, 1)], -1)
            _, _, w = car.rays(cp, cb, qa)
            Wn[p0:p0 + n] = w.view(n, NB, na * na, 3)
        # spacings: patch spacing = sqrt(mean patch area); bin spacing = sqrt(2 pi / NB) rad
        hx = sigma * float(car.patch_area[P].mean().sqrt())
        hw = sigma * math.sqrt(2 * math.pi / NB)
        d = torch.cdist(Xp, Xp)
        self.nbr = d.topk(min(kp, Pm), largest=False).indices                        # [Pm, kp] (includes itself)
        ds = ((Xs[:, :, None, :] - Xp[self.nbr][:, None, :, :]) ** 2).sum(-1)          # [Pm, 25, kp]
        self.ws = torch.exp(-ds / (2 * hx * hx)).to(torch.float32)
        self.Wn, self.Wb, self.hw = Wn.to(torch.float32), Wb.to(torch.float32), hw
        # measure per address and node volumes (lumped readout: node value / volume / measure = radiance)
        self.measure = (car.patch_area[P][:, None] * car.bin_projected[None, :]).to(torch.float32)   # [Pm, NB]
        axes = []
        for size in self.sizes:
            a = torch.full((size,), 1 / (size - 1), dtype=torch.float32, device=dev)
            a[0] *= .5
            a[-1] *= .5
            axes.append(a)
        vol = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).prod(-1)
        self.vol = vol.reshape(ns * ns, na * na)                                      # [25, 121]
        self.patches = P

    def profiles_from_totals(self, addr):
        """addr [Pm, NB, 3] address totals -> node values [Pm, NB, 25, 121, 3], each address summing to its total."""
        Pm, NB = addr.shape[:2]
        L = addr / self.measure[..., None].clamp_min(1e-30)                           # address-average radiance
        out = torch.empty(Pm, NB, 25, 121, 3, dtype=torch.float32, device=addr.device)
        for p0 in range(0, Pm, self.chunk):
            sl = slice(p0, p0 + self.chunk)
            nb = self.nbr[sl]                                                         # [c, kp]
            Wnb = self.Wb[nb]                                                         # [c, kp, NB', 3]
            cosang = torch.einsum("cbad,cjed->cbaje", self.Wn[sl], Wnb).clamp(-1, 1)  # [c, NB, 121, kp, NB']
            wa = torch.exp(-(2 * (1 - cosang)) / (2 * self.hw ** 2))
            T = torch.einsum("cbaje,cjek->cbajk", wa, L[nb])                          # [c, NB, 121, kp, 3]
            D = wa.sum(-1)                                                            # [c, NB, 121, kp]
            num = torch.einsum("csj,cbajk->cbsak", self.ws[sl], T)
            den = torch.einsum("csj,cbaj->cbsa", self.ws[sl], D)
            rad = num / den[..., None].clamp_min(1e-30)
            m = rad * self.vol[None, None, :, :, None]
            tot = m.sum((2, 3))
            out[sl] = m * (addr[sl] / tot.clamp_min(1e-30))[:, :, None, None, :]
            del cosang, wa, T, D, num, den, rad, m, tot
        return out

    def scattered(self, incident, out):
        op, car, NB = self.op, self.car, self.car.NB
        per_in = incident.lattice.per
        v = incident.values.view(car.NP, NB, per_in, 3)[op.patches].reshape(op.A, per_in, 3).to(torch.float32)
        m = torch.einsum("rn,anc->arc", op.basis, v)
        e0, ei = m[:, 0], m[:, 1:] - .5 * m[:, :1]
        addr = torch.einsum("abc,ac->bc", op.K0, e0) + torch.einsum("abci,aic->bc", op.KG, ei)   # [A, 3]
        o = self.profiles_from_totals(addr.view(len(op.patches), NB, 3))
        ov = out.values.view(car.NP, NB, -1, 3)
        ov[op.patches] += o.reshape(len(op.patches), NB, -1, 3).to(ov.dtype)
        return out

    def __call__(self, incident, out, *, adapter, launches, packets, seed):
        self.scattered(incident, out)
        self.op.ballistic(adapter, incident, out, launches=launches, packets=packets, seed=seed)
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Candidate fix C: consistent entry density.
#
# Every sampled medium operator (v2 atom operator, physical walks, ballistic term) draws its entry atoms with
# FunctionalField.draw: node probability proportional to the node moment, position from the node's hat restricted to
# the address. That is the lumped reconstruction sum_i (m_i / vol_i) phi_i. At an address edge it is biased by the
# first derivative (about -h f'/3 on each side), so the entry density steps at every patch and bin boundary.
#
# ConsistentEntryMedium draws instead from the reconstruction the consistent camera readout uses, the per-address L2
# projection sum_i c_i phi_i with c = M^-1 m (tensor-product inverse hat mass matrices). It can be negative, so the
# draw is signed: node probability proportional to |vol_i c_i| (RGB absolute sum), flux carries the sign. Unbiased for
# that reconstruction. Only the medium boundary rows of the incident state are transformed, in place, and restored
# after the call. General for any carrier and any incident lattice; nothing shape-specific.
def signed_draw(self, count, generator, cell_chunk=4096):
    from coflo.transport.field import _sample_hat
    values, per, nb = self.values, self.lattice.per, self.carrier.NB
    device = values.device
    cells = values.shape[0] // per
    v = values.view(cells, per, 3)
    cell_mass = torch.empty(cells, dtype=torch.float64, device=device)
    for c0 in range(0, cells, cell_chunk):
        cell_mass[c0:c0 + cell_chunk] = v[c0:c0 + cell_chunk].abs().sum(2).sum(1).to(torch.float64)
    total = cell_mass.sum()
    if count == 0 or float(total) <= 0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, torch.empty((0, 4), dtype=torch.float64, device=device), values.new_empty((0, 3))
    cdf = torch.cumsum(cell_mass, 0)
    cdf = cdf / cdf[-1]
    u = torch.rand(count, generator=generator, dtype=torch.float64, device=device)
    cell = torch.searchsorted(cdf, u).clamp(max=cells - 1)
    cell = torch.where(cell_mass[cell] > 0, cell, cell_mass.argmax())
    node = torch.empty(count, dtype=torch.long, device=device)
    flux = torch.empty(count, 3, dtype=torch.float64, device=device)
    order = torch.argsort(cell)
    uniq, counts = torch.unique_consecutive(cell[order], return_counts=True)
    ends = torch.cumsum(counts, 0)
    for u0 in range(0, len(uniq), cell_chunk):
        uc, cc = uniq[u0:u0 + cell_chunk], counts[u0:u0 + cell_chunk]
        d1 = int(ends[u0 + len(uc) - 1])
        d0 = d1 - int(cc.sum())
        local = v[uc].to(torch.float64)                                        # [m, per, 3]
        mass = local.abs().sum(2)                                              # [m, per]
        c = torch.cumsum(mass, 1)
        m = len(uc)
        rows = torch.arange(m, device=device)
        flat = (c / c[:, -1:] + rows[:, None]).reshape(-1)
        row = torch.repeat_interleave(rows, cc)
        r = torch.rand(len(row), generator=generator, dtype=torch.float64, device=device) + row
        k = (torch.searchsorted(flat, r).clamp(max=m * per - 1) - row * per).clamp(0, per - 1)
        k = torch.where(mass[row, k] > 0, k, mass.argmax(1)[row])
        sel = order[d0:d1]
        node[sel] = k
        flux[sel] = local[row, k] / mass[row, k][:, None] * (float(total) / count)
    lattice = self.lattice
    draws = torch.rand((count, 8), generator=generator, dtype=torch.float64, device=device)
    index, coordinates = node, []
    for axis, (size, stride) in enumerate(zip(lattice.sizes, lattice.stride, strict=True)):
        n = index // stride
        index = index % stride
        coordinates.append(_sample_hat(size, n, draws[:, 2 * axis], draws[:, 2 * axis + 1]))
    return cell // nb, cell % nb, torch.stack(coordinates, -1), flux.to(values.dtype)


class ConsistentEntryMedium:
    """Signed flux cannot enter the v2 address-product accumulator (it divides by the address total, which a signed
    sum can drive to zero). So the consistent coefficients are split into their positive and negative parts, each a
    valid non-negative incident state drawn with the production FunctionalField.draw (lumped weights vol * c+ and
    vol * c-, i.e. exactly the densities sum c+ phi and sum c- phi), and the exit is M(c+) - M(c-). The medium operator
    writes only medium-boundary rows of the outgoing state, so M(c-) is subtracted on those rows."""

    def __init__(self, op, car, patches, consistent_values):
        self.op, self.car, self.patches, self.cv = op, car, patches, consistent_values

    def __call__(self, incident, out, *, seed, **kw):
        car, NB, per = self.car, self.car.NB, incident.lattice.per
        rows = incident.values.view(car.NP, NB, per, 3)
        host = rows[self.patches].cpu()
        c = self.cv(rows[self.patches].reshape(-1, 3).clone(), incident.lattice.sizes).view(len(self.patches), NB, per, 3)
        neg = (-c).clamp_min(0)
        ov = out.values.view(car.NP, NB, out.lattice.per, 3)
        try:
            rows[self.patches] = c.clamp_min(0)
            del c
            self.op(incident, out, seed=seed, **kw)                     # out += M(c+)
            before = ov[self.patches].clone()
            rows[self.patches] = neg
            del neg
            self.op(incident, out, seed=int(seed) + 500009, **kw)       # out += M(c-)
            ov[self.patches] = 2 * before - ov[self.patches]             # -> before - M(c-)
            del before
        finally:
            rows[self.patches] = host.to(rows.device)
            del host
        return out


# ---------------------------------------------------------------------------------------------------------------------
# Candidate fix D: assembled (conforming) lumped readout.
#
# Each address carries its own hat lattice, so the edge nodes of an address are one-sided hats. The production lumped
# evaluator divides an edge moment by the one-sided node volume: biased by the first derivative (about -h f'/3 on each
# side), and independent of the neighbour, so the radiance steps at every patch and bin edge. The consistent readout
# (M^-1 per address) removes that bias for smooth fields but amplifies small errors of learned edge-node masses.
#
# The assembled readout treats the nodes that lie on a shared edge (same world point and same world direction on both
# sides) as one degree of freedom, as a conforming finite-element space does: their moments are summed and spread back
# in proportion to the node measures (patch area x bin projected solid angle), so the lumped evaluator returns
# (m_a + m_b) / (V_a + V_b) on both sides. The two one-sided hats form a full hat: second-order accurate, continuous by
# construction, total flux conserved, and no matrix inverse.
#
# Shared edges, from the carrier's own parameterisation (no scene knowledge):
# - spatial: neighbouring patches of one face grid (u wraps on a sphere face); never across faces, so creases between
#   faces stay discontinuous; the grid edges that collapse to a point (sphere poles) are left as they are;
# - angular: neighbouring bins of one address (sectors wrap in phi; ring edges weighted by the ring's projected solid
#   angle); the normal direction (a point) and the horizon are left as they are.
# Frames are a function of the surface point on these faces, so a shared edge has the same local direction on both
# sides.
def assemble_values(values, car, sizes, normal_pole=False):
    """In place on the moments of one field ([NP * NB * per, 3]). normal_pole (readout A2): the outer edge of the last
    ring (z = 1) is one direction, the surface normal, for every sector and every pp node of an address; those nodes
    are assembled into one degree of freedom too (measures: the pp node volumes)."""
    ns0, ns1, na0, na1 = sizes
    NB, NA = car.NB, na0 * na1
    v = values.view(car.NP, NB, ns0, ns1, NA, 3)
    for f, (_i, kind, _o, _eu, _ev, nu, nv) in enumerate(car._faces):
        b0 = car.face_base[f]
        Vf = v[b0:b0 + nu * nv].view(nv, nu, NB, ns0, ns1, NA, 3)     # equal patch areas within a face
        if nu > 1:
            left, right = Vf[:, :, :, ns0 - 1], Vf[:, :, :, 0]
            ia = torch.arange(nu if kind == "sphere" else nu - 1, device=values.device)
            ib = (ia + 1) % nu
            s = (left[:, ia] + right[:, ib]) * 0.5
            left[:, ia] = s
            right[:, ib] = s
            del s
        if nv > 1:
            top, bottom = Vf[:, :, :, :, ns1 - 1], Vf[:, :, :, :, 0]
            s = (top[:-1] + bottom[1:]) * 0.5
            top[:-1] = s
            bottom[1:] = s
            del s
    a = values.view(car.NP, car.nz, car.nphi, ns0 * ns1, na0, na1, 3)
    for p0 in range(0, car.NP, 256):
        blk = a[p0:p0 + 256]
        left, right = blk[..., na1 - 1, :], blk[..., 0, :]
        s = (left + right.roll(-1, dims=2)) * 0.5
        left.copy_(s)
        right.copy_(s.roll(1, dims=2))
        del s
        if car.nz > 1:
            top, bottom = blk[:, :, :, :, na0 - 1], blk[:, :, :, :, 0]
            om = torch.tensor([2 * r + 1 for r in range(car.nz)], dtype=values.dtype, device=values.device)
            w = (om[:-1] / (om[:-1] + om[1:])).view(1, -1, 1, 1, 1, 1)
            s = top[:, :-1] + bottom[:, 1:]
            top[:, :-1] = s * w
            bottom[:, 1:] = s * (1 - w)
            del s
        if normal_pole:
            pole = blk[:, car.nz - 1, :, :, na0 - 1, :]                 # [p, nphi, ns, na1, 3]
            vol = torch.ones(na1, dtype=values.dtype, device=values.device)
            vol[0] = vol[-1] = 0.5                                       # one-sided pp hats: half measure
            vol = vol.view(1, 1, 1, na1, 1)
            rho = pole.sum(dim=(1, 3), keepdim=True) / (vol.sum() * car.nphi)
            pole.copy_(rho * vol)
    return values
