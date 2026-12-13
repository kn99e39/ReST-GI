"""WL128 Stage B / C physical arms on the optical domain (all object-local; flight to the room through scene128.fly).

Functional states (bin-local multilinear lattices, ports128.Lattice; moments = hat-weighted flux, lumped-mass density):
  SRC (7, 3)  H2 / WL125B functional source encoding: 7 x 7 spatial x 3 x 3 within-bin angular hats per (patch, bin), exterior
              incident side (direction = towards where the light comes from, outward hemisphere)
  SRCF (7, 7) refined source encoding (capacity reference)
  OUT (3, 7)  H2 local441 outgoing functional state, exterior outgoing side
  OUTF (5, 11) refined outgoing state (capacity reference)
  INT (3, 7) / INTF (5, 11) interior-side outgoing state of the explicit composition B2
Arms (exact flight of their exit rays unless stated):
  B0     exact branches per atom (oracle)                                   B0a   B0 fed by the decoded SRC encoding
  B2     explicit two-sided composition: exact T_in at the atom -> interior lattice b_int -> exact chord C_int + exact interface at the
         hit (T_out exits flown, R_int re-splatted), Neumann orders until the remaining interior mass < 1e-6 of the input (or ORD_MAX);
         remainder reported as truncated
  B3     ordinary compiled output: B0 exits projected onto OUT and resampled (flown from the lattice density)
  B4     stored correspondence-aware compiled response: exact branches at the INPUT lattice nodes (SRC lattice), per-branch exit
         (point, direction, throughput, face) interpolated multilinearly from the 16 stencil nodes that share the nearest node's exit face
  C1     scalar compiled table T[(patch, bin) -> (patch, bin)] per family (uniform radiance within cells, all orders), scalar source state
  C4     correspondence-only: R_ext + exact direct transmission chord T T (no internal reflection)
"""
import math, time
import numpy as np
import torch

import optics128 as O
import ports128 as P
import scene128 as S

DT, DEV = O.DT, O.DEV
NB = P.NB
SRC, SRCF, OUT, OUTF = (7, 3), (7, 7), (3, 7), (5, 11)
ORD_MAX = 64
KB = 24                                    # stored / learned transmitted branches k = 0 .. KB - 1 (+ analytic R_ext)


def fam_of_k(k):
    return 1 + min(int(k), 2)


# ------------------------------------------------------------------------------------------------ lattice importance sampling
def hat_sample(s, i, u1, u2):
    """Sample x in [0, 1] from the normalised 1-D hat of node i on a uniform s-node grid."""
    h = 1.0 / (s - 1)
    xi = i.to(DT) * h
    t = (u1 - u2)
    x = torch.where(i == 0, h * t.abs(), torch.where(i == s - 1, 1 - h * t.abs(), xi + h * t))
    return x.clamp(0, 1)


def multinomial_safe(pr, N, gen):
    c = torch.cumsum(pr, 0); c = c / c[-1]
    return torch.searchsorted(c, torch.rand(N, generator=gen, dtype=DT, device=DEV)).clamp(max=pr.numel() - 1)


def sample_lattice2(lat, m, N, gen):
    """sample_lattice with an inverse-CDF node draw (no torch.multinomial size limit)."""
    w = m.sum(1)
    tot = w.sum()
    if float(tot) <= 0 or N <= 0:
        z = torch.zeros(0, dtype=torch.long, device=DEV)
        return z, torch.zeros((0, 4), dtype=DT, device=DEV), torch.zeros((0, 3), dtype=DT, device=DEV)
    nz = torch.nonzero(w > 0)[:, 0]
    pick = nz[multinomial_safe(w[nz], N, gen)]
    cell = pick // lat.per; node = pick % lat.per
    idx = []; rem = node
    for ax in range(4):
        idx.append(rem // lat.stride[ax]); rem = rem % lat.stride[ax]
    u = torch.rand((N, 8), generator=gen, dtype=DT, device=DEV)
    q = torch.stack([hat_sample(lat.sizes[ax], idx[ax], u[:, 2 * ax], u[:, 2 * ax + 1]) for ax in range(4)], -1)
    rgb = m[pick] / w[pick][:, None]
    return cell, q, rgb * (tot / N)


# ------------------------------------------------------------------------------------------------ source encoding
def encode(ports, lat, Pb, f, w_dir, flux, side, chunk=1 << 19):
    """Splat boundary rays (direction w_dir pointing away from the surface into the port's medium) into lattice moments.
    Rows are splatted in chunks (the 16-point stencil needs ~1 KB per row); the moments are a linear sum, so chunking only
    changes the float64 accumulation order."""
    out = None
    for st in range(0, max(Pb.shape[0], 1), chunk):
        sl = slice(st, st + chunk)
        pid, bn, q, _ = ports.coords(Pb[sl], f[sl], w_dir[sl], side)
        m = lat.splat(ports.NP, pid * NB + bn, q, flux[sl])
        out = m if out is None else out.add_(m)
    return out


def decode(ports, lat, m, N, gen, side):
    """Resample lattice moments into rays: (P, face, w_dir, flux)."""
    cell, q, flux = sample_lattice2(lat, m, N, gen)
    Pb, fi, w = ports.rays(cell // NB, cell % NB, q, side)
    return Pb, fi, w, flux


def encode_source(pl, lat, Pb, f, d_in, flux):
    return encode(pl.ports, lat, Pb, f, -d_in, flux, +1)


def decode_source(pl, lat, alpha, N, gen):
    Pb, fi, w, flux = decode(pl.ports, lat, alpha, N, gen, +1)
    return Pb, fi, -w, flux


def scalar_source(pl, Pb, f, d_in, flux):
    """Native-compatible scalar source state s[(patch, bin)] [NP * NB, 3]."""
    pid, bn, q, _ = pl.ports.coords(Pb, f, -d_in, +1)
    s = torch.zeros((pl.ports.NP * NB, 3), dtype=DT, device=DEV)
    s.index_add_(0, pid * NB + bn, flux)
    return s


# ------------------------------------------------------------------------------------------------ sinks
class Sink:
    """Receiver for exit rays of one half: direct flight (mode 'fly') or projection onto an outgoing lattice (mode = Lattice)."""

    def __init__(self, pl, lt, maps, lat=None):
        self.pl, self.lt, self.maps, self.lat = pl, lt, maps, lat
        self.m = None if lat is None else torch.zeros((S.NFAM, pl.ports.NP * NB * lat.per, 3), dtype=DT, device=DEV)
        self.tir = None

    def put(self, fam, o, w, flux, tir=None):
        if flux.shape[0] == 0:
            return
        if self.lat is None:
            S.fly(self.pl, self.lt, o, w, flux, self.maps, fam, tir)
            return
        face = self.face_of(o)
        mm = encode(self.pl.ports, self.lat, o, face, w, flux, +1)
        if isinstance(fam, int):
            self.m[fam] += mm
        else:
            raise ValueError('projection sink needs scalar family')

    def face_of(self, o):
        """Exit face of boundary points (closest constraint)."""
        dom = self.pl.dom
        best = torch.full_like(o[:, 0], math.inf); fi = torch.zeros(o.shape[0], dtype=torch.long, device=DEV)
        for i, (k, a, b) in enumerate(dom.cons):
            d = (O.vdot(o, a) - b).abs() if k == 'plane' else (torch.linalg.norm(o - a, dim=-1) - b).abs()
            upd = d < best
            best = torch.where(upd, d, best); fi = torch.where(upd, torch.full_like(fi, i), fi)
        return fi

    def flush(self, N, gen):
        """Resample every family's projected outgoing state with N rays per unit share of flux and fly them."""
        if self.lat is None:
            return
        tot = float(self.m.sum())
        for k in range(S.NFAM):
            share = float(self.m[k].sum()) / max(tot, 1e-30)
            n = int(round(N * share))
            if n == 0:
                continue
            o, fi, w, fl = decode(self.pl.ports, self.lat, self.m[k], n, gen, +1)
            S.fly(self.pl, self.lt, o, w, fl, self.maps, k)


# ------------------------------------------------------------------------------------------------ arms on a batch of atoms
def arm_b0(pl, sink, Pb, f, d_in, flux, gen, kmax=64):
    def cb(b, o, w, tau, face, plen, ntir):
        sink.put(S.branch_family(b), o, w, flux * tau, (ntir >= 1) if (b > 0 and sink.lat is None) else None)
    O.exits(pl.dom, Pb, f, d_in, gen=gen, kmax=kmax, cb=cb)


def arm_c4(pl, sink, Pb, f, d_in, flux, gen):
    """R_ext (exact) + direct transmission chord T T (smooth macro interfaces on every fixture)."""
    def cb(b, o, w, tau, face, plen, ntir):
        sink.put(S.branch_family(b), o, w, flux * tau)
    if pl.dom.alpha > 0:
        # rough fixture: the analytic rough external reflection is exact; the transmitted chord uses the macro (smooth) interfaces
        n0 = pl.dom.normal(Pb, f)
        w_r, wt_r, _, _ = O.rough_interact(d_in, n0, False, pl.dom.ior, pl.dom.alpha, gen)
        sink.put(0, Pb, w_r, flux * wt_r[:, None])
        ex = O.smooth_exits(pl.dom, Pb, f, d_in, kmax=1)
        sink.put(1, ex.o[1], ex.w[1], flux * ex.tau[1])
        return
    O.smooth_exits(pl.dom, Pb, f, d_in, kmax=1, cb=cb)


def arm_b2(pl, sink, lat_int, Pb, f, d_in, flux, gen, n_per_unit, ord_max=ORD_MAX, stop=1e-6):
    """Explicit two-sided composition with the interior outgoing state on lat_int. Returns a ledger dict."""
    dom, ports = pl.dom, pl.ports
    n0 = dom.normal(Pb, f)
    if dom.alpha > 0:
        w_r, wt_r, w_t, wt_t = O.rough_interact(d_in, n0, False, dom.ior, dom.alpha, gen)
        F0 = None
    else:
        w_r, w_t, F0 = O.smooth_interact(d_in, n0, False, dom.ior)
        wt_r, wt_t = F0, 1 - F0
    sink.put(0, Pb, w_r, flux * wt_r[:, None])
    led = {'input': flux.sum(0), 'exit': (flux * wt_r[:, None]).sum(0), 'absorbed': torch.zeros(3, dtype=DT, device=DEV),
           'masked': (flux * (1 - wt_r - wt_t)[:, None]).sum(0) if dom.alpha > 0 else torch.zeros(3, dtype=DT, device=DEV),
           'lost': torch.zeros(3, dtype=DT, device=DEV)}
    m = encode(ports, lat_int, Pb, f, w_t, flux * wt_t[:, None], -1)
    m0 = float(m.sum())
    order = 0
    while order < ord_max and float(m.sum()) > stop * m0:
        n = max(1024, int(n_per_unit * float(m.sum()) / max(m0, 1e-30)))
        Pc, fc, D, fl = decode(ports, lat_int, m, n, gen, -1)
        t, f2 = dom.leave(Pc, D)
        ok = torch.isfinite(t)
        led['lost'] += fl[~ok].sum(0)                                    # chord without a valid exit (accounted, not dropped silently)
        t = torch.where(ok, t, torch.zeros_like(t))
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        led['absorbed'] += (fl * (1 - att))[ok].sum(0)
        fl = torch.where(ok[:, None], fl * att, torch.zeros_like(fl))
        P2 = Pc + t[:, None] * D
        n2 = dom.normal(P2, f2)
        if dom.alpha > 0:
            w_rf, wt_rf, w_tr, wt_tr = O.rough_interact(D, n2, True, dom.ior, dom.alpha, gen)
            led['masked'] += (fl * (1 - wt_rf - wt_tr)[:, None]).sum(0)
        else:
            w_rf, w_tr, F2 = O.smooth_interact(D, n2, True, dom.ior)
            wt_rf, wt_tr = F2, 1 - F2
        ex = fl * wt_tr[:, None]
        sink.put(fam_of_k(order), P2[ok], w_tr[ok], ex[ok])
        led['exit'] += ex[ok].sum(0)
        m = encode(ports, lat_int, P2[ok], f2[ok], w_rf[ok], (fl * wt_rf[:, None])[ok], -1)
        order += 1
    led['truncated'] = m.sum(0); led['orders'] = order
    return led


# ------------------------------------------------------------------------------------------------ B4: stored correspondence table
class CorrTable:
    """Exact smooth branches at the nodes of an input lattice (exterior incident coordinates); per node and branch b (0 = R_ext,
    1 + k transmitted, k < KB): exit point, direction, throughput RGB, exit face. float32 storage."""

    def __init__(self, pl, lat, kb=KB, chunk=1 << 20):
        t0 = time.time()
        self.pl, self.lat, self.kb = pl, lat, kb
        ports = pl.ports
        ncell = ports.NP * NB
        nq = lat.node_q()
        nn = ncell * lat.per
        self.o = torch.zeros((kb + 1, nn, 3), dtype=torch.float32, device=DEV)
        self.w = torch.zeros_like(self.o); self.tau = torch.zeros_like(self.o)
        self.face = torch.zeros((kb + 1, nn), dtype=torch.int16, device=DEV)
        for s in range(0, nn, chunk):
            idx = torch.arange(s, min(nn, s + chunk), device=DEV)
            cell = idx // lat.per; q = nq[idx % lat.per].clone()
            # nodes on a patch edge (u, v in {0, 1}) can lie exactly on a face edge, where the entry ray is degenerate: the node value
            # is the one-sided limit from inside the patch
            q[:, :2] = q[:, :2].clamp(1e-6, 1 - 1e-6)
            Pb, fi, w = ports.rays(cell // NB, cell % NB, q, +1)
            ex = O.smooth_exits(pl.dom, Pb, fi, -w, kmax=kb)
            for b in range(kb + 1):
                self.o[b, idx] = ex.o[b].float(); self.w[b, idx] = ex.w[b].float(); self.tau[b, idx] = ex.tau[b].float()
                self.face[b, idx] = ex.face[b].to(torch.int16)
        self.seconds = time.time() - t0
        self.bytes = sum(x.numel() * x.element_size() for x in (self.o, self.w, self.tau, self.face))

    def eval(self, sink, Pb, f, d_in, flux):
        ports, lat = self.pl.ports, self.lat
        pid, bn, q, _ = ports.coords(Pb, f, -d_in, +1)
        ix, wt = lat.stencil(q)
        node = (pid * NB + bn)[:, None] * lat.per + ix                     # [n, 16]
        near = node.gather(1, wt.argmax(1, keepdim=True))[:, 0]
        for b in range(self.kb + 1):
            fn = self.face[b][node].long(); f0 = self.face[b][near].long()[:, None]
            ww = torch.where(fn == f0, wt, torch.zeros_like(wt)); ww = ww / ww.sum(1, keepdim=True).clamp(min=1e-30)
            o = (self.o[b][node].double() * ww[:, :, None]).sum(1)
            w = O.normalize((self.w[b][node].double() * ww[:, :, None]).sum(1))
            tau = (self.tau[b][node].double() * ww[:, :, None]).sum(1)
            fx = f0[:, 0]
            o = project_to_face(self.pl.dom, o, fx)
            sink.put(S.branch_family(b), o, w, flux * tau)


def project_to_face(dom, o, fi):
    out = o.clone()
    for i, (k, a, b) in enumerate(dom.cons):
        m = fi == i
        if not m.any():
            continue
        if k == 'plane':
            out[m] = o[m] - (O.vdot(o[m], a) - b)[:, None] * a[None, :]
        else:
            out[m] = a + b * O.normalize(o[m] - a)
    return out


# ------------------------------------------------------------------------------------------------ C1: scalar compiled table
class ScalarTable:
    """T[f][(patch, bin)_in -> (patch, bin)_out] flux fractions per family (RGB), built from uniform-radiance input cells with all
    orders of the exact smooth / rough response (kmax 64). Output cells are flown with uniform radiance (area-uniform position,
    cosine-weighted direction within the bin)."""

    def __init__(self, pl, n_per_cell, gen, kmax=64, chunk=1 << 21):
        t0 = time.time()
        self.pl = pl
        ports = pl.ports
        nc = ports.NP * NB
        self.nc = nc
        T = torch.zeros((S.NFAM, nc, nc, 3), dtype=torch.float32, device=DEV)
        wsum = torch.zeros(nc, dtype=DT, device=DEV)
        tot = nc * n_per_cell
        for s in range(0, tot, chunk):
            idx = torch.arange(s, min(tot, s + chunk), device=DEV)
            cell = idx // n_per_cell
            q = self._q_uniform_radiance(cell, idx.numel(), gen)
            Pb, fi, w = ports.rays(cell // NB, cell % NB, q, +1)
            wsum.index_add_(0, cell, torch.ones(idx.numel(), dtype=DT, device=DEV))

            def cb(b, o, ww, tau, face, plen, ntir):
                pid, bn, _, _ = ports.coords(o, face, ww, +1)
                k = S.branch_family(b)
                flat = cell * nc + pid * NB + bn
                T[k].view(-1, 3).index_add_(0, flat, tau.float())
            O.exits(pl.dom, Pb, fi, -w, gen=gen, kmax=kmax, cb=cb)
        T /= wsum.float()[None, :, None, None]
        self.T = T
        self.seconds = time.time() - t0
        self.bytes = T.numel() * T.element_size()

    @classmethod
    def from_table(cls, pl, T):
        """Reuse a stored object-local table (Stage E: no rebuild under a rigid placement change; T is indexed by domain-local
        (patch, bin) cells only)."""
        self = cls.__new__(cls)
        self.pl, self.nc, self.T = pl, T.shape[1], T.to(DEV)
        self.seconds, self.bytes = 0.0, T.numel() * T.element_size()
        return self

    def _q_uniform_radiance(self, cell, n, gen):
        ports = self.pl.ports
        u = torch.rand((n, 4), generator=gen, dtype=DT, device=DEV)
        fi = ports.face_of_patch(cell // NB)
        tri = torch.zeros(n, dtype=torch.bool, device=DEV)
        for i, fc in enumerate(ports.faces):
            if fc.kind == 'tri':
                tri |= fi == i
        u0 = torch.where(tri, torch.sqrt(u[:, 0]), u[:, 0])
        ring = (cell % NB) // P.NPHI
        # z = (ring + zz) / 4 with density ~ z on [ring / 4, (ring + 1) / 4]: zz = 4 sqrt(a^2 + u (b^2 - a^2)) - ring
        a = ring.to(DT) / P.NZ; b = (ring.to(DT) + 1) / P.NZ
        z = torch.sqrt(a * a + u[:, 2] * (b * b - a * a))
        zz = (z * P.NZ - ring.to(DT)).clamp(0, 1)
        return torch.stack([u0, u[:, 1], zz, u[:, 3]], -1)

    def apply(self, s):
        """Output scalar state b[f, (patch, bin), 3] from the input scalar state s[(patch, bin), 3]."""
        return torch.einsum('ic,fioc->foc', s.float(), self.T).double()

    def fly(self, sink, b, N, gen):
        tot = float(b.sum())
        for k in range(S.NFAM):
            fl = b[k]
            n = int(round(N * float(fl.sum()) / max(tot, 1e-30)))
            if n == 0:
                continue
            w = fl.sum(1)
            nz = torch.nonzero(w > 0)[:, 0]
            pick = nz[multinomial_safe(w[nz], n, gen)]
            q = self._q_uniform_radiance(pick, n, gen)
            o, fi, ww = self.pl.ports.rays(pick // NB, pick % NB, q, +1)
            flux = fl[pick] / w[pick][:, None] * (float(w.sum()) / n)
            sink.put(k, o, ww, flux)
