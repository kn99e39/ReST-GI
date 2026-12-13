"""WL130 order-separated composition b_(n+1) = K C_F b_n on the medium-aware state, with per-order ledgers, receivers and exit-boundary
statistics.

Coupling ownership (C_F = block_diag(C_ext, C_int)):
  C_int  internal one-flight relation of the convex domain: an interior outgoing atom (x, w) is delivered to the next interior
         incident atom at the first boundary hit along w (analytic convex chord, object-local, geometry only), with Beer attenuation
         exp(-sigma_a t) over the chord length t. No reflection / refraction is inside C_int; every medium transition is a boundary
         response K. A chord without a valid exit is accounted as lost.
  C_ext  exterior one-flight: an exterior outgoing atom leaves the convex domain (no self re-entry) and flies to the room receivers
         (scene128 flight: exact for atoms). Exterior incident states are external sources (emitter atoms; room opaque state through
         the gather coupling of couple130).
State contracts (arms):
  atoms   (selected mixed state, concentrated component) exterior incident atoms -> K -> interior outgoing atoms (one continuation
          per atom per order: no support growth) -> C_int -> K -> ... ; exits flown exactly
  moments (existing H2 / refined distributed-only control) source moments on a SRC lattice, interior and exterior outgoing
          moments on an OUT lattice; each order decodes its interior moments (lumped-mass importance sampling, WL128 decode) and
          re-encodes the responded state
Ledger per input: input = sum_order exit + absorbed + masked + lost + trapped (finite-order remainder after ORD_MAX orders).
"""
import math
import torch

import optics128 as O
import ports128 as P
import scene128 as S
import arms128 as A

DT, DEV = O.DT, O.DEV
NB = P.NB
ORD_MAX = 64
NORD = 9                        # order groups: 0 = R (exterior reflection), 1 + k = T R^k T for k = 0..6, 8 = k >= 7
F3 = S.scale_factor(3.125)


def ord_group(k):
    """k = number of internal reflections of a transmitted exit (None = exterior reflection)."""
    return 0 if k is None else min(1 + int(k), NORD - 1)


def _coarse_lut():
    lut = torch.empty(S.NBIN, dtype=torch.long, device=DEV)
    off = 0
    for fc in range(5):
        nu, nv = S.FACE_NB[fc]
        iv, iu = torch.meshgrid(torch.arange(nv, device=DEV), torch.arange(nu, device=DEV), indexing='ij')
        lut[S.FACE_OFF[fc]:S.FACE_OFF[fc] + nu * nv] = (off + (iv // F3) * (nu // F3) + iu // F3).reshape(-1)
        off += (nu // F3) * (nv // F3)
    return lut, off


LUT3, NC3 = _coarse_lut()


class Ledger:
    def __init__(self):
        z = lambda: torch.zeros(3, dtype=DT, device=DEV)
        self.input, self.absorbed, self.masked, self.lost, self.trapped = z(), z(), z(), z(), z()
        self.exit = torch.zeros((ORD_MAX + 1, 3), dtype=DT, device=DEV)        # row 0 = R, row 1 + k = T R^k T
        self.orders = 0

    def add(self, o):
        for k in ('input', 'absorbed', 'masked', 'lost', 'trapped', 'exit'):
            setattr(self, k, getattr(self, k) + getattr(o, k))
        self.orders = max(self.orders, o.orders)

    def report(self):
        r = self.input - self.exit.sum(0) - self.absorbed - self.masked - self.lost - self.trapped
        tot = float(self.input.sum().abs().clamp(min=1e-300))
        return {'input': self.input.tolist(), 'exit_total': self.exit.sum(0).tolist(), 'exit_by_order': self.exit.sum(1).tolist(),
                'absorbed': self.absorbed.tolist(), 'masked': self.masked.tolist(), 'lost': self.lost.tolist(),
                'trapped': self.trapped.tolist(), 'orders': self.orders,
                'closure_rel': float(r.sum().abs()) / tot, 'closure_rel_rgb': (r.abs() / self.input.abs().clamp(min=1e-300)).tolist()}


class Sink:
    """Receivers of one half: family maps [NFAM + 1, NBIN, 3] (WL128 layout, exact flight), order maps [NORD, NC3, 3] at 3.125 cm,
    exterior exit-boundary state by order [NORD, NP * NB, 3] (scalar (patch, bin) histogram of the exits)."""

    def __init__(self, pl, lt, maps, omaps, xb):
        self.pl, self.lt, self.maps, self.omaps, self.xb = pl, lt, maps, omaps, xb

    def put(self, fam, og, o, w, flux, tir=None, face=None):
        if flux.shape[0] == 0:
            return
        pl = self.pl
        if face is None:
            face = A.Sink.face_of(self, o)
        pid, bn, _, _ = pl.ports.coords(o, face, w, +1)
        self.xb[og].index_add_(0, pid * NB + bn, flux)
        ow = pl.rigid.to_world_p(o); ww = pl.rigid.to_world_d(w)
        fc, u, v, _ = S.G.room_hit(ow, ww, O.t3(self.lt['pos']))
        idx = S.bin_index(fc, u, v)
        m = idx >= 0
        self.maps[fam].index_add_(0, idx[m], flux[m])
        if tir is not None:
            mt = m & tir
            self.maps[S.NFAM].index_add_(0, idx[mt], flux[mt])
        self.omaps[og].index_add_(0, LUT3[idx[m]], flux[m])


def new_sink(pl, lt, nh=2):
    maps = torch.zeros((nh, S.NFAM + 1, S.NBIN, 3), dtype=DT, device=DEV)
    omaps = torch.zeros((nh, NORD, NC3, 3), dtype=DT, device=DEV)
    xb = torch.zeros((nh, NORD, pl.ports.NP * NB, 3), dtype=DT, device=DEV)
    return maps, omaps, xb


# ------------------------------------------------------------------------------------------------ atom-state composition
def compose_atoms(pl, K, sink, Pb, f, d_in, flux, gen, ord_max=ORD_MAX, entry=True):
    """Exterior incident atoms (P on face f, travelling along d_in) -> all exits through order ord_max. Returns a Ledger."""
    dom = pl.dom
    led = Ledger()
    led.input = flux.sum(0)
    n0 = dom.normal(Pb, f)
    w_r, wt_r, w_t, wt_t, _ = K.interact(d_in, n0, False, gen)
    ex = flux * wt_r[:, None]
    sink.put(0, 0, Pb, w_r, ex, face=f)
    led.exit[0] += ex.sum(0)
    led.masked += (flux * (1 - wt_r - wt_t)[:, None]).sum(0)
    tau = flux * wt_t[:, None]
    Pc, D = Pb, w_t
    ntir = torch.zeros(Pb.shape[0], dtype=torch.long, device=DEV)
    act = tau.max(1).values > 0
    smooth = dom.alpha == 0
    k = 0
    for k in range(ord_max):
        t, f2 = dom.leave(Pc, D)                                       # C_int: one flight to the next interior incidence
        ok = act & torch.isfinite(t)
        led.lost += torch.where((act & ~ok)[:, None], tau, torch.zeros_like(tau)).sum(0)
        t = torch.where(ok, t, torch.zeros_like(t))
        att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
        led.absorbed += torch.where(ok[:, None], tau * (1 - att), torch.zeros_like(tau)).sum(0)
        tau = torch.where(ok[:, None], tau * att, torch.zeros_like(tau))
        P2 = Pc + t[:, None] * D
        n2 = dom.normal(P2, f2)
        w_rf, wt_rf, w_tr, wt_tr, tir = K.interact(D, n2, True, gen)       # K at the interior side
        ex = torch.where(ok[:, None], tau * wt_tr[:, None], torch.zeros_like(tau))
        sink.put(A.fam_of_k(k), ord_group(k), P2, w_tr, ex, (ntir >= 1) if smooth else None, face=f2)
        led.exit[1 + k] += ex.sum(0)
        led.masked += torch.where(ok[:, None], tau * (1 - wt_rf - wt_tr)[:, None], torch.zeros_like(tau)).sum(0)
        ntir = ntir + (ok & tir).long()
        tau = torch.where(ok[:, None], tau * wt_rf[:, None], torch.zeros_like(tau))
        Pc, D, act = P2, w_rf, ok & (tau.max(1).values > 0)
        if not bool(act.any()):
            break
    led.trapped = tau.sum(0)
    led.orders = k + 1
    return led


# ------------------------------------------------------------------------------------------------ moment-state composition
def _encode(ports, lat, Pb, f, w, flux, side):
    return A.encode(ports, lat, Pb, f, w, flux, side)


def _decode_batches(ports, lat, m, N, gen, side, batch=1 << 20):
    """Lumped-mass importance decoding of moments m into N rays, in batches (flux sums to the moment mass in expectation per
    channel and exactly in the channel sum)."""
    tot = float(m.sum())
    done = 0
    while done < N:
        nb = min(batch, N - done)
        Pc, fc, D, fl = A.decode(ports, lat, m, nb, gen, side)
        yield Pc, fc, D, fl * (nb / N)
        done += nb


def compose_moments(pl, K, sink, lat_src, lat_int, lat_ext, alpha, N, gen, ord_max=ORD_MAX, stop=1e-6):
    """Moment-only state: exterior incident source moments alpha (lat_src, side +1) -> composition with interior / exterior
    outgoing moment states (lat_int side -1, lat_ext side +1). N rays per unit of input mass. Returns a Ledger."""
    dom, ports = pl.dom, pl.ports
    led = Ledger()
    led.input = alpha.sum(0)
    m_int = None
    m_ext = None
    for Pb, f, w, fl in _decode_batches(ports, lat_src, alpha, N, gen, +1):
        d_in = -w
        n0 = dom.normal(Pb, f)
        w_r, wt_r, w_t, wt_t, _ = K.interact(d_in, n0, False, gen)
        e = _encode(ports, lat_ext, Pb, f, w_r, fl * wt_r[:, None], +1)
        m_ext = e if m_ext is None else m_ext.add_(e)
        led.masked += (fl * (1 - wt_r - wt_t)[:, None]).sum(0)
        mi = _encode(ports, lat_int, Pb, f, w_t, fl * wt_t[:, None], -1)
        m_int = mi if m_int is None else m_int.add_(mi)
    m0 = float(alpha.sum())
    _flush(pl, sink, lat_ext, m_ext, N, m0, gen, 0, 0, led, 0)
    order = 0
    while order < ord_max and float(m_int.sum()) > stop * m0:
        n = max(1024, int(N * float(m_int.sum()) / max(m0, 1e-300)))
        m_next = torch.zeros_like(m_int)
        m_ext = torch.zeros((ports.NP * NB * lat_ext.per, 3), dtype=DT, device=DEV)
        for Pc, fc, D, fl in _decode_batches(ports, lat_int, m_int, n, gen, -1):
            t, f2 = dom.leave(Pc, D)
            ok = torch.isfinite(t)
            led.lost += fl[~ok].sum(0)
            t = torch.where(ok, t, torch.zeros_like(t))
            att = torch.exp(-dom.sigma_a[None, :] * t[:, None])
            led.absorbed += (fl * (1 - att))[ok].sum(0)
            fl = torch.where(ok[:, None], fl * att, torch.zeros_like(fl))
            P2 = Pc + t[:, None] * D
            n2 = dom.normal(P2, f2)
            w_rf, wt_rf, w_tr, wt_tr, _ = K.interact(D, n2, True, gen)
            led.masked += (fl * (1 - wt_rf - wt_tr)[:, None])[ok].sum(0)
            m_ext.add_(_encode(ports, lat_ext, P2[ok], f2[ok], w_tr[ok], (fl * wt_tr[:, None])[ok], +1))
            m_next.add_(_encode(ports, lat_int, P2[ok], f2[ok], w_rf[ok], (fl * wt_rf[:, None])[ok], -1))
        _flush(pl, sink, lat_ext, m_ext, N, m0, gen, A.fam_of_k(order), ord_group(order), led, 1 + order)
        m_int = m_next
        order += 1
    led.trapped = m_int.sum(0)
    led.orders = order
    return led


def _flush(pl, sink, lat, m, N, m0, gen, fam, og, led, row):
    """Exterior outgoing moments of one order: decode with N rays per unit of input mass and fly (projection-sink semantics)."""
    tot = float(m.sum())
    led.exit[row] += m.sum(0)
    if tot <= 0:
        return
    n = max(1, int(round(N * tot / max(m0, 1e-300))))
    for Pc, fc, w, fl in _decode_batches(pl.ports, lat, m, n, gen, +1):
        sink.put(fam, og, Pc, w, fl, face=fc)
