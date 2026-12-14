"""WL131 Amendment 1: B1-QP = B1-Q with a piece-owned canonical address (isolated corrected candidate; b1q129a.CtxQ and every
WL129A result are unchanged).

Defect (diagnosed post hoc after the frozen C6 gate stopped the primary chain, results/gr131/diag/): on a tie, B1-Q addresses
the canonical primitive with the B1 cell lookup evaluated at the reconstructed end point o + w t_c (float32). The lookup
quantises the object-frame point into 25 cm cells and, when the cell has no key of (object, face class), falls back along the
class axis in the order 0, -1, +1. A canonical surface that lies exactly on a cell boundary (lr3 object 7: a +z face at z = 0)
receives an end point a few 1e-8 m on the wrong side of the boundary; the floor gives the neighbouring cell, and if that cell
holds a key of the same object and class (another parallel surface 1.7 - 18 cm away) its patch is returned. That patch owns no
piece of the canonical primitive and does not contain the end point. The historical path is not affected: the renderer's hit
point (barycentric interpolation of the vertices) lies exactly on such a plane.

Correction: the canonical address is the patch that owns the piece of the canonical primitive containing the canonical end point
(the ownership the cell hash approximates): among the B1 pieces cut from that primitive on the requested side, the one with the
smallest float64 point-triangle distance to the object-frame end point; equal distances resolve to the smaller patch id (a point
on a shared piece edge belongs to either piece). No piece on the requested side -> -1 (as KBACK = -1 for one-sided objects).
Nothing else changes: candidates, canonical choice, end point t_c, side, flags, bins (from the addressed patch frame), the
historical path (patch_of) and every non-tie record are bit for bit B1-Q.
"""
import numpy as np

import b1q129a as BQ

mi, dr = BQ.mi, BQ.dr
F, U, I32, F64 = BQ.F, BQ.U, BQ.I32, BQ.F64


def pt_tri_dist(p, a, e1, e2):
    """float64 point-triangle distance (closest point by Voronoi regions), vectorised over rows."""
    b = a + e1; c = a + e2
    ap = p - a; bp = p - b; cp = p - c
    d1 = (e1 * ap).sum(1); d2 = (e2 * ap).sum(1)
    d3 = (e1 * bp).sum(1); d4 = (e2 * bp).sum(1)
    d5 = (e1 * cp).sum(1); d6 = (e2 * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(den == 0, 1.0, den)
    q = a + e1 * (vb / den)[:, None] + e2 * (vc / den)[:, None]          # interior
    rA = (d1 <= 0) & (d2 <= 0)
    rB = (d3 >= 0) & (d4 <= d3)
    rC = (d6 >= 0) & (d5 <= d6)
    rAB = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    rAC = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    rBC = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    sd = lambda x, y: x / np.where(y == 0, 1.0, y)
    q = np.where(rBC[:, None], b + (c - b) * sd(d4 - d3, (d4 - d3) + (d5 - d6))[:, None], q)
    q = np.where(rAC[:, None], a + e2 * sd(d2, d2 - d6)[:, None], q)
    q = np.where(rAB[:, None], a + e1 * sd(d1, d1 - d3)[:, None], q)
    q = np.where(rC[:, None], c, q)
    q = np.where(rB[:, None], b, q)
    q = np.where(rA[:, None], a, q)
    return np.linalg.norm(p - q, axis=1)


class PieceOwner:
    """Pieces of the object-frame B1 table grouped by (source triangle, side)."""

    def __init__(self, tab, chunk=1 << 20):
        self.V0, self.E1, self.E2 = (np.asarray(x, np.float64) for x in (tab.T_V0, tab.T_E1, tab.T_E2))
        pid = np.asarray(tab.T_PID if hasattr(tab, "T_PID") else np.repeat(np.arange(tab.N), tab.P_TCNT), np.int64)
        self.pid = pid
        tri = np.asarray(tab.T_TRI, np.int64)
        side = np.asarray(tab.PSIDE, np.int64)[pid]
        key = tri * 2 + (side < 0)
        o = np.lexsort((pid, key))
        self.key, self.ord = key[o], o
        self.chunk = chunk

    def lookup(self, tri, x, front):
        """tri [n] global triangle ids, x [n,3] object-frame points, front [n] bool -> patch [n] (-1: no piece on that side)."""
        n = len(tri)
        out = np.full(n, -1, np.int64)
        if not n:
            return out
        k = tri.astype(np.int64) * 2 + (~front.astype(bool))
        lo = np.searchsorted(self.key, k, "left"); hi = np.searchsorted(self.key, k, "right")
        cnt = hi - lo
        best_d = np.full(n, np.inf); best_p = np.full(n, -1, np.int64)
        rows = np.flatnonzero(cnt > 0)
        # expand (ray, piece) pairs in bounded chunks
        cs = np.cumsum(cnt[rows])
        start = 0
        while start < len(rows):
            stop = int(np.searchsorted(cs, (cs[start - 1] if start else 0) + self.chunk, "right"))
            stop = max(stop, start + 1)
            r = rows[start:stop]
            c = cnt[r]
            rr = np.repeat(r, c)
            off = np.arange(len(rr)) - np.repeat(np.cumsum(c) - c, c)
            pc = self.ord[lo[rr] + off]
            d = pt_tri_dist(x[rr], self.V0[pc], self.E1[pc], self.E2[pc])
            p = self.pid[pc]
            # lexicographic (distance, patch id) minimum per ray
            o = np.lexsort((p, d, rr))
            rr_s, d_s, p_s = rr[o], d[o], p[o]
            first = np.r_[True, rr_s[1:] != rr_s[:-1]]
            best_d[rr_s[first]] = d_s[first]; best_p[rr_s[first]] = p_s[first]
            start = stop
        out[:] = best_p
        return out


class CtxQP(BQ.CtxQ):
    """B1-QP relation context: CtxQ with the piece-owned canonical address (overrides only the canonical-path _lookup)."""

    def __init__(self, scene, objs, carrier, coinc):
        self._owner = PieceOwner(carrier.tab)
        super().__init__(scene, objs, carrier, coinc)

    def _lookup(self, sid, tri, x, front, act):
        dr.eval(tri, x, front, act); dr.sync_thread()
        a = np.asarray(act).astype(bool)
        out = np.full(len(a), -1, np.int32)
        if a.any():
            t_ = np.asarray(tri).astype(np.int64)[a]
            x_ = np.stack([np.asarray(x.x), np.asarray(x.y), np.asarray(x.z)], 1).astype(np.float64)[a]
            f_ = np.asarray(front).astype(bool)[a]
            out[a] = self._owner.lookup(t_, x_, f_).astype(np.int32)
        return I32(out)
