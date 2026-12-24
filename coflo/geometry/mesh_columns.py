"""Column index of a mesh chart: the same (patch, u, v) <-> point maps as MeshChart and AtlasChart, without visiting
every piece.

The charts sum over all pieces of a patch for each point, so their cost grows with the triangles per patch (thousands in
detailed meshes). The sums only change at pieces that the sweep line x_a = a meets. Here the sweep range of every patch
is cut into columns; a column holds the pieces that reach into it (and, for the area chart, the patch area below its
left edge). A point then visits the pieces of one column. Points that a column cannot decide (no piece of the hit
triangle in it, a line that meets no piece, a point off the surface) take the original path, so results differ by
rounding only.

    accelerate(carrier)          every mesh chart of a SurfaceCarrier, in place
"""

import math

import torch

from .atlas import AtlasChart
from .mesh import MeshChart, _section

DT = torch.float64
MARGIN = 1e-5                   # columns overlap by this share of the patch size


class _Columns:
    """The column table of a chart and the loop over the pieces of columns."""

    @classmethod
    def index(cls, chart, columns=256, chunk=1 << 20):
        if cls is ColumnChart and chart.chart != "area":
            raise NotImplementedError("the column index of a grid partition needs its area chart")
        chart.__class__ = cls
        G, K, dev = chart.G, int(columns), chart.t_ab.device
        chart.K = K
        chart.c_width = ((chart.p_amax - chart.p_amin) / K).clamp_min(1e-300)
        g = torch.arange(G, device=dev).repeat_interleave(chart.p_cnt)
        rel = (chart.t_ab[:, [0, 4]] - chart.p_amin[g][:, None]) / chart.c_width[g][:, None]
        pad = (MARGIN * chart.patch_size / chart.c_width[g])[:, None]
        first = (rel[:, 0:1] - pad).floor().long().clamp(0, K - 1)[:, 0]
        last = (rel[:, 1:2] + pad).floor().long().clamp(0, K - 1)[:, 0]
        n = last - first + 1
        piece = torch.arange(chart.pieces, device=dev).repeat_interleave(n)
        start = torch.cumsum(n, 0) - n
        col = first[piece] + torch.arange(len(piece), device=dev) - start[piece] + g[piece] * K
        order = torch.sort(col, stable=True).indices            # pieces stay in their order within a column
        chart.c_piece = piece[order]
        chart.c_cnt = torch.bincount(col, minlength=G * K)
        chart.c_off = torch.cumsum(chart.c_cnt, 0) - chart.c_cnt
        if cls is not ColumnChart:                              # u is linear in a: no areas are needed
            return chart
        gain = torch.zeros(G * K, dtype=DT, device=dev)         # area of the patch inside each column
        for s in range(0, len(piece), chunk):
            p, c = piece[s:s + chunk], col[s:s + chunk]
            left = chart.p_amin[g[p]] + chart.c_width[g[p]] * (c % K)
            ab, one = chart.t_ab[p], chart.c_width[g[p]]
            gain.index_add_(0, c, chart.t_rho[p] * (_section(ab, left + one)[3] - _section(ab, left)[3]))
        below = torch.cumsum(gain.view(G, K), 1)
        chart.c_below = torch.cat([torch.zeros(G, 1, dtype=DT, device=dev), below], 1)
        chart.c_below[:, -1] = chart.patch_area
        chart.c_below = torch.cummax(chart.c_below, 1).values.contiguous()
        return chart

    def _columns(self, col):
        """_batches over the pieces of columns: (rows, piece index [m, T], live [m, T], arange T)."""
        cnt = self.c_cnt[col]
        level = torch.ceil(torch.log2(cnt.clamp_min(1).to(DT))).long()
        for k in torch.unique(level).tolist():
            rows = torch.nonzero(level == k)[:, 0]
            T = max(int(cnt[rows].max()), 1)
            ar = torch.arange(T, device=col.device)
            for r in rows.split(max(1, self.elements // T)):
                at = (self.c_off[col[r]][:, None] + ar[None]).clamp_max(len(self.c_piece) - 1)
                yield r, self.c_piece[at], ar[None] < cnt[r][:, None], ar


class ColumnChart(_Columns, MeshChart):
    """A MeshChart (area chart) with a column index (made by ``index``, never constructed directly)."""

    def _evaluate(self, x, g, prim):
        m, dev = len(g), x.device
        pen = torch.full((m,), math.inf, dtype=DT, device=dev)
        piece = torch.zeros(m, dtype=torch.long, device=dev)
        u, v = torch.zeros(m, dtype=DT, device=dev), torch.zeros(m, dtype=DT, device=dev)
        xa, xb, xc = self._coords(x, g)
        k = ((xa[:, 0] - self.p_amin[g]) / self.c_width[g]).floor().long().clamp(0, self.K - 1)
        left = self.p_amin[g] + self.c_width[g] * k
        base = self.c_below[g, k]
        for r, idx, live, ar in self._columns(g * self.K + k):
            ab, rho = self.t_ab[idx], self.t_rho[idx]
            a, b = xa[r], xb[r]
            lo, hi, length, below = _section(ab, a, a >= self.p_amax[g[r]][:, None])
            before_left = _section(ab, left[r][:, None])[3]
            lam = rho * length * live
            total = lam.sum(1)
            d = torch.maximum(torch.maximum(ab[..., 0] - a, a - ab[..., 4]), torch.maximum(lo - b, b - hi)).clamp_min(0)
            d = d + ((length <= 0) & (lo < hi)) * 1e-30      # on a shared edge: the piece that counts in the section
            if prim is None:
                pl = self.t_plane[idx]
                d = torch.maximum(d, (xc[r] - (pl[..., 2] + pl[..., 3] * (a - pl[..., 0]) + pl[..., 4] * (b - pl[..., 1]))).abs())
                d = torch.where(live, d, torch.full_like(d, math.inf))
            else:
                d = torch.where(live & (self.t_parent[idx] == prim[r][:, None]), d, torch.full_like(d, math.inf))
            best, j = d.min(1)
            jj = j[:, None]
            mid = 0.5 * (lo + hi)
            mid_j = mid.gather(1, jj)
            before = (lam * ((mid < mid_j) | ((mid == mid_j) & (ar[None] < jj)))).sum(1)
            lo_j, hi_j = lo.gather(1, jj)[:, 0], hi.gather(1, jj)[:, 0]
            inner = rho.gather(1, jj)[:, 0] * (b[:, 0] - lo_j).clamp_min(0).minimum(hi_j - lo_j)
            pen[r], piece[r] = best, idx.gather(1, jj)[:, 0]
            u[r] = ((base[r] + (rho * (below - before_left) * live).sum(1)) / self.patch_area[g[r]]).clamp(0, 1)
            v[r] = torch.where(total > 0, (before + inner) / total.clamp_min(1e-300), torch.full_like(total, 0.5)).clamp(0, 1)
        rows = torch.nonzero(~(pen <= .5 * MARGIN * self.patch_size))[:, 0]     # a nearer piece may lie in another column
        if len(rows):
            out = super()._evaluate(x[rows], g[rows], None if prim is None else prim[rows])
            pen[rows], piece[rows], u[rows], v[rows] = out
        return pen, piece, u, v

    def points(self, patch, u, v, iterations=60):
        dev = patch.device
        g, back = patch % self.G, patch >= self.G
        area = self.patch_area[g]
        target = u.clamp(0, 1) * area
        k = torch.empty_like(g)
        for r in torch.arange(len(g), device=dev).split(1 << 20):
            k[r] = (torch.searchsorted(self.c_below[g[r]], target[r][:, None], right=True)[:, 0] - 1).clamp(0, self.K - 1)
        base, top = self.c_below[g, k], self.c_below[g, k + 1]
        left = self.p_amin[g] + self.c_width[g] * k
        a0 = left + self.c_width[g] * ((target - base) / (top - base).clamp_min(1e-300)).clamp(0, 1)
        x = torch.zeros((len(patch), 3), dtype=DT, device=dev)
        piece = torch.zeros(len(patch), dtype=torch.long, device=dev)
        undecided = torch.zeros(len(patch), dtype=torch.bool, device=dev)
        ax = self.p_axes[g]
        for r, idx, live, ar in self._columns(g * self.K + k):
            ab, rho = self.t_ab[idx], self.t_rho[idx] * live
            a, lo_r, hi_r, tol = a0[r], left[r], left[r] + self.c_width[g[r]], 1e-14 * area[r]
            tg = target[r] - base[r] + (rho * _section(ab, lo_r[:, None])[3]).sum(1)
            for _ in range(iterations):
                _, _, length, below = _section(ab, a[:, None])
                err = (rho * below).sum(1) - tg
                done = err.abs() <= tol
                if bool(done.all()):
                    break
                slope = (rho * length).sum(1)
                hi_r = torch.where(err > 0, a, hi_r)
                lo_r = torch.where(err <= 0, a, lo_r)
                newton = a - err / slope.clamp_min(1e-300)
                ok = (slope > 0) & (newton > lo_r) & (newton < hi_r)
                a = torch.where(done, a, torch.where(ok, newton, 0.5 * (lo_r + hi_r)))
            lo, hi, length, _ = _section(ab, a[:, None], (a >= self.p_amax[g[r]])[:, None])
            lam = rho * length
            valid = lam > 0
            order = torch.sort(torch.where(valid, 0.5 * (lo + hi), torch.full_like(lo, math.inf)), dim=1, stable=True).indices
            lam_s = lam.gather(1, order)
            cum = torch.cumsum(lam_s, 1)
            t = v[r].clamp(0, 1) * cum[:, -1]
            count = valid.sum(1)
            undecided[r] = count == 0
            kk = torch.searchsorted(cum, t[:, None], right=True)[:, 0].minimum(count - 1).clamp_min(0)[:, None]
            j = order.gather(1, kk)
            previous = (cum.gather(1, kk) - lam_s.gather(1, kk))[:, 0]
            lo_j, hi_j, rho_j = lo.gather(1, j)[:, 0], hi.gather(1, j)[:, 0], rho.gather(1, j)[:, 0]
            b = lo_j + ((t - previous) / rho_j.clamp_min(1e-300)).clamp_min(0).minimum(hi_j - lo_j)
            pj = idx.gather(1, j)[:, 0]
            pl = self.t_plane[pj]
            c = pl[:, 2] + pl[:, 3] * (a - pl[:, 0]) + pl[:, 4] * (b - pl[:, 1])
            xr = torch.zeros((len(r), 3), dtype=DT, device=dev)
            for axis, value in ((1, a), (2, b), (0, c)):
                xr.scatter_(1, ax[r][:, axis:axis + 1], value[:, None])
            x[r], piece[r] = xr, pj
        t, n = self._frame(piece, x, back)
        rows = torch.nonzero(undecided)[:, 0]
        if len(rows):
            x[rows], t[rows], n[rows] = super().points(patch[rows], u[rows], v[rows], iterations)
        return x, t, n


class ColumnAtlas(_Columns, AtlasChart):
    """An AtlasChart with a column index (made by ``index``, never constructed directly)."""

    def _column(self, g, a):
        return ((a - self.p_amin[g]) / self.c_width[g]).floor().long().clamp(0, self.K - 1)

    def _coords(self, g, a, b, prim, piece):
        m, dev = len(g), g.device
        out = torch.zeros(m, dtype=torch.long, device=dev)
        u, v = torch.zeros(m, dtype=DT, device=dev), torch.zeros(m, dtype=DT, device=dev)
        missing = torch.ones(m, dtype=torch.bool, device=dev)
        for r, idx, live, _ in self._columns(g * self.K + self._column(g, a)):
            ab, rho = self.t_ab[idx], self.t_rho[idx]
            aa, bb = a[r][:, None], b[r][:, None]
            lo, hi, length, _ = _section(ab, aa, aa >= self.p_amax[g[r]][:, None])
            lam = rho * length * live
            total = lam.sum(1)
            d = torch.maximum(torch.maximum(ab[..., 0] - aa, aa - ab[..., 4]), torch.maximum(lo - bb, bb - hi)).clamp_min(0)
            d = d + ((length <= 0) & (lo < hi)) * 1e-30
            pr = prim[r][:, None]
            allowed = live & torch.where(pr >= 0, self.t_tri[idx] == pr, idx == piece[r][:, None])
            # the piece of a point is decided inside the column only when the column holds one that the line meets there
            d = torch.where(allowed, d, torch.full_like(d, math.inf))
            best, j = d.min(1)
            missing[r] = ~(best <= .5 * MARGIN * self.patch_size)
            jj = j[:, None]
            mid = 0.5 * (lo + hi)
            mid_j = mid.gather(1, jj)
            before = (lam * ((mid < mid_j) | ((mid == mid_j) & (idx < idx.gather(1, jj))))).sum(1)
            lo_j, hi_j = lo.gather(1, jj)[:, 0], hi.gather(1, jj)[:, 0]
            inner = rho.gather(1, jj)[:, 0] * (bb[:, 0] - lo_j).clamp_min(0).minimum(hi_j - lo_j)
            out[r] = idx.gather(1, jj)[:, 0]
            lo_a, hi_a = self.p_amin[g[r]], self.p_amax[g[r]]
            u[r] = ((aa[:, 0] - lo_a) / (hi_a - lo_a).clamp_min(1e-300)).clamp(0, 1)
            v[r] = torch.where(total > 0, (before + inner) / total.clamp_min(1e-300), torch.full_like(total, 0.5)).clamp(0, 1)
        rows = torch.nonzero(missing)[:, 0]
        if len(rows):
            out[rows], u[rows], v[rows] = super()._coords(g[rows], a[rows], b[rows], prim[rows], piece[rows])
        return out, u, v

    def _place(self, patch, u, v):
        dev = patch.device
        g = patch % self.G
        a = self.p_amin[g] + u.clamp(0, 1) * (self.p_amax[g] - self.p_amin[g])
        b = torch.zeros_like(a)
        piece = torch.zeros(len(patch), dtype=torch.long, device=dev)
        empty = torch.zeros(len(patch), dtype=torch.bool, device=dev)
        for r, idx, live, _ in self._columns(g * self.K + self._column(g, a)):
            ab, rho = self.t_ab[idx], self.t_rho[idx]
            lo, hi, length, _ = _section(ab, a[r][:, None], (a[r] >= self.p_amax[g[r]])[:, None])
            lam = rho * length * live
            valid = lam > 0
            order = torch.sort(torch.where(valid, 0.5 * (lo + hi), torch.full_like(lo, math.inf)), dim=1, stable=True).indices
            lam_s = lam.gather(1, order)
            cum = torch.cumsum(lam_s, 1)
            t = v[r].clamp(0, 1) * cum[:, -1]
            count = valid.sum(1)
            empty[r] = count == 0
            kk = torch.searchsorted(cum, t[:, None], right=True)[:, 0].minimum(count - 1).clamp_min(0)[:, None]
            j = order.gather(1, kk)
            previous = (cum.gather(1, kk) - lam_s.gather(1, kk))[:, 0]
            lo_j, hi_j, rho_j = lo.gather(1, j)[:, 0], hi.gather(1, j)[:, 0], rho.gather(1, j)[:, 0]
            b[r] = lo_j + ((t - previous) / rho_j).clamp_min(0).minimum(hi_j - lo_j)
            piece[r] = idx.gather(1, j)[:, 0]
        x = (self.t_lift[piece] * self._weights(piece, a, b)[..., None]).sum(1)
        rows = torch.nonzero(empty)[:, 0]
        if len(rows):
            x[rows], piece[rows], a[rows], b[rows] = super()._place(patch[rows], u[rows], v[rows])
        return x, piece, a, b


def accelerate(carrier, columns=256):
    """Column indices for the mesh charts of a carrier. A grid partition with the linear chart keeps its own path."""
    for chart, _ in carrier._charts.values():
        if type(chart) is AtlasChart:
            ColumnAtlas.index(chart, columns)
        elif type(chart) is MeshChart and chart.chart == "area":
            ColumnChart.index(chart, columns)
    return carrier
