"""C on split states in one kernel: incident += C outgoing, one lane an entry of the link relation.

What an entry does is written down in ``coflo.transport.link_coupling``: the radiance of the sender's cell towards the
receiver, times the receiver's area, projected solid angle and the entry's coefficient, lands on the receiver's cell and,
where the receiver keeps the direction, on the part of its direction bin that the footprint covers. On tensors each of
these steps is a pass over all entries (or over the ones of a kind, which have to be sorted out first). Here a lane reads its
entry (48 bytes), reads the few nodes of the outgoing state it needs and adds to the few nodes it reaches:

  sender     without direction   its cell's radiance: the mean over the cell from a small table (cells wider than the node
                                 spacing), else the state's bilinear value at the cell's centre
             with direction      the same, times the bilinear stencil of the direction in its bin (4 or 16 nodes)
  receiver   without direction   the cell
             with direction      the cell, and of the 7 x 7 direction nodes those that the footprint's box touches

Then the cells are spread over the spatial nodes they cover, one matrix product each for the two kinds of patches.

``SplitCoupling`` keeps what belongs to the surfaces (areas, node volumes, the hats' means over cells). The relation, the
covered parts of patches (coflo.transport.exposure) and the states are read at every call. The dense states' path of
LinkCoupling computes the same on tensors and is what the tests compare with.
"""

import math

import drjit as dr
import torch
from drjit.cuda import Float32 as F, Int32 as I, Loop, UInt32 as U

from ..physical.interop import array as _array
from .link_coupling import _first_cell, cell_means, chart_cell_means, node_mass_ratio
from .split_states import NOBODY, _put_rows, flat_radiance, pieces

COLUMNS = 12                                        # of an entry's row, coflo.transport.links_kernels.COLUMNS


def entry_rows(rel):
    """[entries, 12] int32: a relation's entries as KernelLinkRelation holds them."""
    data = getattr(rel, "data", None)
    if data is not None:
        return data[:rel.count]
    whole = torch.stack([getattr(rel, k).to(torch.int32) for k in ("row", "col", "cell", "sender")] + [torch.zeros_like(rel.cell)], 1)
    return torch.cat((whole, torch.cat((rel.coef[:, None], rel.ang), 1).contiguous().view(torch.int32)), 1)


def _interval(lo, hi, k):
    """Mean of the hat of node k over [lo, hi], in units of the node spacing (link_coupling.hat_means)."""
    a, b = lo - k, hi - k
    a0, b0, a1, b1 = dr.clamp(a, -1., 0.), dr.clamp(b, -1., 0.), dr.clamp(a, 0., 1.), dr.clamp(b, 0., 1.)
    width = hi - lo
    box = ((b0 - a0) * (1 + .5 * (a0 + b0)) + (b1 - a1) * (1 - .5 * (a1 + b1))) / dr.maximum(width, 1e-30)
    return dr.select(width > 0, box, dr.maximum(1 - .5 * dr.abs(a + b), 0.))


class SplitCoupling:
    def __init__(self, coupling, split, incident=(7, 7), outgoing=(5, 11)):
        self.coupling, self.split = coupling, split
        self.nodes_in, self.nodes_out = incident, outgoing
        car, dev = coupling.car, coupling.car.device
        S, A = outgoing
        full = split.full_patches
        self.slots = torch.where(split.flat, split.row, -1 - split.row).to(torch.int32)               # full row k: -1 - k
        self.slot = _array(I, self.slots)
        self.area, self.projected = _array(F, car.patch_area.float()), _array(F, car.bin_projected.float())
        ratio = node_mass_ratio(car, S)                                          # weighted charts: per u node [NP, S]
        self.per = flat_radiance(car, split.flat_patches, S)[..., None]          # radiance per flux, flat patches [n, S^2, 1]
        axis = lambda n: torch.tensor([2. if k in (0, n - 1) else 1. for k in range(n)], device=dev) * (n - 1)
        self.place = (axis(S)[:, None] * axis(S)[None]).reshape(1, -1).expand(len(full), -1)             # 1 / spatial volume
        if ratio is not None:
            self.place = self.place * ratio[full][:, :, None].expand(-1, -1, S).reshape(len(full), S * S)
        self.direction = _array(F, axis(A)[:, None] * axis(A)[None])
        self.d_place = _array(F, self.place) if len(full) else None
        # the mean of the state over the cells that are wider than the node spacing: [patches or 1, cells, S^2]
        self.coarse = [l for l in range(8) if (1 << l) < S - 1]
        def means(levels, n):
            if ratio is None:
                return torch.cat([cell_means(l, n, dev).view(-1, n * n) for l in levels])[None]
            return torch.cat([chart_cell_means(car, l, n).view(car.NP, -1, n * n) for l in levels], 1)
        self.means, self.weighted = means, ratio is not None
        wide = means(self.coarse, S)
        self.wide_flat, self.wide_full = (wide, wide) if ratio is None else (wide[split.flat_patches], wide[full])
        self._spreads = {}

    # ------------------------------------------------------------------------------------------------ the sender's side
    def _senders(self, outgoing, ex):
        """Tables of the outgoing state: of the flat patches the radiance at the nodes and in the wide cells [n, S^2 + cells,
        3]; of the full ones the wide cells' [n, NB, cells, A^2, 3] and, for patches with a covered part, the rows of
        its exposed part."""
        split, car, (S, A) = self.split, self.coupling.car, self.nodes_out
        out = dict(flat=None, wide=None, own=None, bare=None)
        if len(split.flat_patches):
            node = outgoing.flat * self.per
            wide = torch.matmul(self.wide_flat, node)
            if ex is not None:
                on = ex.partial[split.flat[ex.partial]]
                if len(on):
                    at = split.row[on]
                    node[at] = ex.normalise(outgoing.flat[at][:, None, :, None, :], self.nodes_in[0], S, patches=on)[:, 0, :, 0] * self.per[at]
                    wide[at] = torch.matmul(torch.cat([ex.cell_means(l, S) for l in self.coarse], 1)[ex.row[on]], node[at])
            out["flat"] = torch.cat((node, wide), 1)
        if len(split.full_patches):
            n, NB = len(split.full_patches), car.NB
            values = outgoing.full.values.view(n * NB, S * S, A * A * 3)
            table = self.wide_full * self.place[:, None, :] if self.weighted else self.wide_full * self.place[:1, None, :]
            table = table[:, None].expand(n, NB, -1, S * S).reshape(n * NB, -1, S * S)
            out["wide"] = torch.bmm(table, values).view(n, NB, -1, A * A, 3)
            own = torch.full((n,), -1, dtype=torch.int32, device=car.device)
            on = ex.partial[~split.flat[ex.partial]] if ex is not None else self.split.full_patches[:0]
            if len(on):
                at = split.row[on]
                own[at] = torch.arange(len(on), dtype=torch.int32, device=car.device)
                bare = ex.normalise(values.view(n, NB, S * S, A * A, 3)[at], self.nodes_in[0], S, patches=on)
                table = torch.cat([ex.cell_means(l, S) for l in self.coarse], 1)[ex.row[on]] * self.place[at][:, None, :]
                out["wide"][at] = torch.einsum("pcs,pbsax->pbcax", table, bare)
                out["bare"] = bare
            out["own"] = own
        return out

    # ------------------------------------------------------------------------------------------------ the receiver's side
    def _cells(self, rel, ex, unread):
        """Cells that receive: numbers per patch (or per direction bin of a full patch), and the first row of every full patch's
        cells. The patches with a covered part have elements of finer levels (LinkRelation, cover_level); they come last,
        and the unread ones have none."""
        low = max(rel.r0, rel.max_r, rel.vis_level)
        deep = low + rel.cover_level
        few, many = _first_cell(low + 1), _first_cell(deep + 1)
        full = self.split.full_patches
        involved = torch.zeros(len(full), dtype=torch.bool, device=full.device) if ex is None or not rel.cover_level else ex.involved[full]
        takes = torch.ones_like(involved) if unread is None else ~unread[full]
        plain, covered, idle = (torch.nonzero(kind)[:, 0] for kind in (~involved & takes, involved & takes, ~takes))
        span = torch.where(involved, many, few)
        base = torch.zeros_like(span)
        NB = self.coupling.car.NB
        base[plain] = torch.arange(len(plain), device=full.device) * few * NB
        base[covered] = len(plain) * few * NB + torch.arange(len(covered), device=full.device) * many * NB
        return dict(low=low, deep=deep, few=few, many=many, plain=plain, covered=covered, idle=idle, span=span, base=base,
                    rows=(len(plain) * few + len(covered) * many) * NB)

    def _spread(self, level, patches):
        """[patches or 1, nodes, cells]: the hats' means over the cells of the levels 0 .. level, transposed."""
        if level not in self._spreads:
            self._spreads[level] = self.means(range(level + 1), self.nodes_in[0]).mT.contiguous()
        table = self._spreads[level]
        return table[patches] if self.weighted else table

    def _onto_full(self, part, cells, incident, ex, over):
        """The flux on the cells of the full patches -> the state's nodes, added or in place of what is there."""
        car, NB, (S, A) = self.coupling.car, self.coupling.car.NB, self.nodes_in
        full, X = self.split.full_patches, A * A * 3
        view = incident.full.values.view(len(full), NB, S * S, X)
        n = len(cells["plain"]) * cells["few"] * NB
        for _, rows in pieces(cells["idle"]) if over else ():
            view[rows] = 0
        for own, flux, level in ((cells["plain"], part[:n * X], cells["low"]), (cells["covered"], part[n * X:], cells["deep"])):
            if not len(own):
                continue
            flux = flux.view(len(own), NB, -1, X)
            for k, rows in pieces(own, size=256):
                p = full[rows]
                R = self._spread(level, p)
                if level == cells["deep"] and ex is not None:                    # a covered part takes no flux
                    at = torch.nonzero(ex.row[p] >= 0)[:, 0]
                    if len(at):
                        R = R.expand(len(p), -1, -1).clone()
                        R[at] = torch.cat([ex.cell_means(l, S) for l in range(level + 1)], 1)[ex.row[p[at]]].mT
                m = len(p)
                R = R[:, None].expand(m, NB, -1, -1).reshape(m * NB, S * S, -1)
                if isinstance(rows, slice):
                    view[rows].view(m * NB, S * S, X).baddbmm_(R, flux[k].reshape(m * NB, -1, X), beta=0 if over else 1)
                else:
                    _put_rows(view, rows, torch.bmm(R, flux[k].reshape(m * NB, -1, X)).view(m, NB, S * S, X), over)

    # ------------------------------------------------------------------------------------------------ the entries
    def _k_apply(self, rows, senders, outgoing, cells, all_inside, unread):
        """The entries' sum: (flux on the flat patches' cells, flux on the full patches' cells and direction nodes)."""
        car, split, NB = self.coupling.car, self.split, self.coupling.car.NB
        (S, A), (_, Ai) = self.nodes_out, self.nodes_in
        n_flat, n_full, many = len(split.flat_patches), len(split.full_patches), cells["many"]
        data, lane = _array(I, rows), dr.arange(U, len(rows))
        onto_flat = dr.zeros(F, max(n_flat * many * 3, 1))
        onto_full = dr.zeros(F, max(cells["rows"] * Ai * Ai * 3, 1))
        flat = _array(F, senders["flat"]) if n_flat else None
        if n_full:
            wide, values, own = _array(F, senders["wide"]), _array(F, outgoing.full.values), _array(I, senders["own"])
            bare = None if senders["bare"] is None else _array(F, senders["bare"])
            base, span = _array(I, cells["base"].to(torch.int32)), _array(I, cells["span"].to(torch.int32))
        dr.eval(onto_flat, onto_full)
        whole = lambda k: dr.gather(I, data, lane * COLUMNS + k)
        real = lambda k: dr.reinterpret_array_v(F, whole(k))
        row, col, cell, sender = (U(whole(k)) for k in range(4))
        here = dr.full(dr.mask_t(F), True, len(rows)) if all_inside else (row < car.NP * NB) & (col < car.NP * NB)
        rp, sp = row // NB, col // NB
        rb, sb = row - rp * NB, col - sp * NB
        receives = self.slot if unread is None else _array(I, torch.where(unread, NOBODY, self.slots))
        slot_r, slot_s = dr.gather(I, receives, rp, here), dr.gather(I, self.slot, sp, here)
        here &= dr.neq(slot_r, NOBODY)
        flux = dr.gather(F, self.area, rp, here) * dr.gather(F, self.projected, rb, here) * real(5)
        number = lambda l, i, j: (((U(1) << (l + l)) - 1) // 3) + (i << l) + j            # of a cell among those of all levels
        parts = lambda code: (code >> 16, (code >> 8) & 255, code & 255)
        # the radiance of the sender's cell
        l, i, j = parts(sender)
        coarse = l < len(self.coarse)
        place = number(l, i, j)
        h = (S - 1) / F(U(1) << l)
        u, v = (F(i) + .5) * h, (F(j) + .5) * h
        iu, iv = dr.minimum(U(u), S - 2), dr.minimum(U(v), S - 2)
        fu, fv = u - F(iu), v - F(iv)
        L = [F(0)] * 3
        if n_flat:
            on, first = here & (slot_s >= 0), U(slot_s) * (S * S + _first_cell(len(self.coarse)))
            for a in range(4):
                node = (iu + (a >> 1)) * S + iv + (a & 1)
                w = (fu if a >> 1 else 1 - fu) * (fv if a & 1 else 1 - fv)
                at = (first + dr.select(coarse, S * S + place, node)) * 3
                w = dr.select(coarse, F(1. if a == 0 else 0.), w)
                L = [L[c] + w * dr.gather(F, flat, at + c, on & (~coarse | (a == 0))) for c in range(3)]
        if n_full:
            on, slot = here & (slot_s < 0), U(-1 - slot_s)
            z, p = dr.clamp(real(10), 0., 1.) * (A - 1), dr.clamp(real(11), 0., 1.) * (A - 1)
            iz, ip = dr.minimum(U(z), A - 2), dr.minimum(U(p), A - 2)
            fz, fp = z - F(iz), p - F(ip)
            per = dr.select(on, 1 / (dr.gather(F, self.area, sp, on) * dr.gather(F, self.projected, sb, on)), 0.)
            covered = dr.gather(I, own, slot, on)
            bins, K = slot * NB + sb, _first_cell(len(self.coarse))
            k, X, Y, Z = U(0), F(0), F(0), F(0)
            with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
                loop = Loop("sender nodes", lambda: (k, X, Y, Z))
                while loop(on & (k < dr.select(coarse, U(4), U(16)))):
                    dz, dp, du, dv = (k >> 1) & 1, k & 1, (k >> 3) & 1, (k >> 2) & 1
                    angle = (iz + dz) * A + ip + dp
                    node = (iu + du) * S + iv + dv
                    w = dr.select(dr.eq(dz, 0), 1 - fz, fz) * dr.select(dr.eq(dp, 0), 1 - fp, fp) * dr.gather(F, self.direction, angle)
                    w *= dr.select(coarse, F(1), dr.select(dr.eq(du, 0), 1 - fu, fu) * dr.select(dr.eq(dv, 0), 1 - fv, fv) *
                                   dr.gather(F, self.d_place, slot * (S * S) + node, on & ~coarse))
                    a = ((bins * K + place) * (A * A) + angle) * 3
                    b = ((bins * (S * S) + node) * (A * A) + angle) * 3
                    got = []
                    for c in range(3):
                        x = dr.gather(F, wide, a + c, on & coarse) + dr.gather(F, values, b + c, on & ~coarse & (covered < 0))
                        if bare is not None:
                            d = (((U(covered) * NB + sb) * (S * S) + node) * (A * A) + angle) * 3
                            x += dr.gather(F, bare, d + c, on & ~coarse & (covered >= 0))
                        got.append(x)
                    X, Y, Z = X + w * got[0], Y + w * got[1], Z + w * got[2]
                    k += 1
            L = [L[c] + per * x for c, x in enumerate((X, Y, Z))]
        L = [flux * x for x in L]
        # onto the receiver's cell
        l, i, j = parts(cell)
        place = number(l, i, j)
        with dr.scoped_set_flag(dr.JitFlag.AtomicReduceLocal, False):
            if n_flat:
                on, at = here & (slot_r >= 0), (U(slot_r) * many + place) * 3
                for c in range(3):
                    dr.scatter_reduce(dr.ReduceOp.Add, onto_flat, L[c], at + c, on)
            if n_full:
                on, slot = here & (slot_r < 0), U(-1 - slot_r)
                first = (U(dr.gather(I, base, slot, on)) + rb * U(dr.gather(I, span, slot, on)) + place) * (Ai * Ai)
                ends = [dr.clamp(real(m) + s * real(m + 1), 0., 1.) * (Ai - 1) for m in (6, 8) for s in (-1, 1)]
                lz, hz, lp, hp = ends
                z0, p0 = dr.minimum(U(lz), Ai - 1), dr.minimum(U(lp), Ai - 1)
                nz, np_ = dr.minimum(U(dr.ceil(hz)), Ai - 1) - z0 + 1, dr.minimum(U(dr.ceil(hp)), Ai - 1) - p0 + 1
                k = U(0)
                with dr.scoped_set_flag(dr.JitFlag.LoopRecord, True):
                    loop = Loop("receiver nodes", lambda: (k,))
                    while loop(on & (k < nz * np_)):
                        iz = z0 + k // np_
                        ip = p0 + k % np_
                        w = _interval(lz, hz, F(iz)) * _interval(lp, hp, F(ip))
                        at = (first + iz * Ai + ip) * 3
                        for c in range(3):
                            dr.scatter_reduce(dr.ReduceOp.Add, onto_full, L[c] * w, at + c, on)
                        k += 1
            dr.eval(onto_flat, onto_full)
        return onto_flat.torch(), onto_full.torch()

    def apply(self, outgoing, incident, unread=None, over=False):
        """incident += C outgoing (over: = in place of +=, whatever it holds). unread: [NP] bool, patches on which the result is
        not used; they receive nothing."""
        C, split = self.coupling, self.split
        rel, ex = C.rel, C._exposed()
        rows = entry_rows(rel)
        if not len(rows):
            if over:
                incident.values.zero_()
            return incident
        cells = self._cells(rel, ex, unread)
        flat, full = self._k_apply(rows, self._senders(outgoing, ex), outgoing, cells, rel.car is C.car, unread)
        if len(split.flat_patches):
            if over:
                incident.flat.zero_()
            C._spread(flat, incident, cells["deep"])
        if len(split.full_patches):
            self._onto_full(full, cells, incident, ex, over)
        return incident
