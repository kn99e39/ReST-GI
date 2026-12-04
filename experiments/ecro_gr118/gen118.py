"""WL118 generator state management on top of gen117 (weights, operator and arithmetic of gen117 unchanged).

Gen118(model, kind, compile=True)  adds
  * E1 (exact): geometry-invariant token inputs cached per patch: mat_mlp(mat_states[mat]) and log(area) + 3. Valid while the patch's
    material id and area are unchanged (rigid edits); checked by `invariants_valid` and refreshed otherwise. Same operations on the
    same values as gen117 -> identical tokens.
  * token pass that also returns the per-patch relative change of the final token against a reference token buffer t_ref (A).
  * row-subset head evaluation (A): heads c / a / Q / P (and a_sub / a_ch) on a subset of patch rows, scattered into resident factor
    buffers; the rows are padded to a bucket size by repeating an index (same value written twice) so that each bucket is one static
    shape (CUDA-graph capturable). Heads are row-independent functions of the final token, so recomputed rows are exactly gen117's.
Nothing here changes the operator: apply / outputs are gen117's on whatever factor buffers are resident.
"""
import math
import torch
import gen117 as G


class Gen118(G.Gen117):
    def __init__(self, model, kind='coarse', **kw):
        super().__init__(model, kind, **kw)
        self.inv = None                 # {'mf': [N,16], 'la': [N,1], 'mat': [N], 'area': [N]}

    # ------------------------------------------------------------------------------------------ E1: geometry-invariant inputs
    @torch.no_grad()
    def set_invariants(self, gs):
        m = self.m
        self.inv = {'mf': m.mat_mlp(m.mat_states[gs.mat]).contiguous(), 'la': (torch.log(gs.area).view(gs.N, 1) + 3.0).contiguous(),
                    'mat': gs.mat.clone(), 'area': gs.area.clone()}

    def invariants_valid(self, gs):
        return self.inv is not None and self.inv['mat'].shape == gs.mat.shape and torch.equal(self.inv['mat'], gs.mat) and \
            torch.equal(self.inv['area'], gs.area)

    def tokens(self, gs, c):
        """gen117.tokens with the cached invariant inputs (identical values -> identical tokens)."""
        if self.inv is None:
            return super().tokens(gs, c)
        m, N = self.m, gs.N
        opn = 1.0 - c['rowsum']
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, self.inv['la'], self.inv['mf'], opn], 1)
        t = m.inp(x)
        Ft = c['Ft']
        for l in range(m.rounds):
            ms = G._lin(t, m.msg[l])
            mm = torch.sparse.mm(Ft, ms) if self.sparse else Ft @ ms
            gm = G._lin(t, m.glb[l]).mean(0, keepdim=True).expand(N, -1)
            t = t + m.upd[l](torch.cat([t, mm, gm], 1))
        return t

    # ------------------------------------------------------------------------------------------ A: token change and row-subset heads
    @staticmethod
    def token_change(t, t_ref):
        return (t - t_ref).norm(dim=1) / t_ref.norm(dim=1).clamp(min=1e-30)

    @torch.no_grad()
    def heads_rows(self, t, idx, gs=None):
        """heads on rows idx (LongTensor [n]) of the final token t: dict of row blocks (c, a, Q, P; a_sub on the same patches for dense
        / car kinds, since sup = arange(N) there)."""
        tr = t.index_select(0, idx)
        f = {}
        f['c'], f['a'] = self.heads_ca(tr)
        f['Q'], f['P'] = self.heads_QP(tr)
        if self.kind in ('dense', 'car') and gs is not None and gs.sup.numel():
            assert gs.sup.numel() == gs.N, 'row-subset a_sub assumes sup = arange(N)'
            g2 = type('S', (), {})()
            g2.sup = torch.arange(idx.numel(), device=t.device); g2.desc = gs.desc.index_select(0, idx)
            f['a_sub'] = self.heads_sub(tr, g2)
        return f

    @staticmethod
    def scatter_rows(F, rows, idx):
        for k, v in rows.items():
            F[k].index_copy_(0, idx, v)


def buckets(N, lo=64, ratio=math.sqrt(2)):
    """static row-count buckets lo, lo*ratio, ... , N."""
    b, x = [], float(lo)
    while int(round(x)) < N:
        b.append(int(round(x))); x *= ratio
    b.append(N)
    return sorted(set(b))


def pad_idx(idx, b):
    n = idx.numel()
    if n == b:
        return idx
    return torch.cat([idx, idx[:1].expand(b - n)])
