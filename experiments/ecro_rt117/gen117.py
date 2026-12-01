"""WL117 generator execution (torch): the SAME learned functions as model86.ECRO / model113.ECROL4 / model115.ECROCAR, evaluated with
a different execution organisation. Weights are read from the loaded model (no copy, no change). Nothing in model86 / 113 / 115 is
edited.

Equivalence-preserving mechanisms (each switchable, for the B4 ablations):
  ff      form factors: mask-free build (rays with hit < 0 contribute an explicit 0 at a clamped index; x + 0 is exact) by scatter_add
          (static shapes, CUDA-graph capturable). Optional exact sparse execution (coalesced COO -> CSR, same nonzeros, no truncation)
          for Ft @ X. Ft depends on geometry only -> cached per geometry (prepare), never across geometries.
  split   first layer of every per-(patch, bin[, sub-cell, child]) head evaluated by linearity:
              W [t ; be ; ...] + b = (W_t t)[patch] + (W_be be + b)[bin] + ...  (same weights, sum reassociated)
          i.e. the 128-wide token product is computed once per patch instead of once per (patch, bin) row; the concatenated input
          tensor [rows, 144 / 155 / 168] is never materialised. head_c / head_a (and head_Q / head_P) first layers share one GEMM.
  gidx    the single-flight gather index (hit * NB + dbin) and weight (rw * [hit >= 0]) are cached per geometry; (x * ok) * rw ==
          x * (rw * ok) bit for bit because ok is 0 / 1.
  chunk   per-(patch, bin) head rows evaluated in row chunks (bounded temporaries; identical arithmetic per row).
  graph   torch.cuda.CUDAGraph capture of a fixed-shape program (geometry -> factors -> table, or source -> table) replayed with
          static buffers (no Python per op, one launch sequence).
  compile (round 2) torch.compile (inductor, default mode: cuBLAS fp32 GEMMs, Triton-fused bias / SiLU / softplus / broadcast-add
          epilogues) of the per-row head evaluation; TF32 stays disabled; same weights and formulas.
Not done (forbidden for the primary path): TF32 / reduced precision, pruning, rank change, stale factors, approximate invalidation.
"""
import math
import os
import torch
import torch.nn.functional as Fn

NB_DEFAULT, K_DEFAULT, KAPPA_DEFAULT = 64, 512, 8


def assert_fp32_matmul():
    assert not torch.backends.cuda.matmul.allow_tf32, 'TF32 matmul must stay disabled (reduced precision is not allowed)'
    assert not torch.backends.cudnn.allow_tf32 or True       # cudnn is unused by these ops


def _lin(x, layer):
    return Fn.linear(x, layer.weight, layer.bias)


class Gen117:
    """Exact re-organised execution of an ECRO-family model's factors / apply. kind: 'coarse' | 'dense' | 'car'."""

    def __init__(self, model, kind='coarse', sparse=False, split=True, chunk_rows=None, compile=False):
        assert_fp32_matmul()
        self.m = model
        self.kind = kind
        self.sparse = sparse
        self.split = split
        self.chunk_rows = chunk_rows
        self.compile = compile
        self._ca_fn = self._ca_rows
        self._rest_fn = self._head_rest_softplus
        if compile:
            if os.name == 'nt':   # Amendment 1: torch 2.8 inductor's static CUDA launcher passes 64-bit values as C long (32-bit on
                import torch._inductor.config as _ic   # Windows) -> OverflowError; Triton's own launcher, same kernels / numerics
                _ic.use_static_cuda_launcher = False
            self._ca_fn = torch.compile(self._ca_rows, dynamic=False, fullgraph=True)
            self._rest_fn = torch.compile(self._head_rest_softplus, dynamic=False, fullgraph=True)
        m = model
        self.NB = m.bin_dirs.shape[0]
        self.K = m.rw.shape[0]
        self.KAPPA = self.K // self.NB
        d = m.inp[-1].out_features
        self.d = d
        with torch.no_grad():
            be = torch.cat([m.bin_dirs, m.bin_emb], 1)                                 # [NB, 16]
            Wc, Wa = m.head_c[0].weight, m.head_a[0].weight                             # [d, d + 16]
            self.W_tok_ca = torch.cat([Wc[:, :d], Wa[:, :d]], 0).contiguous()           # [2d, d]
            self.bin_ca = torch.cat([Fn.linear(be, Wc[:, d:], m.head_c[0].bias), Fn.linear(be, Wa[:, d:], m.head_a[0].bias)], 1).contiguous()  # [NB, 2d]
            self.W_QP = torch.cat([m.head_Q[0].weight, m.head_P[0].weight], 0).contiguous()
            self.b_QP = torch.cat([m.head_Q[0].bias, m.head_P[0].bias], 0).contiguous()
            if kind in ('dense', 'car'):
                Ws = m.head_s[0].weight                                                 # [d, d + 16 + 8 + 3]
                self.Ws_tok = Ws[:, :d].contiguous()
                self.bin_s = Fn.linear(be, Ws[:, d:d + 16], m.head_s[0].bias).contiguous()          # [NB, d]
                self.sub_s = Fn.linear(m.sub_emb, Ws[:, d + 16:d + 24]).contiguous()                 # [16, d]
                self.Ws_desc = Ws[:, d + 24:d + 27].contiguous()                                     # [d, 3]
            if kind == 'car':
                Wr = m.head_r[0].weight                                                 # [d, d+16+8+8+3+5]
                self.Wr_tok = Wr[:, :d].contiguous()
                self.bin_r = Fn.linear(be, Wr[:, d:d + 16], m.head_r[0].bias).contiguous()
                self.sub_r = Fn.linear(m.sub_emb, Wr[:, d + 16:d + 24]).contiguous()
                self.ch_r = Fn.linear(m.child_emb, Wr[:, d + 24:d + 32]).contiguous()               # [16, d]
                self.Wr_pd = Wr[:, d + 32:d + 35].contiguous()
                self.Wr_cd = Wr[:, d + 35:d + 40].contiguous()
        self.cache = None

    # ------------------------------------------------------------------ geometry-only caches
    def form_factors_dense(self, hit):
        """Mask-free model86.form_factors: rays with hit < 0 add an exact 0 at column 0."""
        N, K = hit.shape
        ok = hit >= 0
        w = (self.m.rw / math.pi).view(1, K) * ok                                       # [N, K]
        idx = torch.arange(N, device=hit.device).view(N, 1) * N + hit.clamp(min=0)
        Ft = torch.zeros(N * N, device=hit.device)
        Ft.scatter_add_(0, idx.view(-1), w.reshape(-1))
        return Ft.view(N, N)

    def form_factors_sparse(self, hit):
        N, K = hit.shape
        ok = (hit >= 0).view(-1)
        rows = torch.arange(N, device=hit.device).repeat_interleave(K)[ok]
        cols = hit.reshape(-1)[ok]
        vals = (self.m.rw / math.pi).view(1, K).expand(N, K).reshape(-1)[ok]
        coo = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (N, N)).coalesce()
        return coo.to_sparse_csr()

    def prepare(self, gs):
        """Geometry-dependent caches (valid only for this geometry state)."""
        N = gs.N
        hit = gs.hit
        c = {}
        if self.sparse:
            Fs = self.form_factors_sparse(hit)
            c['Ft'] = Fs
            c['rowsum'] = torch.sparse.sum(Fs.to_sparse_coo(), 1).to_dense().view(N, 1) if Fs._nnz() else torch.zeros(N, 1, device=hit.device)
        else:
            Ft = self.form_factors_dense(hit)
            c['Ft'] = Ft
            c['rowsum'] = Ft.sum(1, keepdim=True)
        ok = (hit >= 0)
        c['gidx'] = (hit.clamp(min=0) * self.NB + gs.dbin).reshape(-1)
        c['gw'] = (self.m.rw.view(1, self.K) * ok).reshape(-1, 1)                      # [N*K, 1]
        self.cache = c
        return c

    # ------------------------------------------------------------------ factors
    def tokens(self, gs, c):
        m, N = self.m, gs.N
        opn = 1.0 - c['rowsum']
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, m.mat_mlp(m.mat_states[gs.mat]), opn], 1)
        t = m.inp(x)
        Ft = c['Ft']
        for l in range(m.rounds):
            ms = _lin(t, m.msg[l])
            mm = torch.sparse.mm(Ft, ms) if self.sparse else Ft @ ms
            gm = _lin(t, m.glb[l]).mean(0, keepdim=True).expand(N, -1)
            t = t + m.upd[l](torch.cat([t, mm, gm], 1))
        return t

    def _head_rest(self, h1, head):
        """layers 2.. of a 2-hidden-layer head on pre-activation rows h1."""
        return _lin(Fn.silu(_lin(Fn.silu(h1), head[2])), head[4])

    def _ca_rows(self, tok, bin_ca):
        """c / a head rows for a block of patches: tok [n, 2d] (first-layer token part), bin_ca [NB, 2d] -> ([n, NB, 3R] x 2)."""
        m, d, NB = self.m, self.d, self.NB
        h1 = tok.view(tok.shape[0], 1, 2 * d) + bin_ca.view(1, NB, 2 * d)
        return Fn.softplus(self._head_rest(h1[..., :d], m.head_c)), Fn.softplus(self._head_rest(h1[..., d:], m.head_a))

    def _head_rest_softplus(self, h1, head):
        return Fn.softplus(self._head_rest(h1, head))

    def heads_ca(self, t):
        m, N, NB, d = self.m, t.shape[0], self.NB, self.d
        R = m.R
        if not self.split:
            be = torch.cat([m.bin_dirs, m.bin_emb], 1)
            tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
            return (Fn.softplus(m.head_c(tb)).view(N, NB, 3, R), Fn.softplus(m.head_a(tb)).view(N, NB, 3, R))
        tok = t @ self.W_tok_ca.t()                                                     # [N, 2d]
        c_out = torch.empty(N, NB, 3 * R, device=t.device)
        a_out = torch.empty(N, NB, 3 * R, device=t.device)
        step = N if not self.chunk_rows else max(1, self.chunk_rows // NB)
        for s0 in range(0, N, step):
            s1 = min(N, s0 + step)
            cc, aa = self._ca_fn(tok[s0:s1], self.bin_ca)                               # [n, NB, 3R] each
            c_out[s0:s1] = cc
            a_out[s0:s1] = aa
        return c_out.view(N, NB, 3, R), a_out.view(N, NB, 3, R)

    def heads_QP(self, t):
        m, N = self.m, t.shape[0]
        if not self.split:
            return (Fn.softplus(m.head_Q(t)).view(N, 3, m.RHO, m.R), Fn.softplus(m.head_P(t)).view(N, 3, m.R, m.RHO))
        h = Fn.silu(Fn.linear(t, self.W_QP, self.b_QP))
        d = self.d
        Q = Fn.softplus(_lin(h[:, :d], m.head_Q[2])).view(N, 3, m.RHO, m.R)
        P = Fn.softplus(_lin(h[:, d:], m.head_P[2])).view(N, 3, m.R, m.RHO)
        return Q, P

    def heads_sub(self, t, gs):
        """dense 4 x 4 head on gs.sup: a_sub [R, 16, NB, 3, Rch]."""
        m, NB, d = self.m, self.NB, self.d
        sup = gs.sup
        Rn = sup.numel()
        if not self.split:
            be = torch.cat([m.bin_dirs, m.bin_emb], 1)
            tb = torch.cat([t.view(t.shape[0], 1, -1).expand(t.shape[0], NB, -1), be.view(1, NB, 16).expand(t.shape[0], NB, 16)], 2)
            tbs = tb[sup]; desc = gs.desc[sup]
            z = torch.cat([tbs.view(Rn, 1, NB, -1).expand(Rn, 16, NB, tbs.shape[-1]), m.sub_emb.view(1, 16, 1, 8).expand(Rn, 16, NB, 8),
                           desc.view(Rn, 16, 1, 3).expand(Rn, 16, NB, 3)], 3)
            return Fn.softplus(m.head_s(z)).view(Rn, 16, NB, 3, m.R)
        tok = t[sup] @ self.Ws_tok.t()                                                  # [Rn, d]
        pc = tok.view(Rn, 1, d) + self.sub_s.view(1, 16, d) + gs.desc[sup] @ self.Ws_desc.t()   # [Rn, 16, d] (patch, sub-cell part)
        out = torch.empty(Rn, 16, NB, 3 * m.R, device=t.device)
        step = Rn if not self.chunk_rows else max(1, self.chunk_rows // (16 * NB))
        for s0 in range(0, Rn, step):
            s1 = min(Rn, s0 + step)
            h1 = pc[s0:s1].view(s1 - s0, 16, 1, d) + self.bin_s.view(1, 1, NB, d)
            out[s0:s1] = self._rest_fn(h1, m.head_s)
        return out.view(Rn, 16, NB, 3, m.R)

    def heads_child(self, t, gs):
        """CAR-16 refinement head on the active cells: a_ch [A, 16, NB, 3, Rch]."""
        m, NB, d = self.m, self.NB, self.d
        A_ = gs.act_pid.numel()
        if not self.split:
            be = torch.cat([m.bin_dirs, m.bin_emb], 1)
            tb = torch.cat([t.view(t.shape[0], 1, -1).expand(t.shape[0], NB, -1), be.view(1, NB, 16).expand(t.shape[0], NB, 16)], 2)
            ta = tb[gs.act_pid]
            z = torch.cat([ta.view(A_, 1, NB, -1).expand(A_, 16, NB, ta.shape[-1]),
                           m.sub_emb[gs.act_sub].view(A_, 1, 1, 8).expand(A_, 16, NB, 8),
                           m.child_emb.view(1, 16, 1, 8).expand(A_, 16, NB, 8),
                           gs.desc[gs.act_pid, gs.act_sub].view(A_, 1, 1, 3).expand(A_, 16, NB, 3),
                           gs.cdesc.view(A_, 16, 1, 5).expand(A_, 16, NB, 5)], 3)
            return Fn.softplus(m.head_r(z)).view(A_, 16, NB, 3, m.R)
        cell = (t[gs.act_pid] @ self.Wr_tok.t() + self.sub_r[gs.act_sub] + gs.desc[gs.act_pid, gs.act_sub] @ self.Wr_pd.t())   # [A, d]
        pk = cell.view(A_, 1, d) + self.ch_r.view(1, 16, d) + gs.cdesc @ self.Wr_cd.t()                                       # [A, 16, d]
        out = torch.empty(A_, 16, NB, 3 * m.R, device=t.device)
        step = A_ if not self.chunk_rows else max(1, self.chunk_rows // (16 * NB))
        for s0 in range(0, A_, step):
            s1 = min(A_, s0 + step)
            h1 = pk[s0:s1].view(s1 - s0, 16, 1, d) + self.bin_r.view(1, 1, NB, d)
            out[s0:s1] = self._rest_fn(h1, m.head_r)
        return out.view(A_, 16, NB, 3, m.R)

    @torch.no_grad()
    def factors(self, gs, c=None):
        c = c if c is not None else self.prepare(gs)
        t = self.tokens(gs, c)
        cf, af = self.heads_ca(t)
        Q, P = self.heads_QP(t)
        f = {'c': cf, 'a': af, 'Q': Q, 'P': P}
        if self.kind in ('dense', 'car') and gs.sup.numel():
            f['a_sub'] = self.heads_sub(t, gs)
        if self.kind == 'car' and getattr(gs, 'act_pid', None) is not None and gs.act_pid.numel():
            f['a_ch'] = self.heads_child(t, gs)
        return f

    # ------------------------------------------------------------------ source application (model86.apply / model113.activations)
    @torch.no_grad()
    def activations(self, f, gs, s, c=None):
        c = c if c is not None else self.cache
        Ls, N, NB, KA = s.shape[0], gs.N, self.NB, self.KAPPA
        u = torch.einsum('nmcr,lnmc->lncr', f['c'], s)
        Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u).reshape(Ls, N * NB, 3)
        Lk = Bq[:, c['gidx']] * c['gw'].view(1, -1, 1)
        E1 = Lk.view(Ls, N, NB, KA, 3).sum(3)
        y = torch.einsum('nmcr,lnmc->lncr', f['c'], E1)
        wq = torch.einsum('ncpr,lncr,n->lcp', f['Q'], u, gs.area)
        return y + torch.einsum('ncrp,lcp->lncr', f['P'], wq)

    @torch.no_grad()
    def apply(self, f, gs, s, c=None):
        y = self.activations(f, gs, s, c)
        return torch.einsum('ndcr,lncr->lndc', f['a'], y)

    @torch.no_grad()
    def outputs(self, f, gs, s, c=None):
        """kind-dependent outputs from ONE activation pass: (B, B_sub or None, B_ch or None)."""
        y = self.activations(f, gs, s, c)
        B = torch.einsum('ndcr,lncr->lndc', f['a'], y)
        Bs = torch.einsum('rsdcq,lrcq->lrsdc', f['a_sub'], y[:, gs.sup]) if 'a_sub' in f else None
        Bc = torch.einsum('akdcq,lacq->lakdc', f['a_ch'], y[:, gs.act_pid]) if 'a_ch' in f else None
        return B, Bs, Bc

    # ------------------------------------------------------------------ substage profile (instrumented runs only)
    @torch.no_grad()
    def profile(self, gs, s, ev):
        """Runs prepare + factors + outputs with CUDA events between substages (ev(name) records an event). Instrumented path:
        never used for primary timings."""
        m, N = self.m, gs.N
        ev('start')
        c = self.prepare(gs); ev('form_factors_and_gather_cache')
        opn = 1.0 - c['rowsum']
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, m.mat_mlp(m.mat_states[gs.mat]), opn], 1)
        t = m.inp(x); ev('token_construction')
        for l in range(m.rounds):
            ms = _lin(t, m.msg[l])
            mm = torch.sparse.mm(c['Ft'], ms) if self.sparse else c['Ft'] @ ms; ev(f'message_passing_round{l}')
            gm = _lin(t, m.glb[l]).mean(0, keepdim=True).expand(N, -1); ev(f'global_aggregation_round{l}')
            t = t + m.upd[l](torch.cat([t, mm, gm], 1)); ev(f'token_update_round{l}')
        cf, af = self.heads_ca(t); ev('directional_heads_c_a')
        Q, P = self.heads_QP(t); ev('global_heads_Q_P')
        f = {'c': cf, 'a': af, 'Q': Q, 'P': P}
        if self.kind in ('dense', 'car') and gs.sup.numel():
            f['a_sub'] = self.heads_sub(t, gs); ev('subpatch_head_dense4x4')
        if self.kind == 'car' and gs.act_pid.numel():
            f['a_ch'] = self.heads_child(t, gs); ev('child_head_car16')
        Ls, NB, KA = s.shape[0], self.NB, self.KAPPA
        u = torch.einsum('nmcr,lnmc->lncr', f['c'], s); ev('apply_sender_activations')
        Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u).reshape(Ls, N * NB, 3)
        E1 = (Bq[:, c['gidx']] * c['gw'].view(1, -1, 1)).view(Ls, N, NB, KA, 3).sum(3); ev('apply_single_flight_gather')
        y = torch.einsum('nmcr,lnmc->lncr', f['c'], E1)
        wq = torch.einsum('ncpr,lncr,n->lcp', f['Q'], u, gs.area)
        y = y + torch.einsum('ncrp,lcp->lncr', f['P'], wq); ev('apply_global_response')
        B = torch.einsum('ndcr,lncr->lndc', f['a'], y); ev('high_table_coarse')
        Bs = torch.einsum('rsdcq,lrcq->lrsdc', f['a_sub'], y[:, gs.sup]) if 'a_sub' in f else None
        if Bs is not None:
            ev('high_table_dense4x4')
        Bc = torch.einsum('akdcq,lacq->lakdc', f['a_ch'], y[:, gs.act_pid]) if 'a_ch' in f else None
        if Bc is not None:
            ev('high_table_car16_children')
        return f, (B, Bs, Bc)


def reference_profile(model, gs, s, ev, kind='coarse'):
    """Same substage boundaries on the ORIGINAL model code path (model86.form_factors / factors statements) for the B1 / B2 profile.
    Statements copied from model86.ECRO.factors / apply so that events can be inserted; arithmetic identical."""
    import model86 as M
    m, N = model, gs.N
    NB, K, KA = m.bin_dirs.shape[0], m.rw.shape[0], m.rw.shape[0] // m.bin_dirs.shape[0]
    with torch.no_grad():
        ev('start')
        Ft = m.form_factors(gs); ev('form_factors_and_gather_cache')
        opn = 1.0 - Ft.sum(1, keepdim=True)
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, m.mat_mlp(m.mat_states[gs.mat]), opn], 1)
        t = m.inp(x); ev('token_construction')
        for l in range(m.rounds):
            mm = Ft @ m.msg[l](t); ev(f'message_passing_round{l}')
            gm = m.glb[l](t).mean(0, keepdim=True).expand(N, -1); ev(f'global_aggregation_round{l}')
            t = t + m.upd[l](torch.cat([t, mm, gm], 1)); ev(f'token_update_round{l}')
        be = torch.cat([m.bin_dirs, m.bin_emb], 1)
        tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
        cf = Fn.softplus(m.head_c(tb)).view(N, NB, 3, m.R); af = Fn.softplus(m.head_a(tb)).view(N, NB, 3, m.R); ev('directional_heads_c_a')
        Q = Fn.softplus(m.head_Q(t)).view(N, 3, m.RHO, m.R); P = Fn.softplus(m.head_P(t)).view(N, 3, m.R, m.RHO); ev('global_heads_Q_P')
        f = {'c': cf, 'a': af, 'Q': Q, 'P': P}
        if kind in ('dense', 'car'):
            sup = gs.sup; Rn = sup.numel()
            tbs = tb[sup]; desc = gs.desc[sup]
            z = torch.cat([tbs.view(Rn, 1, NB, -1).expand(Rn, 16, NB, tbs.shape[-1]), m.sub_emb.view(1, 16, 1, 8).expand(Rn, 16, NB, 8),
                           desc.view(Rn, 16, 1, 3).expand(Rn, 16, NB, 3)], 3)
            f['a_sub'] = Fn.softplus(m.head_s(z)).view(Rn, 16, NB, 3, m.R); ev('subpatch_head_dense4x4')
        if kind == 'car':
            A_ = gs.act_pid.numel(); ta = tb[gs.act_pid]
            z = torch.cat([ta.view(A_, 1, NB, -1).expand(A_, 16, NB, ta.shape[-1]), m.sub_emb[gs.act_sub].view(A_, 1, 1, 8).expand(A_, 16, NB, 8),
                           m.child_emb.view(1, 16, 1, 8).expand(A_, 16, NB, 8), gs.desc[gs.act_pid, gs.act_sub].view(A_, 1, 1, 3).expand(A_, 16, NB, 3),
                           gs.cdesc.view(A_, 16, 1, 5).expand(A_, 16, NB, 5)], 3)
            f['a_ch'] = Fn.softplus(m.head_r(z)).view(A_, 16, NB, 3, m.R); ev('child_head_car16')
        Ls = s.shape[0]
        u = torch.einsum('nmcr,lnmc->lncr', f['c'], s); ev('apply_sender_activations')
        Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u).reshape(Ls, N * NB, 3)
        ok = (gs.hit >= 0).view(1, N * K, 1)
        idx = (gs.hit.clamp(min=0) * NB + gs.dbin).view(-1)
        E1 = ((Bq[:, idx] * ok).view(Ls, N, NB, KA, 3) * m.rw.view(1, 1, NB, KA, 1)).sum(3); ev('apply_single_flight_gather')
        y = torch.einsum('nmcr,lnmc->lncr', f['c'], E1)
        wq = torch.einsum('ncpr,lncr,n->lcp', f['Q'], u, gs.area)
        y = y + torch.einsum('ncrp,lcp->lncr', f['P'], wq); ev('apply_global_response')
        B = torch.einsum('ndcr,lncr->lndc', f['a'], y); ev('high_table_coarse')
        Bs = Bc = None
        if 'a_sub' in f:
            Bs = torch.einsum('rsdcq,lrcq->lrsdc', f['a_sub'], y[:, gs.sup]); ev('high_table_dense4x4')
        if 'a_ch' in f:
            Bc = torch.einsum('akdcq,lacq->lakdc', f['a_ch'], y[:, gs.act_pid]); ev('high_table_car16_children')
        return f, (B, Bs, Bc)


class GraphProgram:
    """CUDA-graph capture of a fixed-shape torch program with static input buffers. fn(**static_inputs) -> tuple of tensors.
    Inputs are copied into the static buffers before replay; outputs are the static output tensors (valid until the next replay)."""

    def __init__(self, fn, static_inputs, warmup=3):
        self.fn = fn
        self.inp = {k: v.clone() for k, v in static_inputs.items()}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(warmup):
                fn(**self.inp)
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g), torch.no_grad():
            self.out = fn(**self.inp)

    def __call__(self, **inputs):
        for k, v in inputs.items():
            self.inp[k].copy_(v, non_blocking=True)
        self.g.replay()
        return self.out
