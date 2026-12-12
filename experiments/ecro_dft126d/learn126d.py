"""WL126D Stage C1: learned functional H2 chain on the qualified C0 workload.

    alpha = FunctionalSourceEncoding(source)         WL125B 7x7 spatial x 3x3 within-bin hat moments
    b     = LearnedFunctionalSender(alpha)           local441 outgoing (3x3 spatial x 7x7 angular per bin)
    e     = QualifiedGeometryCoupling(G, b)          b evaluated at the half-A dense bank endpoints, P4L
    T     = LearnedFunctionalReceiver(e)             21 receiver test functionals (Stage B'' actions)

The learned operators are linear in their input. The sender is a sum of R separable terms
S_r(x_o, x_i) A_r(w_i, w_o): S an MLP over node-pair geometry, A an MLP over direction pairs
(full) or a rank-r product U(w_i) V(w_o). The scalar chain is the same family evaluated on
patch-centre / bin-centre nodes (native scalar s in, one value per native address out, P1
incident, bin-centre receiver), so the arms differ only in input information, output
capacity, angular operator structure and supervision.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.utils.checkpoint
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import workload126d as W  # noqa: E402
from workload126d import COLS, DEV, NB, FAMILIES, t, F, U, dr, mi  # noqa: E402
from ports126 import BASES, configure, json_write, local_stencil  # noqa: E402

LOCAL441 = BASES["A4_local441"]
KINDS = ("diffuse", "shifted", "narrow", "correlated")
TWO_PI = 2 * math.pi


# ------------------------------------------------------------------ nodes ---

def unit(z, phi):
    r = np.sqrt(np.clip(1 - z * z, 0, None))
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), -1)


def source_angles(functional):
    """Within-bin source nodes (WL125B features: cz, cp on a 3-point grid) or bin centres."""
    iz, ip = np.divmod(np.arange(NB), 16)
    if not functional:
        return unit((iz + 0.5) / 4, (ip + 0.5) * TWO_PI / 16 - math.pi), np.zeros(NB)
    c = np.array([0.0, 0.5, 1.0])
    m = np.array([0.25, 0.5, 0.25])
    z = (iz[:, None, None] + c[None, :, None] + 0 * c[None, None, :]) / 4
    ph = (ip[:, None, None] + c[None, None, :] + 0 * c[None, :, None]) * TWO_PI / 16 - math.pi
    mass = np.broadcast_to(m[:, None] * m[None, :], (NB, 3, 3))
    return unit(z, ph).reshape(-1, 3), np.log(mass).reshape(-1)


def output_angles(functional):
    """local441 angular nodes (7 x 7 per bin, ports126.local_stencil z mapping) or bin centres."""
    r, p = np.divmod(np.arange(NB), 16)
    if not functional:
        return unit((r + 0.5) / 4, (p + 0.5) * TWO_PI / 16 - math.pi)
    k = np.arange(7) / 6
    zz = np.broadcast_to(k[None, :, None], (NB, 7, 7))
    pp = np.broadcast_to(k[None, None, :], (NB, 7, 7))
    rr = r[:, None, None] + 0 * zz
    z = np.where(rr > 0, (rr + zz) / 4, np.where(zz < 0.5, 2 * zz - 1, (zz - 0.5) / 2))
    ph = (p[:, None, None] + pp) * TWO_PI / 16 - math.pi
    return unit(z, ph).reshape(-1, 3)


def spatial_nodes(ctx, patches, n):
    """World positions, local normals and patch frames of an n x n node grid (n = 1: centre)."""
    g = np.array([0.5]) if n == 1 else np.linspace(0, 1, n)
    a, b = np.meshgrid(g, g, indexing="ij")
    a, b = a.ravel(), b.ravel()
    pid = np.repeat(np.asarray(patches), len(a))
    aa, bb = np.tile(a, len(patches)), np.tile(b, len(patches))
    P = U(pid.astype(np.uint32))
    p, nn_, (tt, bv, nz) = ctx.patch_point(P, F(aa.astype(np.float32)), F(bb.astype(np.float32)))
    col = lambda v: W.as_columns(v.x, v.y, v.z)
    if n == 1:
        mass = np.zeros(len(pid))
    else:
        w1 = np.full(n, 1.0)
        w1[[0, -1]] = 0.5
        w1 /= w1.sum()
        mass = np.log(np.tile(np.outer(w1, w1).ravel(), len(patches)))
    return dict(pos=col(p), nrm=col(nn_), t=col(tt), b=col(bv), n=col(nz), pid=pid, mass=mass)


def spatial_features(out, src):
    d = src["pos"][None] - out["pos"][:, None]
    local = np.stack([(d * out[k][:, None]).sum(-1) for k in ("t", "b", "n")], -1)
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    cosn = (out["nrm"][:, None] * src["nrm"][None]).sum(-1, keepdims=True)
    same = (out["pid"][:, None] == src["pid"][None])[..., None].astype(np.float64)
    mass = np.broadcast_to(src["mass"][None, :, None], dist.shape)
    return np.concatenate((local * 10, dist * 10, cosn, same, mass), -1).astype(np.float32)


def angular_features(wi, mi_, wo):
    mir = wi * np.array([-1, -1, 1])
    h = wi[:, None] + wo[None]
    h = h / np.linalg.norm(h, axis=-1, keepdims=True).clip(1e-6)
    dot = (wo[None] * mir[:, None]).sum(-1, keepdims=True)
    A = np.broadcast_to(wi[:, None], (len(wi), len(wo), 3))
    B = np.broadcast_to(wo[None], (len(wi), len(wo), 3))
    M = np.broadcast_to(mi_[:, None, None], dot.shape)
    hz = h[..., 2:3]
    # log-proximity to the mirror direction and of the half vector to the normal: sharp glossy lobes
    # are smooth in these coordinates (same features for every arm)
    sharp = np.concatenate((np.log(1 - dot + 1e-3), np.log(1 - hz + 1e-3)), -1)
    return np.concatenate((A, B, dot, hz, M, sharp), -1).astype(np.float32)


# ----------------------------------------------------------------- models ---

def mlp(i, o, width=64, depth=3):
    layers, d = [], i
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def chunked(f, x, rows=1 << 19):
    """f over the pair grid x [a, b, d] in checkpointed chunks of rows pairs (identical values; the
    backward recomputes one chunk at a time)."""
    flat = x.reshape(-1, x.shape[-1])
    if not torch.is_grad_enabled():
        return torch.cat([f(c) for c in flat.split(rows)]).reshape(*x.shape[:-1], -1)
    out = [torch.utils.checkpoint.checkpoint(f, c, use_reentrant=False) for c in flat.split(rows)]
    return torch.cat(out).reshape(*x.shape[:-1], -1)


ARMS = {
    # name: (functional input, functional output, angular structure)
    "SS": (False, False, "full"),
    "SS_r16": (False, False, 16),
    "SF": (False, True, "full"),
    "FS": (True, False, "full"),
    "FF_r16": (True, True, 16),
    "FF_r256": (True, True, 256),
    "FF": (True, True, "full"),
}


class Sender(nn.Module):
    def __init__(self, geo, arm, R=2):
        super().__init__()
        fin, fout, ang = ARMS[arm]
        self.fin, self.fout, self.ang, self.R = fin, fout, ang, R
        src = geo["src_f"] if fin else geo["src_s"]
        out = geo["out_f"] if fout else geo["out_s"]
        wi, mi_ = source_angles(fin)
        wo = output_angles(fout)
        self.register_buffer("Fs", t(spatial_features(out, src)))
        self.n_os, self.n_is = self.Fs.shape[:2]
        self.n_ia, self.n_oa = len(wi), len(wo)
        self.S = mlp(self.Fs.shape[-1], R)
        if ang == "full":
            self.register_buffer("Fa", t(angular_features(wi, mi_, wo)))
            self.A = mlp(self.Fa.shape[-1], R * 3)
        else:
            self.register_buffer("Fi", t(np.concatenate((wi, mi_[:, None]), -1)))
            self.register_buffer("Fo", t(wo))
            self.Ui = mlp(4, R * ang * 3)
            self.Vo = mlp(3, R * ang * 3)
        with torch.no_grad():                       # start from small positive kernels
            self.S[-1].bias.fill_(-3.0)
            if ang == "full":
                self.A[-1].bias.fill_(-3.0)
            else:                                   # same initial angular kernel scale as exp(-3):
                b0 = math.log(math.expm1(math.exp(-1.5)))   # softplus(b0)^2 = exp(-3), b0 = -1.386
                self.Ui[-1].bias.fill_(b0)
                self.Vo[-1].bias.fill_(b0)

    def kernels(self):
        # kernel MLPs are recomputed in backward (activation checkpointing: same values, less memory)
        S = nn.functional.softplus(chunked(self.S, self.Fs))                    # [os, is, R]
        if self.ang == "full":
            A = torch.exp(chunked(self.A, self.Fa).clamp(max=30)).reshape(self.n_ia, self.n_oa, self.R, 3)
        else:
            u = nn.functional.softplus(self.Ui(self.Fi)).reshape(self.n_ia, self.R, self.ang, 3)
            v = nn.functional.softplus(self.Vo(self.Fo)).reshape(self.n_oa, self.R, self.ang, 3)
            A = torch.einsum("irlc,orlc->iorc", u, v) / self.ang
        return S, A

    def forward(self, x):
        """x [B, n_is, n_ia, 3] -> b [B, n_os, n_oa, 3]."""
        S, A = self.kernels()
        Y = torch.einsum("oir,bijc->borjc", S, x)
        return torch.einsum("borjc,jkrc->bokc", Y, A)


class Receiver(nn.Module):
    """T[r, j, c] = albedo[r, c] sum_n m_n g_j(node_n) e[r, n, c].

    m_n is the bank quadrature measure of node n (the mean over receivers of the cosine-weighted
    sample mass of the local441 hat, or of the native bin: geometry only, no radiance), g = MLP over
    the node's in-bin coordinates, spatial position and direction (with sin / cos features: 4 octaves of
    a, b, z and 8 azimuth harmonics): a learned response density integrated with the
    measure of the coefficient space it reads. g = exp(MLP) >= 0 (the test functionals are
    non-negative responses). The scalar receiver has only 64 nodes; it uses a free per-bin log
    density (the optimum of the family on the scalar space, reached reliably; the MLP on 64 bin
    centres can stall in a collapsed-lobe minimum), so the scalar comparison is not weakened by
    optimisation."""

    def __init__(self, functional, mass):
        super().__init__()
        self.functional = functional
        r, p = np.divmod(np.arange(NB), 16)
        if functional:
            k = np.arange(7) / 6
            g3 = np.linspace(0, 1, 3)
            sa, sb = np.meshgrid(g3, g3, indexing="ij")
            zz, pp = np.meshgrid(k, k, indexing="ij")
            wo = output_angles(True).reshape(NB, 49, 3)
            parts = [np.broadcast_to(sa.ravel()[None, :, None], (NB, 9, 49)), np.broadcast_to(sb.ravel()[None, :, None], (NB, 9, 49)),
                     np.broadcast_to(zz.ravel()[None, None], (NB, 9, 49)), np.broadcast_to(pp.ravel()[None, None], (NB, 9, 49)),
                     np.broadcast_to(r[:, None, None] / 3, (NB, 9, 49))]
            dirs = np.broadcast_to(wo[:, None], (NB, 9, 49, 3))
        else:
            parts = [np.full(NB, 0.5)] * 4 + [r / 3]
            dirs = output_angles(False)
        phi = np.arctan2(dirs[..., 1], dirs[..., 0])
        z = dirs[..., 2]
        four = [f(np.pi * 2 ** k * x) for x in (parts[0], parts[1], z) for k in range(4) for f in (np.sin, np.cos)]
        four += [f(m * phi) for m in range(1, 9) for f in (np.sin, np.cos)]
        feat = np.stack(parts + [z] + four, -1)
        feat = feat.reshape(-1, feat.shape[-1])
        self.register_buffer("feat", t(feat.astype(np.float32)))
        self.register_buffer("mass", mass.float().reshape(-1))
        if functional:
            self.W = mlp(feat.shape[-1], 7, width=128)
            with torch.no_grad():                   # start from a constant density
                self.W[-1].weight.zero_()
                self.W[-1].bias.fill_(-1.0)
        else:                                       # 64 bins: the free per-bin density is the optimal scalar readout
            self.theta = nn.Parameter(torch.full((NB, 7), -1.0))

    def weights(self):
        log_g = self.W(self.feat) if self.functional else self.theta
        return torch.exp(log_g.clamp(max=30)) * self.mass[:, None]              # [nodes, 7], non-negative

    def forward(self, e, albedo):
        """e [B, n_recv, nodes, 3] -> T [B, n_recv, 21]."""
        T = torch.einsum("nj,brnc->brjc", self.weights(), e) * albedo[None, :, None, :]
        return T.reshape(*T.shape[:2], 21)


# ----------------------------------------------------------------- data ---

class Group:
    """One sender cohort: its families, regenerated banks, coupling and projections."""

    def __init__(self, co, families, c0_root, c0_seed_base):
        self.co = co
        self.c0_seed_base = c0_seed_base
        self.families = families
        self.data, self.configs = {}, {}
        for f in families:
            d = dict(np.load(Path(c0_root) / f"c0_{f}.npz"))
            assert list(d["geometry_digest"]) == co.geometry_digest(), f"bank regeneration mismatch {f}"
            self.data[f] = d
            self.configs[f] = json.loads(str(d["configs"]))
        first = self.data[families[0]]
        for f in families[1:]:
            assert np.array_equal(self.data[f]["sender_q"], first["sender_q"])
        ctx = co.ctx
        self.geo = dict(src_f=spatial_nodes(ctx, co.source_patches, 7), src_s=spatial_nodes(ctx, co.source_patches, 1),
                        out_f=spatial_nodes(ctx, co.patches, 3), out_s=spatial_nodes(ctx, co.patches, 1))
        self.lut = {int(q): i for i, q in enumerate(co.patches)}
        self.albedo = co.albedo
        self._hits = {}
        self._coupling()
        self._queries()

    def items(self, f, splits):
        return [(f, c) for c, cfg in enumerate(self.configs[f]) if cfg["split"] in splits]

    # -- inputs
    def inputs(self, f, idx, functional):
        d = self.data[f]
        P = len(self.co.source_patches)
        if not functional:
            return t(d["s"][idx]).reshape(len(idx), P, NB, 3)
        out = []
        for c in idx:
            k = slice(d["atom_offsets"][c], d["atom_offsets"][c + 1])
            alpha, _ = W.encode_local(t(d["slot"][k], torch.long), t(d["uv"][k]), t(d["power"][k]), self.co.source_patches)
            out.append(alpha.reshape(P, NB, 49, 9, 3).permute(0, 2, 1, 3, 4).reshape(P * 49, NB * 9, 3))
        return torch.stack(out)

    # -- sender queries
    def _queries(self):
        d = self.data[self.families[0]]
        self.q_pid = t(np.array([self.lut[int(p)] for p in d["sender_pid"]]), torch.long)
        self.q_b = t(d["sender_b"], torch.long)
        ix, w = local_stencil(t(d["sender_q"]), self.q_b, LOCAL441)
        self.Qq = evaluation_matrix(self.q_pid, self.q_b, ix, w, len(self.co.patches))

    def at_queries(self, b, functional):
        """b [B, n_os, n_oa, 3] -> sender-query values [B, Nq, 3]."""
        if not functional:
            return b.reshape(b.shape[0], -1, NB, 3)[:, self.q_pid, self.q_b]
        return apply_rows(self.Qq, to_local441(b, len(self.co.patches)))

    # -- coupling: half-A bank endpoints and receiver projections
    def _coupling(self):
        half = self.co.halves[0]
        tg = half["targets"]
        banks = half["banks"]
        src = np.concatenate([bk["src"] for bk in banks])
        self.h_src = t(np.array([self.lut[int(p)] for p in src]), torch.long)
        self.h_sb = t(np.concatenate([bk["sb"] for bk in banks]), torch.long)
        sq = t(np.concatenate([bk["sq"] for bk in banks]))
        ix, w = local_stencil(sq, self.h_sb, LOCAL441)
        self.Qh = evaluation_matrix(self.h_src, self.h_sb, ix, w, len(self.co.patches))
        n = tg.n
        self.n_recv = n
        H = len(self.h_src)
        hr, hc = tg.hit_r, tg.hit_c
        rows_m, vals_m, rows_1, vals_1, seen, mass_f, mass_s = [], [], [], [], [], [], []
        for r in range(n):
            q, w = tg.q[r], tg.w[r]
            bn = torch.as_tensor(np.concatenate([bk["bn"].reshape(n, -1)[r] for bk in banks]), device=DEV).long()
            ix, hw = local_stencil(q, bn, LOCAL441)
            key = bn[:, None] * 441 + ix
            mass = torch.zeros(NB * 441, device=DEV, dtype=torch.float64).index_add_(0, key.reshape(-1), (hw * w[:, None]).reshape(-1).double())
            bmass = torch.zeros(NB, device=DEV, dtype=torch.float64).index_add_(0, bn, w.double())
            mb = mass.reshape(NB, 441)
            sn = mb > mb.amax(-1, keepdim=True).clamp_min(1e-30) * 1e-6
            seen.append(sn)
            mass_f.append((mass.reshape(NB, 441) * sn).float())
            mass_s.append(bmass.float())
            hits = torch.nonzero(hr == r).squeeze(1)
            cols = hc[hits]
            kk = key[cols]                                                           # [h,16]
            vv = (hw[cols] * w[cols, None]).double() / mass[kk].clamp_min(1e-30)
            rows_m.append((r * NB * 441 + kk).reshape(-1))
            vals_m.append((vv * sn.reshape(-1)[kk]).reshape(-1))
            rows_1.append(r * NB + bn[cols])
            vals_1.append(w[cols].double() / bmass[bn[cols]].clamp_min(1e-30))
            hit_ids = hits
            if r == 0:
                cols_m, cols_1 = [], []
            cols_m.append(hit_ids[:, None].expand(-1, 16).reshape(-1))
            cols_1.append(hit_ids)
        self.Pm = torch.sparse_coo_tensor(torch.stack((torch.cat(rows_m), torch.cat(cols_m))), torch.cat(vals_m).float(),
                                          (n * NB * 441, H)).coalesce().to_sparse_csr()
        self.P1 = torch.sparse_coo_tensor(torch.stack((torch.cat(rows_1), torch.cat(cols_1))), torch.cat(vals_1).float(),
                                          (n * NB, H)).coalesce().to_sparse_csr()
        self.seen = torch.stack(seen)                                                # [n,64,441]
        mf, ms = torch.stack(mass_f).mean(0), torch.stack(mass_s).mean(0)
        self.node_mass = {True: mf / ms.sum(), False: ms / ms.sum()}                 # same total measure

    def couple(self, b, functional):
        """b [B, n_os, n_oa, 3] -> incident hit values y [B, H, 3]."""
        if not functional:
            return b.reshape(b.shape[0], -1, NB, 3)[:, self.h_src, self.h_sb]
        return apply_rows(self.Qh, to_local441(b, len(self.co.patches)))

    def project(self, y, functional):
        """Receiver incident state: P4L [B, n, 28224, 3] or P1 [B, n, 64, 3] (linear in y)."""
        B, H, _ = y.shape
        Y = y.permute(1, 0, 2).reshape(H, B * 3)
        e1 = (self.P1 @ Y).reshape(self.n_recv, NB, B, 3).permute(2, 0, 1, 3)
        if not functional:
            return e1
        em = (self.Pm @ Y).reshape(self.n_recv, NB, 441, B, 3).permute(3, 0, 1, 2, 4)
        e = torch.where(self.seen[None, ..., None], em, e1[:, :, :, None, :])
        return e.reshape(B, self.n_recv, NB * 441, 3)

    def physical_hits(self, f, c):
        """Half-A physical incident hit values of configuration c, regenerated with the C0 seed,
        checked against the stored half-A targets once and kept on the host (returned on DEV)."""
        if (f, c) in self._hits:
            return self._hits[(f, c)].to(DEV)
        d = self.data[f]
        if "hits_a" in d:
            y = t(d["hits_a"][c])
        else:
            seed = self.c0_seed_base + list(FAMILIES).index(f) * 104729 + c * 7919
            halves, _ = self.co.values(FAMILIES[f]["kind"], self.configs[f][c], seed=seed)
            y = halves[0]
        T = self.co.halves[0]["targets"](y).cpu().numpy()
        ref = d["T"][c, 0]
        err = float(np.abs(T - ref).sum() / max(np.abs(ref).sum(), 1e-30))
        assert err < 1e-4, f"physical hit regeneration mismatch {f} {c}: {err}"
        self._hits[(f, c)] = y.cpu()
        return y

    def below_horizon(self):
        """Share of the local441 stencil weight on row-0 nodes below the patch horizon (z index < 3 of 7,
        z < 0): bank directions in the lowest native row that the stencil extrapolates. Sender side:
        |Qh| weight over the bank hits. Receiver side: |Pm| row entries weighted by the receiver node
        quadrature measure m_n (Pm rows are normalised per seen hat). Diagnostic only."""
        out = {}
        for name, M, width in (("sender_Qh", self.Qh, None), ("receiver_Pm_measure", self.Pm, NB * 441)):
            C = M.to_sparse_coo().coalesce()
            key = C.indices()[1] if width is None else C.indices()[0] % width
            if width is None:
                key = key % (NB * 441)
            bn, ix = key // 441, key % 441
            zz = (ix % 49) // 7
            w = C.values().abs().double()
            if width is not None:
                w = w * self.node_mass[True].double().reshape(-1)[key]
            row0 = bn < 16
            out[name] = dict(row0_share=float(w[row0].sum() / w.sum()), below_share=float(w[row0 & (zz < 3)].sum() / w.sum()))
        return out


def evaluation_matrix(pid, bn, ix, w, P):
    """Sparse rows evaluating local441 coefficients [P*64*441] at (patch, bin, stencil) queries."""
    rows = torch.arange(len(pid), device=DEV)[:, None].expand(-1, ix.shape[1])
    cols = (pid[:, None] * NB + bn[:, None]) * 441 + ix
    return torch.sparse_coo_tensor(torch.stack((rows.reshape(-1), cols.reshape(-1))), w.reshape(-1).float(),
                                   (len(pid), P * NB * 441)).coalesce().to_sparse_csr()


def apply_rows(Q, coef):
    """coef [B, P, 64, 441, 3] -> Q @ coef per batch and channel, [B, rows, 3]."""
    B = coef.shape[0]
    X = coef.permute(1, 2, 3, 0, 4).reshape(-1, B * 3)
    return (Q @ X).reshape(-1, B, 3).permute(1, 0, 2)


def to_local441(b, P):
    """Sender output nodes [B, P*9, 64*49, 3] -> local441 coefficients [B, P, 64, 441, 3]."""
    B = b.shape[0]
    return b.reshape(B, P, 9, NB, 49, 3).permute(0, 1, 3, 2, 4, 5).reshape(B, P, NB, 441, 3)


# --------------------------------------------------------------- training ---

def rel_l1(pred, ref):
    return ((pred - ref).abs().sum() / ref.abs().sum().clamp_min(1e-30))


def per_config_mse(pred, ref):
    dims = tuple(range(1, pred.dim()))
    return ((pred - ref).square().sum(dims) / ref.square().sum(dims).clamp_min(1e-30)).mean()


def kind_l1(pred, ref):
    """Mean over the four action kinds of the batch-pooled relative L1 (T [B, n, 21]); pooled like the
    evaluation, because a single configuration can have a vanishing lobe reference. A kind's
    denominator is floored at 1e-3 of the all-column magnitude per column, so kinds that carry
    almost no signal (e.g. floor lobes at 1e-9) cannot dominate the shared weights."""
    out = 0.0
    total = ref.abs().sum() / ref.shape[-1]
    for k in KINDS:
        v = COLS[k]
        cols = v.stop - v.start
        out = out + (pred[..., v] - ref[..., v]).abs().sum() / torch.maximum(ref[..., v].abs().sum(), 1e-3 * cols * total).clamp_min(1e-30)
    return out / len(KINDS)


def family_l1(pred, ref, fam):
    """Mean over the families present of kind_l1 pooled within the family: every family of a
    group or cohort carries the same weight whatever its magnitude or configuration count."""
    out, labels = 0.0, sorted(set(fam))
    for f in labels:
        idx = torch.tensor([i for i, x in enumerate(fam) if x == f], device=pred.device)
        out = out + kind_l1(pred[idx], ref[idx])
    return out / len(labels)


class Stratified:
    """Batch sampler: each step draws batch / (number of families) configurations of every family
    (without replacement within the family); one family reproduces the unstratified draw."""

    def __init__(self, train, batch, seed):
        self.rng = np.random.default_rng(seed)
        self.train = train
        fams = sorted({f for f, _ in train}, key=list(FAMILIES).index)
        self.by = [[i for i, (f, _) in enumerate(train) if f == fam] for fam in fams]
        self.k = max(1, batch // len(fams))

    def draw(self):
        out = []
        for ix in self.by:
            out += [self.train[ix[j]] for j in self.rng.choice(len(ix), size=min(self.k, len(ix)), replace=False)]
        return out


def finite_history(hist, step, loss, *parts):
    """Record the loss (and its parts); False (stop training) at the first non-finite value. A
    non-finite run is reported as such, never rescued."""
    value = loss.item()
    hist.append((step, value) + tuple(p_.item() for p_ in parts))
    if step % 1000 == 0:
        print("  step", step, round(value, 4), flush=True)
    return math.isfinite(value)


def train_sender(group, arm, train, steps, seed, lr, batch):
    """Modular sender supervision: per-configuration relative squared error to the physical C0
    sender-query values plus the family-balanced action loss of the coupled output read by the
    exact half-A receiver test functionals against T half A (training only; the composed chain is
    always read by the learned receiver)."""
    torch.manual_seed(seed)
    fin, fout, _ = ARMS[arm]
    model = Sender(group.geo, arm).to(DEV)
    tg = group.co.halves[0]["targets"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    sampler = Stratified(train, batch, seed)
    cache = {}
    hist = []
    for step in range(steps):
        fam = sampler.draw()
        x = torch.cat([cached_input(group, cache, f, c, fin) for f, c in fam])
        y = torch.stack([t(group.data[f]["sender"][c]) for f, c in fam])
        T = torch.stack([t(group.data[f]["T"][c, 0]) for f, c in fam])
        b = model(x)
        lq = per_config_mse(group.at_queries(b, fout), y)
        hy = group.couple(b, fout)
        la = family_l1(torch.stack([tg(hy[j]) for j in range(len(fam))]), T, [f for f, _ in fam])
        loss = lq + la
        if (step % 200 == 0 or step == steps - 1) and not finite_history(hist, step, loss, lq, la):
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model, hist


def cached_input(group, cache, f, c, functional):
    key = (f, c, functional)
    if key not in cache:
        cache[key] = group.inputs(f, [c], functional)
    return cache[key]


def train_receiver(group, functional, train, steps, seed, lr, hits):
    """Full-batch training on the projected physical half-A states of the receiver configurations
    (stored node-major, so one matmul per step); family-balanced loss."""
    torch.manual_seed(seed)
    model = Receiver(functional, group.node_mass[functional]).to(DEV)
    nodes = group.node_mass[functional].numel()
    Et = torch.empty(nodes, len(train), group.n_recv * 3, device=DEV)            # [nodes, N, n*3], filled in place
    for k, it in enumerate(train):
        Et[:, k] = group.project(hits[it].to(DEV)[None], functional)[0].permute(1, 0, 2).reshape(nodes, -1)
    Et = Et.reshape(nodes, -1)
    T = torch.stack([t(group.data[f]["T"][c, 0]) for f, c in train])
    fam = [f for f, _ in train]
    alb = group.albedo[None, :, None, :]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    hist = []
    for step in range(steps):
        Wn = model.weights()
        pred = (Wn.T @ Et).reshape(7, len(train), group.n_recv, 3).permute(1, 2, 0, 3) * alb
        loss = family_l1(pred.reshape(len(train), group.n_recv, 21), T, fam)
        if (step % 200 == 0 or step == steps - 1) and not finite_history(hist, step, loss):
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    del Et
    return model, hist


def train_e2e(group, arm, train, steps, seed, lr, batch):
    """Supervision attribution: sender and receiver trained jointly on half-A targets only."""
    torch.manual_seed(seed)
    fin, fout, _ = ARMS[arm]
    snd = Sender(group.geo, arm).to(DEV)
    rcv = Receiver(fout, group.node_mass[fout]).to(DEV)
    opt = torch.optim.Adam(list(snd.parameters()) + list(rcv.parameters()), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    sampler = Stratified(train, batch, seed)
    cache, hist = {}, []
    for step in range(steps):
        fam = sampler.draw()
        x = torch.cat([cached_input(group, cache, f, c, fin) for f, c in fam])
        T = torch.stack([t(group.data[f]["T"][c, 0]) for f, c in fam])
        pred = rcv(group.project(group.couple(snd(x), fout), fout), group.albedo)
        loss = family_l1(pred, T, [f for f, _ in fam])
        if (step % 200 == 0 or step == steps - 1) and not finite_history(hist, step, loss):
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return snd, rcv, hist


# -------------------------------------------------------------- evaluation ---

def kind_errors(P, T):
    return {k: float(np.abs(P[..., v] - T[..., v]).sum() / max(np.abs(T[..., v]).sum(), 1e-30)) for k, v in COLS.items()}


@torch.no_grad()
def evaluate_arm(group, snd, rcv, arm, items, chunk=4):
    """Composed chain on held configurations, scored against half-B targets, plus diagnostics."""
    fin, fout, _ = ARMS[arm]
    comp, analytic, physrc, sq_num, sq_den, ref = [], [], [], 0.0, 0.0, []
    tg = group.co.halves[0]["targets"]
    for i in range(0, len(items), chunk):
        part = items[i:i + chunk]
        x = torch.cat([group.inputs(f, [c], fin) for f, c in part])
        b = snd(x)
        y = group.couple(b, fout)
        comp.append(rcv(group.project(y, fout), group.albedo).cpu().numpy())
        analytic.append(np.stack([tg(y[j]).cpu().numpy() for j in range(len(part))]))
        yq = group.at_queries(b, fout)
        for j, (f, c) in enumerate(part):
            ys = t(group.data[f]["sender"][c])
            sq_num += float((yq[j] - ys).abs().sum())
            sq_den += float(ys.abs().sum())
            yp = group.physical_hits(f, c)
            physrc.append(rcv(group.project(yp[None], fout), group.albedo)[0].cpu().numpy())
            ref.append(group.data[f]["T"][c, 1])
    ref = np.stack(ref)
    prec = np.stack([group.data[f]["T"][c, 0] for f, c in items])
    return dict(composed=kind_errors(np.concatenate(comp), ref), precision=kind_errors(prec, ref), learned_sender_analytic_receiver=kind_errors(np.concatenate(analytic), ref),
                physical_sender_learned_receiver=kind_errors(np.stack(physrc), ref), sender_query_l1=sq_num / max(sq_den, 1e-30))


def scalar_floors(T, configs, split):
    """Scalar ambiguity floors of one held split, cross-half (half-A subgroup statistic, half-B
    deviations / half-B norm, pooled over subgroups). address: subgroups of every member sharing the
    native scalar (within-bin directions and spatial masks vary); direction: address and spatial mask
    fixed, only the within-bin direction varies. median = the L1-optimal constant per subgroup (the
    C0 floor_crosshalf for address), mean = the L2-optimal constant."""
    out = {}
    for label, key in (("address", lambda c: c["group"]), ("direction", lambda c: (c["group"], c["mask"]))):
        keys = [key(c) if c["split"] == split else None for c in configs]
        uniq = sorted({k for k in keys if k is not None})
        res = {}
        for kind, v in COLS.items():
            med = mean = den = 0.0
            n = 0
            for k in uniq:
                m = np.asarray([x == k for x in keys])
                if m.sum() < 2:
                    continue
                xa, xb = T[m, 0][..., v], T[m, 1][..., v]
                med += float(np.abs(xb - np.median(xa, 0)).sum())
                mean += float(np.abs(xb - xa.mean(0)).sum())
                den += float(np.abs(xb).sum())
                n += 1
            res[kind] = dict(median=med / max(den, 1e-30), mean=mean / max(den, 1e-30), subgroups=n)
        out[label] = res
    return out


def params(m):
    return {k: v.detach().cpu() for k, v in m.named_parameters()}


def digest(m):
    return hashlib.sha256(b"".join(p_.detach().cpu().numpy().tobytes() for p_ in m.parameters())).hexdigest()


def load_params(m, state):
    r = m.load_state_dict(state, strict=False)
    assert not r.unexpected_keys and set(r.missing_keys) == {k for k, _ in m.named_buffers()}, r
    return m


def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(obj, dict) and path.suffix == ".json":
        json_write(tmp, obj)
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def finite(o):
    """JSON-safe copy: non-finite floats become null (a non-finite run is reported, not dropped)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    return o


def n_params(*ms):
    return int(sum(p.numel() for m in ms for p in m.parameters()))


# ------------------------------------------------------------------- main ---

GROUPS = {
    "E2P": dict(families=["BEAM", "LIGHT"], arms=["SS", "SS_r16", "SF", "FS", "FF_r16", "FF_r256", "FF"], e2e=["SS", "FF"]),
    "SYN": dict(families=["SYNTH"], arms=["SS", "FF"], e2e=[]),
    "SYNL": dict(families=["SYNTHL"], arms=["SS", "FF"], e2e=[]),
    "FLOOR": dict(families=["BEAMD"], arms=["SS", "FF"], e2e=[]),
    "N5": dict(families=["SSS_N5"], arms=["SS", "SS_r16", "SF", "FS", "FF_r16", "FF_r256", "FF"], e2e=[]),
    "N7": dict(families=["SSS_N7"], arms=["SS", "FF"], e2e=[]),
}
MAIN_ARMS = ("SS", "FF")


def dev_split(g, f):
    """Development runs never touch held configurations: one fifth of the train configurations of
    each family (fixed draw) is the development validation set, the rest is development train."""
    tr = [c for c, cfg in enumerate(g.configs[f]) if cfg["split"] == "train"]
    val = set(np.random.default_rng(1268000 + list(FAMILIES).index(f)).choice(tr, len(tr) // 5, replace=False).tolist())
    return [(f, c) for c in tr if c not in val], [(f, c) for c in sorted(val)]


def cohort_receivers(g, key, cohort_families, proto, dev, ckdir, run):
    """Scalar and functional receivers of one receiver cohort, trained once on physical half-A
    incident states of train configurations of every family of the cohort (an equal quota per
    family, family-balanced loss). Saved per cohort; a resumed run reloads them and checks the
    parameter digest."""
    hp = proto["training"]
    rng = np.random.default_rng(hp["receiver_pick_seed"])
    quota = hp["receiver_configs"] // len(cohort_families)
    rtrain = []
    for f in cohort_families:
        pool = dev_split(g, f)[0] if dev else g.items(f, ("train",))
        rtrain += [pool[i] for i in sorted(rng.choice(len(pool), min(quota, len(pool)), replace=False))]
    out, hits = {}, None
    for functional in (False, True):
        ck = ckdir / f"receiver_{key[0]}_{key[1]}_{'F' if functional else 'S'}.pt"
        if ck.exists():
            st = torch.load(ck)
            assert st["run"] == run, f"{ck}: from a different run configuration"
            assert st["configs"] == [list(it) for it in rtrain], f"{ck}: different receiver configurations"
            rcv = load_params(Receiver(functional, g.node_mass[functional]).to(DEV), st["params"])
            assert digest(rcv) == st["info"]["digest"], f"{ck}: digest mismatch"
            info = dict(st["info"], reloaded=True)
        else:
            if hits is None:
                hits = {}
                for it in rtrain:                       # training states are not kept in the evaluation cache
                    g.physical_hits(*it)
                    hits[it] = g._hits.pop(it)
            t0 = time.perf_counter()
            rcv, hist = train_receiver(g, functional, rtrain, hp["receiver_steps"] if not dev else (dev.steps or hp["dev_steps"]),
                                       hp["receiver_seed"], hp["receiver_lr"]["functional" if functional else "scalar"], hits)
            info = dict(history=hist, seconds=time.perf_counter() - t0, parameters=n_params(rcv), digest=digest(rcv),
                        non_finite=any(not math.isfinite(h[1]) for h in hist), reloaded=False)
            save_atomic(dict(params=params(rcv), info=info, configs=[list(it) for it in rtrain], run=run), ck)
        rcv.eval()
        out[functional] = dict(model=rcv, **info)
    del hits
    torch.cuda.empty_cache()
    return out, dict(configs=len(rtrain), by_family={f: sum(it[0] == f for it in rtrain) for f in cohort_families},
                     items=[list(it) for it in rtrain])


def run_group(name, g, receivers, receiver_info, proto, dev, root, run):
    spec = GROUPS[name]
    hp = proto["training"]
    steps = (dev.steps or hp["dev_steps"]) if dev else hp["sender_steps"]
    if dev:
        train = [it for f in spec["families"] for it in dev_split(g, f)[0]]
        held = {(f, "dev_val"): dev_split(g, f)[1] for f in spec["families"]}
    else:
        train = [it for f in spec["families"] for it in g.items(f, ("train",))]
        held = {(f, sp): g.items(f, (sp,)) for f in spec["families"] for sp in sorted({c["split"] for c in g.configs[f]}) if sp != "train"}
    results = {}
    runs = [(arm, sd, "modular") for arm in spec["arms"] for sd in (hp["seeds"] if arm in MAIN_ARMS else hp["seeds"][:1])]
    runs += [(arm, hp["seeds"][0], "e2e") for arm in spec["e2e"]]
    if dev and dev.arms:
        runs = [r for r in runs if f"{r[0]}/{r[2]}" in dev.arms]
    for arm, sd, sup in runs:
        key = f"{arm}/{sup}/{sd}"
        stem = f"{name}__{arm}__{sup}__{sd}"
        part = root / "runs" / f"{stem}.json"
        if part.exists():                               # completed run of the same configuration (resume)
            old = json.loads(part.read_text())
            assert old["run"] == run, f"{part} from a different run configuration"
            if sup == "modular":
                assert old["result"]["receiver_digest"] == receivers[ARMS[arm][1]]["digest"], f"{part}: different cohort receiver"
            results[key] = old["result"]
            continue
        fin, fout, _ = ARMS[arm]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        if sup == "modular":
            snd, hist = train_sender(g, arm, train, steps, sd, hp["lr"], hp["batch"])
            rcv = receivers[fout]["model"]
        else:
            snd, rcv, hist = train_e2e(g, arm, train, (dev.steps or hp["dev_steps"]) if dev else hp["e2e_steps"], sd, hp["lr"], hp["e2e_batch"])
            rcv.eval()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        snd.eval()
        ev = {f"{f}/{sp}": evaluate_arm(g, snd, rcv, arm, items) for (f, sp), items in held.items()}
        res = finite(dict(arm=arm, supervision=sup, seed=sd, sender_parameters=n_params(snd), receiver_parameters=n_params(rcv),
                          non_finite=any(not math.isfinite(h[1]) for h in hist), train_seconds=seconds,
                          peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, history=hist, held=ev,
                          sender_digest=digest(snd), receiver_digest=digest(rcv)))
        save_atomic(dict(sender=params(snd), receiver=params(rcv) if sup == "e2e" else None, arm=arm, seed=sd, supervision=sup, run=run),
                    root / "checkpoints" / f"{stem}.pt")
        save_atomic(dict(run=run, result=res), part)
        results[key] = res
        print(name, key, round(seconds, 1), "s", {k: {kk: (round(vv, 3) if vv is not None else None) for kk, vv in v["composed"].items() if kk in KINDS}
                                                  for k, v in res["held"].items()}, flush=True)
        del snd
        torch.cuda.empty_cache()
    floors = "not computed in development runs (held targets)"
    if not dev:
        floors = {f: {sp: scalar_floors(g.data[f]["T"], g.configs[f], sp) for sp in ("held_member", "held_bin")}
                  for f in spec["families"] if FAMILIES[f]["exact"]}
    return finite(dict(group=name, families=spec["families"], train_configs=len(train),
                       held_configs={f"{f}/{sp}": len(v) for (f, sp), v in held.items()},
                       receivers=dict(receiver_info, **{("functional" if k else "scalar"): {kk: vv for kk, vv in v.items() if kk != "model"}
                                                        for k, v in receivers.items()}),
                       hits_per_half=int(len(g.h_src)), below_horizon=g.below_horizon(), floors=floors, runs=results))


def decide_c1(groups, c0, proto):
    """Stage C1 decision from the group results and the C0 statistics (protocol stageC1)."""
    inst = []
    seeds = proto["training"]["seeds"]

    def both(group, fam_split, arm, kind):
        out = []
        rcv = groups[group]["receivers"]["functional" if ARMS[arm][1] else "scalar"]
        for sd in seeds:
            r = groups[group]["runs"][f"{arm}/modular/{sd}"]
            bad = r.get("non_finite") or rcv.get("non_finite")
            out.append(None if bad else r["held"][fam_split]["composed"][kind])
        return out

    def add(gate, where, ff, bound, qualified, extra=None):
        if not qualified:
            status = "NOT_QUALIFIED"
        elif any(v is None for v in list(ff) + list(bound)):
            status = "NON_FINITE"
        else:
            ok = [v <= b for v, b in zip(ff, bound)]
            status = "PASS" if all(ok) else ("FAIL" if not any(ok) else "SEED_DISAGREE")
        inst.append(dict(gate=gate, where=where, ff=ff, bound=bound, status=status, **(extra or {})))

    beam = c0["BEAM"]
    dist = [k for k in ("shifted", "narrow", "correlated") if
            beam["precision"][k] <= 0.10 and min(beam["subgroups"]["direction"][k]["range_pooled_a"],
                                                 beam["subgroups"]["direction"][k]["range_pooled_b"]) >= 0.10
            and beam["subgroups"]["direction"][k]["floor"] >= 2 * beam["precision"][k]]
    fl = groups["E2P"]["floors"]["BEAM"]["held_member"]
    for k in dist:
        ss = both("E2P", "BEAM/held_member", "SS", k)
        ff = both("E2P", "BEAM/held_member", "FF", k)
        floor = fl["direction"][k]["median"]                 # direction-only scalar floor (address and mask fixed)
        wit = beam["linear_witness"]["functional_alpha"]["held_member"][k]
        add("G_C1_direction", f"BEAM/held_member/{k}", ff, [None if a is None else 0.9 * min(a, floor) for a in ss], True,
            dict(ss=ss, floor=floor, address_floor=fl["address"][k]["median"], direction_floor_mean=fl["direction"][k]["mean"],
                 address_floor_mean=fl["address"][k]["mean"], linear_witness=wit, witness_beats_floor=wit <= 0.9 * floor))
    for gname, spec in GROUPS.items():
        for f in spec["families"]:
            for fs in groups[gname]["runs"][f"FF/modular/{seeds[0]}"]["held"]:
                if not fs.startswith(f + "/"):
                    continue
                q = c0[f]["precision"]["diffuse"] <= 0.10
                add("G_C1_diffuse", f"{fs}/diffuse", both(gname, fs, "FF", "diffuse"),
                    [None if v is None else v + 0.03 for v in both(gname, fs, "SS", "diffuse")], q)
                if f in ("LIGHT", "SSS_N5", "SSS_N7"):
                    for k in ("shifted", "narrow", "correlated"):
                        add("G_C1_real", f"{fs}/{k}", both(gname, fs, "FF", k),
                            [None if v is None else v + 0.03 for v in both(gname, fs, "SS", k)], c0[f]["precision"][k] <= 0.10)
    st = [i["status"] for i in inst]
    direction = [i for i in inst if i["gate"] == "G_C1_direction"]
    if any(i["status"] == "FAIL" and (i["gate"] != "G_C1_direction" or i["witness_beats_floor"]) for i in inst):
        outcome = "STOP_LEARNED_OPERATOR_LIMIT"
    elif any(i["status"] == "FAIL" for i in direction):
        outcome = "STOP_REPRESENTATION_LIMIT"
    elif "NON_FINITE" in st:
        outcome = "STOP_NUMERICAL_LIMIT"
    elif not direction or "SEED_DISAGREE" in st:
        outcome = "INCONCLUSIVE"
    else:
        outcome = "PASS_LEARNED_H2_RECOVERY"
    return dict(outcome=outcome, direction_distinguishable=dist,
                counts={s_: st.count(s_) for s_ in ("PASS", "FAIL", "SEED_DISAGREE", "NON_FINITE", "NOT_QUALIFIED")}, instances=inst)


def experiment_modules():
    """Hashes of every loaded module under experiments/ (alpha encoding, coupling, backend, ...)."""
    root = (HERE.parent).resolve()
    out = {}
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and Path(f).resolve().is_relative_to(root) and Path(f).suffix == ".py":
            out[name] = sha_file(Path(f))
    return out


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--protocol", type=Path, default=HERE / "protocol126D.json")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--dev", action="store_true", help="development run: train-internal validation only, never held splits")
    ap.add_argument("--dev-steps", type=int, default=0)
    ap.add_argument("--dev-arms", nargs="*", default=[], help="e.g. FF/modular SS/e2e")
    a = ap.parse_args()
    dev = SimpleNamespace(steps=a.dev_steps, arms=a.dev_arms) if a.dev else None
    configure()
    if a.dev:                                            # share the GPU with a running primary job
        torch.cuda.set_per_process_memory_fraction(0.3)
    full = json.loads(a.protocol.read_text())
    proto = full["stageC1"]
    c0p = dict(full["stageC0"], dev_banks=0)
    c0_root = Path(proto["c0_root"])
    if a.dev:
        assert a.root.resolve() != Path(proto["output"]).resolve(), "development runs must not write the primary output"
    else:
        assert a.root.resolve() == Path(proto["output"]).resolve(), f"primary output must be {proto['output']}"
        c0_decision = json.loads((c0_root / "decision_stageC0.json").read_text())
        assert c0_decision["outcome"] == proto["requires_stageC0_outcome"], c0_decision["outcome"]
    sh = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
    c0_files = sorted(c0_root.glob("c0_*.npz")) + sorted(c0_root.glob("c0_*.json")) + [c0_root / "decision_stageC0.json"]
    run = dict(dev=a.dev, dev_steps=a.dev_steps, dev_arms=a.dev_arms, protocol_sha256=sh(proto), stageC0_protocol_sha256=sh(full["stageC0"]),
               script_sha256=sha_file(Path(__file__)), workload_sha256=sha_file(Path(W.__file__)),
               ports_sha256=sha_file(Path(sys.modules["ports126"].__file__)),
               modules_sha256=experiment_modules(),
               c0_sha256={p_.name: sha_file(p_) for p_ in c0_files})
    for sub in ("", "runs", "checkpoints"):
        (a.root / sub).mkdir(parents=True, exist_ok=True)
    ident = a.root / "run_identity.json"
    if ident.exists():
        assert json.loads(ident.read_text()) == run, f"{ident}: different run configuration"
    else:
        json_write(ident, run)
    cohorts = {}
    out = {}
    for name in a.groups:
        path = a.root / f"c1_{name}.json"
        if path.exists():
            old = json.loads(path.read_text())
            assert old["run"] == run, f"{path} from a different run configuration"
            out[name] = old
            continue
        f0 = FAMILIES[GROUPS[name]["families"][0]]
        key = (f0["tag"], f0["cohort"])
        if key not in cohorts:
            g = receivers = info = co = None             # one receiver cohort resident at a time
            cohorts.clear()
            gc.collect()
            torch.cuda.empty_cache()
            co = W.Cohort(f0["tag"], f0["cohort"], c0p, False)
            cohort_families = [f for f, sp in FAMILIES.items() if (sp["tag"], sp["cohort"]) == key]
            g = Group(co, cohort_families, c0_root, c0p["seed_base"])
            receivers, info = cohort_receivers(g, key, cohort_families, proto, dev, a.root / "checkpoints", run)
            cohorts[key] = (g, receivers, info)
            print("receivers", key, info["by_family"], {("F" if k else "S"): (round(v["seconds"], 1), v["history"][-1], v["reloaded"])
                                                        for k, v in receivers.items()}, flush=True)
        g, receivers, info = cohorts[key]
        t0 = time.perf_counter()
        res = run_group(name, g, receivers, info, proto, dev, a.root, run)
        res.update(run=run, seconds=time.perf_counter() - t0)
        json_write(path, res)
        out[name] = res
    if not a.dev and set(a.groups) == set(GROUPS):
        c0 = {f: json.loads((c0_root / f"c0_{f}.json").read_text()) for f in FAMILIES}
        json_write(a.root / "decision_stageC1.json", decide_c1(out, c0, proto))
    print("Stage C1 finished", flush=True)


if __name__ == "__main__":
    main()
