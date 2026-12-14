"""WL132 framework core (torch only; stack independent).

Contents (docs/plans/UNIFIED_ECRO_FRAMEWORK_WL132.md sections 3-5):
  * Provenance / state records (every state carries producer, checkpoint and revision identity).
  * Within-patch spatial hats h_s(u, v) on a geometric chart (u, v in [0, 1]^2) and within-bin angular hats g_a(tz, tp).
  * ECROH2: the unchanged WL86 ECRO generator (model86.ECRO, imported, not edited) + one angular shape head phi.
  * Functional application: spatially resolved source sigma -> node activations -> learned once-scattered functional sender state ->
    one flight over relation records (sender evaluated at the hit chart point / direction, deposited at the receiver origin's chart
    point) -> receiver functional incident e -> single-flight functional outgoing b; native Q/P tail as a labelled broadcast.
  * Scalar mode (S = A = 1) reproduces model86.ECRO.apply (checked by tests132.py).

Measures (identical to model86): s / sigma / e are incident irradiance by incident bin (cosine included); ray quadrature weight
rw = cos(theta) dOmega / kappa (absolute); B / b are outgoing radiance. Bin = iz * 16 + iphi, z = cos(theta) ring floor(4 z),
phi = atan2(y, x) + pi sector floor(16 phi / 2 pi) in the patch frame (t, b, n).

Spatial deposit (exactly scalar compatible): e_s = sum_k (h~_s(x_k) / m~_s) rw_k L_k, with the effective hats h~ (raw hats
renormalised over the patch's active nodes, Chart.set_mass / set_mass_exact) and node masses m~_s = patch-area mean of h~_s;
sum_s m~_s e_s = sum_k rw_k L_k = E1 because the effective hats are a partition of unity.

Exact chart masses (F1 fix, 2026-12-14): the raw node masses m_s = (1 / A_patch) int_patch h_s dA are integrated exactly over the
patch's own triangles (fan_cells + fan_integrate: every triangle is clipped to the cells of the tent grid, on which h_s is
bilinear, and integrated with a degree-5 rule); set_mass_exact applies the unchanged M_MIN active-node rule to them. The Monte
Carlo path Chart.set_mass is kept for the D01 backend.

Functional source (F1 fix): sigma_rescale implements the hat-weighted area-average source with the scalar contract restored
exactly: sigma_s = sigma_hat_s * s / sum_t m~_t sigma_hat_t (sigma_hat from an independent dense quadrature, see lr3_132).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'experiments' / 'ecro86'))
import model86 as M86  # noqa: E402  (unchanged WL86 generator; hash recorded by provenance())

NB, NZ, NPHI = 64, 4, 16
M_MIN = 0.02          # active spatial node threshold (Chart.set_mass); fixed before any freeze


# ------------------------------------------------------------------------------------------------------------------ provenance
def sha256_file(path, normalise_eol=True):
    b = Path(path).read_bytes()
    if normalise_eol:
        b = b.replace(b'\r\n', b'\n')
    return hashlib.sha256(b).hexdigest()


def sha256_state_dict(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(tuple(t.shape)).encode()); h.update(str(t.dtype).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@dataclasses.dataclass
class Prov:
    """Provenance of one state: who produced it from what. Logged by every consumer."""
    producer: str
    representation: str                     # 'scalar' | 'functional' | 'atoms' | 'broadcast' | 'physical'
    checkpoint: str | None = None           # sha256 of the producing parameters (None for physical / geometric producers)
    revisions: dict = dataclasses.field(default_factory=dict)   # geometry / source / transport / domain / camera revisions
    inputs: list = dataclasses.field(default_factory=list)      # provenance ids of consumed states
    note: str = ''

    def id(self):
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:16]

    def to_json(self):
        d = dataclasses.asdict(self); d['id'] = self.id(); return d


class Ledger:
    """Consumption log: (operator, consumed provenance records, produced provenance record)."""

    def __init__(self):
        self.rows = []

    def consume(self, operator, consumed, produced):
        self.rows.append({'operator': operator, 'consumed': [p.to_json() for p in consumed], 'produced': produced.to_json()})
        return produced

    def dump(self, path):
        Path(path).write_text(json.dumps(self.rows, indent=1))


# ------------------------------------------------------------------------------------------------------------------ hats
def tent(t, n):
    """1-D tent (bilinear) hats on [0, 1] with n nodes at i / (n - 1); n = 1 -> constant 1. t [...] -> [..., n]; partition of unity."""
    if n == 1:
        return torch.ones(*t.shape, 1, dtype=t.dtype, device=t.device)
    x = t.clamp(0.0, 1.0) * (n - 1)
    nodes = torch.arange(n, dtype=t.dtype, device=t.device)
    return (1.0 - (x.unsqueeze(-1) - nodes).abs()).clamp(min=0.0)


def tent_mass(n, dtype=torch.float32, device='cpu'):
    """Integral of each tent over [0, 1] (uniform measure): end nodes 1 / (2 (n - 1)), interior 1 / (n - 1); n = 1 -> [1]."""
    if n == 1:
        return torch.ones(1, dtype=dtype, device=device)
    m = torch.full((n,), 1.0 / (n - 1), dtype=dtype, device=device)
    m[0] = m[-1] = 0.5 / (n - 1)
    return m


def hat2(u, v, nu, nv):
    """2-D product hats: u, v [...] -> [..., nu * nv], index iu * nv + iv."""
    return (tent(u, nu).unsqueeze(-1) * tent(v, nv).unsqueeze(-2)).flatten(-2)


@dataclasses.dataclass(frozen=True)
class Basis:
    """Functional resolution (configuration, not an architectural invariant). S = su * sv spatial, A = az * ap angular per bin."""
    su: int = 3
    sv: int = 3
    az: int = 3
    ap: int = 3

    @property
    def S(self):
        return self.su * self.sv

    @property
    def A(self):
        return self.az * self.ap

    def spatial(self, u, v):
        return hat2(u, v, self.su, self.sv)

    def angular(self, tz, tp):
        return hat2(tz, tp, self.az, self.ap)

    def angular_mass(self, dtype=torch.float32, device='cpu'):
        """Within-bin angular node masses (uniform in (cos theta, phi) = equal solid angle): product tent masses, sum 1."""
        return (tent_mass(self.az, dtype, device).unsqueeze(-1) * tent_mass(self.ap, dtype, device).unsqueeze(-2)).flatten()


SCALAR = Basis(1, 1, 1, 1)


def bin_local(x, y, z):
    """Patch-frame direction components -> (bin, tz, tp): within-bin coordinates in [0, 1] (uniform solid angle)."""
    zc = z.clamp(0.0, 1.0 - 1e-7)
    fz = zc * NZ
    iz = fz.floor().clamp(0, NZ - 1)
    ph = torch.atan2(y, x) + math.pi
    fp = ph * (NPHI / (2 * math.pi))
    ip = fp.floor().clamp(0, NPHI - 1)
    return (iz * NPHI + ip).long(), (fz - iz).clamp(0, 1), (fp - ip).clamp(0, 1)


# ------------------------------------------------------------------------------------------------------------------ chart
@dataclasses.dataclass
class Chart:
    """Within-patch geometric chart (owner-approved adapter, 2026-12-14): tangent-frame box projection.
    (u, v) = ((p - c) . t - lo_t) / (hi_t - lo_t), ((p - c) . b - lo_b) / (hi_b - lo_b), with the box of the patch's own geometry.
    Never the pt114a sample-space (a, b). On analytic rectangles this is the rectangle's own (u, v).
      cen, t, b [N, 3] float64; lo, hi [N, 2] float64; mass [N, S] (patch-area mean of each EFFECTIVE spatial hat h~: exact
      integration over the patch triangles with set_mass_exact, or Monte Carlo over area-uniform samples with set_mass)."""
    cen: np.ndarray
    t: np.ndarray
    b: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    mass: np.ndarray | None = None
    basis: Basis = Basis()
    active: np.ndarray | None = None

    def uv(self, pid, p):
        """pid [M] long, p [M, 3] (numpy or torch, float64 preferred) -> u, v [M]. NOT clamped: a point outside the patch box gets
        u or v outside [0, 1] (callers count it); the hats clamp (tent() clamps its argument to [0, 1])."""
        tt = torch if torch.is_tensor(p) else np
        cen, t, b, lo, hi = (self._a(x, p) for x in (self.cen, self.t, self.b, self.lo, self.hi))
        d = p - cen[pid]
        ct = (d * t[pid]).sum(-1); cb = (d * b[pid]).sum(-1)
        ext = hi[pid] - lo[pid]
        u = (ct - lo[pid, 0]) / tt.maximum(ext[:, 0], ext[:, 0] * 0 + 1e-12)
        v = (cb - lo[pid, 1]) / tt.maximum(ext[:, 1], ext[:, 1] * 0 + 1e-12)
        return u, v

    @staticmethod
    def _a(x, like):
        if torch.is_tensor(like):
            return torch.as_tensor(x, dtype=like.dtype, device=like.device)
        return x

    @staticmethod
    def from_points(pid, p, cen, t, b, n_patches, pad=1e-6):
        """Box from sample points of each patch's surface (area-uniform samples covering the patch; pad in metres)."""
        lo = np.full((n_patches, 2), np.inf); hi = np.full((n_patches, 2), -np.inf)
        d = p - cen[pid]
        ct = (d * t[pid]).sum(-1); cb = (d * b[pid]).sum(-1)
        np.minimum.at(lo[:, 0], pid, ct); np.minimum.at(lo[:, 1], pid, cb)
        np.maximum.at(hi[:, 0], pid, ct); np.maximum.at(hi[:, 1], pid, cb)
        return Chart(cen, t, b, lo - pad, hi + pad)

    def set_mass(self, pid, p, n_patches, m_min=M_MIN):
        """Node masses over area-uniform samples (pid, p), with the active-node rule (Stage A design amendment, 2026-12-14, before
        any freeze): a spatial node is active iff its raw mass (patch-area mean of h_s) >= m_min. The effective hats are the raw hats
        renormalised over active nodes, h~_s = h_s 1[active_s] / sum_s' h_s' 1[active_s'], and the masses are recomputed with h~:
        m~_s = patch-area mean of h~_s (sum_s m~_s = 1). Deposits use h~_s / m~_s (exact scalar identity), sender evaluation and camera
        readout use h~ (the functional state lives in the span of the active nodes). Rationale: on irregular mesh patches the tangent
        box leaves nodes with masses down to 1e-8 (LR3 dev measurement), which makes h/m deposit weights up to ~2.6e3 (variance).
        On full rectangles the smallest tent-product mass is 1/16 > m_min, so analytic layouts are unchanged."""
        u, v = self.uv(pid, p)
        h = self.basis.spatial(torch.as_tensor(u), torch.as_tensor(v)).double().numpy()
        cnt = np.maximum(np.bincount(pid, minlength=n_patches).astype(np.float64), 1)
        raw = np.stack([np.bincount(pid, weights=h[:, s], minlength=n_patches) for s in range(self.basis.S)], 1) / cnt[:, None]
        act = active_rule(raw, m_min)
        self.active = act
        ht = self._renorm(h, act[pid])
        self.mass = np.stack([np.bincount(pid, weights=ht[:, s], minlength=n_patches) for s in range(self.basis.S)], 1) / cnt[:, None]
        self.raw_mass = raw
        self.m_min = m_min
        self.mass_mode = 'monte_carlo'
        return self.mass

    def set_mass_exact(self, raw_mass, tilde_mass_fn, m_min=M_MIN):
        """Exact-mass entry point (F1 fix): raw_mass [N, S] = exact patch-area means of the RAW hats (exact_chart_masses); the
        active-node rule is the one of set_mass, unchanged (active_rule on the raw masses); the effective masses m~ are
        tilde_mass_fn(self) evaluated after self.active is set (exact_chart_masses integrates h~ over the patch triangles)."""
        raw = np.asarray(raw_mass, np.float64)
        self.active = active_rule(raw, m_min)
        self.raw_mass = raw
        self.m_min = m_min
        self.mass = np.asarray(tilde_mass_fn(self), np.float64)
        self.mass_mode = 'exact'
        return self.mass

    def hat_diag(self, pid, u, v):
        """Raw-hat diagnostics BEFORE renormalisation (F1 fix: computed from the raw hats, so they can be non-zero):
        leak [M] = sum of raw hats on inactive nodes, fallback [M] bool = (sum of raw hats over active nodes == 0) (h~ is then the
        uniform average over active nodes, Chart._renorm)."""
        h = self.basis.spatial(u, v)
        act = torch.as_tensor(self.active, device=h.device)[pid]
        leak = (h * (~act).to(h.dtype)).sum(-1)
        fb = (h * act.to(h.dtype)).sum(-1) == 0
        return leak, fb

    @staticmethod
    def _renorm(h, act):
        tt = torch if torch.is_tensor(h) else np
        ht = h * act
        den = ht.sum(-1, keepdims=True) if not torch.is_tensor(h) else ht.sum(-1, keepdim=True)
        fb = act / tt.maximum(act.sum(-1, keepdims=True) if not torch.is_tensor(h) else act.sum(-1, keepdim=True), act[..., :1] * 0 + 1)
        return tt.where(den > 0, ht / tt.maximum(den, den * 0 + 1e-300), fb)

    def hats(self, pid, u, v):
        """Effective hats h~ [M, S] at chart coordinates (torch). Points whose raw hats touch only inactive nodes (possible only
        in thin corners of the box) get the uniform average over active nodes (counted by callers as leakage)."""
        h = self.basis.spatial(u, v)
        act = torch.as_tensor(self.active, device=h.device)[pid].to(h.dtype)
        return self._renorm(h, act)

    def deposit(self, pid, u, v):
        """Deposit weights h~_s / m~_s [M, S]; sum_s m~_s w_s = 1 exactly."""
        h = self.hats(pid, u, v)
        m = torch.as_tensor(self.mass, device=h.device, dtype=h.dtype)[pid]
        return torch.where(m > 0, h / m.clamp(min=1e-300), torch.zeros_like(h))

    def digest(self):
        h = hashlib.sha256()
        for x in (self.cen, self.t, self.b, self.lo, self.hi, self.mass):
            h.update(np.ascontiguousarray(np.asarray(x, np.float64)).tobytes())
        h.update(repr(self.basis).encode())
        return h.hexdigest()


def active_rule(raw, m_min=M_MIN):
    """Active-node rule (Stage A design amendment, 2026-12-14): node s of a patch is active iff its raw mass >= m_min; a patch
    with no such node keeps its largest node (then h~ == 1 there). raw [N, S] -> bool [N, S]."""
    raw = np.asarray(raw, np.float64)
    act = raw >= m_min
    none = ~act.any(1)
    act[none, np.argmax(raw[none], 1)] = True
    return act


# ------------------------------------------------------------------------------------------------------------------ exact chart integration
class deterministic_index:
    """Context: torch deterministic algorithms ON (warn_only) for the enclosed index_add_ calls (CUDA float atomics otherwise make
    the per-patch sums order dependent in the last bits, so repeated runs gave different exact masses / sigma), restored after."""

    def __enter__(self):
        self.prev = torch.are_deterministic_algorithms_enabled()
        self.prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        return self

    def __exit__(self, *a):
        torch.use_deterministic_algorithms(self.prev, warn_only=self.prev_warn)
        return False


# Dunavant degree-5, 7-point rule on a triangle (barycentric points, weights summing to 1); exact for polynomials of degree <= 5.
# The integrands used here are bilinear hats (degree 2) times at most a linear field (degree 3) on each tent cell.
_S15 = math.sqrt(15.0)
_DA, _DB = (6.0 - _S15) / 21.0, (6.0 + _S15) / 21.0
TRI_RULE5_PTS = np.array([[1 / 3, 1 / 3, 1 / 3],
                          [1 - 2 * _DA, _DA, _DA], [_DA, 1 - 2 * _DA, _DA], [_DA, _DA, 1 - 2 * _DA],
                          [1 - 2 * _DB, _DB, _DB], [_DB, 1 - 2 * _DB, _DB], [_DB, _DB, 1 - 2 * _DB]], np.float64)
TRI_RULE5_W = np.array([9 / 40] + [(155 - _S15) / 1200] * 3 + [(155 + _S15) / 1200] * 3, np.float64)


@dataclasses.dataclass
class Fan:
    """Triangles of the patch surfaces split at the tent-cell lines of a Basis: on every fan triangle the raw hats are a bilinear
    polynomial of (u, v). uv [Q, 3, 2] float64 chart coordinates of the corners, w [Q] float64 true surface area of the fan
    triangle, pid [Q] long patch, cell [Q, 2] long tent cell (iu, iv); stats: counts (degenerate / folded / clipped triangles)."""
    uv: torch.Tensor
    w: torch.Tensor
    pid: torch.Tensor
    cell: torch.Tensor
    stats: dict


def _clip_halfplane(P, n, d):
    """Sutherland-Hodgman against one half-plane, vectorised. P [M, V, C] polygon vertices (any attributes; the half-plane value d
    [M, V] is affine in them), n [M] vertex counts -> (P' [M, V + 1, C], n'). Inside: d >= 0. Attributes interpolate linearly."""
    M, V, Cc = P.shape
    i = torch.arange(V, device=P.device).view(1, V)
    valid = i < n.view(-1, 1)
    nxt = torch.where(i + 1 < n.view(-1, 1), i + 1, torch.zeros_like(i))
    Pn = torch.gather(P, 1, nxt.unsqueeze(-1).expand(M, V, Cc))
    dn = torch.gather(d, 1, nxt)
    cin = (d >= 0) & valid
    nin = (dn >= 0) & valid
    cross = valid & (cin != nin)
    t = torch.where(cross, d / torch.where(cross, d - dn, torch.ones_like(d)), torch.zeros_like(d))
    X = P + t.unsqueeze(-1) * (Pn - P)
    cand = torch.stack([P, X], 2).reshape(M, 2 * V, Cc)
    keep = torch.stack([cin, cross], 2).reshape(M, 2 * V)
    order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :V + 1]
    P2 = torch.gather(cand, 1, order.unsqueeze(-1).expand(M, V + 1, Cc))
    return P2, keep.sum(1)


def fan_cells(uv_tri, area_tri, pid_tri, basis: Basis, chunk=1 << 18):
    """Split every patch triangle at the tent-cell lines of `basis` (exact).
    uv_tri [T, 3, 2] float64 chart coordinates of the triangle corners, area_tri [T] float64 true areas, pid_tri [T] long.
    Clipping is done in each triangle's barycentric parameter domain against the pull-back of the cell's axis-aligned box
    (u >= u_i, u <= u_i+1, v >= v_j, v <= v_j+1 are affine half-planes there): identical to clipping the projected triangle in
    (u, v) with the Jacobian A_tri / A_proj, and still well defined for triangles whose projection has zero area (edge-on to the
    patch plane; counted). A fan triangle's surface area is 2 A_tri x its barycentric area. Corners outside [0, 1]^2 are counted
    (the tents clamp there, so a triangle reaching outside is not polynomial on the outer cells; the patch box contains every
    corner by construction, so the count is expected to be 0)."""
    uv_tri = torch.as_tensor(uv_tri, dtype=torch.float64)
    area_tri = torch.as_tensor(area_tri, dtype=torch.float64, device=uv_tri.device)
    pid_tri = torch.as_tensor(pid_tri, dtype=torch.long, device=uv_tri.device)
    dev = uv_tri.device
    T = uv_tri.shape[0]
    cu, cv = max(basis.su - 1, 1), max(basis.sv - 1, 1)
    e1 = uv_tri[:, 1] - uv_tri[:, 0]; e2 = uv_tri[:, 2] - uv_tri[:, 0]
    a_uv = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    stats = {'triangles': int(T), 'zero_area_triangles': int((area_tri <= 0).sum()),
             'projected_area_abs_lt_1e-14': int((a_uv.abs() < 1e-14).sum()),
             'folded_triangles(projected_area<0)': int((a_uv < 0).sum()),
             'corners_outside_unit_box': int(((uv_tri < -1e-12) | (uv_tri > 1 + 1e-12)).any(-1).any(-1).sum()),
             'cells_u': cu, 'cells_v': cv}
    # cell index range per triangle (single-cell triangles need no clipping)
    def crange(x, nc):
        f = (x * nc).clamp(0, nc - 1e-9)
        return f.min(1).values.floor().long(), f.max(1).values.floor().long()
    iu0, iu1 = crange(uv_tri[..., 0], cu) if basis.su > 1 else (torch.zeros(T, dtype=torch.long, device=dev),) * 2
    iv0, iv1 = crange(uv_tri[..., 1], cv) if basis.sv > 1 else (torch.zeros(T, dtype=torch.long, device=dev),) * 2
    single = (iu0 == iu1) & (iv0 == iv1)
    out_uv, out_w, out_pid, out_cell = [], [], [], []
    s_idx = torch.nonzero(single).view(-1)
    out_uv.append(uv_tri[s_idx]); out_w.append(area_tri[s_idx]); out_pid.append(pid_tri[s_idx])
    out_cell.append(torch.stack([iu0[s_idx], iv0[s_idx]], 1))
    m_idx = torch.nonzero(~single).view(-1)
    stats['single_cell_triangles'] = int(s_idx.numel()); stats['clipped_triangles'] = int(m_idx.numel())
    nfan = 0
    for a in range(0, m_idx.numel(), chunk):
        ti = m_idx[a:a + chunk]
        # candidate cells: every cell of the triangle's index box (at most cu * cv)
        cells = [(i, j) for i in range(cu) for j in range(cv)]
        ci = torch.tensor([c[0] for c in cells], device=dev); cj = torch.tensor([c[1] for c in cells], device=dev)
        inbox = ((ci.view(1, -1) >= iu0[ti].view(-1, 1)) & (ci.view(1, -1) <= iu1[ti].view(-1, 1)) &
                 (cj.view(1, -1) >= iv0[ti].view(-1, 1)) & (cj.view(1, -1) <= iv1[ti].view(-1, 1)))
        tt, cc = torch.nonzero(inbox, as_tuple=True)
        tri = ti[tt]; iu = ci[cc]; iv = cj[cc]
        M = tri.numel()
        U3 = uv_tri[tri]                                                                   # [M, 3, 2]
        bary = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64, device=dev)
        P = torch.cat([bary.view(1, 3, 2).expand(M, 3, 2), U3], 2)                         # attributes (b1, b2, u, v)
        n = torch.full((M,), 3, dtype=torch.long, device=dev)
        planes = []
        if basis.su > 1:
            planes += [(2, iu.double() / cu, 1.0), (2, (iu + 1).double() / cu, -1.0)]
        if basis.sv > 1:
            planes += [(3, iv.double() / cv, 1.0), (3, (iv + 1).double() / cv, -1.0)]
        for col, val, sgn in planes:
            d = sgn * (P[..., col] - val.view(-1, 1))
            P, n = _clip_halfplane(P, n, d)
        ok = n >= 3
        P, n, tri, iu, iv = P[ok], n[ok], tri[ok], iu[ok], iv[ok]
        for k in range(1, P.shape[1] - 1):
            sel = n > k + 1
            if not bool(sel.any()):
                break
            A0, A1, A2 = P[sel, 0], P[sel, k], P[sel, k + 1]
            ab = 0.5 * ((A1[:, 0] - A0[:, 0]) * (A2[:, 1] - A0[:, 1]) - (A1[:, 1] - A0[:, 1]) * (A2[:, 0] - A0[:, 0])).abs()
            out_uv.append(torch.stack([A0[:, 2:], A1[:, 2:], A2[:, 2:]], 1))
            out_w.append(2.0 * area_tri[tri[sel]] * ab)
            out_pid.append(pid_tri[tri[sel]]); out_cell.append(torch.stack([iu[sel], iv[sel]], 1))
            nfan += int(sel.sum())
    stats['fan_triangles_from_clipping'] = nfan
    fan = Fan(torch.cat(out_uv), torch.cat(out_w), torch.cat(out_pid), torch.cat(out_cell), stats)
    stats['fan_triangles'] = int(fan.w.numel())
    return fan


def _subdivide(uv, w, level):
    """Midpoint 4-split, `level` times: uv [Q, 3, 2], w [Q] -> [Q * 4^level, 3, 2], w / 4^level."""
    for _ in range(level):
        a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        uv = torch.stack([torch.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], 1).reshape(-1, 3, 2)
        w = (w / 4.0).repeat_interleave(4)
    return uv, w


def fan_integrate(fan: Fan, fn, n_patches, level=0, sel=None, chunk=1 << 18):
    """sum over fan triangles (optionally a boolean / index selection sel) of int fn dA, per patch.
    fn(pid [M] long, u [M], v [M]) -> [M, k] (torch, float64 preferred); evaluated at the degree-5 rule points of every
    (sub)triangle (level: midpoint subdivisions, for non-polynomial integrands). -> [n_patches, k] float64 (fan device)."""
    uv, w, pid = fan.uv, fan.w, fan.pid
    if sel is not None:
        uv, w, pid = uv[sel], w[sel], pid[sel]
    dev = uv.device
    lam = torch.as_tensor(TRI_RULE5_PTS, device=dev); qw = torch.as_tensor(TRI_RULE5_W, device=dev)
    out = None
    nsub = 4 ** level
    step = max(1, chunk // nsub)
    pid_np = pid.cpu().numpy()
    for a in range(0, w.numel(), step):
        u3, w3 = _subdivide(uv[a:a + step], w[a:a + step], level)
        p3 = pid[a:a + step].repeat_interleave(nsub)
        q = torch.einsum('pj,qjc->qpc', lam, u3)                                          # [Q, 7, 2]
        val = fn(p3.repeat_interleave(7), q[..., 0].reshape(-1), q[..., 1].reshape(-1)).double()
        val = val.view(u3.shape[0], 7, -1)
        contrib = torch.einsum('qpk,p,q->qk', val, qw, w3)
        contrib = contrib.view(-1, nsub, contrib.shape[1]).sum(1).cpu().numpy()           # per fan triangle (deterministic)
        if out is None:
            out = np.zeros((n_patches, contrib.shape[1]))
        pa = pid_np[a:a + step]
        for k in range(contrib.shape[1]):                                                  # sequential host sums: reproducible
            out[:, k] += np.bincount(pa, weights=contrib[:, k], minlength=n_patches)
    if out is None:
        out = np.zeros((n_patches, 1))
    return torch.as_tensor(out, device=dev)


def mixed_cell_mask(fan: Fan, active, basis: Basis):
    """Fan triangles whose tent cell has active AND inactive corner nodes (there h~ may be a rational function of (u, v); on all
    other cells h~ is a polynomial of degree <= 2 and the degree-5 rule is exact). active [N, S] bool."""
    act = torch.as_tensor(np.asarray(active), device=fan.uv.device)
    iu, iv = fan.cell[:, 0], fan.cell[:, 1]
    corners = []
    for du in ((0, 1) if basis.su > 1 else (0,)):
        for dv in ((0, 1) if basis.sv > 1 else (0,)):
            corners.append(act[fan.pid, (iu + du) * basis.sv + (iv + dv)])
    c = torch.stack(corners, 1)
    return c.any(1) & ~c.all(1)


def exact_chart_masses(chart: Chart, fan: Fan, n_patches, patch_area=None, level=4, m_min=M_MIN):
    """Exact node masses for `chart` from the fan of its patch triangles (fan_cells with chart.basis), then the active-node rule.
      raw m_s = (1 / A) int h_s dA  (exact: bilinear on every fan triangle, degree-5 rule);
      m~_s    = (1 / A) int h~_s dA (exact on cells with all / no active corners; on mixed cells h~ is rational and the rule is
                applied to `level` midpoint subdivisions; the level vs level + 1 difference is returned as the error bound).
    A = sum of the fan's triangle areas per patch (compared with patch_area if given). Sets chart.raw_mass / active / mass."""
    basis = chart.basis
    S = basis.S
    A = torch.as_tensor(np.bincount(fan.pid.cpu().numpy(), weights=fan.w.cpu().numpy(), minlength=n_patches), device=fan.w.device)
    raw = fan_integrate(fan, lambda p, u, v: basis.spatial(u, v), n_patches) / A.clamp(min=1e-300).view(-1, 1)
    st = {'area_rel_err_vs_patch_area_max': None if patch_area is None else
          float(np.abs((A.cpu().numpy() - np.asarray(patch_area)) / np.asarray(patch_area)).max()),
          'raw_sum_minus_1_max_abs': float((raw.sum(1) - 1).abs().max())}

    def tilde(ch):
        mix = mixed_cell_mask(fan, ch.active, basis)
        fn = lambda p, u, v: ch.hats(p, u, v)
        base = fan_integrate(fan, fn, n_patches, sel=~mix)
        mL = fan_integrate(fan, fn, n_patches, level=level, sel=mix)
        mL1 = fan_integrate(fan, fn, n_patches, level=level + 1, sel=mix)
        st.update(mixed_cell_fan_triangles=int(mix.sum()), subdivision_level=level,
                  tilde_mass_level_diff_max_abs=float(((mL1 - mL) / A.clamp(min=1e-300).view(-1, 1)).abs().max()),
                  patches_with_mixed_cells=int(torch.unique(fan.pid[mix]).numel()))
        mt = (base + mL1) / A.clamp(min=1e-300).view(-1, 1)
        return mt.cpu().numpy()
    chart.set_mass_exact(raw.cpu().numpy(), tilde, m_min=m_min)
    st.update(tilde_sum_minus_1_max_abs=float(np.abs(chart.mass.sum(1) - 1).max()),
              active_nodes=int(chart.active.sum()), inactive_nodes=int((~chart.active).sum()),
              patches_with_inactive=int((~chart.active).any(1).sum()), m_min=m_min)
    chart.mass_stats = st
    return chart.mass, st


def tent_interval_mass(n, lo, hi):
    """Analytic integral of each 1-D tent (n nodes) over [lo, hi] subset of [0, 1] (uniform measure): float64 [n] (numpy)."""
    if n == 1:
        return np.array([hi - lo])
    nodes = np.arange(n) / (n - 1)
    h = 1.0 / (n - 1)
    out = np.zeros(n)
    for i, c in enumerate(nodes):
        for a, b in ((c - h, c), (c, c + h)):          # rising / falling half
            x0, x1 = max(a, lo, 0.0), min(b, hi, 1.0)
            if x1 <= x0:
                continue
            f = (lambda x: (x - a) ** 2 / (2 * h)) if b == c else (lambda x: -(b - x) ** 2 / (2 * h))
            out[i] += f(x1) - f(x0)
    return out


# ------------------------------------------------------------------------------------------------------------------ functional source
def sigma_rescale(sig_hat, s, mass):
    """Scalar-contract rescale of a hat-weighted average source estimate (F1 fix, plan 4.1):
      sigma_s = sigma_hat_s * s / (sum_t m~_t sigma_hat_t)  per (patch, bin, channel),
    so sum_s m~_s sigma_s == s up to rounding for every cell with a non-zero denominator. Cells with denominator 0 but s > 0
    (quadrature saw no light where the native points did) fall back to the broadcast sigma_s = s (counted, with their share of
    s); cells with s == 0 get sigma = 0 (cells whose sigma_hat > 0 there are counted).
    sig_hat [N, S, NB, 3], s [N, NB, 3], mass [N, S] (float64 torch) -> (sigma [N, S, NB, 3] float64, stats)."""
    den = torch.einsum('ns,nsmc->nmc', mass, sig_hat)
    pos_s = s > 0
    good = den > 0
    fb = pos_s & ~good
    ratio = torch.where(good, s / torch.where(good, den, torch.ones_like(den)), torch.zeros_like(den))
    sigma = sig_hat * ratio.unsqueeze(1)
    sigma = torch.where(fb.unsqueeze(1), s.unsqueeze(1).expand_as(sigma), sigma)
    zero_s_hat_pos = (~pos_s) & (sig_hat > 0).any(1)
    st = {'cells': int(s.numel()), 'cells_s_pos': int(pos_s.sum()),
          'fallback_broadcast_cells': int(fb.sum()),
          'fallback_share_of_s': float(s[fb].sum() / s.sum().clamp(min=1e-300)),
          's_zero_cells_with_sigma_hat_pos': int(zero_s_hat_pos.sum()),
          # scalar mass of the quadrature estimate that the exact contract forces to 0 (light seen by the dense quadrature in cells
          # where the native s is 0): share of sum_cells sum_t m~_t sigma_hat_t
          'sigma_hat_scalar_share_in_s_zero_cells': float(den[~pos_s].sum() / den.sum().clamp(min=1e-300)),
          'sigma_hat_scalar_in_s_zero_cells_over_sum_s': float(den[~pos_s].sum() / s.sum().clamp(min=1e-300)),
          'ratio_s_over_den_q': {f'q{q:g}': float(torch.quantile(ratio[good & pos_s][:1 << 24].float(), q))
                                 for q in (0.01, 0.5, 0.99)} if bool((good & pos_s).any()) else {}}
    return sigma, st


# ------------------------------------------------------------------------------------------------------------------ relation records
@dataclasses.dataclass
class Relation:
    """One flight's relation records (backend-independent; see RelationBackend in plan section 6).
    Receiver-major: ray r belongs to receiver patch r // K, incident bin (r % K) // kappa.
      hit [N*K] long (-1: none / back face / optical domain), dbin [N*K] long (outgoing bin at the hit patch),
      rw [N*K] float (cos dOmega / kappa, absolute), domain [N*K] bool (ray ended at an optical domain: owned by optics, section 7.3),
      hr [N*K, S] receiver spatial weights h_s(x_origin) / m_s  (functional deposit),
      hs [N*K, S] sender spatial hats h_s(x_hit), ga [N*K, A] sender within-bin angular hats of -w in the hit frame."""
    N: int
    K: int
    kappa: int
    hit: torch.Tensor
    dbin: torch.Tensor
    rw: torch.Tensor
    domain: torch.Tensor | None = None
    hr: torch.Tensor | None = None
    hs: torch.Tensor | None = None
    ga: torch.Tensor | None = None
    prov: Prov | None = None

    def to(self, dev):
        f = lambda x: None if x is None else x.to(dev)
        return dataclasses.replace(self, hit=f(self.hit), dbin=f(self.dbin), rw=f(self.rw), domain=f(self.domain),
                                   hr=f(self.hr), hs=f(self.hs), ga=f(self.ga))


# ------------------------------------------------------------------------------------------------------------------ generator
class ECROH2(nn.Module):
    """model86.ECRO (unchanged module, used by composition) + angular shape head phi.

    phi[n, bin, r, a] >= 0 with sum_a mu_a phi[..., a] = 1 (mu = within-bin angular node masses): the bin mean of the functional
    outgoing radiance equals the native scalar formula exactly; phi only distributes it within the bin. A = 1 -> phi == 1 and the
    model is the native generator (the extra head is then not evaluated)."""

    def __init__(self, basis: Basis = Basis(), native: M86.ECRO | None = None):
        super().__init__()
        self.basis = basis
        self.native = native if native is not None else M86.ECRO()
        R, d = self.native.R, M86.A['token_dim']
        self.R = R
        if basis.A > 1:
            self.head_phi = M86.mlp(d + 16, d, R * basis.A, 2)
            with torch.no_grad():
                self.head_phi[-1].weight.mul_(0.1); self.head_phi[-1].bias.zero_()   # start near-uniform within the bin
        else:
            self.head_phi = None
        self.register_buffer('mu', basis.angular_mass())

    # The generator trunk is model86's; phi needs the per-(patch, bin) head input tb, so the trunk is re-run here with the
    # unchanged submodules (identical arithmetic to model86.ECRO.factors; checked bitwise by tests132).
    def factors(self, gs):
        m = self.native
        N = gs.N
        Ft = m.form_factors(gs) if not hasattr(gs, 'rw_ray') else form_factors_rays(gs)
        opn = 1.0 - Ft.sum(1, keepdim=True)
        x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, m.mat_mlp(m.mat_states[gs.mat]), opn], 1)
        t = m.inp(x)
        for l in range(m.rounds):
            msg = Ft @ m.msg[l](t)
            gm = m.glb[l](t).mean(0, keepdim=True).expand(N, -1)
            t = t + m.upd[l](torch.cat([t, msg, gm], 1))
        be = torch.cat([m.bin_dirs, m.bin_emb], 1)
        tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
        f = {'c': Fn.softplus(m.head_c(tb)).view(N, NB, 3, m.R),
             'a': Fn.softplus(m.head_a(tb)).view(N, NB, 3, m.R),
             'Q': Fn.softplus(m.head_Q(t)).view(N, 3, m.RHO, m.R),
             'P': Fn.softplus(m.head_P(t)).view(N, 3, m.R, m.RHO)}
        if self.head_phi is not None:
            w = Fn.softplus(self.head_phi(tb)).view(N, NB, m.R, self.basis.A) + 1e-6
            f['phi'] = w / (w * self.mu).sum(-1, keepdim=True)
        return f


def form_factors_rays(gs):
    """Form factors with per-ray quadrature weights (D01 layouts draw independent ray sets per patch): gs.rw_ray [N, K]."""
    N, K = gs.hit.shape
    w = gs.rw_ray / math.pi
    ok = gs.hit >= 0
    idx = (torch.arange(N, device=w.device).view(N, 1) * N + gs.hit.clamp(min=0))[ok]
    return torch.zeros(N * N, device=w.device, dtype=w.dtype).index_put_((idx,), w[ok], accumulate=True).view(N, N)


# ------------------------------------------------------------------------------------------------------------------ application
def node_activations(f, sigma):
    """sigma [L, N, S, NB, 3] -> u [L, N, S, 3, R] = c . sigma_s (local response at every spatial node)."""
    return torch.einsum('nmcr,lnsmc->lnscr', f['c'], sigma)


def flight(f, rel: Relation, u, basis: Basis, chunk=1 << 19):
    """One learned flight of the once-scattered functional sender state.
    Sender radiance on ray k (sender j = hit_k, outgoing bin d = dbin_k):
        L_k[c] = sum_r a[j, d, c, r] * phi~_k[r] * sum_s hs[k, s] u[j, s, c, r],   phi~_k[r] = sum_a ga[k, a] phi[j, d, r, a]
    Receiver deposit: e[i, s, m, c] = sum_{k in (i, m)} hr[k, s] rw_k L_k[c]   (hr = h_s / m_s: scalar compatible).
    u [L, N, S, 3, R] -> e [L, N, S, NB, 3]. Rays with hit < 0 (none / back face / optical domain) contribute nothing."""
    Ls, N, S = u.shape[0], rel.N, basis.S
    K, kap = rel.K, rel.kappa
    a, phi = f['a'], f.get('phi')
    if S > 1:
        chunk = min(chunk, 1 << 16)          # u[:, j] gathers [L, k, S, 3, R]
    acc = u.new_zeros(Ls, N * NB, S, 3)
    total = N * K
    for r0 in range(0, total, chunk):
        r1 = min(total, r0 + chunk)
        hit = rel.hit[r0:r1]; ok = hit >= 0
        j = hit.clamp(min=0); d = rel.dbin[r0:r1]
        A_k = a[j, d]                                                                       # [k, 3, R]
        if phi is not None:
            A_k = A_k * torch.einsum('ka,kra->kr', rel.ga[r0:r1], phi[j, d]).unsqueeze(1)
        if S == 1:
            u_k = u[:, j, 0]                                                                 # [L, k, 3, R]
        else:
            u_k = torch.einsum('ks,lkscr->lkcr', rel.hs[r0:r1], u[:, j])
        Lk = (A_k.unsqueeze(0) * u_k).sum(-1) * (ok.to(u.dtype) * rel.rw[r0:r1]).view(1, -1, 1)   # [L, k, 3]
        ridx = torch.arange(r0, r1, device=u.device)
        recv = ridx // K; m = (ridx % K) // kap
        slot = recv * NB + m                                                                 # receiver (patch, bin)
        if S == 1:
            acc = acc.index_add(1, slot, Lk.unsqueeze(2))
        else:
            dep = torch.einsum('ks,lkc->lksc', rel.hr[r0:r1], Lk)                             # [L, k, S, 3]
            acc = acc.index_add(1, slot, dep)
    return acc.view(Ls, N, NB, S, 3).permute(0, 1, 3, 2, 4).contiguous()


def tail(f, gs, u_mean):
    """Native Q/P global tail (scalar, broadcast): u_mean [L, N, 3, R] (node-mass mean of u) -> y_g [L, N, 3, R]."""
    wq = torch.einsum('ncpr,lncr,n->lcp', f['Q'], u_mean, gs.area)
    return torch.einsum('ncrp,lcp->lncr', f['P'], wq)


def outgoing_coeffs(f, y, phi=True):
    """y [L, N, S, 3, R] -> functional outgoing coefficients b [L, N, S, NB, A, 3] (or [L, N, S, NB, 1, 3] without phi)."""
    if phi and 'phi' in f:
        return torch.einsum('ndcr,lnscr,ndra->lnsdac', f['a'], y, f['phi'])
    return torch.einsum('ndcr,lnscr->lnsdc', f['a'], y).unsqueeze(-2)


def evaluate(f, y_single, y_tail, pid, bn, hsp, gang):
    """Point evaluation of the outgoing radiance at samples (patch pid, outgoing bin bn, spatial hats hsp [M, S], angular hats
    gang [M, A]); y_single [L, N, S, 3, R] (functional), y_tail [L, N, 3, R] (broadcast) -> L_single [L, M, 3], L_tail [L, M, 3]."""
    a = f['a'][pid, bn]                                                                     # [M, 3, R]
    ys = torch.einsum('ms,lmscr->lmcr', hsp, y_single[:, pid])
    if 'phi' in f:
        ph = torch.einsum('ma,mra->mr', gang, f['phi'][pid, bn])
        Ls_ = (a.unsqueeze(0) * ph.view(1, -1, 1, a.shape[-1]) * ys).sum(-1)
    else:
        Ls_ = (a.unsqueeze(0) * ys).sum(-1)
    Lt = (a.unsqueeze(0) * y_tail[:, pid]).sum(-1)
    return Ls_, Lt


def bin_mean_tables(f, y_single, y_tail, mass):
    """Native-compatible scalar tables: patch-area x bin solid-angle means. y [L,N,S,3,R], mass [N,S] -> (Bsingle, Btail) [L,N,NB,3]."""
    ym = torch.einsum('ns,lnscr->lncr', mass, y_single)
    Bs = torch.einsum('ndcr,lncr->lndc', f['a'], ym)
    Bt = torch.einsum('ndcr,lncr->lndc', f['a'], y_tail)
    return Bs, Bt


def apply_h2(f, gs, rel: Relation, sigma, mass, basis: Basis, use_single=True, use_global=True, e_extra=None):
    """Full integrated application on one geometry.
      sigma [L, N, S, NB, 3] functional source; mass [N, S]; e_extra [L, N, S, NB, 3] optional additional incident functional
      (optical exit deposition, witness B) that enters the receiver response (and, as a once-scattered sender, the next flight
      when the caller composes a second pass).
    Returns dict with y_single [L,N,S,3,R], y_tail [L,N,3,R], u [L,N,S,3,R], e [L,N,S,NB,3]."""
    u = node_activations(f, sigma)
    Ls, N = u.shape[0], gs.N
    out = {'u': u}
    y = torch.zeros_like(u)
    if use_single:
        e = flight(f, rel, u, basis)
        if e_extra is not None:
            e = e + e_extra
        out['e'] = e
        y = y + node_activations(f, e)
    out['y_single'] = y
    if use_global:
        um = torch.einsum('ns,lnscr->lncr', mass.to(u.dtype), u)
        out['y_tail'] = tail(f, gs, um)
    else:
        out['y_tail'] = torch.zeros(Ls, N, 3, u.shape[-1], device=u.device, dtype=u.dtype)
    return out


def relation_from_native(gs, rw_shared=None, rw_ray=None):
    """Scalar Relation from a model86-style GeoState (hit / dbin [N, K]) and the shared rw[K] or per-ray rw [N, K]."""
    N, K = gs.hit.shape
    rw = rw_ray.reshape(-1) if rw_ray is not None else rw_shared.view(1, K).expand(N, K).reshape(-1)
    return Relation(N, K, K // NB, gs.hit.reshape(-1), gs.dbin.reshape(-1), rw)
