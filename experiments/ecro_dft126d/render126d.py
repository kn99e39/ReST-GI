"""WL126D Stage D / E: integrated Event-3 / HIGH rendering of the learned H2 chain and the
frozen-weight E2 geometry-edit witness.

ECRO HIGH at a camera pixel is thr(x1) * B[patch(x2), bin(x2 -> x1)] (pt86 / tracer115 event-2
readout), where B holds the outgoing radiance of x2 made of two or more scattering events. The
learned H2 chain of a receiver cohort (C1) produces the single-flight Event-3 part of B at the
cohort's 16 Lambert receivers that is carried by light leaving the cohort's sender patches:

    B = REST + COH + TAIL

REST = native Event-3 of every other (sender, receiver) pair, TAIL = native Q/P global tail, both
common to every arm (historical readout); COH = the cohort flight, the only arm-dependent part. The
native table is linear in the sender outgoing radiance b and in the receiver latent, so
REST = B3(b) - B3(b restricted to cohort senders, at cohort receivers) exactly; D0 = REST +
native COH + TAIL is the historical native ECRO image (checked against the WL125B arm A render).

For a Lambert receiver the outgoing radiance is direction independent, so a chain's COH rows are
its four bilinear diffuse probes T_s = int phi_s(u, v) L_out(u, v) du dv:
    patch readout  (primary)   : one value per receiver patch, sum_s T_s, every bin and subcell
    subcell readout (secondary) : 4 x 4 subcell averages of the L2 bilinear reconstruction.
The physical oracle rows come from the dense-bank physical incident hit values of independent
halves (half B is the reference, half A its precision); the subcell oracle bins those hit values
by subcell. All COH tables are rendered in one paired camera pass with REST and TAIL, so every
arm shares LOW, camera paths, REST and TAIL; images compose linearly from the per-table readouts.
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

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import learn126d as L  # noqa: E402
import workload126d as W  # noqa: E402
from workload126d import t, NB, FAMILIES, dr, mi, F, U  # noqa: E402
from ports126 import configure, json_write  # noqa: E402
sys.path.insert(0, str(HERE.parent / "ecro_fs125b"))
from source125b import acquire, native_scalar  # noqa: E402
import pt86  # noqa: E402
from backend124 import G, D115, deflate  # noqa: E402
from data125a import anchors, load_glossy, read  # noqa: E402
from render124 import State  # noqa: E402
from render125 import registry  # noqa: E402
from render125a import communicate  # noqa: E402
from train125a import native, load_base  # noqa: E402
from ecro125 import native_global  # noqa: E402
from spatial125b import SplitContext, original, junction, FSR  # noqa: E402
from physical126 import PRIMARY, make, capture, rows  # noqa: E402
import closure83_dr as CD  # noqa: E402
import tracer115  # noqa: E402
import analyzeB115 as AB  # noqa: E402
import masks86  # noqa: E402

DEV = "cuda"
KA = 8
LUM = np.array([0.2126, 0.7152, 0.0722])
GROUP_OF = {"E2_T0": "E2P", "E2_T1": "E2P", "N5": "N5", "N7": "N7"}
COHORT_KEY = {"E2P": ("E2_T0", "stress"), "N5": ("N5", "stress"), "N7": ("N7", "stress")}
FX125B = ROOT / "results" / "fs125b" / "primary" / "render"


# ------------------------------------------------------------------ GPU cap ---

class Throttle:
    """Duty-cycle cap: after each GPU segment, sleep busy * (1 / duty - 1). The control file
    {"duty": d, "torch_memory_fraction": f} is re-read when it changes."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.mtime = None
        self.duty, self.fraction = 1.0, None
        self.busy = self.slept = 0.0
        self.read()

    def read(self):
        if self.path is None or not self.path.exists():
            return
        m = self.path.stat().st_mtime
        if m == self.mtime:
            return
        try:                                    # a partly written control file keeps the previous setting
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        self.mtime = m
        self.duty = min(max(float(d.get("duty", 1.0)), 0.05), 1.0)
        f = d.get("torch_memory_fraction")
        if f is not None and f != self.fraction:
            torch.cuda.set_per_process_memory_fraction(float(f))
            torch.cuda.empty_cache()
            self.fraction = f

    def sync(self):
        dr.sync_thread()
        torch.cuda.synchronize()

    def begin(self):
        self.sync()
        self.t0 = time.perf_counter()

    def end(self):
        self.sync()
        busy = time.perf_counter() - self.t0
        self.busy += busy
        self.read()
        if self.duty < 1:
            s = busy * (1 / self.duty - 1)
            time.sleep(s)
            self.slept += s
        return busy


TH = Throttle(None)


def timed(key, rec, fn, reps=1):
    """Median busy seconds of fn over reps runs (synchronised; throttle sleep outside the timing)."""
    out, ts = None, []
    for _ in range(reps):
        TH.begin()
        out = fn()
        ts.append(TH.end())
    if rec is not None:
        rec[key] = float(np.median(ts))
    return out


# --------------------------------------------------------------- coupling ---

class Coupling:
    """Group._coupling / couple / project for any bank list (dense half A, native relation rays or
    the edited geometry). per = samples per bin per receiver of the banks."""

    def __init__(self, co, banks, per, lut):
        n = len(co.recv)
        m = len(banks)
        q = np.concatenate([bk["q"].reshape(n, -1, 4) for bk in banks], 1)
        w = np.concatenate([bk["ww"].reshape(n, -1) for bk in banks], 1) / m
        self.q, self.w = t(q), t(w)
        stride = NB * per
        self.hit_r = t(np.concatenate([bk["hit"] // stride for bk in banks]), torch.long)
        self.hit_c = t(np.concatenate([k * stride + bk["hit"] % stride for k, bk in enumerate(banks)]), torch.long)
        self.n_recv, self.P = n, len(co.patches)
        src = np.concatenate([bk["src"] for bk in banks])
        self.h_src = t(np.array([lut[int(p)] for p in src]), torch.long)
        self.h_sb = t(np.concatenate([bk["sb"] for bk in banks]), torch.long)
        sq = t(np.concatenate([bk["sq"] for bk in banks]))
        ix, wq = L.local_stencil(sq, self.h_sb, L.LOCAL441)
        self.Qh = L.evaluation_matrix(self.h_src, self.h_sb, ix, wq, self.P)
        H = len(self.h_src)
        rows_m, vals_m, rows_1, vals_1, cols_m, cols_1, seen, mass_f, mass_s = [], [], [], [], [], [], [], [], []
        for r in range(n):
            qr, wr = self.q[r], self.w[r]
            bn = torch.as_tensor(np.concatenate([bk["bn"].reshape(n, -1)[r] for bk in banks]), device=DEV).long()
            ix, hw = L.local_stencil(qr, bn, L.LOCAL441)
            key = bn[:, None] * 441 + ix
            mass = torch.zeros(NB * 441, device=DEV, dtype=torch.float64).index_add_(0, key.reshape(-1), (hw * wr[:, None]).reshape(-1).double())
            bmass = torch.zeros(NB, device=DEV, dtype=torch.float64).index_add_(0, bn, wr.double())
            mb = mass.reshape(NB, 441)
            sn = mb > mb.amax(-1, keepdim=True).clamp_min(1e-30) * 1e-6
            seen.append(sn)
            mass_f.append((mb * sn).float())
            mass_s.append(bmass.float())
            hits = torch.nonzero(self.hit_r == r).squeeze(1)
            cols = self.hit_c[hits]
            kk = key[cols]
            vv = (hw[cols] * wr[cols, None]).double() / mass[kk].clamp_min(1e-30)
            rows_m.append((r * NB * 441 + kk).reshape(-1))
            vals_m.append((vv * sn.reshape(-1)[kk]).reshape(-1))
            rows_1.append(r * NB + bn[cols])
            vals_1.append(wr[cols].double() / bmass[bn[cols]].clamp_min(1e-30))
            cols_m.append(hits[:, None].expand(-1, 16).reshape(-1))
            cols_1.append(hits)
        self.Pm = torch.sparse_coo_tensor(torch.stack((torch.cat(rows_m), torch.cat(cols_m))), torch.cat(vals_m).float(),
                                          (n * NB * 441, H)).coalesce().to_sparse_csr()
        self.P1 = torch.sparse_coo_tensor(torch.stack((torch.cat(rows_1), torch.cat(cols_1))), torch.cat(vals_1).float(),
                                          (n * NB, H)).coalesce().to_sparse_csr()
        self.seen = torch.stack(seen)
        mf, ms = torch.stack(mass_f).mean(0), torch.stack(mass_s).mean(0)
        self.node_mass = {True: mf / ms.sum(), False: ms / ms.sum()}

    def couple(self, b, functional):
        if not functional:
            return b.reshape(b.shape[0], -1, NB, 3)[:, self.h_src, self.h_sb]
        return L.apply_rows(self.Qh, L.to_local441(b, self.P))

    def project(self, y, functional):
        B, H, _ = y.shape
        Y = y.permute(1, 0, 2).reshape(H, B * 3)
        e1 = (self.P1 @ Y).reshape(self.n_recv, NB, B, 3).permute(2, 0, 1, 3)
        if not functional:
            return e1
        em = (self.Pm @ Y).reshape(self.n_recv, NB, 441, B, 3).permute(3, 0, 1, 2, 4)
        e = torch.where(self.seen[None, ..., None], em, e1[:, :, :, None, :])
        return e.reshape(B, self.n_recv, NB * 441, 3)

    def nbytes(self):
        sp = lambda M: M.values().nbytes + M.col_indices().nbytes + M.crow_indices().nbytes
        return dict(Qh=sp(self.Qh), Pm=sp(self.Pm), P1=sp(self.P1), hits=int(len(self.h_src)))


def same_coupling(a, g):
    """Coupling reproduces the C1 Group coupling exactly (dense half A)."""
    eq = lambda x, y: x.shape == y.shape and bool(torch.equal(x, y))
    csr = lambda x, y: (x.shape == y.shape and bool(torch.equal(x.crow_indices(), y.crow_indices()))
                        and bool(torch.equal(x.col_indices(), y.col_indices())) and bool(torch.equal(x.values(), y.values())))
    return dict(h_src=eq(a.h_src, g.h_src), h_sb=eq(a.h_sb, g.h_sb), seen=eq(a.seen, g.seen),
                P1=csr(a.P1, g.P1), Qh=csr(a.Qh, g.Qh), Pm=csr(a.Pm, g.Pm),
                node_mass=all(bool(torch.equal(a.node_mass[k], g.node_mass[k])) for k in (True, False)))


def native_banks(ctx, recv, patches):
    """The native relation rays (8 per receiver address, u_state offsets) in bank format."""
    rand = ctx.u_state_np[:, 0].T.astype(np.float64)
    K = NB * KA
    bins = np.arange(K) // KA
    q = rand.copy()
    q[:, 2] = (bins // 16 + rand[:, 2]) * 0.25
    q[:, 3] = (bins % 16 + rand[:, 3]) / 16
    b = np.tile(bins, len(recv))
    q = np.tile(q, (len(recv), 1)).astype(np.float32)
    bank = trace_bank(ctx, recv, patches, b, q)
    bank["ww"] = q[:, 2] * (2 * math.pi / (NB * KA))
    return bank


def trace_bank(ctx, recv, patches, b, q):
    """workload126d.bank_geometry with given (bin, q) samples (one block of NB * per per receiver)."""
    per = len(q) // len(recv)
    pid = np.repeat(recv, per)
    keep_ix, src, coord, sbin = [], [], [], []
    for start in range(0, len(pid), W.LANES):
        section = slice(start, start + W.LANES)
        p = U(np.ascontiguousarray(pid[section], dtype=np.uint32))
        u, v, z, f = (F(np.ascontiguousarray(a, dtype=np.float32)) for a in q[section].T)
        tt, bv, n = ctx.patch_frame(p)
        point, nn, _ = ctx.patch_point(p, u, v)
        az = (2 * f - 1) * math.pi
        h = dr.sqrt(dr.maximum(1 - z * z, 0.))
        w = tt * (h * dr.cos(az)) + bv * (h * dr.sin(az)) + n * z
        ok = dr.dot(w, nn) > 1e-3
        ray = mi.Ray3f(point + 1e-4 * nn, w)
        si = ctx.scene.ray_intersect(ray, ok)
        valid = ok & si.is_valid() & (si.to_local(-w).z > 1e-6)
        sid = ctx.shape_id(si)
        hit, bins = ctx.patch_bin(si, sid, -w)
        hh, bb, vv = W.as_columns(hit, bins, valid).T.astype(np.int32)
        ix = np.flatnonzero(vv.astype(bool) & np.isin(hh, patches))
        if not len(ix):
            continue
        idx = U(ix.astype(np.uint32))
        gsi = dr.gather(mi.SurfaceInteraction3f, si, idx)
        gw = -dr.gather(mi.Ray3f, ray, idx).d
        gh = dr.gather(U, hit, idx)
        ta, bi, no = ctx.patch_frame(gh)
        a0, a1 = ctx.subcoord(gsi, gh)
        query = W.as_columns(a0, a1, dr.dot(gw, no), (dr.atan2(dr.dot(gw, bi), dr.dot(gw, ta)) + math.pi) / (2 * math.pi))
        query[:, :2] = query[:, :2].clip(0, 1)
        keep_ix.append(start + ix)
        src.append(hh[ix])
        coord.append(query)
        sbin.append(bb[ix])
    cat = lambda x, d: np.concatenate(x) if x else np.zeros(0, d)
    return dict(q=q, bn=b, hit=cat(keep_ix, np.int64), src=cat(src, np.int32),
                sq=(np.concatenate(coord) if coord else np.zeros((0, 4))).astype(np.float32), sb=cat(sbin, np.int32))


class EditCohort(W.Cohort):
    """workload126d.Cohort on another geometry with a fixed cohort identity (sender patches,
    receivers) and the bank / sender-query seeds of the training geometry."""

    def __init__(self, tag, seed_tag, patches, recv, proto):
        self.tag = tag
        self.ctx, self.cfg, self.sss = make(tag)
        capture(self.ctx)
        self.patches = np.sort(np.asarray(patches))
        self.source_patches = (np.arange(self.ctx.G.SBASE, self.ctx.G.N) if self.sss else self.patches)
        self.recv = np.asarray(recv)
        self.albedo = t(self.ctx.mats.states[self.ctx.G.PMAT[self.recv]][:, [0, 8, 16]])
        m = proto["banks_per_half"]["sss" if self.sss else "er"]
        base = proto["seed_base"] + PRIMARY.index(seed_tag) * 1207723
        self.halves = []
        for h in range(2):
            banks = [W.bank_geometry(self.ctx, self.recv, self.patches, base + h * W.HALF_STRIDE + k * 172279) for k in range(m)]
            self.halves.append(dict(banks=banks, targets=W.Targets(banks, self.recv, self.albedo)))
        self.sender = W.sender_geometry(self.ctx, self.patches, proto["sender_queries_per_bin"], base + 7733299, self.sss)
        self.parts = []
        for h in self.halves:
            bk = h["banks"]
            sq = []
            for b_ in bk:
                ofs = np.cumsum([0] + [dr.width(r) for r in b_["rays"]])
                sq.extend(b_["sq"][ofs[i]:ofs[i + 1]] for i in range(len(b_["rays"])))
            self.parts.append(W.Flat(self.ctx, [r for b_ in bk for r in b_["rays"]], [x for b_ in bk for x in b_["sis"]], sq))
            for b_ in bk:
                b_.pop("rays"), b_.pop("sis"), b_.pop("sids")
        sg = self.sender
        self.parts.append(W.Flat(self.ctx, sg["rays"], sg["sis"], np.split(sg["q"], np.cumsum([dr.width(r) for r in sg["rays"]])[:-1]),
                                 sids=sg["sids"], keep_chunks=self.sss))
        for k in ("rays", "sis", "sids"):
            sg.pop(k)
        PTB = np.asarray(self.ctx.PTB).reshape(-1, 21)
        self.normal = PTB[self.patches[0], 15:18].astype(np.float32)
        self.frames = PTB[self.patches, 9:18].reshape(-1, 3, 3)


# ------------------------------------------------------------------ chain ---

D_ARMS = {   # name: (C1 sender arm, coupling)
    "D1_SS": ("SS", "dense"), "D2_FF_r16": ("FF_r16", "dense"), "D2_FF_r256": ("FF_r256", "dense"),
    "D3_FF": ("FF", "dense"), "D4_FF_native": ("FF", "native"), "D4_SS_native": ("SS", "native"),
}


def checkpoint_paths(c1_root, group):
    out = {}
    for name, (arm, _) in D_ARMS.items():
        for sd in (1268101, 1268102):
            p = c1_root / "checkpoints" / f"{group}__{arm}__modular__{sd}.pt"
            if p.exists():
                out[(name, sd)] = p
    return out


class Chain:
    """Frozen C1 senders and cohort receivers on one geometry: inputs from a light configuration,
    T for every arm, physical targets and oracle diagnostics."""

    def __init__(self, g, co, group, c1_root, couplings, rec=None):
        self.g, self.co, self.group = g, co, group
        self.cpl = couplings                                  # {"dense": ..., "native": ...}
        self.lut = {int(q): i for i, q in enumerate(co.patches)}
        tag, cohort = COHORT_KEY[group]
        self.rcv, self.rcv_digest, self.snd, self.snd_digest = {}, {}, {}, {}
        for functional in (False, True):
            st = torch.load(c1_root / "checkpoints" / f"receiver_{tag}_{cohort}_{'F' if functional else 'S'}.pt")
            r = L.load_params(L.Receiver(functional, g.node_mass[functional]).to(DEV), st["params"])
            assert L.digest(r) == st["info"]["digest"]
            self.rcv[functional] = r.eval()
            self.rcv_digest[functional] = st["info"]["digest"]
        geo = dict(src_f=L.spatial_nodes(co.ctx, co.source_patches, 7), src_s=L.spatial_nodes(co.ctx, co.source_patches, 1),
                   out_f=L.spatial_nodes(co.ctx, co.patches, 3), out_s=L.spatial_nodes(co.ctx, co.patches, 1))
        self.geo = geo
        for (name, sd), p in checkpoint_paths(c1_root, group).items():
            arm = D_ARMS[name][0]
            if (arm, sd) in self.snd:
                continue
            ck = torch.load(p)
            assert ck["arm"] == arm and ck["seed"] == sd and ck["supervision"] == "modular"
            s = L.load_params(L.Sender(geo, arm).to(DEV), ck["sender"]).eval()
            run = json.loads((c1_root / "runs" / f"{group}__{arm}__modular__{sd}.json").read_text())
            assert L.digest(s) == run["result"]["sender_digest"], p
            self.snd[(arm, sd)] = s
            self.snd_digest[(arm, sd)] = run["result"]["sender_digest"]

    def inputs(self, kind, cfg):
        slot, uv, power = self.co.sources(kind, cfg)
        alpha, s = W.encode_local(slot, uv, power, self.co.source_patches)
        P = len(self.co.source_patches)
        xf = alpha.reshape(P, NB, 49, 9, 3).permute(0, 2, 1, 3, 4).reshape(1, P * 49, NB * 9, 3)
        return {False: s.reshape(1, P, NB, 3), True: xf}, (slot, uv, power)

    def arms(self):
        return [(name, sd) for name, (arm, coupling) in D_ARMS.items() for sd in (1268101, 1268102)
                if (arm, sd) in self.snd and coupling in self.cpl]

    @torch.no_grad()
    def run(self, x, rec=None):
        """T [16, 21] for every (D arm, seed) and the sender-delivered hit values."""
        out, deliver = {}, {}
        for name, sd in self.arms():
            arm, coupling = D_ARMS[name]
            fin, fout, _ = L.ARMS[arm]
            snd = self.snd[(arm, sd)]
            cp = self.cpl[coupling]
            key = f"{name}/{sd}"
            if rec is not None and coupling == "dense" and sd == 1268101:
                b = timed(f"sender/{arm}", rec, lambda: snd(x[fin]), reps=3)
                y = timed(f"couple/{arm}", rec, lambda: cp.couple(b, fout), reps=3)
                e = timed(f"project/{arm}", rec, lambda: cp.project(y, fout), reps=3)
                T = timed(f"receiver/{arm}", rec, lambda: self.rcv[fout](e, self.co.albedo), reps=3)
            else:
                b = snd(x[fin])
                y = cp.couple(b, fout)
                T = self.rcv[fout](cp.project(y, fout), self.co.albedo)
            out[key] = T[0]
            deliver[key] = y[0]
        return out, deliver

    @torch.no_grad()
    def physical(self, kind, cfg, seed, draws):
        halves, _ = self.co.values(kind, cfg, seed=seed, draws=draws)
        T = [self.co.halves[h]["targets"](halves[h]) for h in (0, 1)]
        sub = [binned_subcells(self.co.halves[h]["targets"], halves[h], self.co.albedo) for h in (0, 1)]
        return halves, T, sub

    @torch.no_grad()
    def oracles(self, y_phys_a, deliveries):
        """Physical half-A incident -> learned receiver; learned sender -> exact half-A functionals."""
        cp = self.cpl["dense"]
        out = {}
        for functional, label in ((False, "SS"), (True, "FF")):
            out[f"O_phys_to_{label}_receiver"] = self.rcv[functional](cp.project(y_phys_a[None], functional), self.co.albedo)[0]
        tg = self.co.halves[0]["targets"]
        for key, y in deliveries.items():
            if key.startswith(("D1_SS/", "D3_FF/")):
                out[f"O_{key.split('/')[0][3:]}_sender_to_exact/{key.split('/')[1]}"] = tg(y)
        return out


C1_ROOT = ROOT / "results" / "dft126d" / "stageC1"


def binned_subcells(tg, y, albedo):
    """Physical 4 x 4 subcell Lambert outgoing radiance of a half: albedo / pi * 16 * sum w y."""
    u = tg.q[tg.hit_r, tg.hit_c, 0]
    v = tg.q[tg.hit_r, tg.hit_c, 1]
    w = tg.w[tg.hit_r, tg.hit_c]
    sub = (u * 4).floor().clamp(0, 3).long() + 4 * (v * 4).floor().clamp(0, 3).long()
    out = torch.zeros(tg.n * 16, 3, device=DEV, dtype=torch.float64)
    out.index_add_(0, tg.hit_r * 16 + sub, (w[:, None] * y).double())
    return (out.reshape(tg.n, 16, 3) * albedo[:, None, :].double() * (16 / math.pi)).float()


def _bilinear_subcell_matrix():
    """[16 subcells, 4 probes]: subcell average of the L2 bilinear reconstruction from the four
    SPATIAL4 moments (probe s = 2 iu + iv, subcell k = su + 4 sv)."""
    G1 = np.array([[1 / 3, 1 / 6], [1 / 6, 1 / 3]])
    Ginv = np.linalg.inv(np.kron(G1, G1))
    h = lambda i, j: (2 * j + 1) / 8 if i == 1 else 1 - (2 * j + 1) / 8
    A = np.zeros((16, 4))
    for su in range(4):
        for sv in range(4):
            for iu in range(2):
                for iv in range(2):
                    A[su + 4 * sv, 2 * iu + iv] = h(iu, su) * h(iv, sv)
    return A @ Ginv


BIL = _bilinear_subcell_matrix()


def rows_from_T(T):
    """T [n, 21] -> patch rows [n, 3] and subcell rows [n, 16, 3] (Lambert receivers)."""
    d = T.reshape(-1, 7, 3)[:, :4, :]
    patch = d.sum(1)
    sub = torch.einsum("ks,nsc->nkc", t(BIL), d)
    return patch, sub


# ---------------------------------------------------------------- tables ---

def pc_rep(N, recv, rows):
    """'pc' representation: 16 subcells x NB bins at the cohort receivers, zero elsewhere.
    rows [n, 16, NB, 3]."""
    n = len(recv)
    vals = torch.zeros(n * 16 * NB + NB, 3, device=DEV)
    vals[: n * 16 * NB] = rows.reshape(-1, 3)
    Kp = np.ones(N, np.uint32)
    off = np.full(N, n * 16 * NB, np.uint32)
    Kp[recv] = 4
    off[recv] = np.arange(n, dtype=np.uint32) * 16 * NB
    T_ = F(vals.reshape(-1).contiguous())
    dr.eval(T_)
    return {"kind": "pc", "Kp": U(Kp), "off": U(off), "T": T_, "T_owner": vals}


def full_rep(table):
    """'pc' representation of a per-patch table [N, NB, 3] (Kp = 1)."""
    N = table.shape[0]
    T_ = F(table.reshape(-1).contiguous())
    dr.eval(T_)
    return {"kind": "pc", "Kp": U(np.ones(N, np.uint32)), "off": U((np.arange(N) * NB).astype(np.uint32)), "T": T_, "T_owner": table}


def expand_rows(x):
    """[n, 3] -> [n, 16, NB, 3]; [n, 16, 3] -> [n, 16, NB, 3]; [n, NB, 3] -> [n, 16, NB, 3]."""
    if x.dim() == 2:
        return x[:, None, None, :].expand(-1, 16, NB, 3).contiguous()
    if x.shape[1] == 16:
        return x[:, :, None, :].expand(-1, 16, NB, 3).contiguous()
    return x[:, None].expand(-1, 16, NB, 3).contiguous()


# --------------------------------------------------------------- renderers ---

def pc_lookup(rep, pid, bn, a, b, active):
    Kp = dr.gather(U, rep["Kp"], pid)
    off = dr.gather(U, rep["off"], pid)
    Kf = F(Kp)
    su = U(dr.clamp(dr.floor(a * Kf), 0, Kf - 1))
    sv = U(dr.clamp(dr.floor(b * Kf), 0, Kf - 1))
    idx = off + (su + Kp * sv) * NB + bn
    return [dr.gather(F, rep["T"], idx * 3 + c, active) for c in range(3)]


def er_trace2(ctx, ray, N, rng, lights, reps):
    """pt86.Ctx.trace for ref 'ER', mode 'ecro', kmax 2, with every table of reps read at x2."""
    scene, mats = ctx.scene, ctx.mats
    thr = mi.Color3f(1.0)
    active = mi.Bool(True)
    out = {}

    def add(name, c):
        for i, ch in enumerate((c.x, c.y, c.z)):
            key = f"{name}{i}"
            out[key] = out[key] + ch if key in out else ch

    for k in (1, 2):
        si = scene.ray_intersect(ray, active)
        active &= si.is_valid()
        sid = ctx.shape_id(si)
        mid = dr.gather(U, ctx.SMAT, sid)
        wi = si.to_local(-ray.d)
        active &= wi.z > 1e-6
        wi = dr.select(active, wi, mi.Vector3f(0, 0, 1))
        if k == 2:
            pid, bn = ctx.patch_bin(si, sid, -ray.d)
            a, b = ctx.subcoord(si, pid)
            for name, rep in reps.items():
                v = pc_lookup(rep, pid, bn, a, b, active)
                add("hl|" + name, dr.select(active, thr * mi.Color3f(*v), 0.0))
        cl = CD.DrClosure83("ER", mats.states, mid)
        c = mi.Color3f(0.0)
        for li in range(lights.n):
            dl = lights.pos[li] - si.p
            d2 = dr.squared_norm(dl)
            wl = dl * dr.rsqrt(d2)
            wo_l = si.to_local(wl)
            on = active & (wo_l.z > 1e-6) & (dr.dot(-wl, lights.axis[li]) > lights.cc[li])
            occ = scene.ray_test(si.spawn_ray_to(lights.pos[li]), on)
            vis = on & ~occ
            wo_s = dr.select(vis, wo_l, mi.Vector3f(0, 0, 1))
            f = cl.eval(wi, wo_s, vis)
            c += dr.select(vis, thr * f * lights.rgb[li] * dr.rcp(d2), 0.0)
        add("e1" if k == 1 else "e2", c)
        if k == 2:
            break
        u1 = rng.next_float32()
        u2 = mi.Point2f(rng.next_float32(), rng.next_float32())
        wo, pdf, w, valid = cl.sample(wi, u1, u2, active)
        thr = thr * dr.select(valid, w, 0.0)
        active &= valid
        ray = si.spawn_ray(si.to_world(wo))
    return out


def er_render(ctx, lights, cam, res, spp, seed, reps=None, mode="ecro", kmax=None, b=16):
    """Per-launch seeding of pt86.Ctx.render (seed * 1000003 + launch); mode 'ecro' reads every
    table of reps, mode 'cam' is the pt86 path tracer (kmax camera events). Throttled per launch."""
    n = res * res
    acc = {}
    done, launch = 0, 0
    while done < spp:
        TH.begin()
        bb = min(b, spp - done)
        N = n * bb
        sd = dr.opaque(mi.UInt64, seed * 1000003 + launch)
        rng = mi.PCG32(size=N, initstate=sd, initseq=mi.UInt64(0))
        ray, pix = pt86.gen_rays(cam, res, bb, rng)
        if mode == "ecro":
            out = er_trace2(ctx, ray, N, rng, lights, reps)
        else:
            out, _ = ctx.trace(ray, N, rng, sd, "ER", kmax, lights, "cam")
        a = ctx.accum(out, pix, n)
        for k_, v in a.items():
            acc[k_] = acc[k_] + v if k_ in acc else v
        TH.end()
        done += bb
        launch += 1
    names = sorted({k[:-1] for k in acc})
    return {nm: (np.stack([acc[f"{nm}{c}"] for c in range(3)], -1).reshape(res, res, 3) / spp).astype(np.float32) for nm in names}


def sss_render(ctx, lights, cam, res, spp, seed, reps, b=64, group=8):
    """tracer115.Ctx115.readout_multi with a throttle per launch (same seeding and estimator)."""
    n = res * res
    img = {}
    for launch, done in enumerate(range(0, spp, b)):
        TH.begin()
        bb = min(b, spp - done)
        Nl = n * bb
        sd = dr.opaque(mi.UInt64, seed * 1000003 + launch)
        rng = mi.PCG32(size=Nl, initstate=sd, initseq=mi.UInt64(0))
        ray, pix = tracer115.PT.gen_rays(cam, res, bb, rng)
        out, cap = ctx.prefix2(ray, rng, lights)
        dr.eval(cap["pid"], cap["bin"], cap["a"], cap["b"], cap["p"], cap["w"], cap["thr"], cap["act"], pix, list(out.values()))
        dr.sync_thread()
        a = ctx.accum(out, pix, n)
        for k_, v in a.items():
            img[k_] = img.get(k_, 0.) + v
        th, act = cap["thr"], cap["act"]
        names = list(reps)
        for g0 in range(0, len(names), group):
            vals = {}
            for name in names[g0:g0 + group]:
                val = ctx.lookup(reps[name], cap)
                vals.update({f"hl|{name}|{c}": dr.select(act, tc * vc, 0.) for c, (tc, vc) in enumerate(zip((th.x, th.y, th.z), val))})
            a2 = ctx.accum(vals, pix, n)
            for k_, v in a2.items():
                img[k_] = img.get(k_, 0.) + v
        TH.end()
    res_img = {nm: (np.stack([img[f"{nm}{c}"] for c in range(3)], -1).reshape(res, res, 3) / spp).astype(np.float32) for nm in ("e1", "e2")}
    for name in reps:
        res_img["hl|" + name] = (np.stack([img[f"hl|{name}|{c}"] for c in range(3)], -1).reshape(res, res, 3) / spp).astype(np.float32)
    dr.flush_malloc_cache()
    return res_img


# ----------------------------------------------------------- native scene ---

class NativeE2:
    """Native ECRO of an E2 geometry (WL125B render_er setup) with the cohort decomposition."""

    def __init__(self, ctx, seed, cfg, patches, recv):
        self.model = load_glossy(seed)
        self.gs, _, self.f = anchors(self.model, ctx)
        self.gen = G.Gen117(self.model, "coarse")
        self.cache = self.gen.prepare(self.gs)
        f, gs = self.f, self.gs
        self.s = native_scalar(acquire(ctx, cfg), gs.N)
        b = native(f["a"], f["c"], self.s)
        ms = torch.zeros(gs.N, device=DEV)
        ms[t(patches, torch.long)] = 1
        mr = torch.zeros(gs.N, device=DEV)
        mr[t(recv, torch.long)] = 1
        y = torch.einsum("nmcr,nmc->ncr", f["c"], communicate(gs, self.cache, b))
        yc = torch.einsum("nmcr,nmc->ncr", f["c"], communicate(gs, self.cache, b * ms[:, None, None]) * mr[:, None, None])
        yg = native_global(self.model, f, gs, self.s)
        base = lambda x: torch.einsum("ndcr,ncr->ndc", f["a"], x)
        self.table_all = base(y)
        self.rest = base(y - yc)
        self.coh = base(yc)
        self.tail = base(yg)
        self.recv = recv
        native_s = torch.as_tensor(ctx.source(pt86.Lights(cfg)), device=DEV)          # WL125B render_er source check
        self.check = dict(native_source=float(L.rel_l1(self.s, native_s)),
                          activation=float(L.rel_l1(base(y) + self.tail, base(self.gen.activations(f, gs, self.s[None], self.cache)[0]))),
                          closure=float(L.rel_l1(self.rest + self.coh, self.table_all)))

    def coh_rows(self):
        return self.coh[t(self.recv, torch.long)]                   # [n, NB, 3] native per-bin rows

    @torch.no_grad()
    def frame(self):
        """One native ECRO table evaluation of the whole scene (economics)."""
        f, gs = self.f, self.gs
        y = torch.einsum("nmcr,nmc->ncr", f["c"], communicate(gs, self.cache, native(f["a"], f["c"], self.s)))
        return torch.einsum("ndcr,ncr->ndc", f["a"], y + native_global(self.model, f, gs, self.s))


class NativeSSS:
    """Native ECRO of an SSS view (WL125B render_sss setup) with the cohort decomposition."""

    def __init__(self, v, seed, patches, recv):
        self.model = load_base(seed)
        st = State(v, self.model)
        st.ctx.__class__ = SplitContext
        self.st = st
        f, gs = st.f, st.gs
        self.s = native_scalar(acquire(st.ctx, v["l"]), gs.N)
        b = native(f["a"], f["c"], self.s)
        ms = torch.zeros(gs.N, device=DEV)
        ms[t(patches, torch.long)] = 1
        mr = torch.zeros(gs.N, device=DEV)
        mr[t(recv, torch.long)] = 1
        y = torch.einsum("nmcr,nmc->ncr", f["c"], communicate(gs, st.cache, b))
        yc = torch.einsum("nmcr,nmc->ncr", f["c"], communicate(gs, st.cache, b * ms[:, None, None]) * mr[:, None, None])
        yg = native_global(self.model, f, gs, self.s)
        self.y, self.yc, self.yg = y, yc, yg
        self.recv = recv
        native_s = torch.as_tensor(st.ctx.source(st.light), device=DEV)
        self.check = dict(native_source=float(L.rel_l1(self.s, native_s)),
                          activation=float(L.rel_l1(y + yg, st.gen.activations(f, gs, self.s[None], st.cache)[0])))

    @torch.no_grad()
    def frame(self):
        """One native ECRO evaluation of the whole scene up to the per-patch latent (economics)."""
        st = self.st
        f, gs = st.f, st.gs
        y = torch.einsum("nmcr,nmc->ncr", f["c"], communicate(gs, st.cache, native(f["a"], f["c"], self.s)))
        return y + native_global(self.model, f, gs, self.s)

    def reps(self, prefix=""):
        st = self.st
        tail = original(st, self.yg)
        r = {prefix + "REST": original(st, self.y - self.yc), prefix + "NC_hist": original(st, self.yc), prefix + "TAIL": tail,
             prefix + "D0_direct": junction(original(st, self.y), tail)}
        coarse = (st.f["a"] * self.yc[:, None]).sum(-1)[t(self.recv, torch.long)]            # [n, NB, 3]
        sub = (st.f["a_sub"] * self.yc[:, None, None]).sum(-1)[t(self.recv, torch.long)]     # [n, 16, NB, 3]
        r[prefix + "NC_patch"] = pc_rep(st.gs.N, self.recv, expand_rows(coarse))
        r[prefix + "NC_sub"] = pc_rep(st.gs.N, self.recv, sub)
        return r, dict(coarse=coarse, sub=sub)


# ---------------------------------------------------------------- metrics ---

def lum(x):
    return x @ LUM


def rel_l1_img(x, r, m=None):
    a, b = lum(x), lum(r)
    if m is not None:
        a, b = a[m], b[m]
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-30))


def bias_img(x, r, m=None):
    a, b = lum(x), lum(r)
    if m is not None:
        a, b = a[m], b[m]
    return float((a - b).sum() / max(np.abs(b).sum(), 1e-30))


def table_errors(T, TB):
    """Patch-mean rows and subcell rows (bilinear) of a chain vs half-B physical (pooled rel L1)."""
    p, s = rows_from_T(T)
    pb, sb = rows_from_T(TB)
    f = lambda x, y: float((x - y).abs().sum() / y.abs().sum().clamp_min(1e-30))
    return dict(patch=f(p, pb), probes=f(T.reshape(-1, 7, 3)[:, :4], TB.reshape(-1, 7, 3)[:, :4]), all21=f(T, TB))


def sha_file(p):
    return L.sha_file(Path(p))


# ----------------------------------------------------------------- driver ---

SID_BOXB = 8                                   # scene86.SID_BOXB: the box moved by the E2_T1 edit
SEEDS = (1268101, 1268102)
FAMILY_OF = {"E2P": "LIGHT", "N5": "SSS_N5", "N7": "SSS_N7"}


def view_light(spec, g, v):
    """The view's light list: the fixture light of the geometry, or a C0 LIGHT / SSS configuration."""
    if spec["light"] == "fixture":
        if spec["family"] == "er":
            _, ls = pt86.config(spec["geometry"])
            return pt86.S.FX["light_sets"][ls]
        return v["l"]
    fam = FAMILY_OF[spec["group"]]
    return g.configs[fam][int(spec["light"])]["lights"]


def build(spec, c0p, c0_root, cache, rec):
    """Cohort, C0 group, dense / native couplings and the frozen C1 chain of a geometry. One receiver
    cohort is resident at a time (the E2_T1 edit cohort keeps its E2_T0 identity resident)."""
    geo, grp = spec["geometry"], spec["group"]
    if cache.get("_group") != grp:
        cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        cache["_group"] = grp
    if geo in cache:
        return cache[geo]
    contracts = {}
    if geo == "E2_T1":
        base = build(dict(spec, geometry="E2_T0"), c0p, c0_root, cache, None)
        co0, g = base["co"], base["g"]
        TH.begin()
        co = EditCohort("E2_T1", "E2_T0", co0.patches, co0.recv, c0p)
        TH.end()
        contracts["bank_q_equal_T0"] = all(len(co.halves[h]["banks"]) == len(co0.halves[h]["banks"]) for h in (0, 1)) and all(
            np.array_equal(a["q"], b["q"]) for h in (0, 1) for a, b in zip(co.halves[h]["banks"], co0.halves[h]["banks"]))
    else:
        fam = FAMILY_OF[grp]
        # cohort construction = dense banks of both halves + sender query geometry (experimental dense-coupling cost)
        co = timed("cohort_dense_banks_and_sender_queries", rec, lambda: W.Cohort(FAMILIES[fam]["tag"], "stress", c0p, False))
        TH.begin()
        g = L.Group(co, [fam], c0_root, c0p["seed_base"])
        TH.end()
    lut = {int(q): i for i, q in enumerate(co.patches)}
    cd = timed("dense_coupling_build", rec, lambda: Coupling(co, co.halves[0]["banks"], 128, lut))
    nb = timed("native_relation_bank", rec, lambda: native_banks(co.ctx, co.recv, co.patches))
    cn = timed("native_coupling_build", rec, lambda: Coupling(co, [nb], KA, lut))
    if geo == "E2_T1":
        contracts["node_mass_equal_T0"] = all(bool(torch.equal(cd.node_mass[k], g.node_mass[k])) for k in (True, False))
    else:
        contracts["dense_coupling_equals_C1"] = same_coupling(cd, g)
    hit, _, _ = co.ctx.state_rays()
    hh = np.asarray(hit).reshape(co.ctx.N, NB * KA)[co.recv].reshape(-1)
    mine = np.full(len(hh), -1)
    mine[nb["hit"]] = nb["src"]
    contracts["native_bank_hit_agreement"] = float((mine == np.where(np.isin(hh, co.patches), hh, -1)).mean())
    ch = Chain(g, co, grp, C1_ROOT, {"dense": cd, "native": cn})
    sizes = dict(dense=cd.nbytes(), native=cn.nbytes())
    cache[geo] = dict(co=co, g=g, ch=ch, contracts=contracts, sizes=sizes)
    return cache[geo]


def d115_files(tag, v):
    return [(AB.C.WL114_ROOT / "stageB" / f"stream_{tag}_{j}.npz") if v["cls"] == "HELD_SEEN" else (D115 / "refs" / f"ref_{tag}_{j}.npz")
            for j in range(2)]


def references(spec, v, co, cfg, root, cam, dev):
    """HIGH, Event-3 and LOW references per draw. E2: WL125B camera path tracer of the same draw
    (fixture) or the same estimator rendered here (held lights; kmax D and 3). SSS: the D115
    reference streams (two independent draws) and, where listed, the WL124 physical Event-3."""
    out = dict(high=[], event3=[], low=[], A=[], ro_low=[], files={})
    if spec["family"] == "er":
        if spec["refs"] == "wl125b" and not dev:
            for i in range(len(spec["draws"])):
                p = FX125B / "er" / "1" / f"{spec['geometry']}_{i}.npz"
                z = read(p)
                out["high"].append(z["high"])
                out["event3"].append(z["event3_ref"])
                out["low"].append(z["e1"] + z["e2"])
                out["A"].append(z["A"])
                out["files"][str(p.relative_to(ROOT))] = sha_file(p)
        else:
            for i, draw in enumerate(spec["draws"]):
                p = root / "refs" / f"{spec['view']}__{i}.npz"
                if not p.exists():
                    r6 = er_render(co.ctx, pt86.Lights(cfg), cam, spec["res"], spec["spp"], draw, mode="cam", kmax=pt86.D, b=spec["b"])
                    r3 = er_render(co.ctx, pt86.Lights(cfg), cam, spec["res"], spec["spp"], draw, mode="cam", kmax=3, b=spec["b"])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    deflate(p, dict(high=r6["h"], e1=r6["e1"], e2=r6["e2"], event3=r3["h"]))
                z = read(p)
                out["high"].append(z["high"])
                out["event3"].append(z["event3"])
                out["low"].append(z["e1"] + z["e2"])
                out["files"][str(p.resolve().relative_to(ROOT))] = sha_file(p)
        return out
    st, gb = AB.load_refs(D115, spec["registry"], v)
    for p in d115_files(spec["registry"], v):
        out["files"][str(p)] = sha_file(p)
    for j in range(2):
        out["high"].append((st[j]["phys_h"] + st[j]["phys_c7_12"] + st[j]["phys_c13_24"]).astype(np.float32))
        out["low"].append((st[j]["phys_e1"] + st[j]["phys_e2"]).astype(np.float32))
    if spec.get("event3"):
        for j in range(2):
            p = ROOT / spec["event3"].format(j=j)
            out["event3"].append(read(p)["phys_single"].astype(np.float32))
            out["files"][str(p.relative_to(ROOT))] = sha_file(p)
    else:
        out["event3"] = None
    for j in range(2):
        p = FX125B / "sss" / "1" / f"{spec['registry']}_{j}.npz"
        z = read(p)
        out["ro_low"].append((z["ro_e1"], z["ro_e2"]))
        out["A"].append(z["hl|A"])
        out["files"][str(p.relative_to(ROOT))] = sha_file(p)
    out["gb"] = gb
    return out


def view_masks(spec, cfg, refs, v, root, dev):
    if spec["family"] == "er":
        key = "fixture" if spec["light"] == "fixture" else f"cfg{spec['light']}"
        p = root / "masks" / f"E2_{key}{'_dev' if dev else ''}.npz"
        if not p.exists():
            ls = None
            if key != "fixture":
                ls = f"wl126d_{key}"
                masks86.FX["light_sets"][ls] = cfg
            TH.begin()
            m, _ = masks86.compute("E2", ls=ls, res=spec["res"])
            TH.end()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **{k: np.asarray(x, bool) for k, x in m.items()})
            tmp.replace(p)
        with np.load(p) as z:
            return {k: z[k] for k in z.files}, {str(p.resolve().relative_to(ROOT)): sha_file(p)}
    g3, reg, bands = AB.MX.gate_masks(refs["gb"], v["g"], v["l"][0]["pos"])
    m = {k: np.asarray(x, bool) for k, x in g3.items() if not isinstance(x, list)}
    m["frame"] = np.asarray(refs["gb"]["ok"], bool)
    return m, {}


def receiver_classes(co):
    sid = np.asarray(co.ctx.G.PSID)[co.recv]
    return {"moved": sid == SID_BOXB, "stationary": sid != SID_BOXB}


def native_reps(nat, family, recv):
    if family == "er":
        N = nat.table_all.shape[0]
        return {"REST": full_rep(nat.rest), "TAIL": full_rep(nat.tail), "D0_direct": full_rep(nat.table_all + nat.tail),
                "NC_patch": pc_rep(N, recv, expand_rows(nat.coh_rows()))}, N
    r, _ = nat.reps()
    return r, nat.st.gs.N


NATIVE_COMPONENTS = ("NC_hist", "NC_patch", "NC_sub")


def run_view(spec, ix, proto, c0p, c0_root, cache, root, dev, arm_blind=False):
    """One view: chain tables, physical oracle, native decompositions, paired readouts, metrics. arm_blind:
    development check of the fixture references and contracts with native and physical tables only (no
    learned arm is evaluated)."""
    view = spec["view"]
    er = spec["family"] == "er"
    rec = {} if spec.get("economics") and not arm_blind else None
    torch.cuda.reset_peak_memory_stats()
    E = build(spec, c0p, c0_root, cache, rec)
    co, g, ch = E["co"], E["g"], E["ch"]
    v = None if er else dict(registry()[spec["registry"]])
    cfg = view_light(spec, g, v)
    if v is not None:
        v["l"] = cfg
    kind = "light" if er else "sss"
    cfgd = {"lights": cfg}
    cam = dict(pt86.S.FX["camera"] if er else v["cam"], res=spec["res"])
    out = dict(view=view, stage=spec["stage"], geometry=spec["geometry"], group=spec["group"], light=cfg, contracts=dict(E["contracts"]),
               coupling_bytes=E["sizes"])
    x, atoms = timed("encode", rec, lambda: ch.inputs(kind, cfgd), reps=3 if rec is not None else 1)
    out["atoms"] = int(len(atoms[0]))
    seed = proto["physical_seed_base"] + ix * 104729
    TH.begin()
    halves, TP, subP = ch.physical(kind, cfgd, seed, c0p["sss_draws"])
    TH.end()
    Tarm, deliver, orc, stale = {}, {}, {}, {}
    if not arm_blind:
        if rec is None:
            TH.begin()
        Tarm, deliver = ch.run(x, rec)          # with rec: every timed segment is throttled inside
        if rec is None:
            TH.end()
        TH.begin()
        orc = ch.oracles(halves[0], deliver)
        TH.end()
    if spec.get("stale_from") and not arm_blind:
        with np.load(root / "tables" / f"{spec['stale_from']}.npz") as z:
            assert np.array_equal(z["recv"], co.recv) and np.array_equal(z["patches"], co.patches)
            for name in ("D1_SS", "D3_FF"):
                for sd in SEEDS:
                    stale[f"STALE_{name}/{sd}"] = t(z[f"T|{name}/{sd}"])
    allT = {**Tarm, **orc, **stale}
    out["tables"] = {k: table_errors(T, TP[1]) for k, T in allT.items()}
    out["tables"]["O_phys_halfA"] = table_errors(TP[0], TP[1])
    if er:
        cls = receiver_classes(co)
        out["receiver_class_counts"] = {k: int(m.sum()) for k, m in cls.items()}
        out["tables_class"] = {}
        for c, m in cls.items():
            mt = t(m, torch.bool)
            row = {k: table_errors(T[mt], TP[1][mt]) for k, T in allT.items()}
            row["O_phys_halfA"] = table_errors(TP[0][mt], TP[1][mt])
            row["physical_patch_sum_B"] = float(lum(rows_from_T(TP[1][mt])[0].sum(0).cpu().numpy()))
            out["tables_class"][c] = row
    (root / "tables").mkdir(parents=True, exist_ok=True)
    tmp = root / "tables" / f"{view}.tmp.npz"
    np.savez_compressed(tmp, recv=co.recv, patches=co.patches, TP=torch.stack(TP).cpu().numpy(),
                        subP=torch.stack(subP).cpu().numpy(), **{f"T|{k}": T.cpu().numpy() for k, T in allT.items()})
    tmp.replace(root / "tables" / f"{view}.npz")
    # rows rendered through the readout: physical oracle (patch / bilinear sub / binned sub), arms
    rowsP = {}
    for h, lab in ((0, "A"), (1, "B")):
        p_, s_ = rows_from_T(TP[h])
        rowsP[f"OP{lab}_patch"] = expand_rows(p_)
        rowsP[f"OP{lab}_sub"] = expand_rows(s_)
        rowsP[f"OP{lab}_bin"] = expand_rows(subP[h])
    pB = rows_from_T(TP[1])[0]
    out["contracts"]["binned_subcell_mean_equals_patch"] = float((subP[1].mean(1) - pB).abs().max() / pB.abs().max().clamp_min(1e-30))
    rowsA = {}
    for k, T in {**Tarm, **stale}.items():
        p_, s_ = rows_from_T(T)
        rowsA[f"{k}|patch"] = expand_rows(p_)
        rowsA[f"{k}|sub"] = expand_rows(s_)
    for k, T in orc.items():
        rowsA[f"{k}|patch"] = expand_rows(rows_from_T(T)[0])
    refs = references(spec, v, co, cfg, root, cam, dev)
    out["reference_files"] = refs["files"]
    masks, mfiles = view_masks(spec, cfg, refs, v, root, dev)
    out["reference_files"].update(mfiles)
    images = {}
    nd = len(spec["draws"]) if er else 2
    draws = spec["draws"] if er else v["seeds"][:2]
    for ns in proto["native_seeds"]:
        TH.begin()
        if er:
            nat = NativeE2(co.ctx, ns, cfg, co.patches, co.recv)
        else:
            nat = NativeSSS(v, ns, co.patches, co.recv)
        reps, N = native_reps(nat, spec["family"], co.recv)
        TH.end()
        out[f"native{ns}_check"] = nat.check
        if ns == proto["native_seeds"][0]:
            for k, r in {**rowsP, **rowsA}.items():
                reps[k] = pc_rep(N, co.recv, r)
            if rec is not None:
                rec["native_frame"] = 0.0
                timed("native_frame", rec, nat.frame, reps=3)
        for i in range(nd):
            path = root / "images" / f"{view}__n{ns}__{i}.npz"
            if not path.exists():
                t0 = time.perf_counter()
                b0 = TH.busy
                if er:
                    img = er_render(co.ctx, pt86.Lights(cfg), cam, spec["res"], spec["spp"], draws[i], reps=reps, b=spec["b"])
                else:
                    img = sss_render(nat.st.ctx, nat.st.light, cam, spec["res"], spec["spp"], draws[i], reps, b=spec["b"], group=4)
                path.parent.mkdir(parents=True, exist_ok=True)
                deflate(path, img)
                out.setdefault("render", {})[f"n{ns}_{i}"] = dict(wall_s=time.perf_counter() - t0, busy_s=TH.busy - b0, reps=len(reps))
                print(view, "native", ns, "draw", i, round(time.perf_counter() - t0, 1), "s", len(reps), "tables", flush=True)
            images[(ns, i)] = read(path)
        if rec is not None and ns == proto["native_seeds"][0]:
            out["economics_render"] = render_costs(spec, nat, co, cfg, cam, reps)
        del nat, reps
        gc.collect()
        torch.cuda.empty_cache()
    out.update(analyse(spec, images, refs, masks, nd, dev))
    out["peak_torch_bytes"] = int(torch.cuda.max_memory_allocated())
    if rec is not None:
        out["economics"] = economics(rec, ch, x, co, E["sizes"], N)
    return out


def render_costs(spec, nat, co, cfg, cam, reps):
    """Busy seconds per readout launch with no table, the three native tables, and one more table."""
    nat_keys = ["REST", "TAIL", "NC_patch"] if spec["family"] == "er" else ["REST", "TAIL", "NC_hist"]
    sets = {"low_only": [], "native3": nat_keys, "native3_plus_learned": nat_keys + ["D3_FF/1268101|patch"]}
    res = {}
    launches = 8

    def go(sub, n):
        if spec["family"] == "er":
            er_render(co.ctx, pt86.Lights(cfg), cam, spec["res"], spec["b"] * n, 7, reps=sub, b=spec["b"])
        else:
            sss_render(nat.st.ctx, nat.st.light, cam, spec["res"], spec["b"] * n, 7, sub, b=spec["b"], group=4)
    for name, keys in sets.items():
        sub = {k: reps[k] for k in keys}
        go(sub, 1)                                  # warm-up launch: kernel compilation excluded
        b0 = TH.busy
        go(sub, launches)
        res[name] = (TH.busy - b0) / launches
    res["launch_spp"] = spec["b"]
    res["pixels"] = spec["res"] ** 2
    return res


def economics(rec, ch, x, co, sizes, N):
    nparam = lambda m: int(sum(p.numel() for p in m.parameters()))
    return dict(
        busy_seconds=rec,
        source_state_bytes=dict(functional_alpha=int(x[True].numel() * 4), scalar_s=int(x[False].numel() * 4)),
        sender_parameters={f"{a}/{s}": nparam(m) for (a, s), m in ch.snd.items()},
        receiver_parameters={("functional" if k else "scalar"): nparam(m) for k, m in ch.rcv.items()},
        response_rows_bytes=dict(functionals_per_receiver=21 * 4, cohort=int(len(co.recv) * 21 * 4)),
        rendered_table_bytes=dict(cohort_subcell_bins=int(len(co.recv) * 16 * NB * 3 * 4), native_full_table=int(N * NB * 3 * 4)),
        coupling_bytes=sizes,
        note="busy seconds = synchronised medians of three runs on a shared RTX 5080 (the owner's interactive workload ran "
             "concurrently) under the duty cap; contended indications, not uncontended measurements")


def analyse(spec, images, refs, masks, nd, dev):
    """Component, Event-3, HIGH and complete-frame metrics (native seed 1 composites; native seed 2 for
    the D0 spread)."""
    ns1, ns2 = sorted({k[0] for k in images})
    im = lambda ns, i, k: images[(ns, i)]["hl|" + k]
    out = {}
    keys = [k[3:] for k in images[(ns1, 0)] if k.startswith("hl|")]
    comp_keys = [k for k in keys if k not in ("REST", "TAIL", "D0_direct") and not k.startswith(("OPB_", "OPA_"))]
    comp = {}
    for k in comp_keys + ["OPA_patch", "OPA_sub", "OPA_bin", "OPB_sub", "OPB_bin"]:
        comp[k] = {ref: [rel_l1_img(im(ns1, i, k), im(ns1, i, ref)) for i in range(nd)] for ref in ("OPB_patch", "OPB_bin")}
    out["component_per_draw"] = comp
    out["component"] = {k: {r: float(np.mean(v)) for r, v in d.items()} for k, d in comp.items()}
    out["component_precision"] = dict(patch=out["component"]["OPA_patch"]["OPB_patch"], bin=out["component"]["OPA_bin"]["OPB_bin"])
    out["component_signal"] = min(float(lum(im(ns1, i, "OPB_patch")).sum()) for i in range(nd))
    out["component_precision_sub_vs_OPB_sub"] = float(np.mean([rel_l1_img(im(ns1, i, "OPA_sub"), im(ns1, i, "OPB_sub")) for i in range(nd)]))
    hi = refs["high"]
    roi = [(lum(im(ns1, i, "OPB_patch")) >= 0.05 * np.maximum(lum(hi[i]), 1e-30)) & (lum(hi[i]) > 0) for i in range(nd)]
    masks = dict(masks, coh=np.logical_and.reduce(roi))
    out["mask_pixels"] = {k: int(m.sum()) for k, m in masks.items()}
    out["cohort_share"] = {m: float(np.mean([lum(im(ns1, i, "OPB_patch"))[masks[m]].sum() / max(lum(hi[i])[masks[m]].sum(), 1e-30)
                                             for i in range(nd)])) for m in ("frame", "coh")}
    out["reference_precision_high"] = {mk: rel_l1_img(hi[0], hi[1], m) for mk, m in masks.items()}
    # contracts against the historical readout
    c = {}
    c["low_pairing_ref"] = max(float(np.abs(images[(ns, i)]["e1"] + images[(ns, i)]["e2"] - refs["low"][i]).sum() / np.abs(refs["low"][i]).sum())
                               for ns in (ns1, ns2) for i in range(nd)) if spec["family"] == "er" else None
    if spec["family"] != "er":
        c["low_pairing_wl125b"] = None if dev else max(
            float((np.abs(images[(ns, i)]["e1"] - refs["ro_low"][i][0]).sum() + np.abs(images[(ns, i)]["e2"] - refs["ro_low"][i][1]).sum())
                  / (np.abs(refs["ro_low"][i][0]).sum() + np.abs(refs["ro_low"][i][1]).sum())) for ns in (ns1, ns2) for i in range(nd))
        c["low_vs_d115_streams"] = max(float(np.abs(images[(ns1, i)]["e1"] + images[(ns1, i)]["e2"] - refs["low"][i]).sum() / np.abs(refs["low"][i]).sum())
                                       for i in range(nd))
    if refs["A"] and not dev:
        c["D0_vs_wl125b_A"] = max(float(np.abs(images[(ns1, i)]["hl|D0_direct"] - refs["A"][i]).sum() / np.abs(refs["A"][i]).sum()) for i in range(nd))
    nc = "NC_patch" if spec["family"] == "er" else "NC_hist"
    c["composition_closure"] = max(float(np.abs(im(ns, i, "REST") + im(ns, i, nc) + im(ns, i, "TAIL") - im(ns, i, "D0_direct")).sum()
                                         / np.abs(im(ns, i, "D0_direct")).sum()) for ns in (ns1, ns2) for i in range(nd))
    out["readout_contracts"] = c
    # composites: HIGH = REST + C + TAIL, Event-3 = REST + C, complete frame = LOW + HIGH
    high, ev3, full, impact, bias = {}, {}, {}, {}, {}
    cands = {ns: [k for k in NATIVE_COMPONENTS if f"hl|{k}" in images[(ns, 0)]] for ns in (ns1, ns2)}
    cands[ns1] = cands[ns1] + [k for k in comp_keys if k not in NATIVE_COMPONENTS] + ["OPB_patch", "OPA_patch"]
    for ns, cl in cands.items():
        for i in range(nd):
            rest, tail = im(ns, i, "REST"), im(ns, i, "TAIL")
            low = images[(ns, i)]["e1"] + images[(ns, i)]["e2"]
            for a in cl:
                C = im(ns, i, a)
                H = rest + C + tail
                key = f"n{ns}/{a}"
                for mk, m in masks.items():
                    high.setdefault(key, {}).setdefault(mk, []).append(rel_l1_img(H, hi[i], m))
                    full.setdefault(key, {}).setdefault(mk, []).append(rel_l1_img(low + H, refs["low"][i] + hi[i], m))
                    if refs["event3"] is not None:
                        ev3.setdefault(key, {}).setdefault(mk, []).append(rel_l1_img(rest + C, refs["event3"][i], m))
                    if ns == ns1:
                        oref = "OPB_bin" if (a.endswith("|sub") or a == "NC_sub") else "OPB_patch"     # readout-matched
                        d = np.abs(lum(C - im(ns1, i, oref)))[m].sum() / max(lum(hi[i])[m].sum(), 1e-30)
                        impact.setdefault(a, {}).setdefault(mk, []).append(float(d))
                bias.setdefault(key, []).append(bias_img(H, hi[i], masks["coh"]))
    spread = {}
    for i in range(nd):
        H = [im(ns, i, "REST") + im(ns, i, nc) + im(ns, i, "TAIL") for ns in (ns1, ns2)]
        for mk, m in masks.items():
            spread.setdefault(mk, []).append(rel_l1_img(H[1], H[0], m))
    out["native_seed_spread_high"] = {mk: float(np.mean(v)) for mk, v in spread.items()}
    mean = lambda d: {k: {m: float(np.mean(v)) for m, v in x.items()} for k, x in d.items()}
    out["high"] = mean(high)
    out["event3"] = mean(ev3)
    out["full"] = mean(full)
    out["matched_impact"] = mean(impact)
    out["bias_high_coh"] = {k: float(np.mean(v)) for k, v in bias.items()}
    out["high_per_draw"] = high
    return out


# -------------------------------------------------------------- decisions ---

def _finite(*xs):
    return all(x is not None and np.isfinite(x) for x in xs)


def component_class(comp, readout="patch", ref="OPB_patch"):
    per = {}
    for sd in SEEDS:
        ff, ss = comp[f"D3_FF/{sd}|{readout}"][ref], comp[f"D1_SS/{sd}|{readout}"][ref]
        if not _finite(ff, ss):
            per[sd] = "NON_FINITE"
        elif ff <= 0.9 * ss:
            per[sd] = "ADVANTAGE"
        elif ff > ss + 0.03:
            per[sd] = "REGRESSION"
        else:
            per[sd] = "NON_INFERIOR"
    v = list(per.values())
    if "NON_FINITE" in v:
        cls = "NON_FINITE"
    elif v.count("REGRESSION") == 2:
        cls = "REGRESSION"
    elif "REGRESSION" in v:
        cls = "SEED_DISAGREE"
    elif v.count("ADVANTAGE") == 2:
        cls = "ADVANTAGE"
    else:
        cls = "NON_INFERIOR"
    return dict(per_seed={str(k): x for k, x in per.items()}, status=cls)


def frame_survival(r, min_pixels):
    npx = r["mask_pixels"]["coh"]
    rho = r["reference_precision_high"]["coh"]
    per = {}
    for sd in SEEDS:
        iff, iss = r["matched_impact"][f"D3_FF/{sd}|patch"]["coh"], r["matched_impact"][f"D1_SS/{sd}|patch"]["coh"]
        eff, ess = r["high"][f"n1/D3_FF/{sd}|patch"]["coh"], r["high"][f"n1/D1_SS/{sd}|patch"]["coh"]
        if npx < min_pixels or not _finite(iff, iss, eff, ess, rho) or abs(iss - iff) < rho:
            per[sd] = "NOT_RESOLVED"
        elif eff < ess:
            per[sd] = "SURVIVES"
        elif eff > ess + rho:
            per[sd] = "CONTRADICTED"
        else:
            per[sd] = "NOT_RESOLVED"
    v = list(per.values())
    status = v[0] if v[0] == v[1] else "NOT_RESOLVED"
    return dict(per_seed={str(k): x for k, x in per.items()}, status=status, roi_pixels=npx, reference_precision=rho)


def contract_failures(r, th):
    bad = []
    c = dict(r["contracts"], **r["readout_contracts"])
    for k, x in c.items():
        if x is None:
            continue
        if isinstance(x, dict):
            if not all(x.values()):
                bad.append(k)
        elif isinstance(x, bool):
            if not x:
                bad.append(k)
        elif k == "native_bank_hit_agreement":
            if x != 1.0:
                bad.append(k)
        elif k in ("low_pairing_ref", "low_pairing_wl125b", "low_vs_d115_streams"):
            if not x <= th["low_pairing"]:
                bad.append(k)
        elif k == "binned_subcell_mean_equals_patch":
            if not x <= th["binned"]:
                bad.append(k)
        elif not x <= th["readout"]:
            bad.append(k)
    for ns in (1, 2):
        chk = r.get(f"native{ns}_check", {})
        for k, x in chk.items():
            if not x <= th["native"]:
                bad.append(f"native{ns}_{k}")
    return bad


def decide(results, proto):
    th = proto["contract_tolerances"]
    rows, defects = {}, {}
    for name, r in results.items():
        defects[name] = contract_failures(r, th)
        qmax = proto["qualification"]["component_precision_max"]
        pp, pb = r["component_precision"]["patch"], r["component_precision"]["bin"]
        q = not defects[name] and _finite(pp, r["component_signal"]) and r["component_signal"] > 0 and pp <= qmax
        qs = q and _finite(pb) and pb <= qmax
        rows[name] = dict(stage=r["stage"], qualified=bool(q), component_precision=r["component_precision"]["patch"],
                          component=component_class(r["component"]),
                          spatial=(component_class(r["component"], "sub", "OPB_bin") if qs
                                   else dict(status="NOT_QUALIFIED", binned_precision=r["component_precision"]["bin"])),
                          frame=frame_survival(r, proto["qualification"]["roi_min_pixels"]),
                          cohort_share=r["cohort_share"], roi_pixels=r["mask_pixels"]["coh"])
    any_defect = any(defects.values())
    # Stage D
    D = {k: v for k, v in rows.items() if v["stage"] == "D"}
    qd = {k: v for k, v in D.items() if v["qualified"]}
    cls = [v["component"]["status"] for v in qd.values()]
    sp = [v["spatial"]["status"] for v in qd.values()]
    fr = [v["frame"]["status"] for v in qd.values()]
    if any_defect:
        od = "IMPLEMENTATION_DEFECT"
    elif not qd:
        od = "WORKLOAD_UNQUALIFIED"
    elif "NON_FINITE" in cls + sp:
        od = "NUMERICAL_LIMIT"
    elif "REGRESSION" in cls + sp or "CONTRADICTED" in fr:
        od = "RENDERED_REGRESSION"
    elif "SEED_DISAGREE" in cls + sp:
        od = "INCONCLUSIVE"
    elif all(c == "ADVANTAGE" for c in cls):
        od = "PASS_RENDERED_H2_ADVANTAGE"
    else:
        od = "MIXED_RENDERED_NON_INFERIOR"
    # Stage E
    Ev = {}
    for name, r in results.items():
        if r["stage"] != "E":
            continue
        pair = proto["stageE"]["pairs"][name]
        r0 = results[pair]
        pc = r["tables_class"]["moved"]["O_phys_halfA"]["patch"]
        q = (rows[name]["qualified"] and rows[pair]["qualified"] and _finite(pc)
             and pc <= proto["qualification"]["component_precision_max"])
        per = {}
        for sd in SEEDS:
            k = f"D3_FF/{sd}"
            t1, t0 = r["tables_class"]["moved"][k]["patch"], r0["tables_class"]["moved"][k]["patch"]
            c1, c0 = r["component"][f"{k}|patch"]["OPB_patch"], r0["component"][f"{k}|patch"]["OPB_patch"]
            if not _finite(t1, t0, c1, c0):
                per[sd] = "NON_FINITE"
            elif t1 <= t0 + proto["stageE"]["retention_margin"] and c1 <= c0 + proto["stageE"]["retention_margin"]:
                per[sd] = "RETAINED"
            elif t1 > t0 + proto["stageE"]["retention_margin"] and c1 > c0 + proto["stageE"]["retention_margin"]:
                per[sd] = "DEGRADED"
            else:
                per[sd] = "SPLIT"
        v = list(per.values())
        st = "NON_FINITE" if "NON_FINITE" in v else (v[0] if v[0] == v[1] and v[0] != "SPLIT" else "SEED_DISAGREE")
        stale = {sd: dict(fresh=r["component"][f"D3_FF/{sd}|patch"]["OPB_patch"], stale=r["component"][f"STALE_D3_FF/{sd}|patch"]["OPB_patch"])
                 for sd in SEEDS}
        Ev[name] = dict(qualified=bool(q), moved_class_precision=pc, retention_per_seed={str(k): x for k, x in per.items()},
                        retention=st, advantage_at_T1=rows[name]["component"], stale_vs_rebuilt=stale)
    qe = {k: v for k, v in Ev.items() if v["qualified"]}
    re_ = [v["retention"] for v in qe.values()]
    if any_defect:
        oe = "IMPLEMENTATION_DEFECT"
    elif not qe:
        oe = "WORKLOAD_UNQUALIFIED"
    elif "NON_FINITE" in re_:
        oe = "NUMERICAL_LIMIT"
    elif "DEGRADED" in re_:
        oe = "REUSE_DEGRADED"
    elif "SEED_DISAGREE" in re_:
        oe = "INCONCLUSIVE"
    else:
        oe = "PASS_FROZEN_EDIT_REUSE"
    return dict(stageD=dict(outcome=od, views=D), stageE=dict(outcome=oe, views=Ev), contract_failures=defects,
                evaluator="decide() in render126d.py")


# ------------------------------------------------------------------- main ---

def write_json(path, obj):
    """Atomic JSON write that keeps non-finite values (NaN / Infinity literals, read back by json.loads), so a
    non-finite arm reaches the NON_FINITE / NUMERICAL_LIMIT clauses instead of stopping the run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    conv = lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o))
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=True, default=conv), encoding="utf-8", newline="\n")
    tmp.replace(path)


def run_identity(full, proto, specs, dev):
    sh = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
    ck = sorted((C1_ROOT / "checkpoints").glob("*.pt"))
    files = {str(p.relative_to(ROOT)): sha_file(p) for p in ck}
    for p in (C1_ROOT / "decision_stageC1.json", Path(full["stageC1"]["c0_root"]) / "decision_stageC0.json"):
        files[str(Path(p).resolve().relative_to(ROOT))] = sha_file(ROOT / p)
    return dict(dev=dev, protocol_sha256=sh(proto), stageC1_protocol_sha256=sh(full["stageC1"]),
                stageC0_protocol_sha256=sh(full["stageC0"]), views=[s["view"] for s in specs],
                modules_sha256=L.experiment_modules(), inputs_sha256=files)


def dev_spec(spec, proto):
    """Development: a C0 train configuration of the cohort family instead of the view light, fewer
    samples, references rendered here (E2) or the view's D115 streams (SSS, light-mismatched:
    plumbing only)."""
    d = dict(spec, light=proto["development"]["light"][spec["group"]], spp=proto["development"]["spp"][spec["family"]])
    if spec["family"] == "er":
        d["refs"] = "in_run"
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--protocol", type=Path, default=HERE / "protocol126D.json")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev-arm-blind", action="store_true",
                    help="development: fixture views with native and physical tables only (reference / contract check)")
    ap.add_argument("--views", nargs="*")
    ap.add_argument("--control", type=Path)
    a = ap.parse_args()
    assert not (a.dev and a.dev_arm_blind)
    global TH
    TH = Throttle(a.control)
    configure()
    full = json.loads(a.protocol.read_text())
    proto = full["stageD"]
    c0p = dict(full["stageC0"], dev_banks=0)
    c0_root = Path(full["stageC1"]["c0_root"])
    if a.dev or a.dev_arm_blind:
        assert a.root.resolve() != Path(proto["output"]).resolve(), "development runs must not write the primary output"
    else:
        assert a.root.resolve() == Path(proto["output"]).resolve(), f"primary output must be {proto['output']}"
        assert a.control is not None, "the primary run runs under the owner's GPU cap (control file)"
        assert not a.views, "the primary run evaluates every view"
        dec = json.loads((C1_ROOT / "decision_stageC1.json").read_text())
        assert dec["outcome"] == proto["requires_stageC1_outcome"], dec["outcome"]
    specs = [s for s in proto["views"] if not a.views or s["view"] in a.views]
    if a.dev:
        specs = [dev_spec(s, proto) for s in specs]
    a.root.mkdir(parents=True, exist_ok=True)
    run = run_identity(full, {k: full[k] for k in ("stageD", "stageE")}, specs, a.dev or a.dev_arm_blind)
    run["arm_blind"] = a.dev_arm_blind
    ident = a.root / "run_identity.json"
    if ident.exists():
        assert json.loads(ident.read_text()) == run, f"{ident}: different run configuration"
    else:
        json_write(ident, run)
    cache, results = {}, {}
    order = [s["view"] for s in proto["views"]]
    for s in specs:
        path = a.root / "views" / f"{s['view']}.json"
        if path.exists():
            results[s["view"]] = json.loads(path.read_text())
            continue
        t0 = time.perf_counter()
        r = run_view(s, order.index(s["view"]), proto, c0p, c0_root, cache, a.root, a.dev, a.dev_arm_blind)
        r.update(seconds=time.perf_counter() - t0, throttle=dict(busy=TH.busy, slept=TH.slept, duty=TH.duty, memory_fraction=TH.fraction))
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, r)
        results[s["view"]] = r
        print("view", s["view"], "done", round(r["seconds"], 1), "s", flush=True)
    if len(results) == len(proto["views"]) and not a.dev_arm_blind:
        write_json(a.root / ("decision_dev.json" if a.dev else "decision_stageDE.json"), decide(results, dict(proto, stageE=full["stageE"])))
    print("Stage D / E finished", flush=True)


if __name__ == "__main__":
    main()
