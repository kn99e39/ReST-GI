"""WL131 common-domain physical coupling on the B1-Q cases (WL129 H1, H2, H3, LR3, BMW27; WL129A R1).

Quantity (WL129 Module E relation term, on B1-Q addressing): the receiver incident table
    E1[p, b] = sum over the arm's rays of p in bin b of  w * T_f[hit, hbin]
for a sender field table T_f = P_c f (eval129.project: patch x bin means of the WL129 fields physical / diffuse / lobe).
Reference: DENSE E1 with 512 hashed-iid rays per bin on an evaluation subset of receiver patches, two independent halves.
Key decomposition (WL126 key on the B1-Q carrier): key = (receiver p, receiver bin b, sender patch s);
    D = dense E1, A = dense restricted to the keys the arm observed, N = the arm's E1;  missing = D - A, within = N - A.
All arms use the same relation statement (adapt131.relation_q = CtxQ.state_rays_q receiver statements)."""
import envb1_131 as EB  # noqa: F401  (must be first)
import math
import time

import numpy as np
import torch

import adapt131 as AD
import gr131 as G

E9 = EB.E9
CASE_INDEX = {"H1": 1, "H2": 2, "H3": 3, "bmw": 4, "lr3": 5, "R1": 6}


class B1Case:
    def __init__(self, case, cap, n_eval, eval_seed, dev="cuda"):
        self.case = case
        t0 = time.perf_counter()
        self.st = EB.build(case)
        self.ctx = self.st["ctx"]
        self.N = int(self.ctx.N)
        self.t_build = time.perf_counter() - t0
        self.cap = cap
        self.dev = dev
        rng = np.random.default_rng(eval_seed + CASE_INDEX[case])
        self.recv = np.sort(rng.choice(self.N, size=min(n_eval, self.N), replace=False))
        self.refresh()

    def refresh(self):
        t0 = time.perf_counter()
        self.px = AD.proxiesB1(self.ctx, self.st["tab"])
        if not hasattr(self, "H"):
            self.H = G.Hierarchy(self.px.obj, np.asarray(self.st["tab"].PC, np.float64))
        self.nodes = self.H.refit(self.px)
        self.t_hierarchy = time.perf_counter() - t0

    def discover(self, receivers):
        t0 = time.perf_counter()
        recs = G.discover(self.px, self.H, self.nodes, receivers, self.cap, self.dev)
        recs["kleaf"] = self.H.KLEAF[recs["node"].cpu().numpy()]
        fp = G.footprints(self.px, self.nodes, recs, self.dev)
        torch.cuda.synchronize()
        recs["seconds"] = time.perf_counter() - t0
        return recs, fp

    # ------------------------------------------------------------------ fields
    def tables(self, S, seed):
        E9.install_hasback(self.ctx)
        out = {}
        for f in (E9.Physical(), E9.Uniform(), E9.Lobe([0.3, 0.8, 0.5], 100.0)):
            t0 = time.perf_counter()
            out[f.name] = E9.project(self.ctx, f, S, seed + len(out))
            out[f.name + "__seconds"] = time.perf_counter() - t0
        return out

    # ------------------------------------------------------------------ tracing
    def trace(self, r, seg=False):
        out = AD.relation_q(self.ctx, r["pid"], r["b"], r["u0"], r["u1"], r["u2"], r["u3"], seg=seg)
        d = dict(hit=out[0], hbin=out[1], t=out[3], flags=out[4], z=out[2])
        if seg:
            d["seg"] = out[5]
        return d


# ---------------------------------------------------------------------------------------------------- arms (receiver set R)
def arm_native(ctx, R):
    u = ctx.u_state_np[:, 0]
    n = len(R); k = np.arange(512)
    return dict(pid=np.repeat(R, 512), b=np.tile(k // 8, n), u0=np.tile(u[0], n), u1=np.tile(u[1], n), u2=np.tile(u[2], n),
                u3=np.tile(u[3], n), w=None)


def arm_rcontrol(N, R, kind, seed, kappa=8):
    off = AD.control_offsets(kind, N, seed, kappa)[:, R]
    n = len(R); k = np.arange(G.NB * kappa)
    return dict(pid=np.repeat(R, G.NB * kappa), b=np.tile(k // kappa, n), u0=off[0].ravel(), u1=off[1].ravel(), u2=off[2].ravel(),
                u3=off[3].ravel(), w=None, kappa=kappa)


def native_w(r, kappa=8):
    return ((r["b"] // G.NPHI) + r["u2"].astype(np.float64)) / G.NZ * G.DOMEGA / kappa


def arm_r3(R, recs, fp, seed, dev, budget=512, pass_id=3, scale=1.0):
    c = G.bin_weights(fp, recs, len(R), dev).cpu().numpy()
    counts = G.apportion(budget, c)
    return G.stratified_rays(counts, R, seed, pass_id, scale), counts


def arm_r4(case, R, recs, fp, seed, budget=512, tmax=64):
    return G.r4_plan(R, recs, fp, case.H, seed, budget, tmax, case.trace, case.dev)


# ---------------------------------------------------------------------------------------------------- E1 and keys
def e1_and_keys(R, r, tr, table, N):
    """E1 [n, NB, 3] and per-ray key codes / contributions of an arm's traced rays."""
    row = np.searchsorted(R, r["pid"])
    w = r["w"] if r["w"] is not None else native_w(r, r.get("kappa", 8))
    hit = tr["hit"]
    ok = hit >= 0
    v = np.zeros((len(hit), 3))
    v[ok] = table[hit[ok], tr["hbin"][ok].astype(np.int64)] * w[ok, None]
    slot = row * G.NB + r["b"]
    E1 = np.stack([np.bincount(slot, weights=v[:, c], minlength=len(R) * G.NB) for c in range(3)], -1).reshape(len(R), G.NB, 3)
    code = np.where(ok, slot.astype(np.int64) * N + np.maximum(hit, 0), -1)
    return E1, code, v


class DenseB1:
    """Dense reference rays on the evaluation receivers: kappa_d hashed-iid rays per bin (uniform in the bin, uniform on the
    patch), weight z dOmega / kappa_d; two halves (j < kappa_d / 2 and the rest)."""

    def __init__(self, case, R, kappa, seed, chunk_patches=128):
        self.R, self.kappa = R, kappa
        self.codes, self.half, self.hit, self.hbin, self.w, self.row, self.b = [], [], [], [], [], [], []
        for c0 in range(0, len(R), chunk_patches):
            P_ = R[c0:c0 + chunk_patches]
            pid = np.repeat(P_, G.NB * kappa); b = np.tile(np.repeat(np.arange(G.NB), kappa), len(P_))
            j = np.tile(np.arange(kappa), len(P_) * G.NB)
            u = [G.hash_u01(seed, pid, b, j, d) for d in range(4)]
            h, hb, z, t, fl = AD.relation_q(case.ctx, pid, b, *u)
            self.hit.append(h); self.hbin.append(hb); self.w.append(z * G.DOMEGA / kappa)
            self.row.append(np.searchsorted(R, pid)); self.b.append(b); self.half.append((j >= kappa // 2).astype(np.int8))
        cat = np.concatenate
        self.hit, self.hbin, self.w, self.row, self.b, self.half = (cat(x) for x in (self.hit, self.hbin, self.w, self.row, self.b, self.half))

    def keyed(self, table, N):
        """Aggregated dense key table: codes [K], sums [K, 3] over both halves, and per-half E1."""
        ok = self.hit >= 0
        slot = self.row * G.NB + self.b
        v = np.zeros((len(self.hit), 3))
        v[ok] = table[self.hit[ok], self.hbin[ok].astype(np.int64)] * self.w[ok, None]
        code = slot.astype(np.int64)[ok] * N + self.hit[ok]
        uc, inv = np.unique(code, return_inverse=True)
        sums = np.stack([np.bincount(inv, weights=v[ok][:, c], minlength=len(uc)) for c in range(3)], -1)
        E1h = []
        for h in (0, 1):
            m = self.half == h
            E1h.append(np.stack([np.bincount(slot[m], weights=2 * v[m][:, c], minlength=len(self.R) * G.NB) for c in range(3)], -1)
                       .reshape(len(self.R), G.NB, 3))
        return uc, sums, E1h


def metrics(N_, D, A):
    s = max(D.sum(), 1e-30)
    missed, within, final = D - A, N_ - A, N_ - D
    return dict(missing_share=float(missed.sum() / s), within_l1=float(np.abs(within).sum() / s), total_l1=float(np.abs(final).sum() / s),
                signed=float(final.sum() / s), cancellation=float((np.abs(missed).sum() + np.abs(within).sum() - np.abs(final).sum()) / s))


def observed_dense(dense_codes, dense_sums, codes_arm, nR, N):
    """A [nR, NB, 3]: dense E1 restricted to the keys the arm observed."""
    have = np.unique(codes_arm[codes_arm >= 0])
    m = np.isin(dense_codes, have)
    slot = dense_codes[m] // N
    A = np.stack([np.bincount(slot, weights=dense_sums[m][:, c], minlength=nR * G.NB) for c in range(3)], -1).reshape(nR, G.NB, 3)
    return A, int(len(have))
