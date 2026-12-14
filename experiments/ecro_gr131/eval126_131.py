"""WL131 evaluation on the WL126 fixtures (N5, N7, E2_T0, E2_T1; WL86 world grid, 16 Lambertian receivers per fixture).

Arms (512 relation rays per receiver patch; every arm in the native measure cos dOmega, patch-mean):
  R0  native WL86 rays (u_state offsets, shared by every patch)
  R1  WL129 R-Control 'SA' (and 'A') offsets, per-patch, seed s
  R3  geometry-driven discovery + per-bin allocation (gr131), jitter seed s
  R4  R3 pass (256, weight 1/2) + relation-local mixture pass (256, weight 1/2), seed s
Common-domain physical coupling (couple126 / coverage126 decomposition, generalised to any arm):
  D  dense physical action (mean over dense banks, couple126.trace_bank, 128 Sobol rays per bin per receiver per bank)
  A  D restricted to the keys (receiver, receiver bin, sender patch) the arm observed
  N  the arm's action;  N - D = (N - A) - (D - A):  missing = D - A, within-key = N - A
Reported per (fixture, arm, seed): missing share sum(D - A) / sum(D), within-key L1, total L1, signed bias, plus the seed-mean
action's L1 (expectation error) and the dense half-split precision.
"""
import env131  # noqa: F401  (must be first)
import json
import math
import time

import numpy as np
import torch

import couple126 as CP
import coverage126 as CV
from couple126 import BANK, KA, make, trace_bank, receiver_tensors, moments, tensor
from data125a import read

import adapt131 as AD
import gr131 as G

ROOT = env131.REPO / "results" / "dft126" / "primary"


# --------------------------------------------------------------------------------------------------------- fixture state
class Fixture:
    def __init__(self, tag, cap, dev="cuda", canon_geom=None):
        self.tag = tag
        self.stage = read(ROOT / "physical" / f"{tag}.npz")
        self.cmp = json.loads((ROOT / f"stageB_{tag}.json").read_text())["stress"]
        self.ctx, self.cfg, self.sss = make(tag)
        group = json.loads(str(self.stage["meta"]))["groups"]
        self.patches = np.sort(group["sphere" if self.sss else "panel"])
        self.recv = np.array(self.cmp["receiver_patches"])
        self.rgb = tensor(self.ctx.mats.states[self.ctx.G.PMAT[self.recv]][:, [0, 8, 16]], torch.float32)
        self.dev = dev
        t0 = time.perf_counter()
        self.px = AD.proxies86(self.ctx.G)
        canon = AD.proxies86(canon_geom).c if canon_geom is not None else self.px.c
        self.H = G.Hierarchy(self.px.obj, canon)
        self.nodes = self.H.refit(self.px)
        self.t_hierarchy = time.perf_counter() - t0
        self.cap = cap

    def discover(self, receivers):
        t0 = time.perf_counter()
        recs = G.discover(self.px, self.H, self.nodes, receivers, self.cap, self.dev)
        recs["kleaf"] = self.H.KLEAF[recs["node"].cpu().numpy()]
        fp = G.footprints(self.px, self.nodes, recs, self.dev)
        torch.cuda.synchronize()
        recs["seconds"] = time.perf_counter() - t0
        return recs, fp


# --------------------------------------------------------------------------------------------------------- arms
def arm_native(fx):
    u = fx.ctx.u_state_np[:, 0]                       # [4, 512]
    n = len(fx.recv)
    k = np.arange(G.NB * KA)
    return dict(pid=np.repeat(fx.recv, len(k)), b=np.tile(k // KA, n), u0=np.tile(u[0], n), u1=np.tile(u[1], n),
                u2=np.tile(u[2], n), u3=np.tile(u[3], n), w=None)


def arm_rcontrol(fx, kind, seed):
    off = AD.control_offsets(kind, fx.ctx.N, seed)    # [4, N, 512] (WL129 statement, every patch)
    o = off[:, fx.recv]
    n = len(fx.recv)
    k = np.arange(G.NB * KA)
    return dict(pid=np.repeat(fx.recv, len(k)), b=np.tile(k // KA, n), u0=o[0].ravel(), u1=o[1].ravel(),
                u2=o[2].ravel(), u3=o[3].ravel(), w=None)


def native_weights(r):
    z = (r["b"] // G.NPHI + r["u2"].astype(np.float64)) / G.NZ
    return z * G.DOMEGA / KA


def arm_r3(fx, recs, fp, seed, budget=512, pass_id=3, scale=1.0):
    c = G.bin_weights(fp, recs, len(fx.recv), fx.dev).cpu().numpy()
    counts = G.apportion(budget, c)
    r = G.stratified_rays(counts, fx.recv, seed, pass_id, scale)
    return r, counts, c


def arm_r4(fx, recs, fp, seed, budget=512, tmax=64):
    """R4 through the shared gr131.r4_plan; pass-1 rays traced with the WL86 statement (identities / distances only)."""
    trace = lambda p: AD.trace86(fx.ctx, p["pid"], p["b"], p["u0"], p["u1"], p["u2"], p["u3"], fx.patches, fx.cfg, fx.sss,
                                 0, 0, response=False)
    r, stats, (p1, tr1) = G.r4_plan(fx.recv, recs, fp, fx.H, seed, budget, tmax, trace, fx.dev)
    return r, stats, tr1


def order_by_receiver(fx, r):
    """Stable sort of an arm's rays into contiguous 512-ray receiver blocks (receiver order of fx.recv)."""
    row = G._rows(fx.recv, r["pid"])
    o = np.argsort(row, kind="stable")
    out = {k: (v[o] if isinstance(v, np.ndarray) and len(v) == len(row) else v) for k, v in r.items()}
    cnt = np.bincount(row, minlength=len(fx.recv))
    assert np.all(cnt == cnt[0]), cnt
    return out, int(cnt[0])


# --------------------------------------------------------------------------------------------------------- decomposition
def action_of(fx, ray, per):
    _, p, _, w = receiver_tensors(ray, len(fx.recv), per)
    return moments(tensor(ray["ref"]).mean(0).reshape(len(fx.recv), -1, 3), p, w) * fx.rgb[:, None, :] / math.pi


class Dense:
    """Dense banks (couple126.trace_bank) of a fixture: the stored WL126 bank seeds plus extra prospectively seeded banks.
    Keeps per-bank (keys, per-key action contributions) to form A for any arm's observed key set."""

    def __init__(self, fx, seeds):
        self.fx = fx
        self.seeds = list(seeds)
        self.banks = []
        for s in self.seeds:
            ray = trace_bank(fx.ctx, fx.recv, fx.patches, fx.cfg, fx.sss, s, 128)
            code = CV.pair_codes(ray, fx.patches, len(fx.recv))
            _, p, _, w = receiver_tensors(ray, len(fx.recv), BANK)
            value = tensor(ray["ref"]).mean(0).reshape(len(fx.recv), -1, 3)
            # per-ray action contribution H^T (y w) decomposed by ray: keep the per-ray [n_func] x RGB product lazily
            self.banks.append(dict(code=code, p=p, w=w, value=value))

    def action(self, keys=None, subset=None):
        idx = range(len(self.banks)) if subset is None else subset
        tot = 0
        for k in idx:
            bk = self.banks[k]
            v = bk["value"]
            if keys is not None:
                m = tensor(np.isin(bk["code"], keys)).reshape(len(self.fx.recv), -1, 1)
                v = v * m
            tot = tot + moments(v, bk["p"], bk["w"])
        return tot * self.fx.rgb[:, None, :] / (math.pi * len(idx))


def decompose(dense, ray, per, fx):
    code = CV.pair_codes(ray, fx.patches, len(fx.recv))
    have = np.unique(code[code >= 0])
    N = action_of(fx, ray, per)
    D = dense.action()
    A = dense.action(keys=have)
    s = D.sum().clamp_min(1e-20)
    missed, within, final = D - A, N - A, N - D
    return dict(missing_share=float(missed.sum() / s), within_l1=float(within.abs().sum() / s),
                total_l1=float(final.abs().sum() / s), signed=float(final.sum() / s),
                missing_abs=float(missed.abs().sum() / s), keys=int(len(have)),
                cancellation=float((missed.abs().sum() + within.abs().sum() - final.abs().sum()) / s)), N


def trace_arm(fx, r, seed_resp):
    tr = AD.trace86(fx.ctx, r["pid"], r["b"], r["u0"], r["u1"], r["u2"], r["u3"], fx.patches, fx.cfg, fx.sss, 128, seed_resp)
    ray = dict(q=tr["q"], bn=tr["bn"], ww=(r["w"] if r["w"] is not None else native_weights(r)).astype(np.float32),
               src=tr["src"], sq=tr["sq"], sb=tr["sb"], ref=tr["ref"])
    return ray, tr
