"""WL114 GPU metric kernels (torch). Statements follow common_r111 (frame_metrics: debiased relative HDR RMSE, signed
luminance bias, gradient ratio / error) evaluated with mask matrices so that every arm and replicate is cheap.

Masks: a dict name -> bool (H,W) numpy, converted once per item to a float (M, H*W) matrix.
"""
import math

import numpy as np
import torch

import common_r114 as C

LUMA_T = None


def _luma(x):
    global LUMA_T
    if LUMA_T is None or LUMA_T.device != x.device:
        LUMA_T = torch.as_tensor(C.LUMA, dtype=torch.float64, device=x.device)
    return torch.tensordot(LUMA_T, x.double(), 1)


class Masks:
    def __init__(self, masks, device="cuda"):
        self.names = [k for k, v in masks.items() if np.asarray(v).any()]
        m = np.stack([np.asarray(masks[k], bool) for k in self.names]).reshape(len(self.names), -1)
        self.M = torch.as_tensor(m, dtype=torch.float64, device=device)
        self.n = self.M.sum(1)
        self.bool = {k: torch.as_tensor(np.asarray(masks[k], bool), device=device) for k in self.names}

    def sums(self, plane):
        """plane (H,W) -> per-mask sums (M,)."""
        return self.M @ plane.reshape(-1).double()


def ref_stats(ref, var_ref, mk):
    """Per-mask mean ref^2 and mean reference variance (over ROI x RGB)."""
    r2 = mk.sums((ref.double() ** 2).sum(0)) / (3 * mk.n)
    vr = mk.sums(var_ref.double().sum(0)) / (3 * mk.n)
    lr = mk.sums(_luma(ref)) / mk.n
    return {"ref2": r2, "var_ref": vr, "lref": lr}


def roi_metrics(y, ref, rs, mk, grad_rois=()):
    """-> {roi: {mse, rel_rmse, bias}} for an output y (3,H,W) against ref with precomputed ref_stats rs."""
    d = y.double() - ref.double()
    mse = mk.sums((d * d).sum(0)) / (3 * mk.n)
    ly = mk.sums(_luma(y)) / mk.n
    out = {}
    for i, k in enumerate(mk.names):
        m, r2, vr = float(mse[i]), float(rs["ref2"][i]), float(rs["var_ref"][i])
        out[k] = {"mse": m, "rel_rmse": math.sqrt(max(m - vr, 0.0) / r2) if r2 > 0 else None,
                  "bias": float((ly[i] - rs["lref"][i]) / rs["lref"][i]) if float(rs["lref"][i]) != 0 else None}
    for k in grad_rois:
        if k in mk.bool:
            out[k]["grad_ratio"], out[k]["grad_error"] = grads(y, ref, mk.bool[k])
    return out


def sse_by(y, ref, mk):
    """Per-mask raw squared error sums (all channels) -> list aligned with mk.names."""
    d = y.double() - ref.double()
    return [float(v) for v in mk.sums((d * d).sum(0))]


def grads(y, t, m):
    yl, tl = _luma(y), _luma(t)
    num = den = num_e = 0.0
    for ax in (0, 1):
        dy, dt = torch.diff(yl, dim=ax), torch.diff(tl, dim=ax)
        mm = (m[:-1, :] | m[1:, :]) if ax == 0 else (m[:, :-1] | m[:, 1:])
        num += float((dy[mm] ** 2).sum())
        den += float((dt[mm] ** 2).sum())
        num_e += float(((dy - dt)[mm] ** 2).sum())
    if den <= 0:
        return None, None
    return math.sqrt(num / den), math.sqrt(num_e / den)


class Moments:
    def __init__(self, shape, device="cuda"):
        self.s = torch.zeros(shape, dtype=torch.float64, device=device)
        self.q = torch.zeros(shape, dtype=torch.float64, device=device)
        self.n = 0

    def add(self, y):
        y = y.double()
        self.s += y
        self.q += y * y
        self.n += 1

    def mean_var(self):
        m = self.s / self.n
        v = ((self.q / self.n - m * m) * self.n / (self.n - 1)).clamp(min=0)
        return m, v


def decompose(mom, ref, var_ref, mk):
    """Bias / variance decomposition per mask (common_r111a.decompose statements, as sums and means):
    bias2 = mean((mean - ref)^2) - mean(var) / n - mean(var_ref); also SSE-scale sums (x 3 n_pix) for disjoint accounting."""
    m, v = mom.mean_var()
    n = mom.n
    d2 = mk.sums(((m - ref.double()) ** 2).sum(0)) / (3 * mk.n)
    vb = mk.sums(v.sum(0)) / (3 * mk.n)
    vr = mk.sums(var_ref.double().sum(0)) / (3 * mk.n)
    r2 = mk.sums((ref.double() ** 2).sum(0)) / (3 * mk.n)
    lm = mk.sums(_luma(m)) / mk.n
    lr = mk.sums(_luma(ref)) / mk.n
    out = {}
    for i, k in enumerate(mk.names):
        b2 = float(d2[i] - vb[i] / n - vr[i])
        cnt = 3 * float(mk.n[i])
        out[k] = {"bias2": b2, "var": float(vb[i]), "mse": b2 + float(vb[i]), "ref2": float(r2[i]), "var_ref": float(vr[i]),
                  "sse_bias2": b2 * cnt, "sse_var": float(vb[i]) * cnt, "n_pix": int(mk.n[i]),
                  "signed_bias_of_mean": float((lm[i] - lr[i]) / lr[i]) if float(lr[i]) != 0 else None}
    return out
