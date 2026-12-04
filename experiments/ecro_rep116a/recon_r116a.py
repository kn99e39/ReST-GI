"""WL116A exact-execution realization of the WL116 TCK arms (G / T / D): same TNet module, same checkpoint, same statements up
to (logits, beta); the modulation runs inside the filtering kernel (kern_r116a._atrous_tck) instead of recon_r116.modulate +
recon_r111.spatial_fused.

  historical (WL116)   run_t / GraphT:   TNet -> logits (fp16, channels_last), beta = softplus(head_b) (fp32, channels_last)
                                         -> modulate (PyTorch: unfold relations, products, sums, stack; (1,150,H,W) fp32)
                                         -> spatial_fused (3 passes x 2 components of kern_r111._atrous)
  exact execution      run_x / GraphX:   TNet -> logits, beta (identical tensors) -> tck_fused (3 passes of _atrous_tck; both
                                         components per program; the relation evaluated in registers, never stored)
The TNet forward, the input packing, the 3 x 5 x 5 operator, the dilation order 1 / 2 / 4, reflect indexing, the invalid-hit
rule (logA = 0 when either pixel has no valid sub-sample), LOW / HIGH / TOTAL composition and every learned parameter are
unchanged. U is untouched (WL115 run_u / GraphU).
"""
import numpy as np
import torch

import common_r116a  # noqa: F401  (sys.path)
import recon_r111 as RC
import recon_r115 as RU
import recon_r116 as R6

S0SQ = float(np.float32(R6.S0 * R6.S0))          # the fp32 value PyTorch uses for the Python scalar S0 * S0
_K = None


def _kern():
    global _K
    if _K is None:
        import triton
        import kern_r116a as KA
        _K = {"tck": KA._atrous_tck, "cl2nchw": KA._cl2nchw, "triton": triton}
    return _K


def to_nchw(x):
    """(1,C,H,W) channels_last -> NCHW copy (tiled Triton transpose; exact). NCHW input is returned unchanged."""
    if x.is_contiguous():
        return x
    K = _kern()
    B, CH, H, W = x.shape
    assert B == 1 and x.is_contiguous(memory_format=torch.channels_last)
    y = torch.empty((1, CH, H, W), dtype=x.dtype, device=x.device)
    K["cl2nchw"][(K["triton"].cdiv(H * W, 64), K["triton"].cdiv(CH, 32))](x, y, H * W, CH, BP=64, BC=32)
    return y


def tck_fused(low, high, logits, beta, mu, sig, valid, block=256, transpose=True):
    """low / high (1,3,H,W) fp32; logits (1,150,H,W) fp16 / fp32, NCHW or channels_last; beta (1,6R,H,W) fp32 any pixel-linear
    layout; mu / sig / valid (1,R,H,W) fp32 -> (LOW', HIGH') (1,3,H,W) views of one (2,3,H,W) buffer.
    transpose=True (the Stage B realization): channels_last logits are first copied to NCHW by the tiled transpose;
    transpose=False: the first realization (logits read in place through their strides; kept for the Stage B record)."""
    K = _kern()
    if transpose:
        logits = to_nchw(logits)
    _, _, H, W = low.shape
    HW = H * W
    R = mu.shape[1]
    assert R in (1, 2) and beta.shape[1] == R6.NBETA * R
    cur = torch.cat([low, high], 0).contiguous().float()
    nxt = torch.empty_like(cur)
    _, lC, lH, lW = logits.stride()
    _, bC, bH, bW = beta.stride()
    assert lH == W * lW and bH == W * bW, "pixel-linear layout required (NCHW or channels_last)"
    mu, sig, valid = mu.contiguous(), sig.contiguous(), valid.contiguous()
    for p, d in enumerate(RC.DILATIONS):
        K["tck"][(K["triton"].cdiv(HW, block),)](cur, nxt, logits, lC, lW, beta, bC, bW, mu, sig, valid, H, W, HW, S0SQ,
                                                 P=p, D=d, R=R, BLOCK=block)
        cur, nxt = nxt, cur
    return cur[0:1], cur[1:2]


@torch.no_grad()
def run_x(net, low, high, spp, g, xd, return_beta=False):
    """Eager exact-execution inference; the run_t statements up to (logits, beta), then tck_fused. -> (LOW', HIGH')."""
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), float(spp), device=low.device)
    d = RU.desc_m(g["alb"][None], g["alb_std"][None, None])
    x = R6.features_t(low[None], high[None], g["scf"][None], g["normal"][None], g["depth"][None, None], ess, d, xd["feat"][None])
    with torch.autocast("cuda", dtype=torch.float16):
        logits, beta = net(x.contiguous(memory_format=torch.channels_last))
    lo, hi = tck_fused(low[None].float(), high[None].float(), logits, beta.float(), xd["mu"][None].float(),
                       xd["sig"][None].float(), xd["valid"][None].float())
    if return_beta:
        return lo[0], hi[0], beta[0], logits[0]
    return lo[0], hi[0]


class GraphX(R6.GraphT):
    """CUDA graph of one TNet with the exact-execution operator (GraphT's buffers and copies; the body's modulate +
    spatial_fused replaced by tck_fused)."""

    def _body(self):
        H, W = self.H, self.W
        ess = self.par.view(1, 1, 1, 1).expand(1, 1, H, W)
        d = RU.desc_m(self.alb[None], self.alb_std[None, None])
        x = R6.features_t(self.lo[None], self.hi[None], self.scf[None], self.normal[None], self.depth[None, None], ess, d,
                          self.xf[None])
        with torch.autocast("cuda", dtype=torch.float16):
            logits, beta = self.net(x.contiguous(memory_format=torch.channels_last))
        lo, hi = tck_fused(self.lo[None], self.hi[None], logits, beta.float(), self.mu[None], self.sig[None], self.val[None])
        self.out_lo.copy_(lo[0])
        self.out_hi.copy_(hi[0])
