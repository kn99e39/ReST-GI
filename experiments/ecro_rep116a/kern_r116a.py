"""WL116A exact-execution Triton kernel: the WL116 TCK modulation fused into the WL111 a-trous softmax-kernel pass.

The WL116 (historical) execution of one TCK pass p (dilation D) is
  recon_r116.modulate   (PyTorch, inside the CUDA graph): for every relation r, three reflect-padded unfolds of mu / sig / valid
                        (25 taps each), the Gaussian overlap logA_r (B,25,H,W), the products beta_r[p, c] * logA_r and the sums
                        with the fp16 -> fp32 converted logits, then torch.stack of the three passes (B,150,H,W) fp32;
  kern_r111._atrous     one program per (pixel block, component): max over the 25 modulated logits, exp(l - max), normalized
                        weighted sum of the 25 reflect-indexed taps of the component image.
_atrous_tck computes the same modulated logits inside the filtering kernel and never materializes logA, the products, the
modulated logits or the converted logits:
  * one program per pixel block handles BOTH components, so logA_r(p, q) of a tap is evaluated once and used for LOW and HIGH
    (the relation does not depend on the component; beta does);
  * the modulated logit is recomputed in the max loop and in the exp loop (deterministic: the same statements give the same
    value), which keeps the two-loop softmax of _atrous instead of an online (rescaled) softmax;
  * the relation statements follow recon_r116.relation / modulate in order with explicit round-to-nearest single operations
    (libdevice add_rn / mul_rn / div_rn), so no multiply-add contraction or approximate division can occur where the PyTorch
    eager statements round each operation separately; the softmax / filtering statements are those of _atrous unchanged
    (same expressions, same compiler options).
The logits are read through their strides (NCHW or channels_last fp16, as kern_r111._atrous), beta likewise (channels_last
fp32 from the TNet head).

Stage B correction (the one evidence-driven implementation correction, devkern_r116a): the first realization read the TNet
head's channels_last fp16 logits in place (a stride of 150 elements between pixels); on SSS 512^2 its three passes took 1.36 ms
against 0.42 ms on the same logits in NCHW layout (bitwise equal outputs), and the PyTorch .contiguous() conversion costs 0.53 ms
(9.97 ms at 1280 x 720). _cl2nchw is a tiled transpose (an exact copy: fp16 in, fp16 out) of the channels_last logits into
NCHW, 0.26 ms at 512^2 / 0.92 ms at 1280 x 720; _atrous_tck then reads coalesced planes.
"""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rel(mp, sp, mq, sq, vv, S0SQ):
    """recon_r116.relation: max(-(mu_p - mu_q)^2 / (2 (S0^2 + s_p^2 + s_q^2)), -20) * (valid_p valid_q), each op rounded."""
    dd = libdevice.add_rn(mp, -mq)
    num = libdevice.mul_rn(dd, dd)
    den = libdevice.add_rn(libdevice.add_rn(libdevice.mul_rn(sp, sp), S0SQ), libdevice.mul_rn(sq, sq))
    la = libdevice.div_rn(-num, libdevice.mul_rn(den, 2.0))
    la = tl.maximum(la, -20.0)
    return libdevice.mul_rn(la, vv)


@triton.jit
def _atrous_tck(img, out, logits, LCS, LPS, beta, BCS, BPS, mu, sig, val, H, W, HW, S0SQ,
                P: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    pix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pix < HW
    y = pix // W
    x = pix % W
    lb0 = logits + (P * 2 + 0) * 25 * LCS          # pass P, component LOW: channel (2P + 0) * 25 + k
    lb1 = logits + (P * 2 + 1) * 25 * LCS          # pass P, component HIGH
    mp0 = tl.load(mu + pix, mask=mask, other=0.0)
    sp0 = tl.load(sig + pix, mask=mask, other=0.0)
    vp0 = tl.load(val + pix, mask=mask, other=0.0)
    b00 = tl.load(beta + (P * 2 + 0) * BCS + pix * BPS, mask=mask, other=0.0)      # relation 0: beta channel 6r + 2P + c
    b01 = tl.load(beta + (P * 2 + 1) * BCS + pix * BPS, mask=mask, other=0.0)
    if R == 2:
        mp1 = tl.load(mu + HW + pix, mask=mask, other=0.0)
        sp1 = tl.load(sig + HW + pix, mask=mask, other=0.0)
        vp1 = tl.load(val + HW + pix, mask=mask, other=0.0)
        b10 = tl.load(beta + (6 + P * 2 + 0) * BCS + pix * BPS, mask=mask, other=0.0)
        b11 = tl.load(beta + (6 + P * 2 + 1) * BCS + pix * BPS, mask=mask, other=0.0)
    m0 = tl.full((BLOCK,), -1e30, tl.float32)
    m1 = tl.full((BLOCK,), -1e30, tl.float32)
    for k in range(25):
        yy = y + (k // 5 - 2) * D
        xx = x + (k % 5 - 2) * D
        yy = tl.where(yy < 0, -yy, yy)
        yy = tl.where(yy >= H, 2 * H - 2 - yy, yy)
        xx = tl.where(xx < 0, -xx, xx)
        xx = tl.where(xx >= W, 2 * W - 2 - xx, xx)
        q = yy * W + xx
        la = _rel(mp0, sp0, tl.load(mu + q, mask=mask, other=0.0), tl.load(sig + q, mask=mask, other=0.0),
                  libdevice.mul_rn(vp0, tl.load(val + q, mask=mask, other=0.0)), S0SQ)
        l0 = libdevice.add_rn(tl.load(lb0 + k * LCS + pix * LPS, mask=mask, other=-1e30).to(tl.float32), libdevice.mul_rn(b00, la))
        l1 = libdevice.add_rn(tl.load(lb1 + k * LCS + pix * LPS, mask=mask, other=-1e30).to(tl.float32), libdevice.mul_rn(b01, la))
        if R == 2:
            la = _rel(mp1, sp1, tl.load(mu + HW + q, mask=mask, other=0.0), tl.load(sig + HW + q, mask=mask, other=0.0),
                      libdevice.mul_rn(vp1, tl.load(val + HW + q, mask=mask, other=0.0)), S0SQ)
            l0 = libdevice.add_rn(l0, libdevice.mul_rn(b10, la))
            l1 = libdevice.add_rn(l1, libdevice.mul_rn(b11, la))
        m0 = tl.maximum(m0, l0)
        m1 = tl.maximum(m1, l1)
    s0 = tl.zeros((BLOCK,), tl.float32)
    s1 = tl.zeros((BLOCK,), tl.float32)
    a00 = tl.zeros((BLOCK,), tl.float32)
    a01 = tl.zeros((BLOCK,), tl.float32)
    a02 = tl.zeros((BLOCK,), tl.float32)
    a10 = tl.zeros((BLOCK,), tl.float32)
    a11 = tl.zeros((BLOCK,), tl.float32)
    a12 = tl.zeros((BLOCK,), tl.float32)
    ib0 = img
    ib1 = img + 3 * HW
    for k in range(25):
        yy = y + (k // 5 - 2) * D
        xx = x + (k % 5 - 2) * D
        yy = tl.where(yy < 0, -yy, yy)
        yy = tl.where(yy >= H, 2 * H - 2 - yy, yy)
        xx = tl.where(xx < 0, -xx, xx)
        xx = tl.where(xx >= W, 2 * W - 2 - xx, xx)
        q = yy * W + xx
        la = _rel(mp0, sp0, tl.load(mu + q, mask=mask, other=0.0), tl.load(sig + q, mask=mask, other=0.0),
                  libdevice.mul_rn(vp0, tl.load(val + q, mask=mask, other=0.0)), S0SQ)
        l0 = libdevice.add_rn(tl.load(lb0 + k * LCS + pix * LPS, mask=mask, other=-1e30).to(tl.float32), libdevice.mul_rn(b00, la))
        l1 = libdevice.add_rn(tl.load(lb1 + k * LCS + pix * LPS, mask=mask, other=-1e30).to(tl.float32), libdevice.mul_rn(b01, la))
        if R == 2:
            la = _rel(mp1, sp1, tl.load(mu + HW + q, mask=mask, other=0.0), tl.load(sig + HW + q, mask=mask, other=0.0),
                      libdevice.mul_rn(vp1, tl.load(val + HW + q, mask=mask, other=0.0)), S0SQ)
            l0 = libdevice.add_rn(l0, libdevice.mul_rn(b10, la))
            l1 = libdevice.add_rn(l1, libdevice.mul_rn(b11, la))
        e0 = tl.exp(l0 - m0)
        s0 += e0
        a00 += e0 * tl.load(ib0 + q, mask=mask, other=0.0)
        a01 += e0 * tl.load(ib0 + HW + q, mask=mask, other=0.0)
        a02 += e0 * tl.load(ib0 + 2 * HW + q, mask=mask, other=0.0)
        e1 = tl.exp(l1 - m1)
        s1 += e1
        a10 += e1 * tl.load(ib1 + q, mask=mask, other=0.0)
        a11 += e1 * tl.load(ib1 + HW + q, mask=mask, other=0.0)
        a12 += e1 * tl.load(ib1 + 2 * HW + q, mask=mask, other=0.0)
    tl.store(out + pix, a00 / s0, mask=mask)
    tl.store(out + HW + pix, a01 / s0, mask=mask)
    tl.store(out + 2 * HW + pix, a02 / s0, mask=mask)
    tl.store(out + 3 * HW + pix, a10 / s1, mask=mask)
    tl.store(out + 4 * HW + pix, a11 / s1, mask=mask)
    tl.store(out + 5 * HW + pix, a12 / s1, mask=mask)


@triton.jit
def _cl2nchw(src, dst, HW, CH, BP: tl.constexpr, BC: tl.constexpr):
    """channels_last (pixel-major, CH contiguous) -> NCHW (channel planes); an exact element copy."""
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (p[:, None] < HW) & (c[None, :] < CH)
    x = tl.load(src + p[:, None] * CH + c[None, :], mask=m)
    tl.store(dst + c[None, :] * HW + p[:, None], x, mask=m)
