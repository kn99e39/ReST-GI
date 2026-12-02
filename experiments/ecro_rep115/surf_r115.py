"""WL115 (Denoise_Reconstructor): the scene-independent surface-information contract SCF-9 (surface correspondence field).

Input: a per-sub-sample surface key buffer keys (m, H, W) int32 on an n x n sub-pixel-centre lattice (m = n^2), key >= 0 the
renderer's surface key of the primary hit of that sub-sample (SSS fixture: the Mitsuba shape index; LR3: the Mitsuba shape
registry id), key < 0 a miss (background). Keys are relational only: the contract uses nothing but equality of two keys, so any
bijective relabeling of the keys leaves every output bit unchanged, and the output size does not depend on how many surfaces
the scene or the footprint contains.

Semantics (all quantities are expectations over independent uniform draws of one sub-sample per pixel):
  c_p(k)      = #{s in p : key = k} / m                                 coverage of surface k in pixel p (k >= 0)
  A(p, q)     = sum_k c_p(k) c_q(k)                                     same-surface probability: a random sub-sample of p
                                                                         and one of q hit the same surface (misses never match)
  v_p         = sum_k c_p(k)                                            hit (valid) fraction
  S_p         = A(p, p)                                                 self same-surface probability (mixedness; S = v^2
                                                                         for a pure pixel, S < v^2 for a mixed one)
  A_o(p)      = A(p, R(p + o))   o in E (0,+1), S (+1,0), SE (+1,+1), SW (+1,-1)      direction-resolved at distance 1
  Rg_r(p)     = (1/8) sum_{o in r {-1,0,1}^2 \\ 0} A(p, R(p + o))   r in 2, 4, 8          isotropic rings at the CT-AK tap radii
  R(.)        = the reflect index map of the CT-AK operator's padding (the pixel a tap actually reads)
Channel order (9): v, S, A_E, A_S, A_SE, A_SW, Rg_2, Rg_4, Rg_8. Every value is an integer count / m^2 (rings: / 8 m^2), exact in
fp32, in [0, 1].

Implementations: scf_ref (torch, exact integer counting, any m) and scf_triton (one fused kernel; integer counting in int32,
identical arithmetic, bitwise equal to scf_ref; tested). The fused kernel's work per pixel is 28 x m^2 key comparisons,
independent of the number of distinct surfaces (no data-dependent branching, no per-surface allocation).
"""
import torch

try:                                    # the fused kernel needs triton (triton-windows on Main); the reference does not
    import triton
    import triton.language as tl
except ImportError:                     # pragma: no cover
    triton = tl = None

NCH = 9
NAMES = ("v", "S", "A_E", "A_S", "A_SE", "A_SW", "Rg2", "Rg4", "Rg8")
DIR1 = ((0, 1), (1, 0), (1, 1), (1, -1))
RINGS = (2, 4, 8)
RING_OFFS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def reflect_index(i, n):
    """torch reflect-padding index map (no edge repeat): -1 -> 1, n -> n - 2 (valid for |offset| < n)."""
    i = torch.where(i < 0, -i, i)
    return torch.where(i >= n, 2 * (n - 1) - i, i)


def _shift(keys, dy, dx):
    m, H, W = keys.shape
    ys = reflect_index(torch.arange(H, device=keys.device) + dy, H)
    xs = reflect_index(torch.arange(W, device=keys.device) + dx, W)
    return keys[:, ys][:, :, xs]


def _count(kp, kq):
    """Integer sum over (s, t) of [kp_s == kq_t >= 0] -> (H, W) int32."""
    m = kp.shape[0]
    acc = torch.zeros(kp.shape[1:], dtype=torch.int32, device=kp.device)
    for s in range(m):
        a = kp[s]
        acc += ((kq == a[None]) & (a[None] >= 0)).sum(0, dtype=torch.int32)
    return acc


@torch.no_grad()
def scf_ref(keys):
    """Reference implementation (exact). keys (m, H, W) integer (int32 / int64) -> (9, H, W) float32."""
    keys = keys.to(torch.int64)
    m, H, W = keys.shape
    inv = 1.0 / float(m * m)
    v = (keys >= 0).sum(0, dtype=torch.int32).float() / m
    out = [v, _count(keys, keys).float() * inv]
    for dy, dx in DIR1:
        out.append(_count(keys, _shift(keys, dy, dx)).float() * inv)
    for r in RINGS:
        acc = torch.zeros((H, W), dtype=torch.int32, device=keys.device)
        for dy, dx in RING_OFFS:
            acc += _count(keys, _shift(keys, r * dy, r * dx))
        out.append(acc.float() * (inv / 8.0))
    return torch.stack(out)


def mixed_mask(keys):
    """True where the pixel is not fully covered by one surface (S < 1): identical to WL114's 'max coverage < 1' rule of the
    mixed-age input synthesis for every key assignment (a full miss and a partial miss are mixed)."""
    k0 = keys[0]
    return ~((keys == k0[None]).all(0) & (k0 >= 0))


# ------------------------------------------------------------------------------------------------ fused (Triton)
# Two kernels, exact (bitwise equal to scf_ref):
#   _compact  per pixel the two largest valid keys k1 > k2 with their counts n1, n2, the valid count nv and an overflow flag
#             (nv > n1 + n2: more than two distinct surfaces in the footprint);
#   _scf_fast per pixel and offset A = n1p (n1q [k1p = k1q] + n2q [k1p = k2q]) + n2p (n1q [k2p = k1q] + n2q [k2p = k2q])
#             (absent slots have n = 0; exact when neither footprint overflows);
#   _scf_exact for every pixel whose own footprint or one of its 28 partners' overflows: all channels by the exact m x m
#             comparison of the raw keys (only blocks containing such a pixel do work: a block-uniform branch).
@triton.jit
def _compact(kptr, cptr, HW, M: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < HW
    sub = tl.arange(0, M)
    kp = tl.load(kptr + i[:, None] + sub[None, :] * HW, mask=mask[:, None], other=-1)
    ok = kp >= 0
    nv = tl.sum(ok.to(tl.int32), axis=1)
    k1 = tl.max(tl.where(ok, kp, -1), axis=1)
    n1 = tl.sum((ok & (kp == k1[:, None])).to(tl.int32), axis=1)
    o2 = ok & (kp != k1[:, None])
    k2 = tl.max(tl.where(o2, kp, -1), axis=1)
    n2 = tl.sum((o2 & (kp == k2[:, None])).to(tl.int32), axis=1)
    ov = (nv > n1 + n2).to(tl.int32)
    tl.store(cptr + i, k1, mask=mask)
    tl.store(cptr + HW + i, n1, mask=mask)
    tl.store(cptr + 2 * HW + i, k2, mask=mask)
    tl.store(cptr + 3 * HW + i, n2, mask=mask)
    tl.store(cptr + 4 * HW + i, ov, mask=mask)
    tl.store(cptr + 5 * HW + i, nv, mask=mask)


@triton.jit
def _nb(py, px, dy, dx, H, W):
    qy = py + dy
    qx = px + dx
    qy = tl.where(qy < 0, -qy, qy)
    qy = tl.where(qy >= H, 2 * (H - 1) - qy, qy)
    qx = tl.where(qx < 0, -qx, qx)
    qx = tl.where(qx >= W, 2 * (W - 1) - qx, qx)
    return qy * W + qx


@triton.jit
def _pair_fast(cptr, k1p, n1p, k2p, n2p, qi, HW, mask):
    k1q = tl.load(cptr + qi, mask=mask, other=-1)
    n1q = tl.load(cptr + HW + qi, mask=mask, other=0)
    k2q = tl.load(cptr + 2 * HW + qi, mask=mask, other=-1)
    n2q = tl.load(cptr + 3 * HW + qi, mask=mask, other=0)
    return n1p * (n1q * (k1p == k1q).to(tl.int32) + n2q * (k1p == k2q).to(tl.int32)) \
        + n2p * (n1q * (k2p == k1q).to(tl.int32) + n2q * (k2p == k2q).to(tl.int32))


@triton.jit
def _pair_exact(kptr, kp, okp, qi, HW, M: tl.constexpr, mask):
    sub = tl.arange(0, M)
    kq = tl.load(kptr + qi[:, None] + sub[None, :] * HW, mask=mask[:, None], other=-1)            # [B, M]
    eq = (kp[:, :, None] == kq[:, None, :]) & okp[:, :, None]                                     # [B, M, M]
    return tl.sum(tl.sum(eq.to(tl.int32), axis=2), axis=1)


@triton.jit
def _ring_fast(cptr, k1p, n1p, k2p, n2p, py, px, r, H, W, HW, mask):
    a = _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, -r, -r, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, -r, 0, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, -r, r, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, 0, -r, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, 0, r, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, r, -r, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, r, 0, H, W), HW, mask)
    a += _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, r, r, H, W), HW, mask)
    return a


@triton.jit
def _ring_exact(kptr, kp, okp, py, px, r, H, W, HW, M: tl.constexpr, mask):
    a = _pair_exact(kptr, kp, okp, _nb(py, px, -r, -r, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, -r, 0, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, -r, r, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, 0, -r, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, 0, r, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, r, -r, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, r, 0, H, W), HW, M, mask)
    a += _pair_exact(kptr, kp, okp, _nb(py, px, r, r, H, W), HW, M, mask)
    return a


@triton.jit
def _ov_ring(cptr, py, px, r, H, W, HW, mask):
    o = tl.load(cptr + 4 * HW + _nb(py, px, -r, -r, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, -r, 0, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, -r, r, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, 0, -r, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, 0, r, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, r, -r, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, r, 0, H, W), mask=mask, other=0)
    o |= tl.load(cptr + 4 * HW + _nb(py, px, r, r, H, W), mask=mask, other=0)
    return o


@triton.jit
def _scf_fast(cptr, optr, H, W, HW, M: tl.constexpr, BLOCK: tl.constexpr):
    """Exact where neither p nor any of its 28 partners has more than two distinct surfaces (else overwritten by _scf_exact)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < HW
    py = i // W
    px = i % W
    k1p = tl.load(cptr + i, mask=mask, other=-1)
    n1p = tl.load(cptr + HW + i, mask=mask, other=0)
    k2p = tl.load(cptr + 2 * HW + i, mask=mask, other=-1)
    n2p = tl.load(cptr + 3 * HW + i, mask=mask, other=0)
    nv = tl.load(cptr + 5 * HW + i, mask=mask, other=0)
    inv = 1.0 / (M * M)
    tl.store(optr + i, nv.to(tl.float32) * (1.0 / M), mask=mask)
    tl.store(optr + HW + i, (n1p * n1p + n2p * n2p).to(tl.float32) * inv, mask=mask)
    c = _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, 0, 1, H, W), HW, mask)
    tl.store(optr + 2 * HW + i, c.to(tl.float32) * inv, mask=mask)
    c = _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, 1, 0, H, W), HW, mask)
    tl.store(optr + 3 * HW + i, c.to(tl.float32) * inv, mask=mask)
    c = _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, 1, 1, H, W), HW, mask)
    tl.store(optr + 4 * HW + i, c.to(tl.float32) * inv, mask=mask)
    c = _pair_fast(cptr, k1p, n1p, k2p, n2p, _nb(py, px, 1, -1, H, W), HW, mask)
    tl.store(optr + 5 * HW + i, c.to(tl.float32) * inv, mask=mask)
    c = _ring_fast(cptr, k1p, n1p, k2p, n2p, py, px, 2, H, W, HW, mask)
    tl.store(optr + 6 * HW + i, c.to(tl.float32) * (inv / 8.0), mask=mask)
    c = _ring_fast(cptr, k1p, n1p, k2p, n2p, py, px, 4, H, W, HW, mask)
    tl.store(optr + 7 * HW + i, c.to(tl.float32) * (inv / 8.0), mask=mask)
    c = _ring_fast(cptr, k1p, n1p, k2p, n2p, py, px, 8, H, W, HW, mask)
    tl.store(optr + 8 * HW + i, c.to(tl.float32) * (inv / 8.0), mask=mask)


@triton.jit
def _scf_exact(kptr, cptr, optr, H, W, HW, M: tl.constexpr, BLOCK: tl.constexpr):
    """Recomputes every channel by the exact m x m comparison for the pixels whose own footprint or a partner's has more than
    two distinct surfaces; blocks without such a pixel do no work (block-uniform branch)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < HW
    py = i // W
    px = i % W
    fl = tl.load(cptr + 4 * HW + i, mask=mask, other=0)
    fl |= tl.load(cptr + 4 * HW + _nb(py, px, 0, 1, H, W), mask=mask, other=0)
    fl |= tl.load(cptr + 4 * HW + _nb(py, px, 1, 0, H, W), mask=mask, other=0)
    fl |= tl.load(cptr + 4 * HW + _nb(py, px, 1, 1, H, W), mask=mask, other=0)
    fl |= tl.load(cptr + 4 * HW + _nb(py, px, 1, -1, H, W), mask=mask, other=0)
    fl |= _ov_ring(cptr, py, px, 2, H, W, HW, mask)
    fl |= _ov_ring(cptr, py, px, 4, H, W, HW, mask)
    fl |= _ov_ring(cptr, py, px, 8, H, W, HW, mask)
    if tl.max(fl, axis=0) > 0:
        st = mask & (fl > 0)
        sub = tl.arange(0, M)
        kp = tl.load(kptr + i[:, None] + sub[None, :] * HW, mask=st[:, None], other=-1)
        okp = kp >= 0
        inv = 1.0 / (M * M)
        c = _pair_exact(kptr, kp, okp, i, HW, M, st)
        tl.store(optr + HW + i, c.to(tl.float32) * inv, mask=st)
        c = _pair_exact(kptr, kp, okp, _nb(py, px, 0, 1, H, W), HW, M, st)
        tl.store(optr + 2 * HW + i, c.to(tl.float32) * inv, mask=st)
        c = _pair_exact(kptr, kp, okp, _nb(py, px, 1, 0, H, W), HW, M, st)
        tl.store(optr + 3 * HW + i, c.to(tl.float32) * inv, mask=st)
        c = _pair_exact(kptr, kp, okp, _nb(py, px, 1, 1, H, W), HW, M, st)
        tl.store(optr + 4 * HW + i, c.to(tl.float32) * inv, mask=st)
        c = _pair_exact(kptr, kp, okp, _nb(py, px, 1, -1, H, W), HW, M, st)
        tl.store(optr + 5 * HW + i, c.to(tl.float32) * inv, mask=st)
        c = _ring_exact(kptr, kp, okp, py, px, 2, H, W, HW, M, st)
        tl.store(optr + 6 * HW + i, c.to(tl.float32) * (inv / 8.0), mask=st)
        c = _ring_exact(kptr, kp, okp, py, px, 4, H, W, HW, M, st)
        tl.store(optr + 7 * HW + i, c.to(tl.float32) * (inv / 8.0), mask=st)
        c = _ring_exact(kptr, kp, okp, py, px, 8, H, W, HW, M, st)
        tl.store(optr + 8 * HW + i, c.to(tl.float32) * (inv / 8.0), mask=st)


BLOCK_C, BLOCK_S, BLOCK_E = 64, 128, 16


@torch.no_grad()
def scf_triton(keys, out=None, work=None):
    """Fused SCF-9. keys (m, H, W) int32 contiguous CUDA (m in 16, 64) -> (9, H, W) float32 (bitwise equal to scf_ref).
    work: optional preallocated (6, H, W) int32 compact buffer."""
    m, H, W = keys.shape
    assert keys.dtype == torch.int32 and keys.is_contiguous() and keys.is_cuda
    if out is None:
        out = torch.empty((NCH, H, W), dtype=torch.float32, device=keys.device)
    if work is None:
        work = torch.empty((6, H, W), dtype=torch.int32, device=keys.device)
    HW = H * W
    bc = BLOCK_C if m <= 16 else 16
    _compact[(triton.cdiv(HW, bc),)](keys, work, HW, M=m, BLOCK=bc, num_warps=4)
    _scf_fast[(triton.cdiv(HW, BLOCK_S),)](work, out, H, W, HW, M=m, BLOCK=BLOCK_S, num_warps=4)
    be = BLOCK_E if m <= 16 else 2
    _scf_exact[(triton.cdiv(HW, be),)](keys, work, out, H, W, HW, M=m, BLOCK=be, num_warps=4)
    return out


def overflow_fraction(keys):
    """Share of pixels with more than two distinct surfaces in the footprint (exact fallback path), reference statement."""
    m = keys.shape[0]
    k = keys.to(torch.int64)
    srt = torch.sort(torch.where(k >= 0, k, torch.full_like(k, -1)), 0).values
    distinct = ((srt[1:] != srt[:-1]) & (srt[1:] >= 0)).sum(0) + (srt[0] >= 0).long()
    return float((distinct > 2).float().mean())


def scf(keys, fused=True):
    if fused and keys.is_cuda:
        return scf_triton(keys.to(torch.int32).contiguous())
    return scf_ref(keys)


# ------------------------------------------------------------------------------------------------ the WL114 interface (for audits)
def cover9(keys):
    """WL114's per-shape coverage channels from the same keys (shape ids 0..8 count; any other key or a miss is dropped)."""
    m = keys.shape[0]
    return torch.stack([(keys == c).sum(0, dtype=torch.int32).float() / m for c in range(9)])
