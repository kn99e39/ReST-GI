"""WL116A Stage C: exact information-acquisition execution of the WL116 TCK descriptor field (no semantic change).

WL116 acquisition (desc_r116.Ctx116X.guide_pass_x / stageB_lr3_r116.guide_pass_x): ONE Dr.Jit primary-ray pass on the 4 x 4
guide lattice computes the guide lanes and, from the same hits, the R1 table gather and the edir shadow / emitter queries; then
recon_r116.field per descriptor in PyTorch:
    z = (stack(rgb lanes) * luma).sum(1)          (m,H,W)       n = w.sum(0)
    tot = float((z * w).sum()); cnt = float(w.sum())            <- two device -> host synchronizations per descriptor
    eps = 1e-3 * (tot / cnt if cnt > 0 else 1) + 1e-12          (host float64)
    lz = log(clamp(z, 0) + eps); mu = (lz w).sum(0) / max(n, 1); sig = sqrt(clamp(((lz - mu)^2 w).sum(0) / max(n, 1), 0))
    mrgb = (rgb w).sum(0) / max(n, 1); feat = [log1p(clamp(mrgb, 0)), sig]; valid = (n > 0)
Stage A attribution: the Dr.Jit statements of R1 / edir cost ~0.3 ms of device time on SSS, but each field costs ~0.7 ms of wall
(15 PyTorch kernels, (m,3,H,W) stack copies and two host stalls); 3.6 ms each at LR3 1280 x 720.

Exact realizations (the Dr.Jit statements, lanes, sample locations, RNG (none), visibility and table addresses are unchanged):
  field_dev    the recon_r116.field statements with eps kept on the device (float64 tensors; identical IEEE operations, no host
               synchronization). Bitwise identical by construction.
  field_fused  two Triton kernels + the PyTorch full reductions for tot / cnt:
                 _fz   z = ((r0 l0 + r1 l1) + r2 l2) + 0 per sub-sample (the order of PyTorch's 3-element reduction over dim 1:
                       one thread, accumulators v_i = 0 + x_i, combine ((v0 + v1) + v2) + v3, v3 = 0), read straight from the lanes
                       (no (m,3,H,W) stack); n = sum of w;
                 tot = (z * w).sum(), cnt = w.sum() by PyTorch (the same kernels as WL116 -> the same tot), eps on the device;
                 _fstat per pixel: mu / sig / mrgb with PyTorch's 16-term reduction order over dim 0 (four strided accumulators
                       v_i = ((0 + x_i) + x_{i+4}) + x_{i+8}) + x_{i+12}, combine ((v0 + v1) + v2) + v3), IEEE division / sqrt
                       (div_rn / sqrt_rn) and libdevice log / log1p (the CUDA logf / log1pf PyTorch calls).
               Bitwise identity with recon_r116.field is a measured property (equiv tests), not assumed; the reduction order is
               that of PyTorch 2.8's Reduce.cuh for these shapes.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

import common_r116a as C
import recon_r116 as R6


# ------------------------------------------------------------------------------------------------ device-side eps
def field_dev(z_rgb, w, luma):
    """recon_r116.field with eps computed on the device (no host synchronization); identical statements otherwise."""
    lumw = torch.as_tensor(luma, dtype=z_rgb.dtype, device=z_rgb.device).view(1, 3, 1, 1)
    z = (z_rgb * lumw).sum(1)
    n = w.sum(0)
    eps = eps_dev(z, w)
    lz = torch.log(z.clamp(min=0) + eps)
    nn_ = n.clamp(min=1)
    mu = (lz * w).sum(0) / nn_
    sig = ((((lz - mu) ** 2) * w).sum(0) / nn_).clamp(min=0).sqrt()
    mrgb = (z_rgb * w[:, None]).sum(0) / nn_
    feat = torch.cat([torch.log1p(mrgb.clamp(min=0)), sig[None]], 0)
    return {"feat": feat, "mu": mu, "sig": sig, "valid": (n > 0).float()}


def eps_dev(z, w):
    """eps = EPS_REL x mean valid luminance + 1e-12 as recon_r116.field computes it on the host: tot / cnt in float64 from the
    float32 sums, x EPS_REL, + 1e-12 (separate float64 operations), rounded to float32 when it is added to the float32 tensor."""
    tot = (z * w).sum().double()
    cnt = w.sum().double()
    m = torch.where(cnt > 0, tot / torch.where(cnt > 0, cnt, torch.ones_like(cnt)), torch.ones_like(tot))
    e = m * R6.EPS_REL
    e = e + 1e-12
    return e.float()


# ------------------------------------------------------------------------------------------------ fused kernels
@triton.jit
def _fz(c0, c1, c2, w, z, n, l0, l1, l2, HW, M: tl.constexpr, BLOCK: tl.constexpr):
    pix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pix < HW
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(M):
        x0 = libdevice.mul_rn(tl.load(c0 + i * HW + pix, mask=mask, other=0.0), l0)
        x1 = libdevice.mul_rn(tl.load(c1 + i * HW + pix, mask=mask, other=0.0), l1)
        x2 = libdevice.mul_rn(tl.load(c2 + i * HW + pix, mask=mask, other=0.0), l2)
        zz = libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(0.0, x0), libdevice.add_rn(0.0, x1)),
                                               libdevice.add_rn(0.0, x2)), 0.0)
        tl.store(z + i * HW + pix, zz, mask=mask)
        acc += tl.load(w + i * HW + pix, mask=mask, other=0.0)
    tl.store(n + pix, acc, mask=mask)


@triton.jit
def _sum16(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15):
    """PyTorch's order for a 16-element reduction over dim 0 (vt0 = 4 strided accumulators, then combined in order)."""
    v0 = libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(0.0, a0), a4), a8), a12)
    v1 = libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(0.0, a1), a5), a9), a13)
    v2 = libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(0.0, a2), a6), a10), a14)
    v3 = libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(0.0, a3), a7), a11), a15)
    return libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(v0, v1), v2), v3)


@triton.jit
def _ld(p, i, HW, pix, mask):
    return tl.load(p + i * HW + pix, mask=mask, other=0.0)


@triton.jit
def _fstat(c0, c1, c2, w, z, n, epsp, mu, sig, valid, feat, HW, BLOCK: tl.constexpr):
    """per pixel (M = 16 sub-samples): the recon_r116.field statistics with PyTorch's operation order."""
    pix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pix < HW
    eps = tl.load(epsp)
    nn = tl.load(n + pix, mask=mask, other=0.0)
    nn1 = tl.maximum(nn, 1.0)
    w0, w1, w2, w3 = _ld(w, 0, HW, pix, mask), _ld(w, 1, HW, pix, mask), _ld(w, 2, HW, pix, mask), _ld(w, 3, HW, pix, mask)
    w4, w5, w6, w7 = _ld(w, 4, HW, pix, mask), _ld(w, 5, HW, pix, mask), _ld(w, 6, HW, pix, mask), _ld(w, 7, HW, pix, mask)
    w8, w9, w10, w11 = _ld(w, 8, HW, pix, mask), _ld(w, 9, HW, pix, mask), _ld(w, 10, HW, pix, mask), _ld(w, 11, HW, pix, mask)
    w12, w13, w14, w15 = _ld(w, 12, HW, pix, mask), _ld(w, 13, HW, pix, mask), _ld(w, 14, HW, pix, mask), _ld(w, 15, HW, pix, mask)
    l0 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 0, HW, pix, mask), 0.0), eps))
    l1 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 1, HW, pix, mask), 0.0), eps))
    l2 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 2, HW, pix, mask), 0.0), eps))
    l3 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 3, HW, pix, mask), 0.0), eps))
    l4 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 4, HW, pix, mask), 0.0), eps))
    l5 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 5, HW, pix, mask), 0.0), eps))
    l6 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 6, HW, pix, mask), 0.0), eps))
    l7 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 7, HW, pix, mask), 0.0), eps))
    l8 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 8, HW, pix, mask), 0.0), eps))
    l9 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 9, HW, pix, mask), 0.0), eps))
    l10 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 10, HW, pix, mask), 0.0), eps))
    l11 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 11, HW, pix, mask), 0.0), eps))
    l12 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 12, HW, pix, mask), 0.0), eps))
    l13 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 13, HW, pix, mask), 0.0), eps))
    l14 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 14, HW, pix, mask), 0.0), eps))
    l15 = libdevice.log(libdevice.add_rn(tl.maximum(_ld(z, 15, HW, pix, mask), 0.0), eps))
    m_ = libdevice.div_rn(_sum16(libdevice.mul_rn(l0, w0), libdevice.mul_rn(l1, w1), libdevice.mul_rn(l2, w2), libdevice.mul_rn(l3, w3),
                                 libdevice.mul_rn(l4, w4), libdevice.mul_rn(l5, w5), libdevice.mul_rn(l6, w6), libdevice.mul_rn(l7, w7),
                                 libdevice.mul_rn(l8, w8), libdevice.mul_rn(l9, w9), libdevice.mul_rn(l10, w10), libdevice.mul_rn(l11, w11),
                                 libdevice.mul_rn(l12, w12), libdevice.mul_rn(l13, w13), libdevice.mul_rn(l14, w14), libdevice.mul_rn(l15, w15)), nn1)
    d0, d1, d2, d3 = libdevice.add_rn(l0, -m_), libdevice.add_rn(l1, -m_), libdevice.add_rn(l2, -m_), libdevice.add_rn(l3, -m_)
    d4, d5, d6, d7 = libdevice.add_rn(l4, -m_), libdevice.add_rn(l5, -m_), libdevice.add_rn(l6, -m_), libdevice.add_rn(l7, -m_)
    d8, d9, d10, d11 = libdevice.add_rn(l8, -m_), libdevice.add_rn(l9, -m_), libdevice.add_rn(l10, -m_), libdevice.add_rn(l11, -m_)
    d12, d13, d14, d15 = libdevice.add_rn(l12, -m_), libdevice.add_rn(l13, -m_), libdevice.add_rn(l14, -m_), libdevice.add_rn(l15, -m_)
    var = libdevice.div_rn(_sum16(libdevice.mul_rn(libdevice.mul_rn(d0, d0), w0), libdevice.mul_rn(libdevice.mul_rn(d1, d1), w1),
                                  libdevice.mul_rn(libdevice.mul_rn(d2, d2), w2), libdevice.mul_rn(libdevice.mul_rn(d3, d3), w3),
                                  libdevice.mul_rn(libdevice.mul_rn(d4, d4), w4), libdevice.mul_rn(libdevice.mul_rn(d5, d5), w5),
                                  libdevice.mul_rn(libdevice.mul_rn(d6, d6), w6), libdevice.mul_rn(libdevice.mul_rn(d7, d7), w7),
                                  libdevice.mul_rn(libdevice.mul_rn(d8, d8), w8), libdevice.mul_rn(libdevice.mul_rn(d9, d9), w9),
                                  libdevice.mul_rn(libdevice.mul_rn(d10, d10), w10), libdevice.mul_rn(libdevice.mul_rn(d11, d11), w11),
                                  libdevice.mul_rn(libdevice.mul_rn(d12, d12), w12), libdevice.mul_rn(libdevice.mul_rn(d13, d13), w13),
                                  libdevice.mul_rn(libdevice.mul_rn(d14, d14), w14), libdevice.mul_rn(libdevice.mul_rn(d15, d15), w15)), nn1)
    s_ = libdevice.sqrt_rn(tl.maximum(var, 0.0))
    tl.store(mu + pix, m_, mask=mask)
    tl.store(sig + pix, s_, mask=mask)
    tl.store(valid + pix, tl.where(nn > 0.0, 1.0, 0.0), mask=mask)
    tl.store(feat + 3 * HW + pix, s_, mask=mask)
    tl.store(feat + pix, libdevice.log1p(tl.maximum(_mrgb(c0, HW, pix, mask, nn1, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15), 0.0)), mask=mask)
    tl.store(feat + HW + pix, libdevice.log1p(tl.maximum(_mrgb(c1, HW, pix, mask, nn1, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15), 0.0)), mask=mask)
    tl.store(feat + 2 * HW + pix, libdevice.log1p(tl.maximum(_mrgb(c2, HW, pix, mask, nn1, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15), 0.0)), mask=mask)


@triton.jit
def _mrgb(cp, HW, pix, mask, nn1, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15):
    return libdevice.div_rn(_sum16(libdevice.mul_rn(_ld(cp, 0, HW, pix, mask), w0), libdevice.mul_rn(_ld(cp, 1, HW, pix, mask), w1),
                                   libdevice.mul_rn(_ld(cp, 2, HW, pix, mask), w2), libdevice.mul_rn(_ld(cp, 3, HW, pix, mask), w3),
                                   libdevice.mul_rn(_ld(cp, 4, HW, pix, mask), w4), libdevice.mul_rn(_ld(cp, 5, HW, pix, mask), w5),
                                   libdevice.mul_rn(_ld(cp, 6, HW, pix, mask), w6), libdevice.mul_rn(_ld(cp, 7, HW, pix, mask), w7),
                                   libdevice.mul_rn(_ld(cp, 8, HW, pix, mask), w8), libdevice.mul_rn(_ld(cp, 9, HW, pix, mask), w9),
                                   libdevice.mul_rn(_ld(cp, 10, HW, pix, mask), w10), libdevice.mul_rn(_ld(cp, 11, HW, pix, mask), w11),
                                   libdevice.mul_rn(_ld(cp, 12, HW, pix, mask), w12), libdevice.mul_rn(_ld(cp, 13, HW, pix, mask), w13),
                                   libdevice.mul_rn(_ld(cp, 14, HW, pix, mask), w14), libdevice.mul_rn(_ld(cp, 15, HW, pix, mask), w15)), nn1)


def field_fused(c0, c1, c2, w, luma, block=256):
    """c0 / c1 / c2 / w: (16, H, W) float32 contiguous (the Dr.Jit lanes as torch views) -> the recon_r116.field dict."""
    m, H, W = w.shape
    assert m == 16, "the fused statistics kernel implements the 4 x 4 lattice (16 sub-samples)"
    HW = H * W
    dev = w.device
    c0, c1, c2, w = c0.contiguous(), c1.contiguous(), c2.contiguous(), w.contiguous()
    lw = torch.as_tensor(luma, dtype=torch.float32)
    z = torch.empty((m, H, W), dtype=torch.float32, device=dev)
    n = torch.empty((H, W), dtype=torch.float32, device=dev)
    grid = (triton.cdiv(HW, block),)
    _fz[grid](c0, c1, c2, w, z, n, float(lw[0]), float(lw[1]), float(lw[2]), HW, M=m, BLOCK=block)
    eps = eps_dev(z, w).reshape(1)
    mu = torch.empty((H, W), dtype=torch.float32, device=dev)
    sig = torch.empty_like(mu)
    valid = torch.empty_like(mu)
    feat = torch.empty((4, H, W), dtype=torch.float32, device=dev)
    _fstat[grid](c0, c1, c2, w, z, n, eps, mu, sig, valid, feat, HW, BLOCK=block)
    return {"feat": feat, "mu": mu, "sig": sig, "valid": valid}


# ------------------------------------------------------------------------------------------------ exact-acquisition guide passes
FIELD = {"torch": None, "dev": "dev", "fused": "fused"}


def _fields(L, xnames, wR, wE, impl):
    fl = []
    for x in xnames:
        if x == "edir":
            c, w = (L["e0"], L["e1"], L["e2"]), L[wE]
        else:
            c, w = (L["r0"], L["r1"], L["r2"]), L[wR]
        if impl == "torch":
            fl.append(R6.field(torch.stack(list(c), 1), w, C.LUMA))
        elif impl == "dev":
            fl.append(field_dev(torch.stack(list(c), 1), w, C.LUMA))
        else:
            fl.append(field_fused(c[0], c[1], c[2], w, C.LUMA))
    return R6.stack_fields(fl)


def guide_pass_sss(ctx, cam, nsub, xnames, rep=None, lights=None, impl="fused", fused=True, return_lanes=False):
    """desc_r116.Ctx116X.guide_pass_x statements (Dr.Jit part, guides, SCF-9, material unchanged); descriptor fields by `impl`
    ('torch' = WL116 recon_r116.field, 'dev' = device-side eps, 'fused' = Triton kernels). xnames () = the U guide pass."""
    import desc_r116 as D
    import surf_r115 as SF
    mi, dr, F, U = D.mi, D.dr, D.F, D.U
    RES = D.RES
    ray, m = ctx.lattice_rays(cam, nsub)
    d = ray.d
    si = ctx.scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    sid = dr.select(ok, U(ctx.shape_id(si)), U(15))
    nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
    lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
    for q, comp in enumerate((nn.x, nn.y, nn.z)):
        lanes[f"n{q}"] = dr.select(ok, comp, 0.)
    pid, bn = ctx.patch_bin(si, dr.minimum(sid, U(8)), -d)
    mid = dr.gather(U, ctx.PMATU, pid, ok)
    for c in range(3):
        lanes[f"a{c}"] = dr.select(ok, dr.gather(F, ctx.ALBF, mid * 3 + c, ok), 0.)
    if any(x in ("R1", "R1D") for x in xnames):
        wi = si.to_local(-d)
        front = ok & (wi.z > 1e-6)
        a, b = ctx.subcoord(si, pid)
        v = ctx.lookup(rep, {"pid": pid, "bin": bn, "a": a, "b": b, "w": mi.Vector3f(-d), "act": front})
        lanes["rw"] = dr.select(front, F(1.), F(0.))
        for c in range(3):
            lanes[f"r{c}"] = dr.select(front, v[c], 0.)
    if "edir" in xnames:
        E = [F(0.), F(0.), F(0.)]
        for l_ in range(lights.n):
            dl = lights.pos[l_] - si.p
            d2 = dr.squared_norm(dl)
            wl = dl / dr.maximum(dr.sqrt(d2), 1e-12)
            cosv = dr.dot(nn, wl)
            on = ok & (cosv > 1e-6) & (dr.dot(-wl, lights.axis[l_]) > lights.cc[l_])
            sray, sing = ctx.spawn_to(si, lights.pos[l_])
            on = on & ~sing
            vis = on & ~ctx.scene.ray_test(sray, on)
            g_ = dr.select(vis, cosv / dr.maximum(d2, 1e-12), 0.)
            for c, ch in enumerate((lights.rgb[l_].x, lights.rgb[l_].y, lights.rgb[l_].z)):
                E[c] = E[c] + g_ * ch
        for c in range(3):
            lanes[f"e{c}"] = E[c]
    keys_ = sorted(lanes)
    dr.eval([lanes[k] for k in keys_], sid)
    dr.sync_thread()
    L = {k: lanes[k].torch().view(m, RES, RES) for k in keys_}
    sidt = sid.torch().view(m, RES, RES)
    okb = L["ok"] > 0
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    keys = torch.where(okb, sidt.to(torch.int32), torch.full_like(sidt, -1, dtype=torch.int32)).contiguous()
    g["keys"] = keys
    g["scf"] = SF.scf(keys, fused=fused)
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        g["x"] = _fields(L, xnames, "rw", "ok", impl)
    return (g, L) if return_lanes else g


def guide_pass_lr3(lr3, cam, res, nsub, xnames, table=None, sens=None, impl="fused", fused=True, return_lanes=False):
    """stageB_lr3_r116.guide_pass_x statements (Dr.Jit part, guides, SCF-9, material unchanged); descriptor fields by `impl`."""
    import lr3_r115 as A
    import surf_r115 as SF
    import stageB_lr3_r116 as BL
    P, mi, dr, F, U = A.P, A.mi, A.dr, A.F, A.U
    W, H = res
    sens = sens or A.sensor(cam, res)
    n = W * H
    m = nsub * nsub
    lane = dr.arange(U, n * m)
    pix = lane % n
    sub = lane // n
    jx = (F(sub % nsub) + 0.5) / nsub
    jy = (F(sub // nsub) + 0.5) / nsub
    pos = mi.Point2f((F(pix % W) + jx) / W, (F(pix // W) + jy) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    ray = mi.Ray3f(ray)
    si = lr3.scene.ray_intersect(ray, mi.Bool(True))
    ok = si.is_valid()
    key = lr3.shape_key(si)
    d = ray.d
    nn = dr.select(dr.dot(si.n, d) > 0, -si.n, si.n)
    lanes = {"ok": dr.select(ok, F(1.), F(0.)), "t": dr.select(ok, si.t, 0.)}
    for q, comp in enumerate((nn.x, nn.y, nn.z)):
        lanes[f"n{q}"] = dr.select(ok, comp, 0.)
    a = si.bsdf().eval_diffuse_reflectance(si, ok)
    for c, comp in enumerate((a.x, a.y, a.z)):
        lanes[f"a{c}"] = dr.select(ok, comp, 0.)
    ctx = lr3.ctx
    if xnames:
        sid = ctx.shape_id(si)
        pid, front = ctx.patch_of(si, sid, -d)
        okp = ok & (pid >= 0)
        si.n = dr.select(front, si.n, -si.n)
        si.sh_frame = mi.Frame3f(dr.select(front, si.sh_frame.n, -si.sh_frame.n))
        si.wi = si.to_local(-d)
    if any(x in ("R1", "R1D") for x in xnames):
        fr = okp & (si.wi.z > 1e-6)
        p = U(dr.maximum(pid, 0))
        bn = ctx.bin_of(*[dr.dot(-d, v) for v in ctx.patch_frame(p)])
        i3 = (p * P.NB + bn) * 3
        lanes["rw"] = dr.select(fr, F(1.), F(0.))
        for c in range(3):
            lanes[f"r{c}"] = dr.select(fr, dr.gather(F, table, i3 + c, fr), 0.)
    if "edir" in xnames:
        E = [F(0.), F(0.), F(0.)]
        for j in range(BL.KLIGHT):
            vv = F(sub) * 0.6180339887 + (j + 0.5) * 0.7548776662
            u = mi.Point2f((F(sub) + (j + 0.5) / BL.KLIGHT) / m, vv - dr.floor(vv))
            ds, ew = lr3.scene.sample_emitter_direction(si, u, True, okp)
            cosv = dr.maximum(dr.dot(si.n, ds.d), 0.)
            on = okp & (ds.pdf > 0)
            for c, ch in enumerate((ew.x, ew.y, ew.z)):
                E[c] = E[c] + dr.select(on, ch * cosv, 0.) * (1.0 / BL.KLIGHT)
        lanes["ew"] = dr.select(okp, F(1.), F(0.))
        for c in range(3):
            lanes[f"e{c}"] = E[c]
    names = sorted(lanes)
    dr.eval([lanes[k] for k in names], key)
    dr.sync_thread()
    L = {k: lanes[k].torch().view(m, H, W) for k in names}
    keys = key.torch().view(m, H, W).to(torch.int32).contiguous()
    cnt = L["ok"].sum(0)
    w = cnt.clamp(min=1.0)
    g = {"keys": keys, "normal": torch.stack([L[f"n{q}"].sum(0) for q in range(3)]) / w, "depth": L["t"].sum(0) / w, "valid_frac": cnt / m}
    g["scf"] = SF.scf(keys, fused=fused)
    alb = torch.stack([L[f"a{c}"] for c in range(3)], 1)
    g["alb"] = alb.sum(0) / w
    lum = (alb * torch.as_tensor(C.LUMA, dtype=alb.dtype, device=alb.device).view(1, 3, 1, 1)).sum(1)
    mean_l = lum.sum(0) / w
    g["alb_std"] = ((lum * lum).sum(0) / w - mean_l * mean_l).clamp(min=0).sqrt() * (cnt > 0)
    if xnames:
        g["x"] = _fields(L, xnames, "rw", "ew", impl)
    return (g, L) if return_lanes else g
