"""WL116A Stage B development diagnosis of the first fused TCK operator (development only; inputs = the Stage A attribution
workload saved by prof_r116a.py; never sealed evidence).

The first realization (_atrous_tck reading the TNet head's channels_last fp16 logits in place) is bitwise equal to the WL116
operator but its three passes take ~1.3 ms on SSS 512^2, against 0.14 ms for U's six plain a-trous programs. This script
separates the candidate causes on the same tensors (device time, CUDA events, median of N):
  orig        recon_r116.modulate + recon_r111.spatial_fused (WL116)
  x_cl        tck_fused on the channels_last logits (first realization)
  x_nchw      tck_fused on NCHW fp16 logits (layout effect; the conversion itself timed separately as 'cvt_torch')
  cvt_tiled   a tiled Triton transpose channels_last fp16 -> NCHW fp16 (exact copy)
  x_norel     tck_fused with beta = 0 on the same layout (relation arithmetic vs data movement)
and checks every variant bitwise against orig.

python devkern_r116a.py <input name> [--n 50]
"""
import argparse

import torch
import triton
import triton.language as tl

import common_r116a as C
import recon_r111 as RC
import recon_r115 as RU
import recon_r116 as R6
import recon_r116a as RX


@triton.jit
def _cl2nchw(src, dst, HW, CH, BP: tl.constexpr, BC: tl.constexpr):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (p[:, None] < HW) & (c[None, :] < CH)
    x = tl.load(src + p[:, None] * CH + c[None, :], mask=m)
    tl.store(dst + c[None, :] * HW + p[:, None], x, mask=m)


def cl2nchw(x):
    B, CH, H, W = x.shape
    assert B == 1 and x.is_contiguous(memory_format=torch.channels_last)
    y = torch.empty((1, CH, H, W), dtype=x.dtype, device=x.device)
    _cl2nchw[(triton.cdiv(H * W, 64), triton.cdiv(CH, 32))](x, y, H * W, CH, BP=64, BC=32)
    return y


def dev_ms(fn, n):
    for _ in range(3):
        fn()
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1))
    out.sort()
    return out[len(out) // 2]


@torch.no_grad()
def main(name, n):
    d = torch.load(C.OUT / "stageA" / "inputs" / f"{name}.pt")
    dev = lambda g: {k: (dev(v) if isinstance(v, dict) else v.cuda()) for k, v in g.items()}
    low, high = d["low"].cuda(), d["high"].cuda()
    gT = dev(d["gT"])
    sfx = "_LR3" if name.startswith("lr3") else ""
    tnet = R6.load_t(C.MODELS116 / f"T{sfx}_r0.pt").to(memory_format=torch.channels_last)
    H, W = low.shape[-2:]
    ess = torch.full((1, 1, H, W), 4.0, device="cuda")
    dsc = RU.desc_m(gT["alb"][None], gT["alb_std"][None, None])
    x = R6.features_t(low[None], high[None], gT["scf"][None], gT["normal"][None], gT["depth"][None, None], ess, dsc, gT["x"]["feat"][None])
    with torch.autocast("cuda", dtype=torch.float16):
        logits, beta = tnet(x.contiguous(memory_format=torch.channels_last))
    beta = beta.float()
    mu, sig, val = gT["x"]["mu"][None].float(), gT["x"]["sig"][None].float(), gT["x"]["valid"][None].float()
    L, Hh = low[None].float(), high[None].float()
    ref = RC.spatial_fused(L, Hh, R6.modulate(logits, beta, mu, sig, val))
    ln = logits.contiguous()
    lt = cl2nchw(logits)
    res = {"name": name, "logits_layout_channels_last": bool(logits.is_contiguous(memory_format=torch.channels_last)),
           "tiled_transpose_exact": bool(torch.equal(ln, lt))}
    b0 = torch.zeros_like(beta)
    var = {"orig": lambda: RC.spatial_fused(L, Hh, R6.modulate(logits, beta, mu, sig, val)),
           "x_cl": lambda: RX.tck_fused(L, Hh, logits, beta, mu, sig, val, transpose=False),
           "x_nchw": lambda: RX.tck_fused(L, Hh, ln, beta, mu, sig, val, transpose=False),
           "cvt_torch": lambda: logits.contiguous(),
           "cvt_tiled": lambda: cl2nchw(logits),
           "x_tiled_total": lambda: RX.tck_fused(L, Hh, logits, beta, mu, sig, val, transpose=True),
           "x_norel_nchw": lambda: RX.tck_fused(L, Hh, ln, b0, mu, sig, val, transpose=False),
           "plain_atrous_nchw_fp16": lambda: RC.spatial_fused(L, Hh, ln)}
    for blk in (128, 512):
        var[f"x_nchw_block{blk}"] = (lambda b=blk: RX.tck_fused(L, Hh, ln, beta, mu, sig, val, block=b, transpose=False))
    res["device_ms"] = {k: dev_ms(f, n) for k, f in var.items()}
    eq = {}
    for k in ("x_cl", "x_nchw", "x_tiled_total", "x_nchw_block128", "x_nchw_block512"):
        o = var[k]()
        eq[k] = bool(torch.equal(o[0], ref[0]) and torch.equal(o[1], ref[1]))
    res["bitwise_vs_orig"] = eq
    print(res, flush=True)
    C.write(C.OUT / "stageB_dev" / f"devkern_{name}.json", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    (C.OUT / "stageB_dev").mkdir(parents=True, exist_ok=True)
    main(a.name, a.n)
