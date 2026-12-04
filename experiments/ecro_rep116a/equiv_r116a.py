"""WL116A Stage B exact-execution equivalence (frozen tolerances: protocol/rep116a.json 'stageB').

synthetic  (renderer-free; any env) focused tensor-level checks of recon_r116a.tck_fused against the WL116 statements
           (recon_r116.relation / modulate + recon_r111.spatial_fused / kern_r111._atrous) on stress fields:
             relation field logA_r per tap and the modulated logits (beta, logit sums) through debug kernels that execute the
             SAME jit statements as _atrous_tck (kern_r116a._rel, the add_rn / mul_rn order);
             each filtering pass separately (one pass of _atrous_tck vs kern_r111._atrous on the modulated logits);
             LOW / HIGH / TOTAL of the three passes; NCHW vs channels_last logits; the tiled transpose (exact copy);
             kernel normalization (constant image), non-negativity, constant-field preservation; R = 1 and R = 2.
           Stress cases: HDR images (1e-6 .. 1e4, zeros), invalid hits (valid = 0 blocks and isolated pixels, an all-invalid
           frame), mixed coverage (large sigma), large beta (0, 1.2e-4, 5, 50, 1e3: logA hits the -20 clamp), artificial
           transport seams (mu steps of 0.5 .. 30), odd image sizes (reflect indexing at all borders, partial blocks).
replay     --scene sss|lr3 [--spp ...] [--reps 8]   real frozen-ECRO frames: every WL116 decision view (SSS sealed116 Y00-Y13,
           LR3 final116 LG00-LG11), the WL116 eval seeds and spp, all 18 TCK checkpoints (T / G / D x 6) + U: the WL116 operator
           (run_t) and the exact-execution operator (run_x) on identical inputs (bitwise LOW' / HIGH' / beta), the ROI metrics
           of run_x against WL116's stored eval items (bitwise / max relative difference), and GraphX vs eager.
-> OUT/stageB/equiv_synthetic.json, OUT/stageB/replay_<scene>.json
"""
import argparse
import json
import time

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

import common_r116a as C
import recon_r111 as RC
import recon_r116 as R6
import recon_r116a as RX
from kern_r116a import _rel


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@triton.jit
def _mod_debug(out, la_out, logits, LCS, LPS, beta, BCS, BPS, mu, sig, val, H, W, HW, S0SQ,
               P: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    """_atrous_tck's modulated-logit statements, stored: out (2, 25, HW) = [component][tap] of pass P; la_out (R, 25, HW)."""
    pix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pix < HW
    y = pix // W
    x = pix % W
    lb0 = logits + (P * 2 + 0) * 25 * LCS
    lb1 = logits + (P * 2 + 1) * 25 * LCS
    mp0 = tl.load(mu + pix, mask=mask, other=0.0)
    sp0 = tl.load(sig + pix, mask=mask, other=0.0)
    vp0 = tl.load(val + pix, mask=mask, other=0.0)
    b00 = tl.load(beta + (P * 2 + 0) * BCS + pix * BPS, mask=mask, other=0.0)
    b01 = tl.load(beta + (P * 2 + 1) * BCS + pix * BPS, mask=mask, other=0.0)
    if R == 2:
        mp1 = tl.load(mu + HW + pix, mask=mask, other=0.0)
        sp1 = tl.load(sig + HW + pix, mask=mask, other=0.0)
        vp1 = tl.load(val + HW + pix, mask=mask, other=0.0)
        b10 = tl.load(beta + (6 + P * 2 + 0) * BCS + pix * BPS, mask=mask, other=0.0)
        b11 = tl.load(beta + (6 + P * 2 + 1) * BCS + pix * BPS, mask=mask, other=0.0)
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
        tl.store(la_out + k * HW + pix, la, mask=mask)
        l0 = libdevice.add_rn(tl.load(lb0 + k * LCS + pix * LPS, mask=mask, other=-1e30).to(tl.float32), libdevice.mul_rn(b00, la))
        l1 = libdevice.add_rn(tl.load(lb1 + k * LCS + pix * LPS, mask=mask, other=-1e30).to(tl.float32), libdevice.mul_rn(b01, la))
        if R == 2:
            la = _rel(mp1, sp1, tl.load(mu + HW + q, mask=mask, other=0.0), tl.load(sig + HW + q, mask=mask, other=0.0),
                      libdevice.mul_rn(vp1, tl.load(val + HW + q, mask=mask, other=0.0)), S0SQ)
            tl.store(la_out + (25 + k) * HW + pix, la, mask=mask)
            l0 = libdevice.add_rn(l0, libdevice.mul_rn(b10, la))
            l1 = libdevice.add_rn(l1, libdevice.mul_rn(b11, la))
        tl.store(out + k * HW + pix, l0, mask=mask)
        tl.store(out + (25 + k) * HW + pix, l1, mask=mask)


def mod_debug(logits, beta, mu, sig, val, p):
    _, _, H, W = mu.shape
    HW = H * W
    R = mu.shape[1]
    out = torch.empty((2, 25, H, W), dtype=torch.float32, device=mu.device)
    la = torch.empty((R, 25, H, W), dtype=torch.float32, device=mu.device)
    _, lC, _, lW = logits.stride()
    _, bC, _, bW = beta.stride()
    _mod_debug[(triton.cdiv(HW, 256),)](out, la, logits, lC, lW, beta, bC, bW, mu.contiguous(), sig.contiguous(), val.contiguous(),
                                        H, W, HW, RX.S0SQ, P=p, D=RC.DILATIONS[p], R=R, BLOCK=256)
    return out, la


def one_pass_x(img2, logits, beta, mu, sig, val, p):
    """one pass of _atrous_tck on a (2,3,H,W) image pair."""
    K = RX._kern()
    _, _, H, W = mu.shape
    HW = H * W
    nxt = torch.empty_like(img2)
    lg = RX.to_nchw(logits)
    _, lC, _, lW = lg.stride()
    _, bC, _, bW = beta.stride()
    K["tck"][(triton.cdiv(HW, 256),)](img2, nxt, lg, lC, lW, beta, bC, bW, mu.contiguous(), sig.contiguous(), val.contiguous(),
                                      H, W, HW, RX.S0SQ, P=p, D=RC.DILATIONS[p], R=mu.shape[1], BLOCK=256)
    return nxt


def one_pass_ref(img2, lg_mod, p):
    """one pass of kern_r111._atrous (the WL116 filtering kernel) on the modulated fp32 logits (1,150,H,W)."""
    import kern_r111 as K1
    _, _, H, W = img2.shape
    HW = H * W
    nxt = torch.empty_like(img2)
    lp = lg_mod[:, p * 50:(p + 1) * 50]
    sN, sC, sH, sW = lg_mod.stride()
    K1._atrous[(triton.cdiv(HW, 256), 2)](img2, lp, nxt, H, W, HW, sC, sW, D=RC.DILATIONS[p], BLOCK=256)
    return nxt


def case(seed, H, W, R, kind):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device="cuda")
    ru = lambda *s: torch.rand(*s, generator=g, device="cuda")
    logits = (rn(1, 150, H, W) * 3.0).half().contiguous(memory_format=torch.channels_last)
    beta = torch.nn.functional.softplus(rn(1, 6 * R, H, W) * 2.0 - 3.0).contiguous(memory_format=torch.channels_last)
    mu = rn(1, R, H, W) * 2.0
    sig = ru(1, R, H, W) * 0.5
    val = (ru(1, R, H, W) > 0.05).float()
    low = ru(1, 3, H, W)
    high = ru(1, 3, H, W)
    if kind == "hdr":
        low = torch.exp(rn(1, 3, H, W) * 5.0).clamp(1e-6, 1e4)
        high = torch.where(ru(1, 3, H, W) < 0.2, torch.zeros_like(high), torch.exp(rn(1, 3, H, W) * 5.0).clamp(1e-6, 1e4))
        mu = rn(1, R, H, W) * 12.0 - 8.0
    elif kind == "invalid":
        val[:, :, H // 4:H // 2, W // 3:2 * W // 3] = 0.0
        val = val * (ru(1, R, H, W) > 0.3).float()
    elif kind == "all_invalid":
        val = torch.zeros_like(val)
    elif kind == "mixed":
        sig = ru(1, R, H, W) * 6.0
    elif kind == "beta_zero":
        beta = torch.zeros_like(beta)
    elif kind == "beta_init":
        beta = torch.full_like(beta, float(torch.nn.functional.softplus(torch.tensor(R6.BETA_BIAS))))
    elif kind in ("beta_5", "beta_50", "beta_1000"):
        beta = torch.full_like(beta, float(kind.split("_")[1])) * (0.5 + ru(1, 6 * R, H, W)).contiguous(memory_format=torch.channels_last)
    elif kind == "seams":
        yy = torch.arange(H, device="cuda").view(1, 1, H, 1).float()
        xx = torch.arange(W, device="cuda").view(1, 1, 1, W).float()
        step = torch.floor(xx / 7.0) * 0.5 + torch.floor(yy / 11.0) * 3.0 + (xx > W // 2).float() * 30.0
        mu = step.expand(1, R, H, W).contiguous() + rn(1, R, H, W) * 0.01
        sig = torch.zeros_like(sig)
        beta = torch.full_like(beta, 20.0)
    elif kind == "constant":
        low = torch.full_like(low, 0.37)
        high = torch.full_like(high, 0.74)
    return logits, beta.contiguous(memory_format=torch.channels_last), mu.contiguous(), sig.contiguous(), val.contiguous(), low, high


@torch.no_grad()
def synthetic():
    kinds = ("random", "hdr", "invalid", "all_invalid", "mixed", "beta_zero", "beta_init", "beta_5", "beta_50", "beta_1000",
             "seams", "constant")
    sizes = ((64, 80), (129, 257), (512, 512), (360, 640))
    res = {"cases": [], "all_bitwise": True}
    n = 0
    for R in (1, 2):
        for (H, W) in sizes:
            for kind in kinds:
                n += 1
                logits, beta, mu, sig, val, low, high = case(116_000 + n, H, W, R, kind)
                rec = {"R": R, "H": H, "W": W, "kind": kind}
                lg_mod = R6.modulate(logits, beta, mu, sig, val)
                ok_rel, ok_mod = True, True
                for p, d in enumerate(RC.DILATIONS):
                    mo, la = mod_debug(logits, beta, mu, sig, val, p)
                    for r in range(R):
                        ref_la = R6.relation(mu[:, r:r + 1], sig[:, r:r + 1], val[:, r:r + 1], d)[0]
                        ok_rel &= bool(torch.equal(la[r], ref_la))
                    ok_mod &= bool(torch.equal(mo.view(1, 50, H, W), lg_mod[:, p * 50:(p + 1) * 50]))
                rec["relation_bitwise"], rec["modulated_logits_bitwise"] = ok_rel, ok_mod
                img2 = torch.cat([low, high], 0).contiguous()
                ok_pass = True
                cur_x, cur_r = img2, img2
                for p in range(3):
                    nx = one_pass_x(cur_x, logits, beta, mu, sig, val, p)
                    nr = one_pass_ref(cur_r, lg_mod, p)
                    ok_pass &= bool(torch.equal(nx, nr))
                    cur_x, cur_r = nx, nr
                rec["pass_by_pass_bitwise"] = ok_pass
                lo_r, hi_r = RC.spatial_fused(low, high, lg_mod)
                lo_x, hi_x = RX.tck_fused(low, high, logits, beta, mu, sig, val)
                lo_n, hi_n = RX.tck_fused(low, high, logits.contiguous(), beta, mu, sig, val)
                lo_s, hi_s = RX.tck_fused(low, high, logits, beta, mu, sig, val, transpose=False)
                rec["low_bitwise"] = bool(torch.equal(lo_x, lo_r))
                rec["high_bitwise"] = bool(torch.equal(hi_x, hi_r))
                rec["total_bitwise"] = bool(torch.equal(lo_x + hi_x, lo_r + hi_r))
                rec["nchw_input_bitwise"] = bool(torch.equal(lo_n, lo_r) and torch.equal(hi_n, hi_r))
                rec["first_realization_bitwise"] = bool(torch.equal(lo_s, lo_r) and torch.equal(hi_s, hi_r))
                rec["transpose_exact"] = bool(torch.equal(RX.to_nchw(logits), logits.contiguous()))
                one = torch.ones_like(low)
                lo1, hi1 = RX.tck_fused(one, one, logits, beta, mu, sig, val)
                rec["normalization_max_dev"] = float(max((lo1 - 1).abs().max(), (hi1 - 1).abs().max()))
                rec["nonneg_min"] = float(min(lo_x.min(), hi_x.min())) if bool((low >= 0).all() and (high >= 0).all()) else None
                rec["finite"] = bool(torch.isfinite(lo_x).all() and torch.isfinite(hi_x).all())
                if kind == "constant":
                    rec["constant_max_dev"] = float(max((lo_x - 0.37).abs().max(), (hi_x - 0.74).abs().max()))
                keys = ("relation_bitwise", "modulated_logits_bitwise", "pass_by_pass_bitwise", "low_bitwise", "high_bitwise",
                        "total_bitwise", "nchw_input_bitwise", "first_realization_bitwise", "transpose_exact", "finite")
                rec["ok"] = all(rec[k] for k in keys)
                res["all_bitwise"] &= rec["ok"]
                res["cases"].append(rec)
                if not rec["ok"]:
                    log("SYNTH_FAIL", rec)
    res["n_cases"] = len(res["cases"])
    res["max_normalization_dev"] = max(c["normalization_max_dev"] for c in res["cases"])
    res["min_output_nonneg_cases"] = min(c["nonneg_min"] for c in res["cases"] if c["nonneg_min"] is not None)
    res["constant_max_dev"] = max(c.get("constant_max_dev", 0.0) for c in res["cases"])
    log("SYNTHETIC", {k: res[k] for k in ("n_cases", "all_bitwise", "max_normalization_dev", "min_output_nonneg_cases", "constant_max_dev")})
    return res


# ------------------------------------------------------------------------------------------------ real-frame replay
def item(S, tag, scene):
    import eval_r115 as E5
    import eval_r116 as EV
    import metrics_r114 as MT
    import roi_r116 as RO
    v, cam, ref_mean, ref_var, meta, aux, g4, dsc, hist, cls = S.prepare(tag)
    dev = "cuda"
    refs = {"e1": ref_mean[0:3], "low": ref_mean[0:3] + ref_mean[3:6], "high": ref_mean[6:9], "total": ref_mean[0:3] + ref_mean[3:6] + ref_mean[6:9]}
    rvar = {"low": ref_var[9:12], "high": ref_var[6:9], "total": ref_var[12:15]}
    xf = EV.xfields(dsc)
    gp = RO.guide_planes(dsc["key"], EV.rgbs(dsc, "rho"), dsc["ok"], g4["normal"], g4["depth"], C.LUMA)
    Td = {k: torch.as_tensor(x, dtype=torch.float32, device=dev) for k, x in refs.items()}
    tbm = RO.tb_masks(torch.as_tensor(ref_mean[3:6] + ref_mean[6:9], dtype=torch.float32, device=dev), Td["high"], Td["low"], gp, C.LUMA)
    masks = dict(hist)
    masks.update(E5.wl115_rois(aux))
    masks["all"] = aux["valid_frac"] > 0
    lum_e1, lum_t = np.tensordot(C.LUMA, refs["e1"], 1), np.tensordot(C.LUMA, refs["total"], 1)
    masks["shadow"] = masks["all"] & (lum_e1 <= EV.SHADOW_FRAC * lum_t)
    for k, m in cls.items():
        masks["cls_" + k] = m
    for k, m in tbm.items():
        masks[k] = m.cpu().numpy() & masks["all"]
    mk = MT.Masks(masks)
    T_ = {k: torch.as_tensor(x, device=dev) for k, x in refs.items()}
    Vr = {k: torch.as_tensor(x, device=dev) for k, x in rvar.items()}
    rs = {k: MT.ref_stats(T_[k], Vr[k], mk) for k in ("total", "low", "high")}
    return v, cam, g4, xf, mk, T_, rs


@torch.no_grad()
def replay(scene, spps, reps):
    import eval_r116 as EV
    import metrics_r114 as MT
    S = EV.SSS("CAR1") if scene == "sss" else EV.LR3S()
    arms = EV.Arms(scene, anchors=False)
    sub = "CAR1" if scene == "sss" else "lr3"
    cls = "sealed116" if scene == "sss" else "final116"
    tags = [t for t, v in sorted(S.V.items(), key=lambda kv: kv[1]["index"]) if v["cls"] == cls]
    out = {"scene": scene, "tags": tags, "spps": spps, "reps": reps, "nets": sorted(arms.t), "items": {}}
    tot = {"outputs": 0, "outputs_bitwise": 0, "beta_bitwise": 0, "metrics": 0, "metrics_bitwise": 0, "max_rel_mse_vs_stored": 0.0,
           "graph_checks": 0, "graph_bitwise": 0}
    for tag in tags:
        v, cam, g4, xf, mk, T_, rs = item(S, tag, scene)
        graphs = {}
        for spp in spps:
            p = C.OUT116 / "eval" / sub / f"{tag}_spp{spp}.json"
            stored = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
            rec = {"outputs_bitwise": 0, "outputs": 0, "metrics_bitwise": 0, "metrics": 0, "max_rel_mse": 0.0}
            for r in range(reps):
                s = EV.eval_seed(scene, v["index"], spp, r, "CAR1")
                if stored is not None:
                    assert stored["replicates"][r]["seed"] == s
                comps = S.frame(cam, spp, s)
                low, high = comps[0:3] + comps[3:6], comps[6:9]
                for name, (xn, net) in sorted(arms.t.items()):
                    xd = R6.stack_fields([xf[x] for x in xn])
                    lo_t, hi_t, b_t, _ = R6.run_t(net, low, high, spp, g4, xd, fused=True, return_beta=True)
                    lo_x, hi_x, b_x, _ = RX.run_x(net, low, high, spp, g4, xd, return_beta=True)
                    bw = bool(torch.equal(lo_t, lo_x) and torch.equal(hi_t, hi_x))
                    rec["outputs"] += 1
                    rec["outputs_bitwise"] += int(bw)
                    tot["beta_bitwise"] += int(bool(torch.equal(b_t, b_x)))
                    if stored is not None:
                        mm = json.loads(json.dumps(MT.roi_metrics(lo_x + hi_x, T_["total"], rs["total"], mk, EV.GRAD_ROIS), default=float))
                        st_ = stored["replicates"][r][name]["total"]
                        rec["metrics"] += 1
                        rec["metrics_bitwise"] += int(json.dumps(mm, sort_keys=True) == json.dumps(st_, sort_keys=True))
                        rel = max(abs(mm[k]["mse"] / st_[k]["mse"] - 1.0) for k in st_ if st_[k]["mse"])
                        rec["max_rel_mse"] = max(rec["max_rel_mse"], rel)
                    if r == 0 and spp == spps[0] and name.endswith("_r0"):
                        H, W = low.shape[-2:]
                        gx = graphs.setdefault(name, RX.GraphX(net, H=H, W=W))
                        og = gx.run(low, high, spp, g4, xd)
                        tot["graph_checks"] += 1
                        tot["graph_bitwise"] += int(bool(torch.equal(og[0], lo_x) and torch.equal(og[1], hi_x)))
            out["items"][f"{tag}_spp{spp}"] = rec
            for k in ("outputs", "outputs_bitwise", "metrics", "metrics_bitwise"):
                tot[k] += rec[k]
            tot["max_rel_mse_vs_stored"] = max(tot["max_rel_mse_vs_stored"], rec["max_rel_mse"])
            log("ITEM", scene, tag, spp, rec)
        del graphs
        torch.cuda.empty_cache()
        S.flush()
    out["totals"] = tot
    log("REPLAY", scene, tot)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("synthetic", "replay"))
    ap.add_argument("--scene", choices=("sss", "lr3"))
    ap.add_argument("--spp", nargs="+", type=int, default=[1, 2, 4, 6, 8])
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    (C.OUT / "stageB").mkdir(parents=True, exist_ok=True)
    if a.cmd == "synthetic":
        C.write(C.OUT / "stageB" / f"equiv_synthetic{a.tag}.json", synthetic())
    else:
        C.write(C.OUT / "stageB" / f"replay_{a.scene}{a.tag}.json", replay(a.scene, a.spp, a.reps))
    log("STAGEB_COMPLETE", a.cmd, a.scene)
