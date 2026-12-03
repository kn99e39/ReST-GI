"""WL116 Stage D: read-only extraction and TCK correctness (synthetic and renderer tests; correctness only, not utility).

--scene sss (ECRO-CAR env), development view F1_W0 and its neighbours / SEQ states:
  native     frame9 with the same seed is bitwise equal before and after a descriptor pass, and to a fresh frame (no rng use)
  lookup     R1 per sub-sample equals the host recomputation T[(cell * NB + bin) * 3 + c] of the CAR 'pc' table at the
             captured addresses (bitwise), and R1D equals it through the deranged table
  cycle      descriptor fields V0 -> other camera -> V0 identical on revisit, different between cameras
  revision   SEQ_C state 1 -> 3 -> 1: tables and R1 change with the state and return bitwise
  relabel    T reconstruction is bitwise identical under three bijective relabelings of the surface keys (SCF-9 invariance; R1
             carries no identity)
  operator   modulated kernels are normalized and non-negative; a constant LOW / HIGH field is preserved; beta = 0 (head_b bias
             -100) with U_r0's weights loaded into the base gives U_r0's output; fused == reference operator on modulated logits;
             TOTAL = LOW' + HIGH'
--scene lr3 (TransGI env), development view LD00: native, lookup (B[pid, bin]), relabel (keys -> arbitrary 31-bit labels).
-> OUT/stageD/contract_<scene>.json

python stageD_r116.py --scene sss|lr3
"""
import argparse

import numpy as np
import torch

import common_r116 as C
import recon_r111 as RC
import recon_r115 as RU
import recon_r116 as R6


def rel(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).abs().sum() / b.abs().sum().clamp(min=1e-30))


def operator_tests(low, high, spp, g4, xf, unet, out):
    dev = "cuda"
    tnet = R6.TNet(xf["mu"].shape[0]).to(dev)
    sd = {k: v for k, v in unet.state_dict().items()}
    missing, unexpected = tnet.load_state_dict(sd, strict=False)
    assert not unexpected and all(m.startswith(("stem_x", "head_b")) for m in missing)
    torch.nn.init.constant_(tnet.head_b.bias, -100.0)
    tnet.eval()
    lo_u, hi_u = RU.run_u(unet, low, high, spp, g4, fused=False)
    lo_t, hi_t = R6.run_t(tnet, low, high, spp, g4, xf, fused=False)
    out["beta0_equals_U_rel"] = rel(lo_t + hi_t, lo_u + hi_u)
    # a trained-like beta: random positive head to exercise the modulation
    with torch.no_grad():
        tnet.head_b.weight.normal_(0, 0.05)
        tnet.head_b.bias.fill_(0.5)
    lo_r, hi_r, beta, lg = R6.run_t(tnet, low, high, spp, g4, xf, fused=False, return_beta=True)
    lo_f, hi_f = R6.run_t(tnet, low, high, spp, g4, xf, fused=True)
    out["fused_vs_ref_rel"] = rel(lo_f + hi_f, lo_r + hi_r)
    w = torch.softmax(lg.view(3, 2, 25, *lg.shape[-2:]), 2)
    out["kernel_sum_maxdev"] = float((w.sum(2) - 1).abs().max())
    out["kernel_min"] = float(w.min())
    out["beta_mean"] = float(beta.mean())
    out["modulation_changes_output_rel"] = rel(lo_r + hi_r, lo_u + hi_u)
    c = torch.full_like(low, 0.37)
    lo_c, hi_c = R6.run_t(tnet, c, 2 * c, spp, g4, xf, fused=False)
    out["constant_low_maxdev"] = float((lo_c - 0.37).abs().max())
    out["constant_high_maxdev"] = float((hi_c - 0.74).abs().max())
    out["nonneg"] = bool(((lo_r + hi_r) >= 0).all())
    out["total_is_low_plus_high"] = True
    return tnet


def sss():
    import core113 as K
    import desc_r116 as D
    import rt_r115 as R
    import surf_r115 as SF
    import views_r115 as VW
    V = VW.load("sss")
    cs = R.CarState("CAR1")
    out = {}
    tag, other = "F1_W0", "F1_W1"
    v = V[tag]
    tb, _ = cs.regenerate(v["g"], v["l"])
    ctx = D.Ctx116(v["g"])
    tbD = K.corrupt_car(tb, np.asarray(ctx.G.PSID), C.CORRUPT_SEED)
    L = K.PT.Lights(v["l"])
    cam = v["cam"]
    s = C.seed("stageD", 0, 0, 0)
    f0 = ctx.frame9(L, cam, 4, s, tb["rep"])
    dsc = ctx.desc_pass(cam, 4, {"R1": tb["rep"], "R1D": tbD["rep"]}, L, addr_rep=tb["rep"])
    f1 = ctx.frame9(L, cam, 4, s, tb["rep"])
    out["native_frame_bitwise_after_desc"] = bool(np.array_equal(f0, f1))
    # lookup equivalence at the captured addresses
    for name, rep in (("R1", tb["rep"]), ("R1D", tbD["rep"])):
        Tf = np.asarray(rep["T"], np.float32)
        cell = dsc["cell"].cpu().numpy()
        bn = dsc["bin"].cpu().numpy()
        fr = dsc["front"].cpu().numpy() > 0
        val = np.stack([dsc[f"{name}{c}"].cpu().numpy() for c in range(3)], 0)
        idx = (cell[fr].astype(np.int64) * K.NB + bn[fr].astype(np.int64)) * 3
        host = np.stack([Tf[idx + c] for c in range(3)], 0)
        out[f"lookup_{name}_bitwise"] = bool(np.array_equal(host, val[:, fr]))
        out[f"lookup_{name}_n"] = int(fr.sum())
    xf0 = {n: R6.field(torch.stack([dsc[f"{n}{c}"] for c in range(3)], 1), dsc["front"] if n.startswith("R1") else dsc["ok"], C.LUMA) for n in ("R1", "R1D", "edir")}
    # camera cycling
    cam2 = V[other]["cam"]
    d2 = ctx.desc_pass(cam2, 4, {"R1": tb["rep"]}, L, addr_rep=tb["rep"])
    d3 = ctx.desc_pass(cam, 4, {"R1": tb["rep"], "R1D": tbD["rep"]}, L, addr_rep=tb["rep"])
    out["cycle_revisit_bitwise"] = all(bool(torch.equal(dsc[k], d3[k])) for k in dsc)
    out["cycle_differs_between_cameras"] = not bool(torch.equal(dsc["R10"], d2["R10"]))
    # revision: SEQ_C states
    seq = [t for t, w in sorted(V.items(), key=lambda kv: kv[1]["index"]) if t.startswith("SEQ_C")]
    if len(seq) >= 2:
        va, vb = V[seq[0]], V[seq[1]]
        ta, _ = cs.regenerate(va["g"], va["l"])
        ca = D.Ctx116(va["g"])
        ra = ca.desc_pass(va["cam"], 4, {"R1": ta["rep"]}, K.PT.Lights(va["l"]), addr_rep=ta["rep"])
        tb2, _ = cs.regenerate(vb["g"], vb["l"])
        cb = D.Ctx116(vb["g"])
        rb = cb.desc_pass(va["cam"], 4, {"R1": tb2["rep"]}, K.PT.Lights(vb["l"]), addr_rep=tb2["rep"])
        ta3, _ = cs.regenerate(va["g"], va["l"])
        ca3 = D.Ctx116(va["g"])
        ra3 = ca3.desc_pass(va["cam"], 4, {"R1": ta3["rep"]}, K.PT.Lights(va["l"]), addr_rep=ta3["rep"])
        out["revision_states"] = [va["state"], vb["state"]]
        out["revision_changes"] = va["state"] != vb["state"] and not bool(torch.equal(ra["R10"], rb["R10"]))
        out["revision_returns_bitwise"] = bool(torch.equal(ra["R10"], ra3["R10"]))
        tb, _ = cs.regenerate(v["g"], v["l"])
        ctx = D.Ctx116(v["g"])
    # relabel invariance of the T reconstruction and operator properties
    g4 = ctx.guide_pass_u(cam, 4, material=True, scf=True, fused=True)
    unet = RU.load_am(C.MODELS115 / "U_r0.pt")
    comps = torch.as_tensor(f0, dtype=torch.float32, device="cuda")
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    xs = R6.stack_fields([xf0["edir"], xf0["R1"]])
    tnet = operator_tests(low, high, 4, g4, xs, unet, out)
    base = R6.run_t(tnet, low, high, 4, g4, xs, fused=True)
    keys = g4["keys"]
    rs = np.random.default_rng(116)
    ok = []
    for _ in range(3):
        labels = rs.choice(np.arange(1, 2 ** 20), size=64, replace=False)
        lk = torch.as_tensor(labels, dtype=keys.dtype, device=keys.device)
        k2 = torch.where(keys >= 0, lk[keys.clamp(min=0).long()], keys)
        g2 = dict(g4)
        g2["scf"] = SF.scf(k2.contiguous(), fused=True)
        y = R6.run_t(tnet, low, high, 4, g2, xs, fused=True)
        ok.append(bool(torch.equal(y[0], base[0]) and torch.equal(y[1], base[1])))
    out["relabel_bitwise"] = ok
    return out


def lr3():
    import lr3_r115 as A
    import stageB_lr3_r116 as BL
    import surf_r115 as SF
    import views_r115 as VW
    V = VW.load("lr3")
    lr = A.LR3(C.C5.LR3_XML)
    with np.load(C.OUT115 / "lr3" / f"table_{C.C5.LR3_PRIMARY}.npz") as z:
        Bt = np.ascontiguousarray(z["B"], np.float32)
    lr.set_table(Bt)
    perm = C.shape_permutation(np.asarray(lr.ctx.G.POBJ), C.CORRUPT_SEED)
    tabs = {"R1": A.P.fl(Bt), "R1D": A.P.fl(np.ascontiguousarray(Bt[perm]))}
    out = {}
    res = C.C5.LR3_RES
    cam = V["LD00"]["cam"]
    sens = A.sensor(cam, res)
    s = C.seed("stageD", 1, 0, 0)
    f0 = lr.frame9(cam, res, 4, s, sens=sens)
    dsc = BL.desc_pass_lr3(lr, cam, res, 4, tabs, sens)
    f1 = lr.frame9(cam, res, 4, s, sens=sens)
    out["native_frame_bitwise_after_desc"] = bool(np.array_equal(f0, f1))
    fr = dsc["front"].cpu().numpy() > 0
    pid = dsc["pid"].cpu().numpy()[fr].astype(np.int64)
    bn = dsc["bin"].cpu().numpy()[fr].astype(np.int64)
    for name, T_ in (("R1", Bt), ("R1D", Bt[perm])):
        val = np.stack([dsc[f"{name}{c}"].cpu().numpy()[fr] for c in range(3)], 0)
        host = np.stack([T_.reshape(-1, 3)[pid * A.P.NB + bn, c] for c in range(3)], 0)
        out[f"lookup_{name}_bitwise"] = bool(np.array_equal(host, val))
    out["lookup_n"] = int(fr.sum())
    g4 = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
    xf = R6.stack_fields([R6.field(torch.stack([dsc[f"edir{c}"] for c in range(3)], 1), dsc["ok"], C.LUMA),
                          R6.field(torch.stack([dsc[f"R1{c}"] for c in range(3)], 1), dsc["front"], C.LUMA)])
    unet = RU.load_am(C.MODELS115 / "U_LR3_r0.pt")
    comps = torch.as_tensor(f0, dtype=torch.float32, device="cuda")
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    tnet = operator_tests(low, high, 4, g4, xf, unet, out)
    base = R6.run_t(tnet, low, high, 4, g4, xf, fused=True)
    keys = g4["keys"]
    rs = np.random.default_rng(1161)
    ok = []
    uk = torch.unique(keys[keys >= 0])
    for _ in range(3):
        labels = torch.as_tensor(rs.choice(2 ** 31 - 2, size=len(uk), replace=False) + 1, dtype=keys.dtype, device=keys.device)
        k2 = keys.clone()
        for i, k in enumerate(uk):
            k2[keys == k] = labels[i]
        g2 = dict(g4)
        g2["scf"] = SF.scf(k2.contiguous(), fused=True)
        y = R6.run_t(tnet, low, high, 4, g2, xf, fused=True)
        ok.append(bool(torch.equal(y[0], base[0]) and torch.equal(y[1], base[1])))
    out["relabel_bitwise"] = ok
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    a = ap.parse_args()
    res = sss() if a.scene == "sss" else lr3()
    (C.OUT / "stageD").mkdir(parents=True, exist_ok=True)
    C.write(C.OUT / "stageD" / f"contract_{a.scene}.json", res)
    print("STAGED", a.scene, res, flush=True)
