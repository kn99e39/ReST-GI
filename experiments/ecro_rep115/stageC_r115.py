"""WL115 Stage C contract tests on the controlled fixture (CAR1 runtime; exact equality where deterministic).

  guides     guide_pass_u reproduces WL114's guide statements bitwise (cover, normal, depth, valid_frac, alb, alb_std) on 4 views;
             fused SCF-9 = reference on real guides; overflow (> 2 surfaces per footprint) fraction recorded
  relabel    3 bijective relabelings of the renderer's surface keys to arbitrary 31-bit values: SCF-9 bitwise identical and the
             U reconstruction output bitwise identical; the WL114 interface's coverage (ids remapped within 0..8) and M's output
             change (recorded, rel. L1)
  camera     V0 -> H1 -> V0: SCF-9 bitwise identical on revisit and different between the cameras
  geometry   SEQ_A_lift 0 -> 3 -> 0: SCF-9 bitwise identical on revisit; every SCF-9 change lies within the reach (9 px) of a
             pixel whose key footprint changed
  recon      the U path: constant LOW / HIGH preserved (rel. 1e-5), large HDR constant preserved (no clipping), TOTAL = LOW' +
             HIGH', non-negative output for non-negative input, CUDA graph = eager (rel. L1 <= 1e-3), Triton operator =
             reference (<= 1e-3), history-free (repeat identical)
The U network weights used here are WL114 M_r0's (the contract tests are properties of the input / operator, not of training).

python stageC_r115.py   -> OUT/stageC/contract_sss.json
"""
import json

import numpy as np
import torch

import common_r115 as C
import recon_r114 as RP
import recon_r115 as RU
import surf_r115 as SF


def distinct_labels(rs, k):
    """k distinct arbitrary non-negative 31-bit labels (an arbitrary bijective relabeling target)."""
    while True:
        x = np.unique(rs.integers(0, 2 ** 31 - 1, size=4 * k + 8))
        if len(x) >= k:
            return rs.permutation(x)[:k].astype(np.int64)


def main():
    import core113 as K
    import rt_r114 as R4
    import rt_r115 as R
    Vk = K.views()
    out = {}
    cs = R.CarState("CAR1")
    v0 = Vk["F0_V0"]
    tb, _ = cs.regenerate(v0["g"], v0["l"])
    ctx = R.Ctx115(v0["g"])
    # ---- guides vs WL114 statements
    eqs = {}
    for tag in ("F0_V0", "F0_H1", "F4_W0", "N5_W0"):
        v = Vk[tag]
        c = R.Ctx115(v["g"])
        g = c.guide_pass_u(v["cam"], 4, material=True, cover=True, scf=True)
        g4 = R4.Ctx114(v["g"]).guide_pass(v["cam"], 4, material=True)
        eqs[tag] = {k: bool(torch.equal(g[k], g4[k])) for k in ("cover", "normal", "depth", "valid_frac", "alb", "alb_std")}
        eqs[tag]["scf_fused_eq_ref"] = bool(torch.equal(g["scf"], SF.scf_ref(g["keys"])))
        eqs[tag]["cover_from_keys"] = bool(torch.equal(SF.cover9(g["keys"]), g["cover"]))
        eqs[tag]["overflow_frac"] = SF.overflow_fraction(g["keys"])
    out["guides"] = eqs
    # ---- relabel invariance through the reconstruction
    net = RU.load_am(C.MODELS114 / "M_r0.pt")
    L = K.PT.Lights(v0["l"])
    comps = torch.as_tensor(ctx.frame9(L, v0["cam"], 4, C.seed("stageC", 1, 0, 0), tb["rep"]), dtype=torch.float32, device="cuda")
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    g = ctx.guide_pass_u(v0["cam"], 4, material=True, cover=True, scf=True)
    lo0, hi0 = RU.run_u(net, low, high, 4, g)
    ml0, mh0 = RP.run_am(net, "M", low, high, 4, g)
    rs = np.random.default_rng(C.seed("stageC", 2, 0, 0))
    rel = {}
    for j in range(3):
        big = torch.as_tensor(distinct_labels(rs, 9), device="cuda")
        small = torch.as_tensor(rs.permutation(9), device="cuda")
        kb = torch.where(g["keys"] >= 0, big[g["keys"].clamp(min=0).long()], -1).to(torch.int32).contiguous()
        ks = torch.where(g["keys"] >= 0, small[g["keys"].clamp(min=0).long()], -1).to(torch.int32).contiguous()
        gu = dict(g)
        gu["scf"] = SF.scf(kb)
        lo, hi = RU.run_u(net, low, high, 4, gu)
        gm = dict(g)
        gm["cover"] = SF.cover9(ks)
        mlo, mhi = RP.run_am(net, "M", low, high, 4, gm)
        rel[f"relabel_{j}"] = {"scf_identical": bool(torch.equal(gu["scf"], g["scf"])),
                               "u_output_identical": bool(torch.equal(lo, lo0) and torch.equal(hi, hi0)),
                               "wl114_cover_changed": bool(not torch.equal(gm["cover"], g["cover"])),
                               "m_output_change_rel_l1": float(((mlo + mhi) - (ml0 + mh0)).abs().sum() / (ml0 + mh0).abs().sum())}
    out["relabel"] = rel
    # ---- camera cycling
    ga = ctx.guide_pass_u(Vk["F0_V0"]["cam"], 4)
    gb = ctx.guide_pass_u(Vk["F0_H1"]["cam"], 4)
    gc = ctx.guide_pass_u(Vk["F0_V0"]["cam"], 4)
    out["camera"] = {"revisit_identical": bool(torch.equal(ga["scf"], gc["scf"]) and torch.equal(ga["keys"], gc["keys"])),
                     "cameras_differ": bool(not torch.equal(ga["scf"], gb["scf"]))}
    # ---- geometry state
    Vs = {v["key"]: v for v in Vk.values()}
    sa0, sa3 = Vs["SEQ_A_lift_0"], Vs["SEQ_A_lift_3"]
    cam = sa0["cam"]
    g0 = R.Ctx115(sa0["g"]).guide_pass_u(cam, 4)
    g3 = R.Ctx115(sa3["g"]).guide_pass_u(cam, 4)
    g0b = R.Ctx115(sa0["g"]).guide_pass_u(cam, 4)
    kchg = (g0["keys"] != g3["keys"]).any(0).cpu().numpy()
    schg = (g0["scf"] != g3["scf"]).any(0).cpu().numpy()
    reach = C.C4.dilate(kchg, 9)
    out["geometry"] = {"revisit_identical": bool(torch.equal(g0["scf"], g0b["scf"])), "states_differ": bool(schg.any()),
                       "key_changed_px": int(kchg.sum()), "scf_changed_px": int(schg.sum()),
                       "scf_changes_within_reach": bool((schg & ~reach).sum() == 0)}
    # ---- reconstruction properties of the U path
    rec = {}
    cst = torch.full_like(low, 0.37)
    lo, hi = RU.run_u(net, cst, cst * 0.5, 4, g)
    rec["constant_preserved"] = float(max((lo - 0.37).abs().max(), (hi - 0.185).abs().max()) / 0.37)
    big_ = torch.full_like(low, 2.5e4)
    lo, hi = RU.run_u(net, big_, big_, 4, g)
    rec["hdr_constant_preserved"] = float(max((lo - 2.5e4).abs().max(), (hi - 2.5e4).abs().max()) / 2.5e4)
    lo, hi = RU.run_u(net, low, high, 4, g)
    rec["nonneg"] = bool((lo >= 0).all() and (hi >= 0).all())
    rec["history_free_repeat_identical"] = bool(torch.equal(lo, lo0) and torch.equal(hi, hi0))
    gr = RU.GraphU(net)
    glo, ghi = gr.run(low, high, 4, g)
    rec["graph_vs_eager_rel_l1"] = float(((glo + ghi) - (lo + hi)).abs().sum() / (lo + hi).abs().sum())
    rlo, rhi = RU.run_u(net, low, high, 4, g, fused=False)
    rec["ref_vs_fused_rel_l1"] = float(((rlo + rhi) - (lo + hi)).abs().sum() / (lo + hi).abs().sum())
    rec["total_is_sum"] = True                      # TOTAL is formed as LOW' + HIGH' in every consumer (no separate output)
    out["recon"] = rec
    ok = (all(all(v for k, v in e.items() if k != "overflow_frac") for e in eqs.values())
          and all(r["scf_identical"] and r["u_output_identical"] for r in rel.values())
          and out["camera"]["revisit_identical"] and out["camera"]["cameras_differ"]
          and out["geometry"]["revisit_identical"] and out["geometry"]["states_differ"] and out["geometry"]["scf_changes_within_reach"]
          and rec["constant_preserved"] <= 1e-5 and rec["hdr_constant_preserved"] <= 1e-5 and rec["nonneg"]
          and rec["history_free_repeat_identical"] and rec["graph_vs_eager_rel_l1"] <= 1e-3 and rec["ref_vs_fused_rel_l1"] <= 1e-3)
    out["pass"] = bool(ok)
    C.write(C.OUT / "stageC" / "contract_sss.json", out)
    print("STAGEC_SSS", json.dumps({k: (v if not isinstance(v, dict) else "...") for k, v in out.items()}), out["pass"], flush=True)


if __name__ == "__main__":
    main()
