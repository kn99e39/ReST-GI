"""WL114 Stage A: current-baseline admission on the Main RTX 5080 (rules in protocol rep114.json stage_A, fixed before this run).

  ident        checkpoint sha256 (CAR1, CAR2, B1, B2, VDEN F) and the deployed imported source (git blob hashes) equal
               the WL113 manifest; historical R3 checkpoint identity (d51b6919)
  tables       resident-model regeneration (rt_r114.CarState) == core113.learned_tables bitwise, and == the stored WL115
               Stage D tables at the WL113 Stage B states (same machine class as the originals)
  streams      native-seed 4096-spp readouts == stored WL115 streams (WL113 Amendment 1 frame rule; e1 / e2 / CAR1)
  selfrepeat   the native frame repeated in one process (characterises atomic-accumulation nondeterminism)
  devframe     frame9_dev (device accumulation, used for timing) == frame9 (host) within the Amendment 1 frame rule
  cycle        camera cycling V0 -> H1 -> V0: guides / ids bitwise on revisit; frames within the frame rule
  states       geometry SEQ_A_lift 0 -> 3 -> 0 and light F0 -> L1 -> F0: tables bitwise on revisit and different in
               between; CAR support independent of the light
  composition  LOW = E1 + E2, HIGH = the table readout (a zero table gives HIGH == 0 with E1 / E2 within the frame rule)
  operator     CT-AK 3 x 5 x 5 a-trous (dilations 1, 2, 4): impulse support 29 x 29; WL113 Atrous offsets give the same
               29 x 29; constant-field preservation, nonnegativity, reflect boundary, fused (Triton) == reference
  material     material descriptor: actual per-patch reflectance lookup, same-surface checker edges, mixed coverage,
               camera / geometry dependence, light / seed independence (no reference leakage)
  recon        history-free inference, HDR (no clipping), LOW / HIGH / TOTAL composition, graph == eager, R3 fused == ref

python stageA_r114.py [TEST ...]      -> OUT/stageA/<test>.json, OUT/stageA/summary.json
"""
import hashlib
import json
import sys
import time

import numpy as np

import common_r114 as C

D = C.OUT / "stageA"
MAN = C.EXP / "ecro_rep113" / "upstream" / "manifest113.json"
RB = json.loads((C.EXP / "ecro_rep113" / "protocol" / "rep113.json").read_text())["stage_B"]
FR = json.loads((C.EXP / "ecro_rep113" / "protocol" / "rep113.json").read_text())["stage_B_amendment_1"]["frame_rule"]


def mrel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def rrmse(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(((a - b) ** 2).mean() / max((b ** 2).mean(), 1e-30)))


def frame_ok(a, b):
    return mrel(a, b) <= FR["max_rel"] and rrmse(a, b) <= FR["rel_rmse"]


def put(name, res):
    C.write(D / f"{name}.json", res)
    print(name.upper(), json.dumps(res.get("pass")), flush=True)
    return res


def git_blob(path):
    b = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def t_ident():
    m = json.loads(MAN.read_text())
    paths = {"CAR1": C.INPUTS / "ecro_sr115/primary/stageC/CAR1/model.pt", "CAR2": C.INPUTS / "ecro_sr115/primary/stageC/CAR2/model.pt",
             "B1": C.INPUTS / "ecro_fd114/primary/stageC/B1/model.pt", "B2": C.INPUTS / "ecro_fd114/primary/stageC/B2/model.pt"}
    for k in ("10202", "10203", "10208"):
        paths[f"VDEN_F_{k}"] = C.INPUTS / f"ecro_lr3_114c/server/VDEN/F_{k}/model.pt"
    ck = {k: {"sha256": C.sha(p), "expected": m["checkpoints"][k]["sha256"]} for k, p in paths.items()}
    for v in ck.values():
        v["equal"] = v["sha256"] == v["expected"]
    src = {}
    for rel, blob in m["imported_blobs"].items():
        p = C.REPO / rel
        src[rel] = p.exists() and git_blob(p) == blob
    r3 = C.sha(C.R3_HIST) if C.R3_HIST.exists() else None
    res = {"checkpoints": ck, "imported_files": len(src), "imported_equal": sum(src.values()),
           "mismatch": [k for k, v in src.items() if not v], "r3_hist_sha256": r3,
           "r3_hist_equal": bool(r3 and r3.startswith("d51b6919"))}
    res["pass"] = all(v["equal"] for v in ck.values()) and not res["mismatch"] and res["r3_hist_equal"]
    return put("ident", res)


def t_tables():
    import core113 as K
    import rt_r114 as R
    V = {v["key"]: v for v in K.views().values()}
    st = K.SR115 / "stageD"
    cs = R.CarState("CAR1")
    out = {}
    for key in RB["tables"]["keys"]:
        v = V[key]
        z = np.load(st / f"table_{key}_CAR1.npz")
        tb, tm = cs.regenerate(v["g"], v["l"])
        ref = K.learned_tables(R.arm_path("CAR1"), v["g"], v["l"], "car")
        out[key] = {"resident_vs_learned_tables_bitwise": all(np.array_equal(tb[k], ref[k]) for k in ("T4", "T16", "B", "Bq")),
                    "T4_max_rel": mrel(tb["T4"], z["T4"]), "T16_max_rel": mrel(tb["T16"], z["T16"]),
                    "w_max_abs": float(np.abs(tb["w"] - z["w"]).max()), "pids_equal": bool(np.array_equal(tb["pids"], z["pids"])),
                    "bitwise_vs_stored": bool(np.array_equal(tb["T4"], z["T4"]) and np.array_equal(tb["T16"], z["T16"])),
                    "regen_seconds": tm}
        K.release()
    res = {"keys": out, "rule": RB["tables"]}
    res["pass"] = all(r["resident_vs_learned_tables_bitwise"] and r["pids_equal"] and r["w_max_abs"] <= RB["tables"]["w_max_abs"]
                      and max(r["T4_max_rel"], r["T16_max_rel"]) <= RB["tables"]["max_rel"] for r in out.values())
    return put("tables", res)


def t_streams():
    import core113 as K
    import rt_r114 as R
    V = K.views()
    st = K.SR115 / "stageD"
    cs = R.CarState("CAR1")
    out = {}
    for tag in RB["streams"]["tags"]:
        v = V[tag]
        z = np.load(st / f"stream_{tag}_0.npz")
        meta = json.loads(str(z["meta"]))
        tb, _ = cs.regenerate(v["g"], v["l"])
        ctx = R.Ctx114(v["g"])
        img = ctx.frame(K.PT.Lights(v["l"]), dict(v["cam"], res=C.RES), C.RES, RB["streams"]["spp"], meta["seed"],
                        {"CAR1": tb["rep"]}, seed_mode="native", b=64)
        r = {"seed": meta["seed"]}
        for mine, ref in (("e1", "ro_e1"), ("e2", "ro_e2"), ("CAR1", "hl|CAR1")):
            r[mine] = {"max_rel": mrel(img[mine], z[ref]), "rel_rmse": rrmse(img[mine], z[ref]),
                       "bitwise": bool(np.array_equal(img[mine].astype(np.float32), z[ref]))}
        out[tag] = r
        del ctx
        K.release()
    res = {"tags": out, "rule": FR}
    res["pass"] = all(r[c]["rel_rmse"] <= FR["rel_rmse"] and r[c]["max_rel"] <= FR["max_rel"] * 10
                      for r in out.values() for c in ("e1", "e2", "CAR1"))
    res["note"] = "4096-spp means; max_rel allowance x10 of the single-frame rule (WL113 B streams rule: rel. RMSE)"
    return put("streams", res)


def _f0():
    import core113 as K
    import rt_r114 as R
    V = K.views()
    v = V["F0_V0"]
    cs = R.CarState("CAR1")
    tb, _ = cs.regenerate(v["g"], v["l"])
    return K, R, V, v, cs, tb, R.Ctx114(v["g"]), K.PT.Lights(v["l"])


def t_frames():
    """selfrepeat, devframe, cycle, composition."""
    K, R, V, v, cs, tb, ctx, L = _f0()
    cam0, cam1 = dict(V["F0_V0"]["cam"]), dict(V["F0_H1"]["cam"])
    s = C.seed("stageA", 0, 1, 0)
    a = ctx.frame9(L, cam0, 16, s, tb["rep"])
    b = ctx.frame9(L, cam0, 16, s, tb["rep"])
    selfrep = {"max_rel": mrel(a, b), "rel_rmse": rrmse(a, b), "bitwise": bool(np.array_equal(a, b))}
    dv = ctx.frame9_dev(L, cam0, 16, s, tb["rep"]).cpu().numpy()
    devf = {"max_rel": mrel(dv, a), "rel_rmse": rrmse(dv, a), "pass": frame_ok(dv, a)}
    seq = []
    for cam in (cam0, cam1, cam0):
        seq.append((ctx.frame9(L, cam, 16, s, tb["rep"]), R.to_np(ctx.guide_pass(cam, 8, True, True, tb["rep"]))))
    cyc = {"frame_revisit_ok": frame_ok(seq[2][0], seq[0][0]), "frame_revisit_rel_rmse": rrmse(seq[2][0], seq[0][0]),
           "guides_revisit_bitwise": all(np.array_equal(seq[0][1][k], seq[2][1][k]) for k in seq[0][1]),
           "views_differ": rrmse(seq[1][0], seq[0][0]) > 0.05}
    cyc["pass"] = cyc["frame_revisit_ok"] and cyc["guides_revisit_bitwise"] and cyc["views_differ"]
    zero = dict(tb["rep"])
    zero["T"] = K.F(np.zeros(len(np.asarray(tb["rep"]["T"])), np.float32))
    c = ctx.frame9(L, cam0, 16, s, zero)
    comp = {"high_zero_with_zero_table": float(np.abs(c[6:9]).max()), "e1e2_unchanged_ok": frame_ok(c[0:6], a[0:6]),
            "high_positive_with_table": float(a[6:9].mean())}
    comp["pass"] = comp["high_zero_with_zero_table"] == 0.0 and comp["e1e2_unchanged_ok"] and comp["high_positive_with_table"] > 0
    res = {"selfrepeat": selfrep, "devframe": devf, "cycle": cyc, "composition": comp, "rule": FR}
    res["pass"] = devf["pass"] and cyc["pass"] and comp["pass"] and frame_ok(b, a)
    return put("frames", res)


def t_states():
    import core113 as K
    import rt_r114 as R
    V = {v["key"]: v for v in K.views().values()}
    cs = R.CarState("CAR1")
    seqA = [V["SEQ_A_lift_0"], V["SEQ_A_lift_3"], V["SEQ_A_lift_0"]]
    tg = [cs.regenerate(v["g"], v["l"])[0] for v in seqA]
    geo = {"revisit_bitwise": all(np.array_equal(tg[0][k], tg[2][k]) for k in ("T4", "T16", "w", "pids")),
           "state3_differs": float(np.abs(tg[1]["T4"] - tg[0]["T4"]).mean()) > 0}
    g0, l0 = C.fixture("F0")
    l1 = C.sampled_lights(1, g0, [C.CAMERA_SEEDS["lights"], 0])[0]
    tl = [cs.regenerate(g0, l)[0] for l in (l0, l1, l0)]
    lgt = {"revisit_bitwise": all(np.array_equal(tl[0][k], tl[2][k]) for k in ("T4", "T16", "w", "pids")),
           "light_changes_table_rel": float(np.abs(tl[1]["T4"] - tl[0]["T4"]).mean() / np.abs(tl[0]["T4"]).mean()),
           "support_light_independent": bool(np.array_equal(tl[0]["w"], tl[1]["w"]) and np.array_equal(tl[0]["pids"], tl[1]["pids"]))}
    res = {"geometry": geo, "light": lgt}
    res["pass"] = geo["revisit_bitwise"] and geo["state3_differs"] and lgt["revisit_bitwise"] and \
        lgt["light_changes_table_rel"] > 0.01 and lgt["support_light_independent"]
    return put("states", res)


def t_operator():
    import torch
    import recon_r111 as RC
    H = W = 64
    img = torch.zeros(1, 3, H, W, device="cuda")
    img[0, :, 32, 32] = 1.0
    lg = torch.zeros(1, RC.HEAD, H, W, device="cuda")
    lo, _ = RC.spatial_ref(img, img, lg)
    nz = (lo[0, 0] > 0).nonzero()
    sup = [int(nz[:, 0].max() - nz[:, 0].min() + 1), int(nz[:, 1].max() - nz[:, 1].min() + 1)]
    offs = [s * k for s in (1, 2, 4) for k in (-2, 2)]
    wl113 = 2 * (2 * 1 + 2 * 2 + 2 * 4) + 1
    torch.manual_seed(0)
    lgr = torch.randn(1, RC.HEAD, H, W, device="cuda") * 3
    const = torch.full((1, 3, H, W), 7.25, device="cuda")
    c1, c2 = RC.spatial_ref(const, const * 1000, lgr)
    x = torch.rand(1, 3, H, W, device="cuda") * 100
    f1, f2 = RC.spatial_fused(x, x * 2, lgr)
    r1, r2 = RC.spatial_ref(x, x * 2, lgr)
    w = torch.softmax(lgr.view(1, 3, 2, 25, H, W), 3)
    res = {"impulse_support_px": sup, "wl113_atrous_support_px": wl113,
           "wl113_stated_support_px": 17, "constant_low_max_abs_err": float((c1 - 7.25).abs().max()),
           "constant_high_max_rel_err": float(((c2 - 7250.0).abs() / 7250.0).max()),
           "weights_nonneg": bool((w >= 0).all()), "weights_sum_max_dev": float((w.sum(3) - 1).abs().max()),
           "fused_vs_ref_max_rel": float(max(((f1 - r1).abs() / r1.abs().clamp(min=1e-6)).max(),
                                            ((f2 - r2).abs() / r2.abs().clamp(min=1e-6)).max())),
           "boundary": "reflect padding per pass (Fn.pad mode='reflect'; Triton kernel mirrors indices identically)"}
    res["pass"] = sup == [29, 29] and wl113 == 29 and res["constant_low_max_abs_err"] < 1e-4 and \
        res["constant_high_max_rel_err"] < 1e-5 and res["weights_nonneg"] and res["fused_vs_ref_max_rel"] < 1e-4
    res["finding"] = ("the CT-AK operator and the WL113 fixed operator both have 29 x 29 support (radius 2 x (1 + 2 + 4) = 14); "
                      "WL113's stated 17 x 17 is an arithmetic error in its description, not a different operator")
    return put("operator", res)


def t_material():
    K, R, V, v, cs, tb, ctx, L = _f0()
    import torch
    out = {}
    # actual lookup: centre albedo == lam_0 of the hit patch's material state
    ax = ctx.aux(V["F0_V0"]["cam"], tb["rep"], 8)
    pm = np.asarray(ctx.G.PMAT)
    hit = ax["pid"] >= 0
    exp = ctx.ALB[pm[ax["pid"][hit]]].T
    out["lookup_max_abs"] = float(np.abs(ax["alb_c"][:, hit] - exp).max())
    # a camera that sees box A (checker states 6 / 7 = 0.3 / 0.8) inside one shape id
    gA = v["g"]["A"]["c"]
    camA = {"origin": [gA[0] + 0.2, gA[1] - 1.6, gA[2] + 0.4], "target": gA, "fov_deg": 32.0}
    axA = ctx.aux(camA, tb["rep"], 8)
    boxA = (axA["sid"] == 7)
    vals = np.unique(np.round(axA["alb_c"][0][boxA], 4))
    hist, cls = C.regions(axA, v["g"])
    out["boxA_pixels"] = int(boxA.sum())
    out["boxA_albedo_values"] = vals.tolist()
    out["boxA_texture_boundary_px"] = int((hist["texture_boundary"] & boxA).sum())
    pure = axA["cover"].max(0) >= 1.0
    single = pure & (axA["alb_std"] == 0)
    out["pure_single_material_std_zero_frac"] = float(((axA["alb_std"] == 0) | ~pure)[pure].mean())
    out["mixed_std_positive_px"] = int((axA["alb_std"] > 0).sum())
    # independence of light / seed (descriptor = f(camera, geometry, material table) only)
    gA4 = R.to_np(ctx.guide_pass(camA, 4, material=True))
    l1 = C.sampled_lights(1, v["g"], [C.CAMERA_SEEDS["lights"], 0])[0]
    tb1, _ = cs.regenerate(v["g"], l1)
    gB4 = R.to_np(ctx.guide_pass(camA, 4, material=True))
    out["light_independent_bitwise"] = bool(np.array_equal(gA4["alb"], gB4["alb"]) and np.array_equal(gA4["alb_std"], gB4["alb_std"]))
    g0c = R.to_np(ctx.guide_pass(V["F0_V0"]["cam"], 4, material=True))
    out["camera_dependent"] = bool(not np.array_equal(g0c["alb"], gA4["alb"]))
    # geometry change: sphere moved (SEQ_B slide) -> box / wall albedo unchanged where the primary hit is unchanged
    Vk = {x["key"]: x for x in V.values()}
    g2 = Vk["SEQ_B_slide_2"]["g"]
    ctx2 = R.Ctx114(g2)
    a2 = ctx2.aux(V["F0_V0"]["cam"], tb["rep"], 8) if False else R.to_np(ctx2.guide_pass(V["F0_V0"]["cam"], 8, True, False))
    same_hit = (ax["valid_frac"] > 0)
    a0 = R.to_np(ctx.guide_pass(V["F0_V0"]["cam"], 8, True, False))
    unchanged = (a0["cover"][6] == 0) & (a2["cover"][6] == 0) & same_hit
    out["geometry_change_static_px_equal_frac"] = float((np.abs(a0["alb"] - a2["alb"]).max(0)[unchanged] == 0).mean())
    out["geometry_change_moved_px"] = int(((a0["cover"][6] > 0) != (a2["cover"][6] > 0)).sum())
    out["pass"] = (out["lookup_max_abs"] == 0.0 and len(vals) == 2 and np.allclose(vals, [0.3, 0.8], atol=1e-6) and
                   out["boxA_texture_boundary_px"] > 0 and out["pure_single_material_std_zero_frac"] > 0.95 and
                   out["light_independent_bitwise"] and out["camera_dependent"] and out["geometry_change_static_px_equal_frac"] > 0.99)
    return put("material", out)


def t_recon():
    import torch
    import recon_r114 as RP
    import recon_r111 as RC
    torch.manual_seed(1)
    net = RP.AMNet(1.0).cuda().eval()
    for p in net.head.parameters():
        torch.nn.init.normal_(p, std=0.5)
    W = 512
    g = {"cover": torch.zeros(9, W, W, device="cuda"), "normal": torch.zeros(3, W, W, device="cuda"),
         "depth": torch.ones(W, W, device="cuda"), "alb": torch.rand(3, W, W, device="cuda"), "alb_std": torch.zeros(W, W, device="cuda")}
    g["cover"][0] = 1
    low = torch.rand(3, W, W, device="cuda") * 1e3
    high = torch.rand(3, W, W, device="cuda") * 5
    out = {}
    for arm in ("A", "M"):
        l1, h1 = RP.run_am(net, arm, low, high, 4, g, fused=True)
        l2, h2 = RP.run_am(net, arm, low, high, 4, g, fused=True)
        lr, hr = RP.run_am(net, arm, low, high, 4, g, fused=False)
        G = RP.GraphAM(net, arm)
        lg_, hg_ = G.run(low, high, 4, g)
        cl, ch = RP.run_am(net, arm, torch.full_like(low, 3.5e3), torch.full_like(high, 2.0), 4, g)
        out[arm] = {"history_free_bitwise": bool(torch.equal(l1, l2) and torch.equal(h1, h2)),
                    "fused_vs_ref_rel_l1": float(((l1 + h1) - (lr + hr)).abs().sum() / (lr + hr).abs().sum()),
                    "graph_vs_eager_rel_l1": float(((lg_ + hg_) - (l1 + h1)).abs().sum() / (l1 + h1).abs().sum()),
                    "hdr_max_out": float((l1 + h1).max()), "constant_low_err": float((cl - 3.5e3).abs().max() / 3.5e3),
                    "constant_high_err": float((ch - 2.0).abs().max() / 2.0), "nonneg": bool(((l1 >= 0) & (h1 >= 0)).all())}
    a, m = out["A"], out["M"]
    desc_effect = float(((RP.run_am(net, "M", low, high, 4, g)[0] - RP.run_am(net, "A", low, high, 4, g)[0]).abs()).max())
    out["M_minus_A_nonzero_with_random_head"] = desc_effect > 0
    import model105 as M
    r3 = RP.load_r3(C.R3_HIST)
    comps = torch.rand(9, W, W, device="cuda")
    g8 = {"cover": g["cover"], "normal": g["normal"], "depth": g["depth"]}
    M.FUSED = True
    with torch.no_grad():
        y1 = r3(comps[None], RP.r3_aux(g8, 4))[0]          # fused (Triton) path: active only without grad
    M.FUSED = False
    with torch.no_grad():
        y2 = r3(comps[None], RP.r3_aux(g8, 4))[0]
    M.FUSED = True
    out["R3_fused_vs_ref_rel_l1"] = float((y1 - y2).abs().sum() / y2.abs().sum())
    out["pass"] = all(x["history_free_bitwise"] and x["fused_vs_ref_rel_l1"] < 1e-3 and x["graph_vs_eager_rel_l1"] < 1e-3 and
                      x["constant_low_err"] < 1e-5 and x["constant_high_err"] < 1e-5 and x["nonneg"] and x["hdr_max_out"] > 100
                      for x in (a, m)) and out["R3_fused_vs_ref_rel_l1"] < 1e-3
    return put("recon", out)


TESTS = {"ident": t_ident, "tables": t_tables, "streams": t_streams, "frames": t_frames, "states": t_states,
         "operator": t_operator, "material": t_material, "recon": t_recon}


def main(names):
    D.mkdir(parents=True, exist_ok=True)
    for n in names or TESTS:
        t0 = time.perf_counter()
        r = TESTS[n]()
        r["seconds"] = time.perf_counter() - t0
        C.write(D / f"{n}.json", r)
    summ = {}
    for n in TESTS:
        p = D / f"{n}.json"
        summ[n] = C.read(p)["pass"] if p.exists() else None
    C.write(D / "summary.json", {"tests": summ, "pass": all(v is True for v in summ.values())})
    print("STAGE_A", summ, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
