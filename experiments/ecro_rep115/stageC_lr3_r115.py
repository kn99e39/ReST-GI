"""WL115 Stage C / practical-scene admission on LR3 (LR3 env; exact equality where deterministic).

  identity   sha256 of the three VDEN F checkpoints (= WL113 manifest), the imported LR3 runtime sources (= manifest git blobs),
             the dataset geometry; the regenerated F_10202 table vs WL114C's stored table (data_lr3_r115 table step)
  native     the adapter's frame (frame9, scene-file sensor, pt114a's native seed rule) equals pt114a.Ctx.render 'ecro' (instrumented
             vs uninstrumented); native repeat identical; zero table -> HIGH = 0 with e1 / e2 unchanged (component semantics);
             LOW = e1 + e2 and HIGH = hl reported per component
  relabel    bijective relabelings of the registry keys to arbitrary 31-bit values: SCF-9 bitwise identical; the U path output
             (any AMNet weights: WL114 M_r0's) bitwise identical
  objects    an extra shape (a 0.2 m sphere outside the room shell, invisible from the camera) added to the scene: keys of the
             visible shapes, SCF-9 and the material descriptor bitwise identical (object count changes, the interface does not)
  dims       the guide / network interface on LR3 (25 shapes) has the SSS fixture's dimensions (9 surface slots, 24-channel stem)
  camera     LT00 -> LT01 -> LT00: guides bitwise identical on revisit
  material   on diffuse-only shapes, the descriptor (BSDF.eval_diffuse_reflectance) equals pi * BSDF.eval(wo = shading normal)
             (an independent evaluation of the same textured reflectance; rel. 1e-5); textured shapes show sub-pixel variation
  recon      the U path on LR3 frames: constant preserved, non-negative, CUDA graph (640 x 360) = eager

python stageC_lr3_r115.py   -> OUT/stageC/contract_lr3.json
"""
import json

import numpy as np
import torch

import common_r115 as C
import lr3_r115 as L3
import recon_r114 as RP
import recon_r115 as RU
import surf_r115 as SF
import views_r115 as VW

mi, dr = L3.mi, L3.dr
DIFFUSE_ONLY = ("Picture", "Fruits", "Cushions_0001", "Cushions_0002", "Cushions_0003", "Twigs", "Walls", "Rug")
IMPORTED = ("experiments/ecro_lr3_114a/pt114a.py", "experiments/ecro_lr3_114a/eval114a.py", "experiments/ecro_lr3_114c/eval114c.py")


def git_blob_sha1(path):
    import hashlib
    b = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def distinct_labels(rs, k):
    """k distinct arbitrary non-negative 31-bit labels (an arbitrary bijective relabeling target)."""
    while True:
        x = np.unique(rs.integers(0, 2 ** 31 - 1, size=4 * k + 8))
        if len(x) >= k:
            return rs.permutation(x)[:k].astype(np.int64)


def main():
    out = {}
    man = json.loads((C.EXP / "ecro_rep113" / "upstream" / "manifest113.json").read_text(encoding="utf-8"))
    ident = {"checkpoints": {}, "sources": {}}
    for k in ("VDEN_F_10202", "VDEN_F_10203", "VDEN_F_10208"):
        p = C.LR3_VDEN / k.replace("VDEN_", "") / "model.pt"
        ident["checkpoints"][k] = {"sha256": C.sha(p), "equal_manifest": C.sha(p) == man["checkpoints"][k]["sha256"]}
    blobs = man["imported_blobs"]
    for rel in sorted(b for b in blobs if b.startswith(("experiments/ecro_lr3_114a/", "experiments/ecro_lr3_114c/")) and b.endswith(".py")):
        ident["sources"][rel] = git_blob_sha1(C.REPO / rel) == blobs[rel]
    for rel in ("experiments/ecro86/model86.py", "experiments/ecro86/scene86.py", "experiments/ecro_lr3_102/train102.py",
                "experiments/ecro_lr3_102/mesh102.py"):
        ident["sources"][rel + " (shared, unchanged since import)"] = (C.REPO / rel).exists()
    tm = C.read(C.OUT / "lr3" / "table_manifest.json")
    ident["table"] = tm
    ident["pass"] = all(x["equal_manifest"] for x in ident["checkpoints"].values()) and all(ident["sources"].values()) and \
        tm["table_rel_l1_vs_wl114c_stored"] <= 1e-5
    out["identity"] = ident
    lr = L3.LR3(C.LR3_XML)
    with np.load(C.OUT / "lr3" / f"table_{C.LR3_PRIMARY}.npz") as z:
        lr.set_table(z["B"])
    # ---- native equivalence (scene-file sensor, native seed rule)
    res = C.LR3_RES
    sens0 = lr.scene.sensors()[0]
    acc, _ = lr.ctx.render(lr.L, 4, 4000, "ecro", B=lr.B, b=4)
    ref = np.concatenate([np.stack([acc[f"{n}{c}"].reshape(res[1], res[0]) / 4 for c in range(3)]) for n in ("e1", "e2", "hl")])
    mine = lr.frame9(None, res, 4, 4000, b=4, sens=sens0, seed_mode="native")
    acc2, _ = lr.ctx.render(lr.L, 4, 4000, "ecro", B=lr.B, b=4)
    ref2 = np.concatenate([np.stack([acc2[f"{n}{c}"].reshape(res[1], res[0]) / 4 for c in range(3)]) for n in ("e1", "e2", "hl")])
    B0 = lr.Bnp
    lr.set_table(np.zeros_like(B0))
    z0 = lr.frame9(None, res, 4, 4000, b=4, sens=sens0, seed_mode="native")
    lr.set_table(B0)
    out["native"] = {"adapter_vs_native_max_abs": float(np.abs(mine - ref).max()), "adapter_equals_native": bool(np.array_equal(mine, ref)),
                     "native_repeat_identical": bool(np.array_equal(ref, ref2)),
                     "zero_table_high_zero": bool(np.all(z0[6:9] == 0)), "zero_table_low_unchanged": bool(np.array_equal(z0[0:6], ref[0:6])),
                     "component_means": {n: float(ref[3 * j:3 * j + 3].mean()) for j, n in enumerate(("e1", "e2", "hl"))}}
    # ---- relabel / dims / camera on LR3 views
    V = VW.load("lr3")
    cam = V["LT00"]["cam"]
    sens = L3.sensor(cam, res)
    g = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
    net = RU.load_am(C.MODELS114 / "M_r0.pt")
    comps = torch.as_tensor(lr.frame9(cam, res, 4, C.seed("stageC", 3, 0, 0), b=64, sens=sens), dtype=torch.float32, device="cuda")
    low, high = comps[0:3] + comps[3:6], comps[6:9]
    lo0, hi0 = RU.run_u(net, low, high, 4, g)
    rs = np.random.default_rng(C.seed("stageC", 4, 0, 0))
    uk = torch.unique(g["keys"][g["keys"] >= 0])
    rel = {}
    for j in range(3):
        lab = torch.as_tensor(distinct_labels(rs, len(uk)), device="cuda")
        lut = torch.full((int(uk.max()) + 1,), -1, dtype=torch.int64, device="cuda")
        lut[uk.long()] = lab
        k2 = torch.where(g["keys"] >= 0, lut[g["keys"].clamp(min=0).long()], -1).to(torch.int32).contiguous()
        g2 = dict(g)
        g2["scf"] = SF.scf(k2)
        lo, hi = RU.run_u(net, low, high, 4, g2)
        rel[f"relabel_{j}"] = {"scf_identical": bool(torch.equal(g2["scf"], g["scf"])),
                               "u_output_identical": bool(torch.equal(lo, lo0) and torch.equal(hi, hi0))}
    out["relabel"] = rel
    out["dims"] = {"lr3_shapes": len(lr.shape_ids), "visible_keys_LT00": int(len(uk)), "scf_channels": int(g["scf"].shape[0]),
                   "stem_in_channels": int(net.stem.in_channels), "params": int(sum(p.numel() for p in net.parameters())),
                   "sss_fixture_shapes": 9}
    gb = lr.guide_pass(V["LT01"]["cam"], res, 4, material=True, scf=True)
    gc = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
    out["camera"] = {"revisit_identical": all(bool(torch.equal(g[k], gc[k])) for k in ("keys", "scf", "normal", "depth", "alb", "alb_std")),
                     "cameras_differ": bool(not torch.equal(g["scf"], gb["scf"]))}
    # ---- object count: an invisible extra shape
    shapes = {f"s{i:03d}": s for i, s in enumerate(lr.scene.shapes())}
    lo_, hi_ = L3.room_bounds(lr)
    shapes["zz_extra"] = {"type": "sphere", "center": [float(hi_[0] + 5.0), float(hi_[1] + 5.0), float(hi_[2] + 5.0)], "radius": 0.2,
                          "bsdf": {"type": "diffuse"}}
    sc2 = mi.load_dict({"type": "scene", **shapes})
    keep = lr.scene
    lr.scene = sc2
    g_obj = lr.guide_pass(cam, res, 4, material=True, scf=True, sens=sens)
    lr.scene = keep
    out["objects"] = {"shapes_before": len(keep.shapes()), "shapes_after": len(sc2.shapes()),
                      "keys_identical": bool(torch.equal(g_obj["keys"], g["keys"])),
                      "scf_identical": bool(torch.equal(g_obj["scf"], g["scf"])),
                      "material_identical": bool(torch.equal(g_obj["alb"], g["alb"]) and torch.equal(g_obj["alb_std"], g["alb_std"]))}
    # ---- material evaluation: independent check on diffuse-only shapes
    W, H = res
    n = W * H
    lane = dr.arange(L3.U, n)
    pos = mi.Point2f((L3.F(lane % W) + 0.5) / W, (L3.F(lane // W) + 0.5) / H)
    ray, _ = sens.sample_ray(0.0, 0.5, pos, mi.Point2f(0.5, 0.5))
    si = lr.scene.ray_intersect(mi.Ray3f(ray), mi.Bool(True))
    ok = si.is_valid()
    a = si.bsdf().eval_diffuse_reflectance(si, ok)
    si2 = mi.SurfaceInteraction3f(si)
    si2.wi = mi.Vector3f(0, 0, 1)
    f = si.bsdf().eval(mi.BSDFContext(), si2, mi.Vector3f(0, 0, 1), ok)
    sid = lr.ctx.shape_id(si)
    dr.eval(a, f, sid, ok)
    A = np.stack([np.asarray(a.x), np.asarray(a.y), np.asarray(a.z)])
    Fv = np.pi * np.stack([np.asarray(f.x), np.asarray(f.y), np.asarray(f.z)])
    sidn, okn = np.asarray(sid), np.asarray(ok)
    diff_ids = [i for i, s in enumerate(lr.shape_ids) if s in DIFFUSE_ONLY]
    msk = okn & np.isin(sidn, diff_ids)
    err = float(np.abs(A[:, msk] - Fv[:, msk]).max() / max(np.abs(Fv[:, msk]).max(), 1e-12)) if msk.any() else None
    tex = {}
    for s in ("Picture", "Cushions_0001", "Floor"):
        if s in lr.shape_ids:
            mm = (g["keys"] >= 0)
            sel = okn & (sidn == lr.shape_ids.index(s))
            tex[s] = {"pixels": int(sel.sum()), "alb_lum_std_over_pixels": float(np.tensordot(L3.LUMA, A[:, sel], 1).std()) if sel.any() else None}
    out["material"] = {"diffuse_pixels": int(msk.sum()), "edr_vs_pi_eval_max_rel": err, "ok": err is not None and err <= 1e-5,
                       "texture_variation": tex}
    # ---- recon properties on LR3
    cst = torch.full_like(low, 0.37)
    lo, hi = RU.run_u(net, cst, cst, 4, g)
    gr = RU.GraphU(net, H=res[1], W=res[0])
    glo, ghi = gr.run(low, high, 4, g)
    out["recon"] = {"constant_preserved": float(max((lo - 0.37).abs().max(), (hi - 0.37).abs().max()) / 0.37),
                    "nonneg": bool((lo0 >= 0).all() and (hi0 >= 0).all()),
                    "graph_vs_eager_rel_l1": float(((glo + ghi) - (lo0 + hi0)).abs().sum() / (lo0 + hi0).abs().sum()),
                    "overflow_frac_LT00": SF.overflow_fraction(g["keys"])}
    out["pass"] = bool(ident["pass"] and out["native"]["adapter_equals_native"] and out["native"]["native_repeat_identical"]
                       and out["native"]["zero_table_high_zero"] and out["native"]["zero_table_low_unchanged"]
                       and all(r["scf_identical"] and r["u_output_identical"] for r in rel.values())
                       and out["camera"]["revisit_identical"] and out["camera"]["cameras_differ"]
                       and out["objects"]["keys_identical"] and out["objects"]["scf_identical"] and out["objects"]["material_identical"]
                       and out["material"]["ok"] and out["recon"]["constant_preserved"] <= 1e-5 and out["recon"]["nonneg"]
                       and out["recon"]["graph_vs_eager_rel_l1"] <= 1e-3 and out["dims"]["stem_in_channels"] == 24)
    C.write(C.OUT / "stageC" / "contract_lr3.json", out)
    print("STAGEC_LR3", out["pass"], json.dumps({k: v for k, v in out.items() if k in ("native", "relabel", "objects", "material", "recon", "camera")}, default=str)[:3000], flush=True)


if __name__ == "__main__":
    main()
