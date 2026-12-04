"""WL117 Amendment QC, Task A: same-environment native-vs-imported regression dump (protocol/rep117_amendment_qc.json).

STANDALONE: it imports ONLY the runtime of the repository root given by --root (its experiments/ecro_rt117 and the modules that runtime
imports from the same root); run it from a directory that holds no runtime module (the job copies it to C:/Projects/rep117a/tools).
  --scene lr3   the statements of Main's ecro_rt117/test117_lr3.py (T1-T8) with their arrays saved
  --scene sss   rt117_rep CAR1 on fixture F0 (bench117_rep statements): relation, source, B1 / B3 outputs and tables, frozen frames
Also saved: loaded-module provenance under --root (sha256 of LF-normalized bytes), versions, Mitsuba / Dr.Jit build file hashes, input
artifact hashes (checkpoints, geometry, scene XML, WL114C stored references), PCG probes.
python upcmp_qc.py --root ROOT --scene lr3|sss --out OUT.npz [--ref-eval DIR] [--tag VDEN_F_10202]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def provenance(root):
    out, rr = {}, str(Path(root).resolve()).lower()
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        if str(p).lower().startswith(rr) and p.suffix == ".py":
            out[name] = {"rel": str(p.relative_to(Path(root).resolve())).replace("\\", "/"),
                         "sha256_lf": hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    return out


def build_hashes(mod):
    d = Path(mod.__file__).resolve().parent
    return {str(p.relative_to(d)).replace("\\", "/"): sha_file(p) for p in sorted(d.rglob("*"))
            if p.is_file() and p.suffix.lower() in (".pyd", ".dll", ".so", ".py")}


def t(x):
    import torch
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def lr3(root, ref_eval, tag, A, meta):
    rtdir = Path(root) / "experiments" / "ecro_rt117"
    sys.path.insert(0, str(rtdir))
    import rt117_lr3 as R                                                   # noqa: E402 (selects the Mitsuba build)
    import env117 as E                                                      # noqa: E402
    import torch                                                            # noqa: E402
    ckpt = Path(root) / "results" / "ecro_lr3_114c" / "server" / "VDEN" / "F_10202" / "model.pt"
    meta["inputs"] = {"ckpt": sha_file(ckpt), "geometry_npz": sha_file(R.DATA / "geometry.npz"), "scene_xml": sha_file(R.XML),
                      "ref_table": sha_file(Path(ref_eval) / f"table_{tag}.npz"),
                      "ref_h0": sha_file(Path(ref_eval) / f"{tag}_spp512_h0.npz"), "ref_h1": sha_file(Path(ref_eval) / f"{tag}_spp512_h1.npz")}
    meta["versions"] = E.versions()
    t0 = time.perf_counter()
    rt2 = R.LR3(str(ckpt), "B2")                                            # test117_lr3 T1
    g = rt2.ctx.G
    for k in ("PC", "PN", "PT", "PAREA", "PMAT"):
        A[f"T1_{k}"] = np.asarray(getattr(g, k))
    B2 = rt2.init_state(use_npz_relation=True)
    hit_r, dbin_r = rt2.relation_full()                                     # T2
    A["T2_hit"], A["T2_dbin"] = t(hit_r), t(dbin_r)
    A["T3_s_gpu"] = t(rt2.s)                                                # T3
    A["T3_s_eager_numpy"] = np.asarray(rt2.ctx.source(rt2.L))
    A["T4_B2"] = t(B2)                                                      # T4
    for k in ("c", "a", "Q", "P"):
        A[f"T4_f2_{k}"] = t(rt2.f[k])
    rt3 = R.LR3(str(ckpt), "B3", graph=False, gen_opts={"compile": True})
    rt3.init_state(use_npz_relation=True)
    for k in ("c", "a", "Q", "P"):
        A[f"T4_f3_{k}"] = t(rt3.f[k])
    B3 = rt3.B
    A["T4_B3"] = t(B3)
    rtg = R.LR3(str(ckpt), "B3", graph=True, gen_opts={"compile": True})   # T5
    A["T5_Bg"] = t(rtg.init_state(use_npz_relation=True).clone())
    A["T5_Bga"] = t(rtg.apply_graph(rtg.s).clone())
    hit_r2, dbin_r2 = rtg.relation_full()
    A["T5_Bgf"] = t(rtg.generate_apply_graph(hit_r2, dbin_r2, rtg.s).clone())
    rt3.set_relation(hit_r2, dbin_r2)
    A["T5_Bnf"] = t(rt3.apply(rt3.generate(), rt3.s))
    rt3.set_relation(torch.as_tensor(rt3.npz["hit"].astype(np.int64), device="cuda").view(rt3.N, -1),
                     torch.as_tensor(rt3.npz["dbin"].astype(np.int64), device="cuda").view(rt3.N, -1))
    s0 = torch.zeros_like(rt3.s)                                            # T6
    A["T6_Bz"] = t(rt3.apply(rt3.f, s0))
    gg = torch.Generator(device="cuda").manual_seed(117)
    s1 = torch.rand(rt3.s.shape, device="cuda", generator=gg) * rt3.s.mean()
    s2_ = torch.rand(rt3.s.shape, device="cuda", generator=gg) * rt3.s.mean()
    A["T6_lhs"] = t(rt3.apply(rt3.f, 0.3 * s1 + 1.7 * s2_))
    A["T6_rhs"] = t(0.3 * rt3.apply(rt3.f, s1) + 1.7 * rt3.apply(rt3.f, s2_))
    img2, comp2 = rt2.frame(rt2.Bd, 4, 4000)                                # T7
    img3, comp3 = rt3.frame(rt3.handoff(B3), 4, 4000)
    acc1 = rt2.ctx.render(rt2.L, 4, 4000, "ecro", B=R.P.fl(B2.detach().cpu().numpy()), b=4)[0]
    A["T7_comp2"], A["T7_comp3"] = t(comp2), t(comp3)
    for k in sorted(acc1):
        A[f"T7_eager_{k}"] = np.asarray(acc1[k])
    Bd3 = rt3.handoff(B3)                                                   # T8
    for h, seed in enumerate((5001, 5002)):
        r3 = rt3.readout(Bd3, 512, seed, 4)
        for k in ("e1", "e2", "hl"):
            A[f"T8_h{h}_{k}"] = np.asarray(r3[k])
    for spp in (1, 4):                                                      # native frames of the integration's runtime (graph B3)
        for seed in (7001, 7002):
            _, comp = rtg.frame(rtg.Bd, spp, seed)
            A[f"N_spp{spp}_s{seed}"] = t(comp)
    rp = R.mi.PCG32(size=8, initstate=R.mi.UInt64(1234567), initseq=R.mi.UInt64(0))
    A["rng_pcg32_f"] = np.asarray(rp.next_float32())
    A["rng_pcg32_u"] = np.asarray(rp.next_uint32())
    meta["seconds"] = time.perf_counter() - t0
    meta["builds"] = {"mitsuba": build_hashes(R.mi), "drjit": build_hashes(R.dr)}


def sss(root, A, meta):
    os.environ["RT117_REP_STACK"] = "new"
    rtdir = Path(root) / "experiments" / "ecro_rt117"
    sys.path.insert(0, str(rtdir))
    import rt117_rep as RP                                                  # noqa: E402
    import gen117 as G                                                      # noqa: E402
    import torch                                                            # noqa: E402
    meta["inputs"] = {"car1": sha_file(RP.ARMS["CAR1"][0])}
    t0 = time.perf_counter()
    geom, lc = RP.C.fixture("F0")
    light = RP.PT.Lights(lc)
    cam = dict(RP.C.C113.V0_CAM, res=RP.C.RES)
    model, kind = RP.load_model("CAR1")
    rep = RP.Rep(geom, model, kind, light, {})
    for k in ("hit", "dbin", "bn"):
        if hasattr(rep.gs, k):
            A[f"S_gs_{k}"] = t(getattr(rep.gs, k))
    A["S_src"] = t(rep.src)
    outs1 = rep.generate_b1()
    for i, nm in enumerate(("B", "B_sub", "B_child")):
        if outs1[i] is not None:
            A[f"S_b1_{nm}"] = t(outs1[i])
    A["S_t1_T"] = np.asarray(rep.table_b1(outs1)["T"])
    gen = G.Gen117(model, kind, compile=True)
    outs3 = rep.generate_b3(gen)
    for i, nm in enumerate(("B", "B_sub", "B_child")):
        if outs3[i] is not None:
            A[f"S_b3_{nm}"] = t(outs3[i])
    meta_t = rep.table_meta_b3()
    flat3 = rep.table_b3(outs3, meta_t)
    A["S_flat3"] = t(flat3)
    Td = RP.R101.t2d(flat3)
    for spp in (1, 4):
        for seed in (11570001, 11570002):
            out = rep.frame_b3(Td, cam, RP.C.RES, spp, seed)
            A[f"S_frame_spp{spp}_s{seed}"] = np.stack([np.asarray(b) for b in out])
    r = RP.R101.pcg_046(8, RP.mi.UInt64(1234567), RP.mi.UInt64(0))
    A["S_rng_pcg046_f"] = np.asarray(r.next_float32())
    meta["seconds"] = time.perf_counter() - t0
    meta["versions"] = {"mitsuba": RP.mi.__version__, "drjit": RP.dr.__version__, "torch": torch.__version__}
    meta["builds"] = {"mitsuba": build_hashes(RP.mi), "drjit": build_hashes(RP.dr)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--scene", required=True, choices=("lr3", "sss"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-eval", default=r"C:\Projects\rep117\inputs\ecro_lr3_114c_eval")
    ap.add_argument("--tag", default="VDEN_F_10202")
    a = ap.parse_args()
    A, meta = {}, {"root": str(Path(a.root).resolve()), "scene": a.scene, "argv": sys.argv, "sys_path0": sys.path[0],
                   "script_sha256": sha_file(__file__)}
    if a.scene == "lr3":
        lr3(a.root, a.ref_eval, a.tag, A, meta)
    else:
        sss(a.root, A, meta)
    meta["provenance"] = provenance(a.root)
    outside = sorted(n for n, m in sys.modules.items() if getattr(m, "__file__", None) and "ecro" in str(getattr(m, "__file__")).lower()
                     and not str(Path(m.__file__).resolve()).lower().startswith(str(Path(a.root).resolve()).lower()))
    meta["ecro_modules_outside_root"] = outside
    meta["sys_path"] = list(sys.path)
    meta["note_N_frames"] = "N_spp*_s* use the graph runtime's table after T5's graph full recompute (same sequence in every run)"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **A)
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print("UPCMP_DONE", a.scene, len(A), round(meta["seconds"], 1), len(meta["provenance"]), "outside", outside, flush=True)
    os._exit(0)
