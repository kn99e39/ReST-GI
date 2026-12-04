"""XRI reconstruction-preservation replay (protocol ../protocol/xri_validation.json, run 'replay'). TREE-AGNOSTIC: imports only the
runtime of --root (this file's own folder is removed from sys.path), so the same file drives
  * the integrated tree C (has experiments/ecro_recon_xri): the public API (ReconPipeline RAW / U / G / T, ResearchPipeline D);
  * the qualified source tree D' (Denoise_Reconstructor 18d94c94): pipe_r117.Pipeline, one mode at a time (D an ordinary mode there).
Workload = WL117's reviewer replay (vis_r117): SSS Y00 and E_geo1, LR3 LG01 (640 x 360); WL117 eval fresh seeds, replicates 0-7,
4 spp, splitmix launch rule; realization 0; TOTAL = LOW + HIGH.
  --phase dump   end-to-end per (tag, mode) vs the stored WL117 arrays (vis_<scene>.npz: replicate-0 TOTAL and the 8-replicate
                 mean = stored bias + reference); saves the replicate-0 inputs (native components, the guides each mode used) and
                 outputs to --io
  --phase check  the same end-to-end in this tree, vs the stored arrays and vs the dumped tree's end-to-end; plus the identical-input
                 reconstruction: the dumped inputs through THIS tree's graphs, compared with the dumped outputs (bitwise expected)
python v_replay_xri.py --root ROOT --scene sss|lr3 --phase dump|check --io DIR --vis VIS.npz --out OUT.json
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if p and Path(p).resolve() != HERE]
import numpy as np  # noqa: E402

MODES = ("RAW", "U", "G", "T", "D")
FRAME_REL, RECON_REL_L1, STAGE_B = 1e-4, 1e-4, (1e-5, 1e-3)     # frozen rules (rules_xri.py)


def st(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.abs(a - b)
    sb = float(np.abs(b).sum())
    cm = [abs(float(a[i].mean()) / float(b[i].mean()) - 1.0) if float(b[i].mean()) != 0 else abs(float(a[i].mean())) for i in range(a.shape[0])]
    return {"bitwise": bool(np.array_equal(a, b)), "max_abs": float(d.max()), "rel_l1": float(d.sum() / sb) if sb > 0 else float(d.max()),
            "component_mean_rel_max": float(max(cm)), "finite": bool(np.isfinite(a).all()), "nonneg": bool((a >= 0).all())}


def ok_of(s, mode):
    if mode == "RAW":
        return bool(s["bitwise"] or s["component_mean_rel_max"] <= FRAME_REL)
    return bool(s["bitwise"] or s["rel_l1"] <= RECON_REL_L1)


def gflat(g, pre="", out=None):
    out = {} if out is None else out
    for k, v in g.items():
        if isinstance(v, dict):
            gflat(v, pre + "x_", out)
        else:
            out[pre + k] = v.detach().cpu().numpy()
    return out


def gunflat(d, torch):
    g, x = {}, {}
    for k, v in d.items():
        t = torch.as_tensor(v, device="cuda")
        if k.startswith("x_"):
            x[k[2:]] = t
        else:
            g[k] = t
    if x:
        g["x"] = x
    return g


def main(a):
    t0 = time.perf_counter()
    root = Path(a.root).resolve()
    sys.path.insert(0, str(root / "experiments" / "ecro_rep117"))
    integrated = (root / "experiments" / "ecro_recon_xri" / "recon_xri.py").is_file()
    if integrated:
        sys.path.insert(0, str(root / "experiments" / "ecro_recon_xri"))
    import common_r117 as C
    import pipe_r117 as PP
    import torch
    if integrated:
        import recon_xri as XR
        rt = XR.open_renderer(a.scene)
        pl_o, pl_r = XR.ReconPipeline(rt), XR.ResearchPipeline(rt)
        pipe_of = lambda m: pl_r if m == "D" else pl_o                    # noqa: E731
        launch = lambda s: C.launch_seed_splitmix(s, 0)                    # noqa: E731
    else:
        if a.scene == "sss":
            import rtsss_r117 as S
            rt = S.Runtime("CAR1")
        else:
            import rtlr3_r117 as L
            rt = L.Runtime((640, 360))
        pl_q = PP.Pipeline(rt, a.scene)
        pipe_of = lambda m: pl_q                                           # noqa: E731
        launch = lambda s: C.launch_seed_splitmix(s, 0)                    # noqa: E731
    import eval_r117 as EV
    import views_r116 as VW
    V = VW.load(a.scene)
    vis = np.load(a.vis)
    io = Path(a.io)
    io.mkdir(parents=True, exist_ok=True)
    dumpf = io / f"replay_{a.scene}.npz"
    D = np.load(dumpf) if a.phase == "check" else None
    out = {"root": str(root), "integrated_api": integrated, "phase": a.phase, "scene": a.scene, "items": {}, "identical_inputs": {}}
    save = {}
    cur = None
    tags = ("Y00", "E_geo1") if a.scene == "sss" else ("LG01",)
    for tag in tags:
        v = V[tag]
        if a.scene == "sss" and cur != v["state"]:
            rt.set_state(v["g"], v["l"])
            cur = v["state"]
        cam = v["cam"]
        sds = [launch(EV.fresh_seed(a.scene, v["index"], 4, r)) for r in range(8)]
        comps0 = rt.frame(cam, 4, sds[0]).clone()
        if a.phase == "dump":
            save[f"{tag}|comps"] = comps0.cpu().numpy()
        else:
            out["items"][f"{tag}|frame_r0_vs_dumped"] = st(comps0.cpu().numpy(), D[f"{tag}|comps"])
        H, W = comps0.shape[-2:]
        for m in MODES:
            pl = pipe_of(m)
            pl.set_mode(m, 0)
            acc = None
            for r, sd in enumerate(sds):
                lo, hi = pl.render(cam, 4, sd)
                y = (lo + hi).double().cpu().numpy()
                acc = y if acc is None else acc + y
                if r == 0:
                    y0 = y.astype(np.float32)
                    if m != "RAW":
                        slot = ("U",) if m == "U" else PP.XN[m]
                        g = pl.cache[slot][1]
                        if a.phase == "dump":
                            for k, arr in gflat(g).items():
                                save[f"{tag}|{m}|g|{k}"] = arr
                            save[f"{tag}|{m}|lo"] = lo.cpu().numpy()
                            save[f"{tag}|{m}|hi"] = hi.cpu().numpy()
            mean = acc / 8.0
            it = {"rep0_vs_stored_wl117": st(y0, vis[f"{tag}_{m}"]),
                  "mean8_vs_stored_wl117": st(mean, vis[f"{tag}_{m}_bias"].astype(np.float64) + vis[f"{tag}_ref"].astype(np.float64))}
            it["ok_vs_stored"] = ok_of(it["rep0_vs_stored_wl117"], m) and ok_of(it["mean8_vs_stored_wl117"], m) and it["rep0_vs_stored_wl117"]["finite"]
            if a.phase == "dump":
                save[f"{tag}|{m}|y0"] = y0
                save[f"{tag}|{m}|mean8"] = mean
            else:
                it["rep0_vs_dumped_tree"] = st(y0, D[f"{tag}|{m}|y0"])
                it["mean8_vs_dumped_tree"] = st(mean, D[f"{tag}|{m}|mean8"])
                it["ok_vs_dumped_tree"] = ok_of(it["rep0_vs_dumped_tree"], m) and ok_of(it["mean8_vs_dumped_tree"], m)
            out["items"][f"{tag}|{m}"] = it
            if a.phase == "check" and m != "RAW":
                c0 = torch.as_tensor(D[f"{tag}|comps"], device="cuda")
                low, high = c0[0:3] + c0[3:6], c0[6:9]
                gd = gunflat({k.split("|g|", 1)[1]: D[k] for k in D.files if k.startswith(f"{tag}|{m}|g|")}, torch)
                gr = pl._graph(m, 0, H, W)
                lo2, hi2 = gr.run(low, high, 4, gd) if m == "U" else gr.run(low, high, 4, gd, gd["x"])
                lo2, hi2 = lo2.cpu().numpy(), hi2.cpu().numpy()
                dl, dh = D[f"{tag}|{m}|lo"], D[f"{tag}|{m}|hi"]
                bit = bool(np.array_equal(lo2, dl) and np.array_equal(hi2, dh))
                sb = bool(np.all(np.abs(lo2.astype(np.float64) - dl) <= STAGE_B[0] * (np.abs(dl) + STAGE_B[1]))
                          and np.all(np.abs(hi2.astype(np.float64) - dh) <= STAGE_B[0] * (np.abs(dh) + STAGE_B[1])))
                out["identical_inputs"][f"{tag}|{m}"] = {"bitwise": bit, "stage_b": sb, "lo": st(lo2, dl), "hi": st(hi2, dh)}
            torch.cuda.empty_cache()
        print(time.strftime("%H:%M:%S"), "REPLAY", tag, {m: out["items"][f"{tag}|{m}"]["ok_vs_stored"] for m in MODES}, flush=True)
    if a.phase == "dump":
        np.savez(dumpf, **save)
    out["ok_vs_stored_all"] = all(v["ok_vs_stored"] for k, v in out["items"].items() if isinstance(v, dict) and "ok_vs_stored" in v)
    if a.phase == "check":
        out["ok_vs_dumped_tree_all"] = all(v["ok_vs_dumped_tree"] for k, v in out["items"].items() if isinstance(v, dict) and "ok_vs_dumped_tree" in v)
        out["identical_inputs_bitwise_all"] = all(v["bitwise"] for v in out["identical_inputs"].values())
        out["identical_inputs_within_stage_b_all"] = all(v["bitwise"] or v["stage_b"] for v in out["identical_inputs"].values())
    mods = {}
    rr = str(root).lower()
    for n, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).is_absolute() and str(Path(f).resolve()).lower().startswith(rr) and f.endswith(".py") and Path(f).is_file():
            mods[n] = str(Path(f).resolve().relative_to(root)).replace("\\", "/")
    out["modules_from_root"] = mods
    out["driver_script"] = str(Path(__file__).resolve())      # the driver itself (may live in the other tree; imports only from --root)
    out["modules_outside_root"] = sorted(n for n, mod in sys.modules.items() if n not in ("__main__", "__mp_main__")
                                         and getattr(mod, "__file__", None) and "ecro" in str(mod.__file__).lower()
                                         and not str(Path(mod.__file__).resolve()).lower().startswith(rr))
    out["seconds"] = time.perf_counter() - t0
    o = Path(a.out)
    if o.exists():
        raise SystemExit(f"refusing to overwrite {o}")
    o.parent.mkdir(parents=True, exist_ok=True)
    import json
    o.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("REPLAY_DONE", a.phase, a.scene, out["ok_vs_stored_all"], out.get("ok_vs_dumped_tree_all"), out.get("identical_inputs_bitwise_all"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--scene", required=True, choices=("sss", "lr3"))
    ap.add_argument("--phase", required=True, choices=("dump", "check"))
    ap.add_argument("--io", required=True)
    ap.add_argument("--vis", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
    os._exit(0)
