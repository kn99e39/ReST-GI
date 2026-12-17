"""WL138 fixtures for the unchanged WL130A physical-room walker and tagged reference."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "ecro_cam130a"))
import walk130a as W

SC = W.SC
TD, MI, C = SC.TD, SC.mi, SC.C
OUT = ROOT / "results/coflo138/primary"
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))["physical"]
VIEWS = (
    ("point_diffuse", "point", "diffuse"),
    ("sphere_diffuse", "sphere", "diffuse"),
    ("rect_small_diffuse", "small", "diffuse"),
    ("rect_large_diffuse", "large", "diffuse"),
    ("rect_tilt_diffuse", "tilt", "diffuse"),
    ("rect_large_rough", "large", "rough"),
    ("rect_large_sharp", "large", "sharp"),
    ("rect_large_mirror", "large", "mirror"),
)


def rgb(value):
    return {"type": "rgb", "value": list(value)}


def scene(emitter, floor):
    cfg = {"object": C.none_cfg(), "lights": [C.FIX_LIGHT]}
    d = TD.scene_dict(cfg, "V0", P["resolution"], 1, 0, None)
    d["back"]["bsdf"]["reflectance"] = dict(type="bitmap", bitmap=MI.Bitmap(SC.texture("cchk").astype(np.float32)),
                                            filter_type="nearest", wrap_mode="clamp", raw=True)
    if floor in ("rough", "sharp"):
        d["floor"]["bsdf"] = dict(type="roughconductor", material="none", distribution="ggx",
                                  alpha=.24 if floor == "rough" else .025, specular_reflectance=rgb([.82] * 3))
    elif floor == "mirror":
        d["floor"]["bsdf"] = dict(type="conductor", material="none", specular_reflectance=rgb([.82] * 3))
    pos = np.asarray(C.FIX_LIGHT["pos"])
    phi = 4 * math.pi**2 * C.R_LIGHT**2 * np.asarray(C.FIX_LIGHT["L"])
    if emitter == "point":
        d["light0"] = dict(type="point", position=pos.tolist(), intensity=rgb(phi / (4 * math.pi)))
    elif emitter != "sphere":
        half = (.16, .12) if emitter == "small" else (.38, .24)
        angle = math.radians(30.) if emitter == "tilt" else 0.
        normal = np.array([0., -math.cos(angle), math.sin(angle)])
        trans = MI.ScalarTransform4f
        placement = trans.look_at(origin=pos, target=pos + normal, up=[0., 0., 1.]) @ trans.scale([*half, 1.])
        radiance = phi / (math.pi * 4 * math.prod(half))
        d["light0"] = dict(type="rectangle", to_world=placement, emitter=dict(type="area", radiance=rgb(radiance)),
                           bsdf=dict(type="diffuse", reflectance=0.))
    sc = MI.load_dict(d)
    ctx = TD.Ctx(cfg, "V0", P["resolution"])
    ctx.scene = sc
    ctx.sensor = sc.sensors()[0]
    ctx.obj = MI.ShapePtr(next(s for s in sc.shapes() if s.id() == "floor"))
    assert not ctx.has_obj
    return ctx, phi.tolist()


def data_metric(x0, x1, y0, y1, mask):
    x0, x1, y0, y1 = [v[mask] for v in (x0, x1, y0, y1)]
    rx, ry = (x0+x1)/2, (y0+y1)/2
    power = np.sum(ry**2)
    noise = np.sum((y0-y1)**2)/4
    sq = np.sum((x0-y0) * (x1-y1)) / power
    return dict(raw_rel_l2=float(np.linalg.norm(rx-ry)/np.sqrt(power)), debiased_squared_rel=float(sq),
                debiased_rel_l2=float(np.sqrt(max(sq, 0.))), ref_split_mean_noise=float(np.sqrt(noise/power)),
                energy_ratio=float(rx.sum()/ry.sum()))


def run(name, emitter, floor, spp=None):
    ctx, phi = scene(emitter, floor)
    spp = spp or P["spp_per_half"]
    native, ref, timing = [], [], []
    torch.cuda.reset_peak_memory_stats()
    for i in range(2):
        t = time.perf_counter()
        n, domain = W.render_n_split(ctx, spp, P["native_seeds"][i], chunk=4, depth=P["depth"])
        assert not np.any(domain)
        torch.cuda.synchronize()
        tn = time.perf_counter() - t
        t = time.perf_counter()
        q = W.qd_camera(ctx, spp, P["reference_seeds"][i], chunk=4, depth=P["depth"])
        torch.cuda.synchronize()
        timing.append([tn, time.perf_counter() - t])
        native.append(n)
        ref.append(q)
    n, q = np.stack(native), np.stack(ref)
    room = W.QB.index("room")
    emit = W.QB.index("emit")
    full = np.ones(n.shape[1:3], dtype=bool)
    floor_crop = np.zeros_like(full)
    sz = P["resolution"]
    floor_crop[int(.69*sz):int(.92*sz), int(.20*sz):int(.8*sz)] = True
    metrics = {k: data_metric(n[0, ..., 3, :], n[1, ..., 3, :], q[0, ..., room, :], q[1, ..., room, :], roi)
               for k, roi in (("room", full), ("floor_crop", floor_crop))}
    stats = dict(emitter=emitter, material=floor, emitted_power=phi, metrics=metrics, spp_per_half=spp,
                 native_direct_share=float(n[..., 0, :].sum()/n[..., 3, :].sum()),
                 native_indirect_share=float(n[..., 1:3, :].sum()/n[..., 3, :].sum()),
                 times_seconds=timing, torch_peak_allocated=torch.cuda.max_memory_allocated())
    np.savez_compressed(OUT / f"{name}.npz", native=n.mean(0).astype("f"), reference=q.mean(0).astype("f"),
                        room=np.int64(room), emit=np.int64(emit))
    (OUT / f"{name}.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(name, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision-repeat", action="store_true",
                        help="Repeat only the two noisy sharp cases with 128 samples per half")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if any("ecro_int132" in getattr(m, "__file__", "") or "ecro_coflo137" in getattr(m, "__file__", "")
           for m in list(sys.modules.values()) if getattr(m, "__file__", None)):
        raise RuntimeError("Unexpected integration import")
    if args.precision_repeat:
        for name, emitter, floor in VIEWS[-2:]:
            run(f"{name}_q128", emitter, floor, spp=128)
    else:
        for view in VIEWS:
            run(*view)
