"""Render exact WL84 and WL101 workloads with no integrated learned model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/coflo138/wl84_wl101/primary"
PROTO = HERE / "fixtures_84_101.json"
P = json.loads(PROTO.read_text())


def insert(name):
    sys.path.insert(0, str(HERE.parent / name))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nv(x):
    return float(np.linalg.norm(np.asarray(x).ravel()))


def score(a, r, mask):
    a, r = a[:, mask].astype(float), r[:, mask].astype(float)
    m, y = a.mean(0), r.mean(0)
    err = a-r
    n = max(nv(y), 1e-30)
    squared = float(np.sum(err[0]*err[1])/n**2)
    return dict(rel_l1=float(np.abs(m-y).sum()/np.abs(y).sum()), energy=float(m.sum()/y.sum()),
                raw_rel_l2=nv(m-y)/n, signed_debiased_l2_sq=squared,
                debiased_rel_l2=np.sqrt(max(squared, 0)), ref_noise=nv(r[0]-r[1])/(2*n), pixels=int(mask.sum()))


def wl84(probe=False):
    spec = P["wl84"]
    insert("fnto_compiled84")
    insert("fnto_compiled83")
    import render84 as ref
    import data83
    insert("ecro_cam130a")
    import walk130a

    history = ROOT / "results/fnto_compiled81/results/data"
    materials = OUT / "original_wl83_materials"
    materials.mkdir(exist_ok=True)
    data83.materials(str(materials), str(history))
    old_meta = ROOT / "results/fnto_compiled83/results/data/materials83_meta.json"
    assert json.loads((materials/"materials83_meta.json").read_text()) == json.loads(old_meta.read_text())
    ref.RR.RES = ref.R81.RES = spec["resolution"]
    n, spp = ref.RR.RES**2, spec["spp_per_half"]
    if probe:
        spp = 4
    rows = []

    def native(scene, seed):
        obj = ref.mi.ShapePtr(scene.shapes()[0])
        acc = np.zeros((n, 3))
        start = time.perf_counter()
        for k, done in enumerate(range(0, spp, 4)):
            b = min(4, spp-done)
            ref.R81.PASS_SEED["v"] = ref.mi.UInt64(seed*100003+k+1)
            ref.dr.make_opaque(ref.R81.PASS_SEED["v"])
            rays, _ = ref.rays_gpu(seed*104729+k, b)
            point, direction = [np.stack([np.broadcast_to(np.asarray(p[j], np.float32), n*b)
                                          for j in range(3)], 1) for p in (rays.o, rays.d)]
            value, _ = walk130a.walk_pt86(scene, obj, point, direction, seed*7919+k, depth=3)
            acc += value.reshape(b, n, 3).sum(0)
        return (acc/spp).reshape(ref.RR.RES, ref.RR.RES, 3), {"wall_s": time.perf_counter()-start}

    for idx, name in enumerate(spec["cases"]):
        tag, light, _ = ref.image_spec(name)
        population, mi = tag.rsplit("_", 1)
        desc = data83.descs(str(materials), str(history), population)[int(mi)]
        mat_name = f"wl138_reference_{tag}"
        ref.R81.REG[mat_name] = desc
        sc = ref.mi.load_dict(ref.R81.scene_dict({"type": "lay81", "key": mat_name}, light, spec["pose"]))
        print(name, "historical physical reference", flush=True)
        # The historical stochastic BSDF nests loops inside virtual calls.
        with (ref.dr.scoped_set_flag(ref.dr.JitFlag.LoopRecord, True),
              ref.dr.scoped_set_flag(ref.dr.JitFlag.VCallRecord, True)):
            references = [ref.render_g(sc, spp, s+idx*100, 8, max_depth=4) for s in spec["reference_seeds"]]
            print(name, "current CoFLO physical walker", flush=True)
            a, ta = zip(*(native(sc, s+idx*100) for s in spec["candidate_seeds"]))
        tr = [result[3] for result in references]
        a, r = np.stack(a), np.stack([result[0] for result in references])
        obj, _ = ref.R81.masks(sc)
        y = ref.R81.lum(r.mean(0))
        highlight = obj & (y >= 3*np.median(y[obj]))
        row = dict(case=name, original_material=desc.tolist(), original_light=light, spp_per_half=spp,
                   object=score(a, r, obj), highlight=score(a, r, highlight), candidate_times=ta, reference_times=tr)
        if probe:
            print(name, "non-primary runtime probe", row["object"], flush=True)
            return
        np.savez_compressed(OUT / f"wl84_{name}.npz", candidate=a.mean(0).astype("f"), reference=r.mean(0).astype("f"),
                            object=obj, highlight=highlight)
        rows.append(row)
        print(name, row["object"], row["highlight"], flush=True)
    (OUT / "wl84.json").write_text(json.dumps(dict(protocol_sha=sha(PROTO), rows=rows), indent=2), encoding="utf-8")


def wl101():
    spec = P["wl101"]
    insert("ecro_dyn101")
    insert("ecro86")
    insert("ecro_material100")
    import seq101
    import pt100
    import common100

    pack = pt100.PT.pack
    scenes = []
    for workload in spec["workloads"]:
        case, all_states = seq101.tour_states(workload)
        two_states = all_states[:2]
        camera = dict(common100.P["datasets"][case]["camera"], res=spec["resolution"])
        frames = []
        geometry = []
        context = []
        for geom, light, sid, _ in two_states:
            ctx = pt100.Ctx(geom, case)
            c = ctx.gbuffer(camera, spec["resolution"])
            geometry.append(c)
            a = []
            for seed in spec["seeds"]:
                raw, timing = ctx.render(pt100.PT.Lights(light), "ER", camera, spec["resolution"],
                                         spec["spp_per_half"], seed+int(sid)*11, "cam", b=8)
                a.append(pack(raw, spec["resolution"], spec["spp_per_half"]))
                print(workload, sid, seed, timing["wall_s"], flush=True)
            frames.append({key: np.stack([x[key] for x in a]) for key in ("e1", "e2", "h")})
            context.append(dict(state=sid, geom=geom, light=light))
        base, edit = frames
        gb0, gb1 = geometry
        material_shape = 5 if case == "near" else 6
        mask = (gb0["sid"] == material_shape) & (gb1["sid"] == material_shape)
        if not mask.any():
            raise ValueError(f"No common visible receiver for {workload}")
        masks = dict(full=np.ones_like(mask), stationary=mask)
        result = {}
        for region, m in masks.items():
            result[region] = {}
            for family in base:
                a, r = base[family][:, m], edit[family][:, m]
                y = r.mean(0)
                delta = r-a
                denom = max(nv(y), 1e-30)
                result[region][family] = dict(signed_mean_pct=float(delta.mean()/max(float(y.mean()), 1e-30)*100),
                                             change_l2=nv(delta.mean(0))/denom,
                                             delta_noise=nv(delta[0]-delta[1])/(2*denom),
                                             signed_debiased_change_sq=float((delta[0]*delta[1]).sum()/denom**2))
        out = {}
        for naming, f in zip(("base", "edit"), frames):
            for family, v in f.items():
                out[f"{naming}_{family}"] = v.mean(0)
            out[f"{naming}_total"] = sum(v.mean(0) for v in f.values())
        np.savez_compressed(OUT / f"wl101_{case}.npz", stationary=mask, **out)
        scenes.append(dict(workload=workload, camera=camera, states=context, results=result,
                           stationary_shape=material_shape, stationary_pixels=int(mask.sum())))
    (OUT / "wl101.json").write_text(json.dumps(dict(protocol_sha=sha(PROTO), config_sha=sha(seq101.CONFIGS), rows=scenes),
                                               indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("wl84", "wl101"))
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "wl84":
        wl84(args.probe)
    else:
        wl101()
