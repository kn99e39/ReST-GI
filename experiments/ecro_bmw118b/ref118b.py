"""WL118B physical reference images: Mitsuba 3.9.1 native 'path' integrator on the exported BMW27 scene (glass refracts,
emitters and everything else as exported), at the six bmw27_gpu.blend cameras, 640 x 360. This is the scene as Mitsuba
renders it, not the ECRO transport semantics (pt114a ends paths at transmissions); it is the visual reference only.

Passes of PASS spp with independent seeds are averaged up to SPP; the per-pass images are kept so that the reference noise
can be estimated (variance of the mean from the pass spread). Resumable per camera.

    python ref118b.py <export_bmw118b.json> <scene.xml> <out_dir> [spp] [pass_spp]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_rt117'))
import env117  # noqa: E402,F401
import mitsuba as mi  # noqa: E402
import drjit as dr  # noqa: E402

RES = (640, 360)


def sensor(cam):
    return mi.load_dict({"type": "perspective", "fov": float(cam["fov_deg"]), "fov_axis": "x",
                         "to_world": mi.ScalarTransform4f().look_at(origin=cam["origin"], target=cam["target"], up=cam["up"]),
                         "film": {"type": "hdrfilm", "width": RES[0], "height": RES[1], "rfilter": {"type": "box"},
                                  "pixel_format": "rgb"},
                         "sampler": {"type": "independent", "sample_count": 1}})


def main(export_json, xml, out, spp=8192, pass_spp=64):
    spp, pass_spp = int(spp), int(pass_spp)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cams = json.loads(Path(export_json).read_text())["cameras"]
    scene = mi.load_file(str(xml), resx=RES[0], resy=RES[1])
    integ = mi.load_dict({"type": "path", "max_depth": 64, "rr_depth": 8})
    for ci, (name, cam) in enumerate(cams.items()):
        fn = out / f"ref_{ci:02d}.npz"
        if fn.exists():
            continue
        sens = sensor(cam)
        t0 = time.perf_counter()
        npass = spp // pass_spp
        passes = np.zeros((npass, RES[1], RES[0], 3), np.float32)
        for p in range(npass):
            img = mi.render(scene, sensor=sens, integrator=integ, spp=pass_spp, seed=118_000 + ci * 10_000 + p)
            passes[p] = np.asarray(img)[..., :3]
        mean = passes.mean(0)
        var_mean = passes.var(0, ddof=1) / npass
        np.savez(fn, mean=mean, var_mean=var_mean, spp=spp, pass_spp=pass_spp, camera=name)
        mi.Bitmap(mean).write(str(out / f"ref_{ci:02d}.exr"))
        dr.flush_malloc_cache()
        print("REF", ci, name, round(time.perf_counter() - t0, 1), "mean", float(mean.mean()), flush=True)
    print("REF_COMPLETE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
