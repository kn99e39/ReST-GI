"""WL118L reviewer previews: Mitsuba path renders of each arm's scene at the scene's own camera (illustration only; not ECRO
transport semantics and not used by any statistic or rule). 640 x 360, 256 spp, the XML's own integrator; env117 stack.
B7 changes only the training lights, so its scene render equals B0's and is not rendered.

    python render118l.py <scenes_dir> <out_dir> <arm> [<arm> ...]       -> <out_dir>/<arm>.npy (float32 H x W x 3), render.json
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_rt117'))
import env117  # noqa: E402,F401
import mitsuba as mi  # noqa: E402

SPP, RES = 256, (640, 360)


def main(scenes, out, arms):
    os.makedirs(out, exist_ok=True)
    meta_p = Path(out) / 'render.json'
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    for a in arms:
        fn = Path(out) / f'{a}.npy'
        if fn.exists() or a == 'B7':
            continue
        t0 = time.perf_counter()
        sc = mi.load_file(str(Path(scenes) / a / 'scene.xml'), resx=RES[0], resy=RES[1])
        img = np.asarray(mi.render(sc, spp=SPP, seed=118), np.float32)[..., :3]
        np.save(str(fn) + '.tmp.npy', img); os.replace(str(fn) + '.tmp.npy', fn)
        meta[a] = {'seconds': time.perf_counter() - t0, 'spp': SPP, 'res': RES, 'mitsuba': mi.__version__, 'finite': bool(np.isfinite(img).all())}
        meta_p.write_text(json.dumps(meta, indent=1))
        print('RENDER', a, round(meta[a]['seconds'], 1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
