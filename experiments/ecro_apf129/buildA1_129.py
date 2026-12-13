"""WL129: build the frozen A1 partition of a scene at the B1 patch count (T0 geometry) and store it.

  python buildA1_129.py OUT_DIR SCENE [--timing-only]

--timing-only prints construction timings and budget accounting only (no allocation statistics), for the
pre-freeze feasibility probe. The stored carrier is the object used by every later stage.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X


def main(out, scene, timing_only=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    T = CM.Timer()
    with T('load'):
        Pm, sc = CM.load(scene)
    objs = C.objects_from_scene(sc, X.mi)
    with T('B1_build'):
        b1 = C.B1(objs)
    cfg = C.A1Config()
    ell_t = {}

    def ell_fn(so, sx, sn):
        t0 = time.perf_counter()
        r = X.coupling_length(sc, so, sx, sn, objs, cfg)
        ell_t['s'] = time.perf_counter() - t0
        return r
    with T('A1_build'):
        a1 = C.A1(objs, b1.tab.N, ell_fn, cfg, log=CM.log)
    rep = dict(scene=scene, scene_sha256=CM.SCENE_SHA[scene], N_B1=int(b1.tab.N), N_A1=int(a1.tab.N), n_split=int(a1.n_split),
               samples=int(len(a1.samples['x'])), coupling_length_s=ell_t.get('s'), timing=T.t, cfg=cfg.__dict__,
               metadata_bytes=a1.metadata_bytes(), maxdepth=int(a1.MAXDEPTH))
    CM.log(rep)
    if timing_only:
        CM.save_json(out / f'A1_timing_{scene}.json', rep)
        return
    with open(out / f'A1_{scene}.pkl', 'wb') as f:
        pickle.dump(a1, f, protocol=4)
    rep['sha256'] = CM.sha_file(out / f'A1_{scene}.pkl')
    CM.save_json(out / f'A1_{scene}.json', rep)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], '--timing-only' in sys.argv)
