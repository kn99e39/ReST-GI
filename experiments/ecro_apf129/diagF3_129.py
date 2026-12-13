"""WL129 post hoc attribution of the Module F B1 authentication miss, part 3 (descriptive; changes no result).

Rebuilds WL118K-S table replica 0 (seed 1973000000, 128 launches x 4) with the HISTORICAL context (pt114a.Ctx, lr.ctx exactly
as T.L3.LR3 builds it, the frozen WL118K-S build loop) and compares it with (a) the retained WL118K-S table_0 and (b) the WL129
Module F B1 table_0. Equal to (b) but not to (a) means today's historical pipeline does not reproduce its own retained file.

  python diagF3_129.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ecro_mis118ks'))
sys.path.insert(0, str(HOME / 'rest_mis118j'))
import ctx129 as X  # noqa: E402,F401  (same runtime set-up as every WL129 stage)
import evidence118ks as KS  # noqa: E402,F401
from evidence118k import T  # noqa: E402
from qualify118k import load  # noqa: E402
import mis118j as J  # noqa: E402

if __name__ == '__main__':
    KS_ROOT = HOME / 'rest_mis118ks/results'
    scene = load(KS_ROOT / 'smooth_scene_validation.json')
    lr = T.L3.LR3(str(Path(scene['smooth_path'])))
    slots = np.arange(lr.N * T.P.NB, dtype=np.int64)
    first = np.zeros((len(slots), 3)); later = np.zeros_like(first); counts = np.zeros(len(slots), np.int64)
    for launch in range(128):
        f, g, ok, _ = J.launch(T, lr, slots, 4, 1973000000, launch, 'bal')
        first += f.reshape(4, -1, 3).sum(0); later += g.reshape(4, -1, 3).sum(0); counts += ok.reshape(4, -1).sum(0)
    den = np.maximum(counts[:, None], 1)
    shape = (lr.N, T.P.NB, 3)
    f2 = (first / den).reshape(shape).astype(np.float32); fh = (later / den).reshape(shape).astype(np.float32)
    native = f2 + fh
    rep = {}
    for name, p in (('WL118KS_retained', KS_ROOT / 'smooth_opaque' / 'table_0.npz'),
                    ('WL129_B1', HOME / 'rest_apf129/results/F/B1/table_0.npz')):
        z = np.load(p)
        rep[name] = {'native_equal': bool(np.array_equal(z['native'], native)), 'f2_equal': bool(np.array_equal(z['f2'], f2)),
                     'counts_equal': bool(np.array_equal(z['counts'], counts.reshape(shape[:2]))),
                     'native_max_abs_diff': float(np.abs(z['native'].astype(np.float64) - native).max()),
                     'native_slots_differ_frac': float(np.mean(np.abs(z['native'] - native).max(-1) > 0))}
    Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
