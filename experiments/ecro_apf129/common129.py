"""WL129 shared setup: runtime stack, scene paths / hashes, loading, small IO helpers.

Runtime: the WL117 stack (env117: Mitsuba >= 3.7 / Dr.Jit >= 1.1; LabServer69 ~/rest_dyn101/external/mi_3.8.0), the unchanged pt114a
transport context and the unchanged mesh102 world-grid layout (the historical B0). Scenes are loaded with optimize=False so every
XML shape stays one Mitsuba shape (needed for per-object rigid edits; the WL118B BMW27 rule).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in ('ecro_rt117', 'ecro_lr3_114a', 'ecro86', 'ecro_lr3_102'):
    p = str(EXP / d)
    if p not in sys.path:
        sys.path.insert(0, p)

HOME = Path.home()
SCENES = {
    'bmw': HOME / 'bmw27_scenes/scene_v2_noglass_smooth/scene_bmw27_noglass_smooth.xml',
    'lr3': HOME / 'TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml',
}
SCENE_SHA = {
    'bmw': 'dc28384d33aaaf467cb130343f636a37a37457688a202f9bd866323ee237b994',
    'lr3': '62583fb9faa68c87109ab4bcfbe84e67b2ed48cb9dc898c1cfadc1f4a4c0969d',
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def sha_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def gpu_stack():
    """Import the WL117 runtime stack and pt114a (only where Mitsuba is needed)."""
    import env117  # noqa: F401  (selects the Mitsuba build before mitsuba is imported)
    import pt114a
    return pt114a


def load(scene, res=(64, 64)):
    P = gpu_stack()
    path = SCENES[scene]
    assert sha_file(path) == SCENE_SHA[scene], f'scene hash mismatch: {path}'
    sc = P.mi.load_file(str(path), resx=res[0], resy=res[1], optimize=False)
    return P, sc


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_conv, allow_nan=True) + '\n', encoding='utf8')
    tmp.replace(path)


def _conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _C:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0
        return _C()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
