"""WL129 post hoc attribution of the Module F B1 authentication miss (descriptive; changes no result).

Compares the B1 carrier tables (MeshGeom built from carrier129.objects_from_scene vertices, float64) with the historical B0
MeshGeom built by mesh102 from the loaded scene (the WL118K-S context arrays), array by array: equality, dtype and max |diff|.

  python diagF129.py OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

import carrier129 as C
import common129 as CM
import ctx129 as X

mi = X.mi
P = X.P
KEYS = ('PC', 'PN', 'PT', 'PB', 'PAREA', 'POBJ', 'PSIDE', 'PCOS', 'PMAT', 'T_V0', 'T_E1', 'T_E2', 'T_CDF', 'P_TOFF', 'P_TCNT',
        'FACE_OBJ', 'FACE_CLS', 'KEYS', 'KFRONT', 'KBACK', 'CMIN', 'CDIM')

if __name__ == '__main__':
    _, sc = CM.load('bmw')
    objs = C.objects_from_scene(sc, mi)
    b1 = C.B1(objs)
    ma = P.MG.mesh_arrays(sc, mi)
    g0 = P.MG.MeshGeom(ma)
    rep = {'mesh_arrays_dtypes': sorted({str(np.asarray(m[2]).dtype) for m in ma}),
           'objs_V_dtype': str(objs[0].V.dtype),
           'vertices_equal_as_float64': bool(all(np.array_equal(np.asarray(m[2], np.float64), o.V) for m, o in zip(ma, objs))),
           'arrays': {}}
    for k in KEYS:
        a, b = np.asarray(getattr(g0, k)), np.asarray(getattr(b1.geom, k))
        r = {'dtype_hist': str(a.dtype), 'dtype_b1': str(b.dtype), 'shape_equal': a.shape == b.shape}
        if a.shape == b.shape:
            r['equal'] = bool(np.array_equal(a, b))
            if not r['equal'] and np.issubdtype(a.dtype, np.number):
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                r['max_abs_diff'] = float(d.max()); r['frac_diff'] = float(np.mean(d > 0))
        rep['arrays'][k] = r
    Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
