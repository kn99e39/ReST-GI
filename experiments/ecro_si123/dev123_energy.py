"""WL123 dev (training light; not evidence): G_S energy vs the ECRO source() recipe with more source points."""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import tracer123 as T  # noqa
import common_d01 as C  # noqa
W = H.parents[1] / 'results' / 'si123' / 'wl119a'
g = json.loads((W / 'cfg_C2_S.json').read_text()); li = 0
cfg = {'object': g[0]['object'], 'lights': [g[0]['lights'][0]]}
ctx = T.Ctx(cfg, 'V0', 64)
G = ctx.incident_tables(16384, 777, encs={'c1': (1, 1)})
E_G = (G['c1']['S'] * G['c1']['W'][..., None]).sum(1)[:, 0]
for ps, ls in ((16, 64), (256, 64), (1024, 16)):
    C.PSRC = ps
    E = ctx.source(cfg['lights'], ls, 1)[ctx.L.NRECT:].sum(1)[:, 0]
    print(f'PSRC {ps} x {ls}: total ratio G/source {E_G.sum() / E.sum():.4f}; per-cell max |rel| {np.max(np.abs(E_G - E) / max(E.max(), 1e-9)):.4f}')
