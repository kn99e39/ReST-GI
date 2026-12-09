"""WL123 development check (training light only; not evidence): incident-table timing, X probe == WL119B probe, constant-field furnace
of the binned walk, energy of G_S against the ECRO source, timing of binned probes."""
import json, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import tracer123 as T  # noqa
sys.path.insert(1, str(H.parent / 'ecro_d01b'))
import stageD_b as SD  # noqa
mi, dr, F = T.mi, T.dr, T.F
W = H.parents[1] / 'results' / 'si123' / 'wl119a'
kind = sys.argv[1] if len(sys.argv) > 1 else 'S'
li = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ndir = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
g = json.loads((W / f'cfg_C2_{kind}.json').read_text())
cfg = {'object': g[li // 8]['object'], 'lights': [g[li // 8]['lights'][li % 8]]}
ctx = T.Ctx(cfg, SD.view_cam(cfg, 'ZC'), 256)
t0 = time.perf_counter()
G = ctx.incident_tables(ndir, 777)
dr.sync_thread(); t1 = time.perf_counter()
print(f'incident tables ndir {ndir}: {t1 - t0:.1f} s')
for e, v in G.items():
    print(e, 'R mean', v['R'].mean((0, 1)), 'S mean', v['S'].mean((0, 1)), 'W sum/cell', v['W'].sum(1).mean(), 'n min/med', v['n'].min(), np.median(v['n']))
# energy: sum_slots G_S W per coarse cell vs the ECRO source (s16 recipe) direct irradiance of the sphere cells
s = ctx.source(cfg['lights'], 64, 1)
E_src = s[ctx.L.NRECT:].sum(1)
E_G = (G['c1']['S'] * G['c1']['W'][..., None]).sum(1)
print('energy G_S vs source per cell (sum):', E_G.sum(0), E_src.sum(0), 'ratio', E_G.sum(0) / np.maximum(E_src.sum(0), 1e-12))
np.savez(H.parents[1] / 'results' / 'si123' / f'dev_G_{kind}{li}.npz', **{f'{e}_{k}': v[k] for e, v in G.items() for k in ('R', 'S', 'W', 'n')})
o = ctx.camera_b(32, 12345, record='c12')
rd = o['reads']
sub = {k: (v[:200000] if isinstance(v, np.ndarray) and v.shape[:1] == rd['pix'].shape else v) for k, v in rd.items()}
Gd = T.gtab_to_dr(G)
one = {'one': {'R': F(np.ones(G['c1']['R'].size, np.float32)), 'S': F(np.zeros(G['c1']['S'].size, np.float32)), 'level': 1, 'm': 1}}
cls = 2 if kind == 'S' else 1
pv = ('pt', 1, 1, 'pt', 2) if cls == 2 else ('pt1', 1, 1, 'pt1', 1)
t2 = time.perf_counter()
a = ctx.probe_reads(sub, [pv], 99, K=1)
b = ctx.probe_reads_in(sub, [pv + (None,)], 99, Gd, K=1)
print('X probe == WL119B probe: max abs diff', float(np.abs(a[pv[0]]['img'] - b[pv[0]]['img']).max()), 'sum', a[pv[0]]['img'].sum())
t3 = time.perf_counter()
f = ctx.probe_reads_in(sub, [(pv[0] + '_one',) + pv[1:] + ('one',)], 99, one, K=1)
# furnace: with R = 1, S = 0 every class-2 lane that reaches the exit scores its throughput (smooth glass: 1); compare with the read thr
sel = np.nonzero(sub['cls'] == cls)[0]
thr_sum = sub['thr'][sel].sum(0) / sub['spp']
print('furnace (R=1, S=0): probe sum', f[pv[0] + '_one']['img'].sum((0, 1, 2)), 'reads thr sum', thr_sum)
t4 = time.perf_counter()
bb = ctx.probe_reads_in(sub, [(pv[0] + '_' + e,) + pv[1:] + (e,) for e in G], 99, Gd, K=1)
t5 = time.perf_counter()
for e in G:
    print(e, 'B sum', bb[pv[0] + '_' + e]['img'].sum((0, 1, 2)), 'X sum', b[pv[0]]['img'].sum((0, 1, 2)))
print(f'timing: WL119B probe+X probe {t3 - t2:.1f} s, furnace {t4 - t3:.1f} s, 4 binned {t5 - t4:.1f} s for {len(sel)} reads')
