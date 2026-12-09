"""WL123 development timing probe (dev light only; not evidence): one C2 camera pass with class-1/2 reads and WL119B probes."""
import json, sys, time
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / 'ecro_d01b')); sys.path.insert(1, str(H.parent / 'ecro_d01'))
import tracer_b as TB, stageD_b as SD  # noqa
W = H.parents[1] / 'results' / 'si123' / 'wl119a'
g = json.loads((W / 'cfg_C2_S.json').read_text())
li = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cfg = {'object': g[li // 8]['object'], 'lights': [g[li // 8]['lights'][li % 8]]}
view = sys.argv[2] if len(sys.argv) > 2 else 'ZC'; spp = int(sys.argv[3]) if len(sys.argv) > 3 else 64
t = time.time()
ctx = TB.Ctx(cfg, SD.view_cam(cfg, view), 256)
print('ctx', round(time.time() - t, 1)); t = time.time()
o = ctx.camera_b(spp, 12345, record='c12')
rd = o['rec'] if 'rec' in o else o.get('reads')
print('camera', round(time.time() - t, 1), 'keys', list(o.keys()))
rd = o['reads']; print('reads', len(rd['pix']), 'cls2', int((rd['cls'] == 2).sum()), 'cls1', int((rd['cls'] == 1).sum()))
var = [('pt', 1, 1, 'pt', 2), ('SA_coarse_m1', 1, 1, 'SA', 2), ('pt1', 1, 1, 'pt1', 1), ('S1_25cm', 1, 1, 'S1', 1)]
t = time.time()
pr = ctx.probe_reads(rd, var, 777, K=4)
print('probes', round(time.time() - t, 1), {k: (round(float(v['img'].sum()), 4), round(v['exhausted'], 4)) for k, v in pr.items()})
