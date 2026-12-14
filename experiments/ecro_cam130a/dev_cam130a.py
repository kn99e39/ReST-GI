"""Development probe (non-evidence): camera-side readout on a Stage A fixture with WL130 maps and the WL128 reference.
Usage: python dev_cam130a.py <A_SPH|A_RSPH|...> <res> <spp_cam> [qd_spp]"""
import json, sys, time
import numpy as np
import torch

import scene130a as SC
import walk130a as W
import camopt130a as CA
import response130 as RS
import stage130 as ST

O, S, R, TD = SC.O, SC.S, SC.R, SC.TD
DEV = O.DEV
key, res, spp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
qd_spp = int(sys.argv[4]) if len(sys.argv) > 4 else 0
sc = SC.catalogue()[key]; SC.activate(sc)
fx = sc.fx
mc = torch.load(SC.CM.REPO / 'results' / 'mch130' / 'stageC' / fx / 'maps_C.pt')
rough = sc.pl.dom.alpha > 0
nets, _ = ST.load_nets(SC.CM.protocol(), rough)
arms = {'B2': RS.PhysK(sc.pl.dom), 'B3_s13001': RS.LearnK(sc.pl.dom, nets[13001]), 'B3_s13002': RS.LearnK(sc.pl.dom, nets[13002]),
        'B4': RS.LearnK(sc.pl.dom, nets[13001])}
src = {'B2': 'B0', 'B3_s13001': 'C2_s13001', 'B3_s13002': 'C2_s13002', 'B4': 'B0'}
Es = {a: {'fix': CA.irradiance(mc[f'FIX:{s}']), 'bounce': CA.irradiance(mc[f'BOUNCE:{s}'])} for a, s in src.items()}
ctx = TD.Ctx(sc.cfg(), 'V0', res)
t0 = time.time()
out = CA.camera_half(sc, ctx, 'V0', res, spp, 11, arms, Es)
print('camera_half', round(time.time() - t0, 1), 's', json.dumps({k: out[k] for k in ('truncated', 'invocations', 'diag')}, default=str))
t0 = time.time()
nr, no = W.render_n_split(ctx, 256, 21)
print('nsplit', round(time.time() - t0, 1))
t0 = time.time()
Esr = {a: Es[a] for a in ('B2', 'B3_s13001')}
opt, cls, _ = CA.opt_readout_ml(sc.pl, 'V0', res, {'B0': Es['B2'], 'C2': Es['B3_s13001']}, 16, 256, 31)
print('opt', round(time.time() - t0, 1))
z = np.load(SC.CM.REPO / 'results' / 'opt128' / 'stageD' / fx / 'images_V0.npz')
if res == 512:
    Q = (z['Q0'] + z['Q1']) / 2
else:
    Q = TD.reference(sc.cfg(), 'V0', res, 1024, 5, sc.integrator(), chunk=256)
nr3 = nr[..., 3, :]
base = nr3 + sum(opt['B0'][k].sum(2) for k in opt['B0'])
obj = out['cover'][..., 1] > 0.999
emr = out['cover'][..., 3] > 0.999
for a in arms:
    F = base + out['emit'] + out['cam'][a].sum(2)
    if a.startswith('B3') or a == 'B4':
        F = nr3 + sum(opt['C2'][k].sum(2) for k in opt['C2']) + out['emit'] + out['cam'][a].sum(2) if a != 'B4' else F
    print(a, 'object region sum ratio', round(float(F[obj].sum() / Q[obj].sum()), 4), 'relL1', round(float(np.abs(F - Q)[obj].sum() / Q[obj].sum()), 4),
          'emitter', round(float(F[emr].sum() / max(Q[emr].sum(), 1e-30)), 4), 'whole', round(float(F.sum() / Q.sum()), 4))
B1 = nr3 + no + sum(opt['C2'][k].sum(2) for k in opt['C2'])
print('B1 object ratio', round(float(B1[obj].sum() / Q[obj].sum()), 4), 'emitter', round(float(B1[emr].sum() / max(Q[emr].sum(), 1e-30)), 4))
c = out['cam']['B2']
for ti, t in enumerate(CA.TAGS):
    print(' B2 tag', t, {k: round(float(c[..., ti * 4 + ki, :][obj].sum() / Q[obj].sum()), 4) for ki, k in enumerate(CA.KINDS)})
if qd_spp:
    t0 = time.time()
    q = W.qd_camera(ctx, qd_spp, 41, sigma=sc.pl.dom.sigma_a.tolist())
    print('qd', round(time.time() - t0, 1), 's')
    for bi, b in enumerate(W.QB):
        print('  QD', b, round(float(q[..., bi, :][obj].sum() / Q[obj].sum()), 4))
np.savez_compressed(SC.CM.REPO / 'results' / 'cam130a' / 'dev' / f'dev_{key}_{res}.npz', **{f'cam_{a}': out['cam'][a] for a in arms}, emit=out['emit'], cover=out['cover'], Q=Q, nr=nr, no=no)
