"""WL128 development (non-evidence): all Stage B / C arms on one fixture at a dev light with the dev network."""
import json, sys, time
import torch
import scene128 as S
import arms128 as A
import learn128 as L
import evalbc128 as E
import ports128 as P

name = sys.argv[1]; n_half = int(sys.argv[2])
pl = S.placement(name)
lt = S.sample_lights(1280001, 2, [(pl.rigid.t, 0.5)])[0]
print('dev light', lt)
g = torch.Generator(device=S.DEV); g.manual_seed(5)
t0 = time.time(); tabs = {'C1': A.ScalarTable(pl, 256, g)}; print('C1 table', round(time.time() - t0, 1), 's', tabs['C1'].bytes / 1e6, 'MB')
if pl.dom.alpha == 0:
    t0 = time.time(); tabs['B4'] = A.CorrTable(pl, P.Lattice(*A.SRC)); print('B4 table', round(time.time() - t0, 1), 's', tabs['B4'].bytes / 1e6, 'MB')
arms = ['B0', 'B0a', 'B0af', 'B2', 'B2f', 'B3', 'B3f', 'C1', 'C4', 'C4a'] + (['B4'] if pl.dom.alpha == 0 else [])
nets = {}
try:
    net = L.Net(pl.dom.alpha > 0).to(S.DEV); net.load_state_dict(torch.load(f'../../results/opt128/dev/c3_{name}_dev.pt'))
    for a, mode in (('C3_d', 'all'), ('C3h_d', 'hyb'), ('C3a_d', 'all'), ('C2a_d', 'all')):
        nets[a] = L.Learned(pl, net, mode); arms.append(a)
except FileNotFoundError:
    pass
res, info = E.run_config(pl, lt, n_half, 77, arms, nets, tabs)
print('oracle noise', {k: round(v, 4) for k, v in E.halves_noise(res['B0']).items()})
for a in arms:
    m = E.metrics(res[a], res['B0'])
    print(f"{a:7s} t={info[a]['seconds']:.1f}s flux {m['flux_rel']:+.4f} fam {[None if x is None else round(x, 3) for x in m['fam_rel']]} "
          f"bias {[round(m[f'bias_{s}'], 3) for s in E.SCALES]} core {m['core_capture']:.3f} famb3 {[None if x is None else round(x, 3) for x in m['fam_bias3']]} "
          f"place {json.dumps({k: (None if v is None else [round(v['disp_cm'], 2), round(v['spread_ratio'], 2)]) for k, v in m['place'].items()})}", flush=True)
