"""WL128 development (non-evidence): capacity / refined-source / correspondence-table arms at the dev light with the dev network."""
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
tabs = {}
arms = ['B0', 'C0', 'B0a', 'B0af']
if pl.dom.alpha == 0:
    for k, lat in (('B4', A.SRC), ('B4f', A.SRCF)):
        t0 = time.time(); tabs[k] = A.CorrTable(pl, P.Lattice(*lat)); print(k, 'table', round(time.time() - t0, 1), 's', tabs[k].bytes / 1e6, 'MB')
        arms.append(k)
net = L.Net(pl.dom.alpha > 0).to(S.DEV); net.load_state_dict(torch.load(f'../../results/opt128/dev/c3_{name}_dev.pt'))
nets = {}
for a in ('C3_d', 'C3a_d', 'C3af_d', 'C2a_d', 'C2af_d'):
    nets[a] = L.Learned(pl, net, 'all'); arms.append(a)
res, info = E.run_config(pl, lt, n_half, 77, arms, nets, tabs)
for a in arms:
    m = E.metrics(res[a], res['B0'])
    print(f"{a:7s} t={info[a]['seconds']:.1f}s flux {m['flux_rel']:+.4f} bias {[round(m[f'bias_{s}'], 3) for s in E.SCALES]} "
          f"famb3 {[None if x is None else round(x, 3) for x in m['fam_bias3']]} place {json.dumps({k: (None if v is None else [round(v['disp_cm'], 2), round(v['spread_ratio'], 2)]) for k, v in m['place'].items()})}", flush=True)
for a, ref in (('C3a_d', 'B0a'), ('C3af_d', 'B0af'), ('C3_d', 'C0')):
    m = E.metrics(res[a], res[ref]); print(f'{a} vs {ref}: flux {m["flux_rel"]:+.4f} bias3 {m["bias_3.125"]:.4f}')
