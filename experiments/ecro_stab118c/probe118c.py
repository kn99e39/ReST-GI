"""WL118C Stage A2: same-state probes on saved training states (no training, no RNG of the runs).

1. Parameter x geometry transplant (2 x 2 per step): every checkpoint (BMW and LR3 runs, same seed and step) is evaluated on BOTH
   scenes' geometry (each scene with its own frozen material rows): trunk RMS per round, increments, head pre-activation
   statistics. If the trunk / pre-activation level follows the geometry it is forward amplification by the scene input; if it
   follows the parameters it is the optimisation trajectory.
2. Trunk perturbation gain: rms(t_3(t_0 + delta) - t_3(t_0)) / rms(delta) for 4 fixed random directions (generator seeded with
   118 + i, scaled to 1e-3 x rms(t_0)), i.e. how strongly the three residual rounds amplify a change of their input tokens.

    python probe118c.py <out.json> <scene>=<data_root>=<run_dir> [<scene>=<data_root>=<run_dir> ...]
Checkpoints ckpt_<step>.pt present in every run dir are used, plus the seeded initial state (step 0).
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118c as TR  # noqa: E402

T, M, DEV = TR.T, TR.M, TR.DEV


def trunk_from(model, gs, t, Ft):
    N = gs.N
    for l in range(model.rounds):
        m = Ft @ model.msg[l](t)
        gm = model.glb[l](t).mean(0, keepdim=True).expand(N, -1)
        t = t + model.upd[l](torch.cat([t, m, gm], 1))
    return t


@torch.no_grad()
def evaluate(model, gs, gin):
    rec = {}
    TR.factors(model, gin, 'base', rec)
    N = gs.N
    Ft = model.form_factors(gin)
    opn = 1.0 - Ft.sum(1, keepdim=True)
    x = torch.cat([gin.cen * 0.5, gin.nrm, gin.tan, torch.log(gin.area).view(N, 1) + 3.0, model.mat_mlp(model.mat_states[gin.mat]), opn], 1)
    t0 = model.inp(x); t3 = trunk_from(model, gin, t0, Ft)
    gains = []
    for i in range(4):
        g = torch.Generator(device=DEV).manual_seed(118 + i)
        dlt = torch.randn(t0.shape, generator=g, device=DEV)
        dlt = dlt * (1e-3 * float(t0.pow(2).mean().sqrt()) / float(dlt.pow(2).mean().sqrt()))
        gains.append(float((trunk_from(model, gin, t0 + dlt, Ft) - t3).pow(2).mean().sqrt() / dlt.pow(2).mean().sqrt()))
    rec['perturbation_gain'] = gains
    return rec


def main(out, *specs):
    runs = []
    for sp in specs:
        scene, root, rd = sp.split('=')
        runs.append((scene, Path(root), Path(rd)))
    geo = {}
    for scene, root, _ in runs:
        if scene not in geo:
            gs, rows = T.geostate(root); geo[scene] = (gs, T.input_state(gs), rows)
    steps = None
    for _, _, rd in runs:
        st = {int(p.stem.split('_')[1]) for p in rd.glob('ckpt_*.pt')}
        steps = st if steps is None else steps & st
    steps = [0] + sorted(steps)
    res = []
    for scene, root, rd in runs:
        meta = json.loads((rd / 'meta.json').read_text())
        for step in steps:
            torch.manual_seed(meta['seed']); np.random.seed(meta['seed'])
            model = M.ECRO().to(DEV)
            if step:
                sd = torch.load(rd / f'ckpt_{step:05d}.pt', map_location=DEV, weights_only=False)['model']
                sd = {k: v for k, v in sd.items() if k != 'mat_states'}
                model.load_state_dict(sd, strict=False)
            for gscene, (gs, gin, rows) in geo.items():
                model.mat_states = rows
                r = evaluate(model, gs, gin)
                row = {'params_from': scene, 'run': str(rd), 'step': step, 'geometry': gscene}
                row.update(r)
                res.append(row)
                print(scene, step, 'on', gscene, 't3 %.3g' % r['t3_rms'], 'preQ %.3g' % r['pre_Q'][0], 'gain %.3g' % np.mean(r['perturbation_gain']), flush=True)
            del model
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
