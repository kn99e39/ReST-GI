"""WL119A (D01) job plans (frozen sample budgets; see protocol/d01.json). Writes job files for jobs_d01.py and configuration lists.
  python plan_d01.py ROOT STAGE [scale]      STAGE: A, C1, C2data, C2fit, C2exc, C2ro, Ddata, Dtrain, Deval, E
  scale (development only): divides every sample budget (default 1 = the frozen budgets)"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402

FIXV0 = list(C.FIXTURES)                  # S R O M N L S_moved O_moved
B = {  # frozen sample budgets
    'ref_spp': 65536, 'dec_spp': 2048, 'dec_spp_v1': 1024, 'barm_spp': 1024, 'deploy_spp': [1, 4, 16], 'deploy_reps': 16,
    'tab_coarse': (65536, 16384), 'tab_refined': (4096, 1024), 'exc_samples': 65536, 'ro_spp': 1024,
    'c2_tab': (16384, 4096), 'c2_ro_spp': 512, 'd_tab': (4096, 1024), 'd_ro_spp': 512, 'e_tab': (16384, 4096), 'e_ro_spp': 512,
}
SEEDS = (11901, 11902)   # Stage D training seeds
D_SPLITS = {'train': ('D_train', 512, 1), 'val': ('D_heldout_geom', 64, 2), 'src': ('D_heldout_light', 32, 2), 'trainhq': ('D_train', 32, 2)}


def sc(x, s):
    return max(1, int(x) // s)


def write(root, name, lines):
    p = Path(root) / 'plans'; p.mkdir(parents=True, exist_ok=True)
    (p / f'{name}.jobs').write_text('\n'.join(lines) + '\n')
    print(name, len(lines))


def stage_A(root, s):
    J = []
    for fix in FIXV0:
        J.append(f'stageA_d01.py {root} masks {fix} V0')
    for fix in ('S', 'R'):
        J.append(f'stageA_d01.py {root} masks {fix} V1')
    for fix in FIXV0:
        for h in (0, 1):
            J.append(f'stageA_d01.py {root} ref {fix} V0 path {h} {sc(B["ref_spp"], s)}')
            J.append(f'stageA_d01.py {root} ref {fix} V0 ptracer {h} {sc(B["ref_spp"], s)}')
        for k in (0, 1):
            J.append(f'stageA_d01.py {root} dec {fix} V0 {k} {sc(B["dec_spp"], s)}')
            J.append(f'stageA_d01.py {root} barm {fix} {k} {sc(B["barm_spp"], s)}')
    for fix in ('S', 'R'):
        for h in (0, 1):
            J.append(f'stageA_d01.py {root} ref {fix} V1 path {h} {sc(B["ref_spp"], s)}')
            J.append(f'stageA_d01.py {root} ref {fix} V1 ptracer {h} {sc(B["ref_spp"], s)}')
        for k in (0, 1):
            J.append(f'stageA_d01.py {root} dec {fix} V1 {k} {sc(B["dec_spp_v1"], s)}')
    for fix in ('S', 'O'):
        for spp in B['deploy_spp']:
            for r in range(B['deploy_reps']):
                J.append(f'stageA_d01.py {root} deploy {fix} {spp} {r}')
    write(root, 'A', J)


def c1_layout(root):
    """Layout selected by the frozen Stage C1 rule ('coarse' or 'spr'); C2 / D / E data use it."""
    return json.loads((Path(root) / 'C' / 'stageC1.json').read_text())['decisions']['layout']


def with_layout(cfg, layout):
    cfg = json.loads(json.dumps(cfg))
    if layout == 'spr':
        cfg['layout'] = 'spr'
    return cfg


def stage_C1(root, s):
    J = [f'stageC_d01.py {root} exc {sc(B["exc_samples"], s)}']
    for fix in ('S', 'O', 'S_moved', 'S_spr', 'O_spr'):
        J.append(f'stageC_d01.py {root} state {fix}')
        for r in (0, 1):
            J.append(f'stageC_d01.py {root} table {fix} 1 {r} {sc(B["tab_coarse"][0], s)} {sc(B["tab_coarse"][1], s)}')
            if fix in ('S', 'O'):
                J.append(f'stageC_d01.py {root} table {fix} 4 {r} {sc(B["tab_refined"][0], s)} {sc(B["tab_refined"][1], s)}')
    write(root, 'C1', J)


def stage_C1ro(root, s):
    """Camera readouts of the C1 tables: a separate job file, run after every table of stage C1 exists (the readouts read the tables;
    in one concurrent job file a readout could start before its table was written)."""
    J = []
    for fix in ('S', 'O'):
        tabs = f'C/tab_{fix}_sub1_r0.npz C/tab_{fix}_sub1_r1.npz C/tab_{fix}_sub4_r0.npz C/tab_{fix}_sub4_r1.npz'
        for k in (0, 1):
            J.append(f'stageC_d01.py {root} readout C1_{fix} {fix} {k} {sc(B["ro_spp"], s)} {tabs}')
            J.append(f'stageC_d01.py {root} readout C1_{fix}_spr {fix}_spr {k} {sc(B["ro_spp"], s)} C/tab_{fix}_spr_sub1_r0.npz C/tab_{fix}_spr_sub1_r1.npz')
    tabs = 'C/tab_S_moved_sub1_r0.npz C/tab_S_moved_sub1_r1.npz C/tab_S_sub1_r0.npz C/tab_S_sub1_r1.npz'
    for k in (0, 1):
        J.append(f'stageC_d01.py {root} readout C1_S_moved S_moved {k} {sc(B["ro_spp"], s)} {tabs}')
    write(root, 'C1ro', J)


C2_NL, C2_NTRAIN, C2_GROUP = 160, 128, 8
C2_RO_LIGHTS = (128, 129, 130, 131)


def c2_sets(root):
    """Stage C2 data sets: the existing ECRO layout always (the existing-factorization verdict and the EXC extension are evaluated there);
    the SPR layout in addition when Stage C1 selected it (the layout Stage D would use; no EXC on SPR: at most one extension)."""
    return [('C2', None)] + ([('C2s', 'spr')] if c1_layout(root) == 'spr' else [])


def stage_C2data(root, s):
    lights = C.c2_lights(C2_NL)
    J = []
    for prefix, lay in c2_sets(root):
        for fix, kind in (('S', 'diel'), ('O', 'opaque')):
            cfgs = [with_layout({'object': C.sphere_cfg(kind, C.FIX_SPHERE_C), 'lights': lights[g * C2_GROUP:(g + 1) * C2_GROUP]}, lay)
                    for g in range(C2_NL // C2_GROUP)]
            (Path(root) / f'cfg_{prefix}_{fix}.json').write_text(json.dumps(cfgs, indent=1))
            for g in range(C2_NL // C2_GROUP):
                for r in (0, 1):
                    J.append(f'stageC_d01.py {root} lighttab {prefix}_{fix} cfg_{prefix}_{fix}.json {g} {r} {sc(B["c2_tab"][0], s)} {sc(B["c2_tab"][1], s)}')
    write(root, 'C2data', J)


def stage_C2fit(root, s):
    """Full fits (two seeds), component diagnostics (seed 1) and, for every full fit, the step-doubling convergence control (seed 1 at
    half the steps). The longest jobs come first."""
    spr = c1_layout(root) == 'spr'
    fixes = (('Ss', 'Os') if spr else ()) + ('S', 'O')
    J = [f'fitC2_d01.py {root} fit {fix} full {seed}' for fix in fixes for seed in (1, 2)]
    J += [f'fitC2_d01.py {root} fit {fix} {v} 1' for fix in ('S', 'O') for v in ('local', 'global')]     # component diagnostics
    J += [f'fitC2_d01.py {root} fit {fix} full 1 half' for fix in fixes]                                 # convergence control
    J.append(f'fitC2_d01.py {root} srcenc')
    write(root, 'C2fit', J)


def stage_C2exc(root, s):
    write(root, 'C2exc', [f'fitC2_d01.py {root} fit S exc {seed}' for seed in (1, 2)] + [f'fitC2_d01.py {root} fit S exc 1 half'])


def stage_C2ro(root, s):
    """Image-level check of the fitted factorization on held-out lights 128-131: camera readouts of [oracle r0, oracle r1, fit s1, s2] for
    the ECRO layout (full; exc when it was fitted) and, when C1 selected SPR, the SPR layout (full)."""
    lights = C.c2_lights(C2_NL)
    arms = [('C2', 'S', 'diel', None, 'S'), ('C2', 'O', 'opaque', None, 'O')]
    if c1_layout(root) == 'spr':
        arms += [('C2s', 'S', 'diel', 'spr', 'Ss'), ('C2s', 'O', 'opaque', 'spr', 'Os')]
    J = []
    for prefix, fix, kind, lay, fname in arms:
        variants = ['full'] + (['exc'] if fname == 'S' and (Path(root) / 'C2F' / 'fit_S_exc_s1.json').exists() else [])
        for li in C2_RO_LIGHTS:
            cfg = with_layout({'object': C.sphere_cfg(kind, C.FIX_SPHERE_C), 'lights': [lights[li]]}, lay)
            name = f'{prefix}_{fix}_l{li}'
            (Path(root) / f'cfg_{name}.json').write_text(json.dumps([cfg]))
            g, k_ = divmod(li, C2_GROUP)
            for v in variants:
                tabs = (f'{prefix}_{fix}/lt_{g:04d}_r0.npz#{k_} {prefix}_{fix}/lt_{g:04d}_r1.npz#{k_} C2F/tab_{fname}_{v}_s1_l{li}.npz '
                        f'C2F/tab_{fname}_{v}_s2_l{li}.npz')
                for k in (0, 1):
                    J.append(f'stageC_d01.py {root} readoutcfg {name}_{v} cfg_{name}.json 0 {k} {sc(B["c2_ro_spp"], s)} {tabs}')
    write(root, 'C2ro', J)


def d_configs(split):
    fam, n, reps = D_SPLITS[split]
    dev = os.environ.get('D01_DEV_DSPLIT')          # development only (never set by the frozen chain): truncated split sizes
    if dev:
        n = min(n, dict(zip(D_SPLITS, map(int, dev.split(','))))[split])
    if split == 'src':      # the first 32 training geometries under new lights (held-out source family)
        import numpy as np
        out = []
        for i in range(n):
            g = C.sample_config(C.SEED['D_train'], i)
            out.append({'object': g['object'], 'lights': C.sample_lights(np.random.default_rng([C.SEED['D_heldout_light'], i]), 4, g['object']['c'])})
        return out
    if split == 'trainhq':  # the first 32 training geometries again: an independent second target replica (debiased train fit)
        return [C.sample_config(C.SEED['D_train'], i) for i in range(n)]
    return [C.sample_config(C.SEED[fam], i) for i in range(n)]


def d_eval_configs(cfgs):
    """Stage D image-evaluation configurations (fixed before evidence): the first 4 dielectric and the first 2 opaque held-out geometries."""
    diel = [i for i, c in enumerate(cfgs) if c['object']['kind'] == 'diel'][:4]
    opq = [i for i, c in enumerate(cfgs) if c['object']['kind'] == 'opaque'][:2]
    return diel + opq


def stage_Ddata(root, s):
    J = []
    for split, (fam, n, reps) in D_SPLITS.items():
        cf = [with_layout(c, c1_layout(root)) for c in d_configs(split)]
        (Path(root) / f'cfg_D_{split}.json').write_text(json.dumps(cf, indent=1))
        reps_list = [1] if split == 'trainhq' else list(range(reps))
        for i in range(len(cf)):
            for r in reps_list:
                J.append(f'stageC_d01.py {root} lighttab D_{split} cfg_D_{split}.json {i} {r} {sc(B["d_tab"][0], s)} {sc(B["d_tab"][1], s)}')
    write(root, 'Ddata', J)


def tags_from(root):
    c2 = json.loads((Path(root) / 'C2F' / 'stageC2.json').read_text())['decisions']
    return [f's{sd}' + ('_exc' if c2['D_use_exc'] else '') for sd in SEEDS], c2['D_use_exc']


def stage_Dtrain(root, s):
    tags, exc = tags_from(root)
    write(root, 'Dtrain', [f'trainD_d01.py {root} train {sd}' + (' exc' if exc else '') for sd in SEEDS])


def stage_Dexport(root, s):
    tags, exc = tags_from(root)
    write(root, 'Dexport', [f'trainD_d01.py {root} exportD {sd}' + (' exc' if exc else '') for sd in SEEDS])


def stage_Dro(root, s):
    """Image-level Stage D readouts of the evaluation configurations: [oracle r0, oracle r1, learned per seed, substitute per seed]."""
    tags, exc = tags_from(root)
    cfgs = json.loads((Path(root) / 'cfg_D_val.json').read_text())
    J = []
    for v in d_eval_configs(cfgs):
        tabs = [f'D_val/lt_{v:04d}_r0.npz', f'D_val/lt_{v:04d}_r1.npz'] + [f'D/tabL_{t}_v{v}.npz' for t in tags]
        if cfgs[v]['object']['kind'] == 'diel':
            tabs += [f'D/tabLsub_{t}_v{v}.npz' for t in tags]
        for k in (0, 1):
            J.append(f'stageC_d01.py {root} readoutcfg D_v{v} cfg_D_val.json {v} {k} {sc(B["d_ro_spp"], s)} ' + ' '.join(tabs))
    write(root, 'Dro', J)


def stage_Edata(root, s):
    (Path(root) / 'cfg_E.json').write_text(json.dumps([with_layout(c, c1_layout(root)) for c in C.e_sequence()], indent=1))
    J = []
    for f in range(len(C.e_sequence())):
        for r in (0, 1):
            J.append(f'stageC_d01.py {root} lighttab E cfg_E.json {f} {r} {sc(B["e_tab"][0], s)} {sc(B["e_tab"][1], s)}')
    write(root, 'Edata', J)


def stage_Eexport(root, s):
    d = json.loads((Path(root) / 'D' / 'stageD.json').read_text())
    write(root, 'Eexport', [f'trainD_d01.py {root} exportE {t[1:].split("_")[0]}' + (' exc' if t.endswith('_exc') else '') for t in d['decisions']['E_tags']])


def stage_Ero(root, s):
    """Per frame: [oracle r0, oracle r1, learned current per admitted tag, learned stale (frame-0 tables) per tag, oracle stale r0, r1]."""
    tags = json.loads((Path(root) / 'D' / 'stageD.json').read_text())['decisions']['E_tags']
    J = []
    for f in range(len(C.e_sequence())):
        tabs = [f'E/lt_{f:04d}_r0.npz', f'E/lt_{f:04d}_r1.npz'] + [f'E/tabL_{t}_f{f}.npz' for t in tags]
        tabs += [f'E/tabL_{t}_f0.npz@cfg_E.json:0' for t in tags] + ['E/lt_0000_r0.npz@cfg_E.json:0', 'E/lt_0000_r1.npz@cfg_E.json:0']
        for k in (0, 1):
            J.append(f'stageC_d01.py {root} readoutcfg E_f{f} cfg_E.json {f} {k} {sc(B["e_ro_spp"], s)} ' + ' '.join(tabs))
    write(root, 'Ero', J)


if __name__ == '__main__':
    root, stage = sys.argv[1], sys.argv[2]
    s = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    {'A': stage_A, 'C1': stage_C1, 'C1ro': stage_C1ro, 'C2data': stage_C2data, 'C2fit': stage_C2fit, 'C2exc': stage_C2exc, 'C2ro': stage_C2ro, 'Ddata': stage_Ddata, 'Dtrain': stage_Dtrain, 'Dexport': stage_Dexport,
     'Dro': stage_Dro, 'Edata': stage_Edata, 'Eexport': stage_Eexport, 'Ero': stage_Ero}[stage](root, s)
