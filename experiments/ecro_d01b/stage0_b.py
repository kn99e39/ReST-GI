"""WL119B (D01B) Stage 0: re-analysis of existing WL119A data (no new evidence; disclosed as WL119A re-analysis), run before the freeze.

  python stage0_b.py ROOT      (ROOT/wl119a -> the WL119A run root, read-only)  -> ROOT/stage0.json

  1 class2_by_roi   WL119A Stage C1 glass-outer-surface (x2 class 1 in WL119A naming = class 2 here) read error per ROI and layout
                    (stageC1.json, fixture S): eps, SE, share of HIGH, energy ratio, verdict -> the gated ROIs of Stage D
  2 caustic_rows    share of the room region's sum fa.fb (the debiased-error denominator of the C2 fits) carried by the floor patches
                    within 0.3 m of each light's caustic centre (C2_S, ECRO layout; per light and pooled; training / held-out)
  3 ss0_admission   WL119A C2 SPR fits (Ss full, Os full; seeds 1, 2; 10k half and 20k): held-out / training errors, doubling
                    ratios and the one-doubling extrapolation against the WL119A limits (the predeclared Stage F admission input)
  4 state_mismatch  the WL119A group-0 state (rays traced with the 8 group-0 light spheres present) versus the per-light state (light-
                    free tracing, light l's own sphere masked): per light, the E1-weighted share of glass and room state rays whose hit
                    differs, split into rays blocked by another light's sphere and rays aimed at light l's own sphere"""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402

NLIGHT, GROUP, NTRAIN = 160, 8, 128


def jdump(x, fn):
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(x, indent=1)); os.replace(tmp, fn)


def class2_by_roi(wl):
    d = json.loads((wl / 'C' / 'stageC1.json').read_text())
    out = {}
    for roi, v in d['fixtures']['S']['rois'].items():
        row = {'npix': v.get('npix')}
        for lay in ('coarse', 'refined', 'spr'):
            if lay not in v:
                continue
            c = v[lay].get('classes', {}).get('x2_class1')
            if c is None:
                continue
            row[lay] = {k: c.get(k) for k in ('eps', 'se', 'share_of_HIGH', 'energy_ratio', 'verdict', 'blocks')}
            row[lay]['all_classes_eps'] = v[lay].get('eps'); row[lay]['all_classes_verdict'] = v[lay].get('verdict')
        out[roi] = row
    gated = sorted(r for r, row in out.items() if any(isinstance(row.get(l), dict) and (row[l].get('share_of_HIGH') or 0) >= 0.01
                                                       for l in ('coarse', 'spr')))
    return {'per_roi': out, 'rois_with_class2_share_ge_0.01': gated, 'rule_class_min_share': d['rules'].get('class_min_share')}


def load_c2(wl, dset):
    d = wl / dset
    z0 = [np.load(d / f'lt_{i:04d}_r0.npz') for i in range(NLIGHT // GROUP)]
    z1 = [np.load(d / f'lt_{i:04d}_r1.npz') for i in range(NLIGHT // GROUP)]
    fa = np.concatenate([z['f'] for z in z0]).astype(np.float64); fb = np.concatenate([z['f'] for z in z1]).astype(np.float64)
    cfgs = []
    for z in z0:
        cf = json.loads(str(z['cfg']))
        for l in cf['lights']:
            c1 = dict(cf); c1['lights'] = [l]; cfgs.append(c1)
    g0 = {k: z0[0][k] for k in ('hit', 'dbin', 'cz', 'pc', 'pn', 'pt', 'parea', 'pmat')}
    return fa, fb, cfgs, g0


def caustic_rows(wl):
    fa, fb, cfgs, g0 = load_c2(wl, 'C2_S')
    pm = np.asarray(g0['pmat']); pc = np.asarray(g0['pc'])
    room = np.isin(pm, [C.MAT[k] for k in ('floor', 'back', 'left', 'right', 'ceiling')]); floor = pm == C.MAT['floor']
    share = []; num_c = []; num_r = []
    for li, cfg in enumerate(cfgs):
        k = C.caustic_centre(cfg['object']['c'], cfg['lights'][0]['pos'])
        cm = floor & (np.hypot(pc[:, 0] - k[0], pc[:, 2] - k[2]) <= 0.3)
        p = (fa[li] * fb[li]).sum(axis=(1, 2))
        num_c.append(p[cm].sum()); num_r.append(p[room].sum()); share.append(p[cm].sum() / max(p[room].sum(), 1e-300))
    share = np.array(share)
    tr, ho = slice(0, NTRAIN), slice(NTRAIN, NLIGHT)
    return {'pooled_all': float(np.sum(num_c) / np.sum(num_r)), 'pooled_train': float(np.sum(num_c[tr]) / np.sum(num_r[tr])),
            'pooled_heldout': float(np.sum(num_c[ho]) / np.sum(num_r[ho])),
            'per_light_q10_q50_q90': [float(np.quantile(share, q)) for q in (0.1, 0.5, 0.9)], 'caustic_radius_m': 0.3}


def ss0_admission(wl):
    d = wl / 'C2F'
    out = {}
    for sset in ('Ss', 'Os', 'S', 'O'):
        for seed in (1, 2):
            fn = d / f'fit_{sset}_full_s{seed}.json'
            if not fn.exists():
                continue
            z = json.loads(fn.read_text())
            row = {}
            for split in ('train', 'heldout'):
                if split in z:
                    row[split] = {r: z[split][r]['rel_rms_debiased'] for r in z[split] if isinstance(z[split][r], dict) and 'rel_rms_debiased' in z[split][r]}
            half = d / f'fit_{sset}_full_s{seed}_half.json'
            if half.exists():
                h = json.loads(half.read_text())
                for split in ('train', 'heldout'):
                    if split in h and split in row:
                        row[split + '_doubling_ratio'] = {r: row[split][r] / max(h[split][r]['rel_rms_debiased'], 1e-12)
                                                          for r in row[split] if r in h[split] and isinstance(h[split][r], dict)}
                        row[split + '_one_more_doubling'] = {r: row[split][r] * row[split + '_doubling_ratio'][r] for r in row[split + '_doubling_ratio']}
            out[f'{sset}_s{seed}'] = row
    # WL119A C2 limits: all / room <= max(0.05, O + 0.02) with O the matching opaque fit; glass <= 0.10
    lim = {}
    for sset, oset in (('Ss', 'Os'), ('S', 'O')):
        o = [out[f'{oset}_s{s}']['heldout'] for s in (1, 2) if f'{oset}_s{s}' in out]
        if o:
            lim[sset] = {'all': max(0.05, max(x['all'] for x in o) + 0.02), 'room': max(0.05, max(x['room'] for x in o) + 0.02), 'glass': 0.10}
    out['limits'] = lim
    reach = {}
    for seed in (1, 2):
        r = out.get(f'Ss_s{seed}', {})
        if 'heldout_one_more_doubling' in r and 'Ss' in lim:
            reach[f'seed{seed}'] = {k: bool(r['heldout_one_more_doubling'][k] <= lim['Ss'][k]) for k in lim['Ss'] if k in r['heldout_one_more_doubling']}
    out['Ss_pass_reachable_by_one_more_doubling'] = reach
    return out


def state_mismatch(root, wl):
    import tracer_b as TB
    import eprep_b as EP
    fa, fb, cfgs, g0 = load_c2(wl, 'C2_S')
    ctx = TB.Ctx(EP.fix_cfg('coarse', 'diel'), None, 32, root=str(root / 'C'))
    hit, dbin, cz, o, w, tt, ok = EP.state_rays_full(ctx)
    hit_g0 = np.asarray(g0['hit']).reshape(-1)
    hf = hit.reshape(-1); czf = np.asarray(cz, np.float64).reshape(-1)
    lights = C.c2_lights(NLIGHT)
    g0_ids = list(range(GROUP))
    blk = {i: EP.blocked_by(o, w, tt, lights[i]) & ok for i in range(NLIGHT)}
    any_g0 = np.zeros_like(ok)
    for i in g0_ids:
        any_g0 |= blk[i]
    nrect = ctx.L.NRECT
    wt = np.where(hf >= 0, czf, 0.0)
    rows = {'free_vs_g0_hit_differs_share': float((wt * (hf != hit_g0)).sum() / wt.sum()),
            'g0_blocked_rays_explain_difference': float(((hf != hit_g0) & ~any_g0).sum())}
    per = []
    for li in range(NLIGHT):
        own = blk[li]; other_g0 = any_g0 & ~own
        hl = np.where(own, -1, hf)
        diff = hl != hit_g0
        per.append({'light': li, 'share_all': float((wt * diff).sum() / wt.sum()),
                    'share_other_g0_spheres': float((wt * (diff & other_g0)).sum() / wt.sum()),
                    'share_own_sphere': float((wt * (diff & own)).sum() / wt.sum()),
                    'share_glass_rays': float((wt * diff)[nrect * C.K:].sum() / max(wt[nrect * C.K:].sum(), 1e-300))})
    arr = np.array([p['share_all'] for p in per])
    rows['per_light_share_all_q10_q50_q90_max'] = [float(np.quantile(arr, q)) for q in (0.1, 0.5, 0.9)] + [float(arr.max())]
    rows['heldout_mean_share_all'] = float(arr[NTRAIN:].mean()); rows['train_mean_share_all'] = float(arr[:NTRAIN].mean())
    rows['per_light'] = per
    return rows


def main(root):
    wl = root / 'wl119a'
    fn = root / 'stage0.json'
    R = {'note': 'WL119B Stage 0: re-analysis of existing WL119A data before the freeze (no new evidence)'}
    R['class2_by_roi'] = class2_by_roi(wl)
    R['caustic_rows'] = caustic_rows(wl)
    R['ss0_admission'] = ss0_admission(wl)
    R['state_mismatch'] = state_mismatch(root, wl)
    jdump(R, fn)
    print(json.dumps({k: (v if k != 'state_mismatch' else {a: b for a, b in v.items() if a != 'per_light'}) for k, v in R.items()
                      if k != 'class2_by_roi'}, indent=1)[:6000], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
    sys.stdout.flush()
    os._exit(0)
