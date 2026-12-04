"""WL119A (D01) Stage C1 / C2 / D / E analysis and the frozen automatic decisions (CPU; numpy).

  python analyzeC_d01.py ROOT C1      -> ROOT/C/stageC1.json
  python analyzeC_d01.py ROOT C2      -> ROOT/C2F/stageC2.json   (EXC trigger, EXC admission, Stage D admission)
  python analyzeC_d01.py ROOT D       -> ROOT/D/stageD.json      (per-seed learned criteria, Stage E seeds)
  python analyzeC_d01.py ROOT E       -> ROOT/E/stageE.json
Frozen rules: protocol/d01.json (stage_C1, stage_C2, stage_D, stage_E); the constants below are those rules.

Image-level representation error (every stage): 8 x 8 block, debiased relative RMS of a HIGH estimate x against the camera HIGH
target h (R1 events >= 3 of the complete estimator Q) from two independent replica pairs (x from table replica r0 read with camera seed
0 against h from camera seed 0; x from replica r1 / the second learned seed read with camera seed 1 against h from camera seed 1);
bootstrap SE over blocks."""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import metrics_d01 as Mx  # noqa: E402

K_TOT, K_LOW, K_HIGH, K_DMEDH, K_ADDR = 0, [1, 2, 3, 4], [5, 6], 7, [8, 9, 10]
ROIS = ('receiver', 'floor_caustic', 'floor_near', 'floor_far', 'walls', 'ceiling', 'object')
MINPIX = 64
C1R = {'tol': 0.05, 'se_max': 0.015, 'parity': 0.02, 'stale_ratio_min': 2.0, 'class_min_share': 0.01}
C2R = {'tol_fit': 0.05, 'parity': 0.02, 'tol_glass': 0.10, 'img_parity': 0.02,
       'srcenc_bin_tol': 0.10, 'srcenc_patch_tol': 0.05, 'srcenc_flux_tol': 0.05, 'doubling_ratio_min': 0.90}
DR = {'gen_ratio_max': 1.5, 'ratio_floor': 0.02, 'field_tol': 0.10, 'img_tol': 0.05, 'img_parity': 0.03, 'signal_se': 2.0}
ER = {'slope': (0.75, 1.25), 'corr_min': 0.8, 'stale_ratio_min': 2.0, 'stale_material_min': 0.05, 'revisit_max': 1e-6,
      'contract_max': 1e-5}
SEEDS = (11901, 11902)


def jdump(x, fn):
    fn = Path(fn); tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(x, indent=1, default=float)); os.replace(tmp, fn)


def high(dec):
    return dec[..., K_HIGH, :].sum(-2).astype(np.float64)


def rd_all(rd, t):
    return rd[..., t, :, :].sum(-2).astype(np.float64)


class Pool:
    """Accumulates block arrays of (x1, h1, x2, h2) over several images, then gives the pooled debiased error and bootstrap SE."""

    def __init__(self):
        self.a, self.b, self.c, self.d, self.w = [], [], [], [], []

    def add(self, x1, h1, x2, h2, m):
        if m.sum() < MINPIX:
            return
        a, w = Mx.blocks(x1, m); b, _ = Mx.blocks(h1, m); c, _ = Mx.blocks(x2, m); d, _ = Mx.blocks(h2, m)
        self.a.append(a); self.b.append(b); self.c.append(c); self.d.append(d); self.w.append(w)

    def value(self, boot=200, seed=0):
        if not self.w:
            return {'eps': None, 'se': None, 'blocks': 0}
        a, b, c, d, w = (np.concatenate(v) for v in (self.a, self.b, self.c, self.d, self.w))
        num = w * (a - b) * (c - d); den = w * b * d

        def val(i):
            dd = den[i].sum()
            return math.sqrt(max(num[i].sum(), 0.0) / dd) if dd > 0 else float('nan')
        rng = np.random.default_rng(seed)
        bs = [val(rng.integers(0, len(w), len(w))) for _ in range(boot)]
        # integrated energy over the ROI (descriptive, not a rule): estimate total / target total, both pairs pooled; blocks are
        # pixel means weighted by their pixel counts, so sum(w * mean) is the ROI pixel sum
        et = float((w * b).sum() + (w * d).sum())
        return {'eps': val(np.arange(len(w))), 'se': float(np.nanstd(bs)), 'blocks': int(len(w)),
                'signed_sq': float(num.sum() / den.sum()) if den.sum() > 0 else None,
                'energy_ratio': float(((w * a).sum() + (w * c).sum()) / et) if et > 0 else None}


def eps_one(x1, h1, x2, h2, m):
    p = Pool(); p.add(x1, h1, x2, h2, m); return p.value()


def verdict(e, tol, se_max):
    if e['eps'] is None:
        return 'NOT_EVALUABLE'
    if e['eps'] <= tol and e['se'] <= se_max:
        return 'ADEQUATE'
    if e['eps'] - 2 * e['se'] > tol:
        return 'INADEQUATE'
    return 'PRECISION_LIMITED'


def load_ro(root, name):
    z = [np.load(root / 'C' / f'ro_{name}_s{k}.npz') for k in (0, 1)]
    cfg = json.loads(str(z[0]['cfg']))
    rois = C.rois(z[0]['cls'], z[0]['P'], cfg)
    return z, rois, cfg


# ------------------------------------------------------------------------------------------------------------------- C1
def table_eps(z, h0, h1, m, ta, tb):
    xa, xb = rd_all(z[0]['rd'], ta), rd_all(z[1]['rd'], tb)
    e = eps_one(xa, h0, xb, h1, m)
    e['verdict'] = verdict(e, C1R['tol'], C1R['se_max'])
    e['table_noise_one_replica'] = Mx.noise_floor(rd_all(z[0]['rd'], ta), rd_all(z[0]['rd'], tb), m)
    e['plain_rel_rms_noisy'] = Mx.rel_rms_noisy(xa, h1, m)
    e['signed_bias'] = float((Mx.lum(xa)[m].sum() + Mx.lum(xb)[m].sum()) / (Mx.lum(h0)[m].sum() + Mx.lum(h1)[m].sum()) - 1)
    # the x2-class split: 0 non-dielectric surface, 1 dielectric outer surface (glass-surface table)
    cls = {}
    for c in (0, 1):
        hc0 = z[0]['dec'][..., K_ADDR[c], :].astype(np.float64); hc1 = z[1]['dec'][..., K_ADDR[c], :].astype(np.float64)
        share = float(Mx.lum(hc0 + hc1)[m].sum() / max(Mx.lum(h0 + h1)[m].sum(), 1e-30))
        ec = eps_one(z[0]['rd'][..., ta, c, :].astype(np.float64), hc0, z[1]['rd'][..., tb, c, :].astype(np.float64), hc1, m)
        ec['share_of_HIGH'] = share
        ec['verdict'] = verdict(ec, C1R['tol'], C1R['se_max']) if share >= C1R['class_min_share'] else 'NOT_MATERIAL'
        cls[f'x2_class{c}'] = ec
    c3 = z[0]['dec'][..., K_ADDR[2], :].astype(np.float64) + z[1]['dec'][..., K_ADDR[2], :]
    cls['x2_class_backface_share_of_HIGH'] = float(Mx.lum(c3)[m].sum() / max(Mx.lum(h0 + h1)[m].sum(), 1e-30))
    e['classes'] = cls
    return e


def stage_C1(root):
    """Oracle output representation at fixed geometry: coarse (ECRO layout), uniform 4 x 4 table refinement (attribution only) and the
    SPR layout (the predeclared dielectric-object surface refinement candidate), each with two independent table replicas; stale vs rebuilt."""
    out = {'rules': C1R, 'fixtures': {}}
    for fix in ('S', 'O'):
        R = {'rois': {}}
        for src, labs in ((f'C1_{fix}', (('coarse', 0, 1), ('refined', 2, 3))), (f'C1_{fix}_spr', (('spr', 0, 1),))):
            z, rois, cfg = load_ro(root, src)
            h0, h1 = high(z[0]['dec']), high(z[1]['dec'])
            R[f'miss_fraction_{src}'] = [z[k]['miss'].tolist() for k in (0, 1)]
            for name in ROIS:
                m = rois[name]
                if m.sum() < MINPIX:
                    continue
                x = R['rois'].setdefault(name, {'npix': int(m.sum())})
                for lab, ta, tb in labs:
                    x[lab] = table_eps(z, h0, h1, m, ta, tb)
                x[f'camera_noise_one_seed_{src}'] = Mx.noise_floor(h0, h1, m)
                x[f'HIGH_share_of_total_{src}'] = float(Mx.lum(h0 + h1)[m].sum() / Mx.lum(z[0]['dec'][..., K_TOT, :] + z[1]['dec'][..., K_TOT, :])[m].sum())
        out['fixtures'][fix] = R
    # stale (S tables read on the moved geometry) vs rebuilt (S_moved tables), coarse layout
    z, rois, cfg = load_ro(root, 'C1_S_moved')
    h0, h1 = high(z[0]['dec']), high(z[1]['dec'])
    st = {}
    for name in ROIS:
        m = rois[name]
        if m.sum() < MINPIX:
            continue
        cur = eps_one(rd_all(z[0]['rd'], 0), h0, rd_all(z[1]['rd'], 1), h1, m)
        sta = eps_one(rd_all(z[0]['rd'], 2), h0, rd_all(z[1]['rd'], 3), h1, m)
        st[name] = {'rebuilt': cur, 'stale': sta, 'stale_over_rebuilt': sta['eps'] / max(cur['eps'], 1e-12) if cur['eps'] is not None else None}
    out['S_moved'] = st
    S, O = out['fixtures']['S']['rois'], out['fixtures']['O']['rois']

    def parity(lab):
        eS, eO = S['receiver'][lab], O['receiver'][lab]
        return bool(eS['eps'] is not None and eO['eps'] is not None and eS['se'] <= C1R['se_max'] and
                    eS['eps'] <= max(C1R['tol'], eO['eps'] + C1R['parity']))
    d = {f'{lab}_{f}_receiver_verdict': (S if f == 'S' else O)['receiver'][lab]['verdict'] for lab in ('coarse', 'refined', 'spr') for f in ('S', 'O')}
    for lab in ('coarse', 'refined', 'spr'):
        d[f'{lab}_S_receiver_parity'] = parity(lab)
        d[f'glass_surface_table_verdict_{lab}'] = S['receiver'][lab]['classes']['x2_class1']['verdict']
    d['stale_ratio_receiver'] = st['receiver']['stale_over_rebuilt']
    d['stale_distinguishable'] = bool(st['receiver']['stale_over_rebuilt'] is not None and st['receiver']['stale_over_rebuilt'] >= C1R['stale_ratio_min'])
    # frozen layout rule: the ECRO coarse layout if it is within dielectric parity; otherwise the SPR extension if SPR is; otherwise
    # no admissible layout (representation boundary; the uniform 4 x 4 refinement attributes the loss but is not a candidate)
    d['layout'] = 'coarse' if d['coarse_S_receiver_parity'] else ('spr' if d['spr_S_receiver_parity'] else None)
    d['extension_used'] = 'SPR' if d['layout'] == 'spr' else None
    d['C1_admits_D'] = d['layout'] is not None
    d['C1_boundary'] = None if d['C1_admits_D'] else (
        'spatial averaging outside the dielectric-object surface (uniform 4x4 within parity)' if d['refined_S_receiver_parity'] else 'not resolved by 4x4 refinement')
    out['decisions'] = d
    jdump(out, root / 'C' / 'stageC1.json')
    print(json.dumps(d, indent=1))


# ------------------------------------------------------------------------------------------------------------------- C2
def fit_val(root, fix, var, region, split='heldout'):
    """Maximum over the fitted seeds (full / exc: seeds 1 and 2; local / global diagnostics: seed 1)."""
    vals = []
    for s in ((1,) if var in ('local', 'global') else (1, 2)):
        fn = root / 'C2F' / f'fit_{fix}_{var}_s{s}.json'
        if not fn.exists():
            return None
        r = json.loads(fn.read_text())[split].get(region)
        vals.append(r['rel_rms_debiased'] if r else None)
    return None if any(v is None for v in vals) else max(vals)


def c2_image(root, var, prefix='C2'):
    """Image-level check of the fitted held-out tables (lights 128-131): pooled over the four lights (prefix C2: ECRO layout; C2s: SPR).
    Oracle: the independent replicas r0 / r1 read with camera seeds 0 / 1. Fit: the fitted tables are deterministic, so each seed's table
    is paired with itself across the two camera seeds (as the learned tables of Stage D); 'fit' = the seed with the larger error (max over
    seeds, as the field-level metric)."""
    res = {}
    for fix in ('S', 'O'):
        if var == 'exc' and fix == 'O':
            continue
        pools = {}
        for li in (128, 129, 130, 131):
            fn = root / 'C' / f'ro_{prefix}_{fix}_l{li}_{var}_s0.npz'
            if not fn.exists():
                break
            z, rois, cfg = load_ro(root, f'{prefix}_{fix}_l{li}_{var}')
            h0, h1 = high(z[0]['dec']), high(z[1]['dec'])
            for name in ROIS:
                m = rois[name]
                for lab, (ta, tb) in (('oracle', (0, 1)), ('fit_s1', (2, 2)), ('fit_s2', (3, 3))):
                    pools.setdefault((name, lab), Pool()).add(rd_all(z[0]['rd'], ta), h0, rd_all(z[1]['rd'], tb), h1, m)
        r = {}
        for (name, lab), p in pools.items():
            r.setdefault(name, {})[lab] = p.value()
        for x in r.values():
            ev = [(s, x[f'fit_s{s}']) for s in (1, 2) if f'fit_s{s}' in x]
            if not ev:
                continue
            if any(e['eps'] is None or not math.isfinite(e['eps']) for _, e in ev):
                x['fit'] = {'eps': None, 'se': None, 'blocks': 0, 'seed': None}
            else:
                s, e = max(ev, key=lambda t: t[1]['eps'])
                x['fit'] = dict(e, seed=s)
        res[fix] = r
    return res


def stage_C2(root):
    """Existing factorization on the existing ECRO layout (S / O; EXC as its single conditional extension), and, when C1 selected SPR,
    the same factorization on the SPR layout (Ss / Os: the layout Stage D would use; no EXC there, at most one extension)."""
    out = {'rules': C2R}
    regions = ('all', 'room', 'glass', 'floor_caustic')
    names = [('S', 'full'), ('S', 'local'), ('S', 'global'), ('S', 'exc'), ('O', 'full'), ('O', 'local'), ('O', 'global'), ('Ss', 'full'), ('Os', 'full')]
    out['fits'] = {f'{fix}_{v}': {r: {'heldout': fit_val(root, fix, v, r), 'train': fit_val(root, fix, v, r, 'train')} for r in regions}
                   for fix, v in names}
    out['fit_convergence'] = {fn.name: json.loads(fn.read_text()).get('loss_last_vs_prev_1000') for fn in sorted((root / 'C2F').glob('fit_*.json'))
                              if not fn.name.endswith('_half.json')}
    # step-doubling convergence control: seed-1 held-out error at the full step budget over the same seed at half the steps, per rule
    # region; a fit still improving by more than 10 % per doubling of the steps (ratio < doubling_ratio_min) is not converged
    sd = {}
    for fn in sorted((root / 'C2F').glob('fit_*_s1_half.json')):
        fix, v = fn.name.split('_')[1:3]
        full = root / 'C2F' / f'fit_{fix}_{v}_s1.json'
        if not full.exists():
            continue
        jh, jf = json.loads(fn.read_text()), json.loads(full.read_text())
        regs = ('all', 'room') + (('glass',) if fix in ('S', 'Ss') else ())
        rr = {}
        for r in regs:
            eh, ef = (jh['heldout'].get(r) or {}).get('rel_rms_debiased'), (jf['heldout'].get(r) or {}).get('rel_rms_debiased')
            rr[r] = {'e_half_steps': eh, 'e_full_steps': ef, 'ratio': ef / eh if eh and ef is not None else None}
        ratios = [x['ratio'] for x in rr.values() if x['ratio'] is not None]
        sd[f'{fix}_{v}'] = {'regions': rr, 'steps': [jh['steps'], jf['steps']], 'min_ratio': min(ratios) if ratios else None,
                            'still_improving': bool(ratios and min(ratios) < C2R['doubling_ratio_min'])}
    out['step_doubling'] = sd
    f = lambda fix, v, r: out['fits'][f'{fix}_{v}'][r]['heldout']
    sencfn = root / 'C2F' / 'srcenc_S.json'
    se = json.loads(sencfn.read_text())['median'] if sencfn.exists() else None
    out['srcenc_median'] = se
    d = {}
    c1 = json.loads((root / 'C' / 'stageC1.json').read_text())['decisions']
    d['layout'] = c1['layout']

    def o_ok(o):
        a, r = f(o, 'full', 'all'), f(o, 'full', 'room')
        return bool(a is not None and r is not None and a <= C2R['tol_fit'] and r <= C2R['tol_fit'])

    def s_ok(s, v, o):
        a, r, g = f(s, v, 'all'), f(s, v, 'room'), f(s, v, 'glass')
        oa, orr = f(o, 'full', 'all'), f(o, 'full', 'room')
        if a is None or oa is None:
            return None
        return bool(a <= max(C2R['tol_fit'], oa + C2R['parity']) and r <= max(C2R['tol_fit'], orr + C2R['parity']) and g <= C2R['tol_glass'])
    # existing ECRO layout
    d['O_full_ok'] = o_ok('O')
    d['S_full_ok'] = s_ok('S', 'full', 'O')
    glass_fail = bool(d['O_full_ok'] and d['S_full_ok'] is False and f('S', 'full', 'glass') is not None and f('S', 'full', 'glass') > C2R['tol_glass'])
    d['EXC_needed'] = glass_fail
    d['EXC_trigger'] = glass_fail          # EXC is evaluated on the ECRO layout whatever layout C1 selected
    if (root / 'C2F' / 'fit_S_exc_s1.json').exists():
        ok = s_ok('S', 'exc', 'O')
        better = (f('S', 'exc', 'room') is not None and f('S', 'exc', 'room') < f('S', 'full', 'room') and f('S', 'exc', 'glass') < f('S', 'full', 'glass'))
        d['EXC_admitted'] = bool(ok and better) if ok is not None else None
    else:
        d['EXC_admitted'] = False
    # SPR layout (Stage D layout when C1 selected SPR)
    if c1['layout'] == 'spr':
        d['Os_full_ok'] = o_ok('Os')
        d['Ss_full_ok'] = s_ok('Ss', 'full', 'Os')
    d['boundary_two_extensions'] = bool(c1['layout'] == 'spr' and d.get('Ss_full_ok') is False and d['EXC_admitted'])
    if se:
        flux_ok = abs(se['flux_ratio_exc_over_probe'] - 1) <= C2R['srcenc_flux_tol']
        if se['rel_rms_debiased'] <= C2R['srcenc_bin_tol'] and flux_ok:
            d['source_encoding'] = 'SUPPORTED'
        elif se['patch_rel_rms_debiased'] <= C2R['srcenc_patch_tol'] and flux_ok:
            d['source_encoding'] = 'CONDITIONAL (bin-level loss; patch-level and flux preserved)'
        else:
            d['source_encoding'] = 'NOT SUPPORTED'
    # image-level checks (if the readouts exist)
    out['image_full'] = c2_image(root, 'full')
    if (root / 'C' / 'ro_C2_S_l128_exc_s0.npz').exists():
        out['image_exc'] = c2_image(root, 'exc')
    if (root / 'C' / 'ro_C2s_S_l128_full_s0.npz').exists():
        out['image_spr'] = c2_image(root, 'full', 'C2s')

    def img_ok(img, fix):
        r = img.get(fix, {}).get('receiver')
        if not r or r['fit']['eps'] is None:
            return None
        return bool(r['fit']['eps'] <= max(C2R['tol_fit'], r['oracle']['eps'] + C2R['img_parity']))
    d['image_full_S_ok'] = img_ok(out['image_full'], 'S'); d['image_full_O_ok'] = img_ok(out['image_full'], 'O')
    if 'image_exc' in out:
        d['image_exc_S_ok'] = img_ok(out['image_exc'], 'S')
    if 'image_spr' in out:
        d['image_spr_S_ok'] = img_ok(out['image_spr'], 'S'); d['image_spr_O_ok'] = img_ok(out['image_spr'], 'O')
    # Stage D admission on the layout C1 selected: ECRO layout -> O_full_ok and (S_full_ok or EXC admitted); SPR layout -> Os_full_ok and
    # Ss_full_ok (no EXC on SPR); no layout -> not admitted
    if c1['layout'] == 'spr':
        d['D_use_exc'] = False
        d['C2_admits_D'] = bool(d['Os_full_ok'] and d['Ss_full_ok'])
    else:
        d['D_use_exc'] = bool(d['EXC_admitted'] and not d['S_full_ok'])
        d['C2_admits_D'] = bool(c1['layout'] == 'coarse' and d['O_full_ok'] and (d['S_full_ok'] or d['EXC_admitted']))
    d['C2_boundary'] = (None if d['C2_admits_D'] else
                        'no admissible C1 layout' if c1['layout'] is None else
                        ('SPR and EXC both required (two extensions)' if d['boundary_two_extensions'] else
                         ('factorization on the SPR layout' if c1['layout'] == 'spr' else 'factorization on the ECRO layout')))
    out['decisions'] = d
    jdump(out, root / 'C2F' / 'stageC2.json')
    print(json.dumps(d, indent=1))


# ------------------------------------------------------------------------------------------------------------------- D
def stage_D(root):
    c2 = json.loads((root / 'C2F' / 'stageC2.json').read_text())
    exc = c2['decisions']['D_use_exc']
    tags = [f's{s}' + ('_exc' if exc else '') for s in SEEDS]
    out = {'rules': DR, 'exc': exc, 'seeds': {}}
    cfgs = json.loads((root / 'cfg_D_val.json').read_text())
    import plan_d01 as PL  # noqa: E402
    evs = PL.d_eval_configs(cfgs)
    # image level: pooled over the dielectric eval configurations and over the opaque ones
    img = {}
    for kind in ('diel', 'opaque'):
        pools = {}
        for v in evs:
            if cfgs[v]['object']['kind'] != kind:
                continue
            z, rois, cfg = load_ro(root, f'D_v{v}')
            h0, h1 = high(z[0]['dec']), high(z[1]['dec'])
            nt = z[0]['rd'].shape[2]
            for name in ROIS:
                m = rois[name]
                pools.setdefault((name, 'oracle'), Pool()).add(rd_all(z[0]['rd'], 0), h0, rd_all(z[1]['rd'], 1), h1, m)
                for si, tg in enumerate(tags):
                    # learned tables are deterministic: replica pair = (seed's table, camera seed 0) x (same table, camera seed 1)
                    pools.setdefault((name, f'L_{tg}'), Pool()).add(rd_all(z[0]['rd'], 2 + si), h0, rd_all(z[1]['rd'], 2 + si), h1, m)
                    if kind == 'diel' and nt > 4:
                        pools.setdefault((name, f'subst_{tg}'), Pool()).add(rd_all(z[0]['rd'], 4 + si), h0, rd_all(z[1]['rd'], 4 + si), h1, m)
        r = {}
        for (name, lab), p in pools.items():
            r.setdefault(name, {})[lab] = p.value()
        img[kind] = r
    out['image'] = img
    pass_seeds = []
    for si, tg in enumerate(tags):
        fn = root / 'D' / f'train_{tg}.json'
        if not fn.exists():
            out['seeds'][tg] = {'status': 'NOT_RUN'}
            continue
        T = json.loads(fn.read_text())
        g = lambda split, key: (T[split].get(key) or {}).get('rel_rms_debiased')
        x = {'val': {k: g('val', k) for k in ('diel/all', 'diel/room', 'diel/glass', 'diel/floor_caustic', 'opaque/all', 'opaque/room', 'any/all')},
             'trainhq': {k: g('trainhq', k) for k in ('diel/all', 'diel/room', 'opaque/all', 'any/all')},
             'src': {k: g('src', k) for k in ('diel/all', 'diel/room', 'opaque/all', 'any/all')},
             'train_s': T['train_s'], 'params': T['params'], 'final_loss': T['log'][-1]['loss'] if T['log'] else None}
        crit = {}
        tr = x['trainhq']
        den = max(tr['any/all'] or 0.0, DR['ratio_floor'])     # denominator floor: a near-zero debiased training fit cannot inflate the ratio
        crit['geometry_generalization'] = bool(x['val']['any/all'] is not None and x['val']['any/all'] <= DR['gen_ratio_max'] * den)
        crit['source_generalization'] = bool(x['src']['any/all'] is not None and x['src']['any/all'] <= DR['gen_ratio_max'] * den)
        crit['field_quality_diel'] = bool(x['val']['diel/room'] is not None and x['val']['diel/room'] <= DR['field_tol'])
        crit['field_quality_opaque'] = bool(x['val']['opaque/room'] is not None and x['val']['opaque/room'] <= DR['field_tol'])
        for kind in ('diel', 'opaque'):
            rr = img[kind].get('receiver', {})
            eL, eO = rr.get(f'L_{tg}'), rr.get('oracle')
            crit[f'image_{kind}'] = bool(eL and eO and eL['eps'] is not None and eL['eps'] <= max(DR['img_tol'], eO['eps'] + DR['img_parity']))
        rr = img['diel'].get('receiver', {})
        eL, eS = rr.get(f'L_{tg}'), rr.get(f'subst_{tg}')
        crit['dielectric_signal'] = bool(eL and eS and eS['eps'] - eL['eps'] >= DR['signal_se'] * math.hypot(eL['se'], eS['se']))
        x['criteria'] = crit
        x['pass'] = bool(all(crit.values()))
        if x['pass']:
            pass_seeds.append(tg)
        out['seeds'][tg] = x
    e_tags = list(tags) if os.environ.get('D01_DEV_FORCE_E') == '1' else pass_seeds     # development only: exercise Stage E code
    out['decisions'] = {'pass_seeds': pass_seeds, 'E_tags': e_tags,
                        'learned_HIGH': 'SUPPORTED' if len(pass_seeds) == len(tags) else ('CONDITIONAL (one seed)' if pass_seeds else 'NOT SUPPORTED')}
    jdump(out, root / 'D' / 'stageD.json')
    print(json.dumps(out['decisions'], indent=1))


# ------------------------------------------------------------------------------------------------------------------- E
def debiased_slope_corr(dx0, dx1, dh0, dh1, w):
    """Slope of the learned change on the reference change and their correlation with the camera noise removed: the learned
    readouts dx0 / dx1 and the targets dh0 / dh1 come from camera seeds 0 / 1 (dx_k and dh_k share camera paths)."""
    s = float((w * dx0 * dh1).sum() / max((w * dh0 * dh1).sum(), 1e-300))
    c = lambda a, b: float((w * (a - (w * a).sum() / w.sum()) * (b - (w * b).sum() / w.sum())).sum())
    vx, vh = c(dx0, dx1), c(dh0, dh1)
    corr = c(dx0, dh1) / math.sqrt(vx * vh) if vx > 0 and vh > 0 else float('nan')
    return s, corr


def stage_E(root):
    d = json.loads((root / 'D' / 'stageD.json').read_text())
    tags = d['decisions']['E_tags']
    out = {'rules': ER, 'tags': tags, 'frames': {}}
    if not tags:
        out['status'] = 'NOT_RUN (no learned candidate admitted by Stage D)'
        jdump(out, root / 'E' / 'stageE.json'); print(out['status']); return
    nf = len(json.loads((root / 'cfg_E.json').read_text()))
    # table order of every frame readout: oracle r0, oracle r1, [learned current per tag], [learned stale (frame 0) per tag],
    # oracle stale r0, r1
    nt = len(tags)
    base = {}
    for f in range(nf):
        z, rois, cfg = load_ro(root, f'E_f{f}')
        base[f] = (z, rois)
    z0, r0 = base[0]
    H0 = (high(z0[0]['dec']), high(z0[1]['dec']))
    X0 = {tg: (rd_all(z0[0]['rd'], 2 + i), rd_all(z0[1]['rd'], 2 + i)) for i, tg in enumerate(tags)}
    per = {}
    track = {tg: {'a': [], 'b': [], 'c': [], 'd': [], 'w': []} for tg in tags}
    for f in range(nf):
        z, rois = base[f]
        h = (high(z[0]['dec']), high(z[1]['dec']))
        m = rois['receiver']
        x = {'oracle': eps_one(rd_all(z[0]['rd'], 0), h[0], rd_all(z[1]['rd'], 1), h[1], m),
             'oracle_stale': eps_one(rd_all(z[0]['rd'], 2 + 2 * nt), h[0], rd_all(z[1]['rd'], 3 + 2 * nt), h[1], m)}
        for i, tg in enumerate(tags):
            x[f'L_{tg}'] = eps_one(rd_all(z[0]['rd'], 2 + i), h[0], rd_all(z[1]['rd'], 2 + i), h[1], m)
            x[f'Lstale_{tg}'] = eps_one(rd_all(z[0]['rd'], 2 + nt + i), h[0], rd_all(z[1]['rd'], 2 + nt + i), h[1], m)
            if f > 0:
                mm = m & r0['receiver']
                dx = [rd_all(z[k]['rd'], 2 + i) - X0[tg][k] for k in (0, 1)]
                dh = [h[k] - H0[k] for k in (0, 1)]
                bl = [Mx.blocks(a, mm) for a in dx + dh]
                w = bl[0][1]
                sl, co = debiased_slope_corr(bl[0][0], bl[1][0], bl[2][0], bl[3][0], w)
                x[f'dH_{tg}'] = {'slope': sl, 'corr': co}
                T = track[tg]; T['a'].append(bl[0][0]); T['b'].append(bl[1][0]); T['c'].append(bl[2][0]); T['d'].append(bl[3][0]); T['w'].append(w)
        # caustic ROI and total composite (physical LOW + EMITVIS-free HIGH) for the record
        for name in ('floor_caustic', 'floor_near'):
            mm = rois[name]
            if mm.sum() >= MINPIX:
                x[name] = {lab: eps_one(rd_all(z[0]['rd'], t0), h[0], rd_all(z[1]['rd'], t1), h[1], mm)
                           for lab, t0, t1 in [('oracle', 0, 1)] + [(f'L_{tg}', 2 + i, 2 + i) for i, tg in enumerate(tags)]}
        per[f] = x
    out['frames'] = per
    dec = {}
    for i, tg in enumerate(tags):
        T = track[tg]
        a, b, c, dd, w = (np.concatenate(T[k]) for k in ('a', 'b', 'c', 'd', 'w'))
        sl, co = debiased_slope_corr(a, b, c, dd, w)
        mat = [f for f in range(1, nf) if per[f]['oracle_stale']['eps'] is not None and per[f]['oracle_stale']['eps'] >= ER['stale_material_min']]
        ratios = [per[f][f'Lstale_{tg}']['eps'] / max(per[f][f'L_{tg}']['eps'], 1e-12) for f in mat]
        ex = json.loads((root / 'D' / f'exportE_{tg}.json').read_text())
        ct = ex['contracts']
        crit = {'dH_slope': bool(ER['slope'][0] <= sl <= ER['slope'][1]), 'dH_corr': bool(co >= ER['corr_min']),
                'stale_ratio': bool(mat and float(np.median(ratios)) >= ER['stale_ratio_min']),
                'revisit': bool(ex['revisit_max_abs_rel'] <= ER['revisit_max']),
                'contracts': bool(ct['zero_input_max'] == 0.0 and ct['nonneg_min'] >= 0.0 and ct['superposition_rel'] <= ER['contract_max']
                                  and ct['scaling_rel'] <= ER['contract_max'])}
        dec[tg] = {'dH_slope': sl, 'dH_corr': co, 'stale_frames': mat, 'stale_ratio_median': float(np.median(ratios)) if ratios else None,
                   'criteria': crit, 'pass': bool(all(crit.values())), 'timing_median': ex['timing_median'], 'peak_mem_mib': ex['peak_mem_mib']}
    out['decisions'] = dec
    out['verdict'] = 'SUPPORTED' if all(v['pass'] for v in dec.values()) and len(dec) == 2 else (
        'CONDITIONAL' if any(v['pass'] for v in dec.values()) else 'NOT SUPPORTED')
    jdump(out, root / 'E' / 'stageE.json')
    print(json.dumps({'decisions': dec, 'verdict': out['verdict']}, indent=1, default=float))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    {'C1': stage_C1, 'C2': stage_C2, 'D': stage_D, 'E': stage_E}[sys.argv[2]](root)
