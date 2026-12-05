"""WL119B development check 2 (not evidence): the revised tracer walk, probes, lens plate / through-lens ROI, Stage E inputs, the
Stage C streaming analysis at reduced samples and the sparse fit arms (short), on a development root.
  python dev_b2.py ROOT  (ROOT/wl119a must link the WL119A run root)"""
import json, sys, time, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa
import common_b as CB  # noqa
import tracer_b as TB  # noqa
import tracer_d01 as T0  # noqa

root = Path(sys.argv[1]); (root / 'C').mkdir(parents=True, exist_ok=True); (root / 'E').mkdir(parents=True, exist_ok=True)
R = {}; t0 = time.time()
step = sys.argv[2] if len(sys.argv) > 2 else 'all'


def tick(k):
    R[f't_{k}'] = round(time.time() - t0, 1)
    (root / 'dev_b2.json').write_text(json.dumps(R, indent=1))


if step in ('all', 'walk'):
    res, spp, seed = 64, 8, 1234567
    decA = T0.Ctx(C.FIXTURES['S'], 'V0', res).camera(spp, seed)
    ctx = TB.Ctx(CB.FIX['S'], 'V0', res, root=str(root / 'C'))
    cls, P = ctx.masks()
    rois = CB.rois(cls, P, CB.FIX['S'])
    o = ctx.camera_b(spp, seed, record='c12', roi_masks={k: rois[k] for k in ('receiver', 'object')}, roi_buckets=[TB.B_TOTAL])
    d = o['dec']
    mapA = {0: TB.B_TOTAL, 1: TB.B_EMITVIS}
    for r in range(3):
        for fam in range(2):
            for ev in range(3):
                mapA[2 + r * 6 + fam * 3 + ev] = TB.B_RULE + r * 6 + fam * 3 + ev
    for ev in range(3):
        mapA[20 + ev] = TB.B_BCOV + ev; mapA[23 + ev] = TB.B_DMED + ev
    for r in range(3):
        for c in range(3):
            mapA[26 + r * 3 + c] = TB.B_ADDR + r * 3 + c
    R['repro_pix_max_abs'] = float(max(np.abs(decA[..., a, :] - d[..., b, :]).max() for a, b in mapA.items()))
    tot = d[..., 0, :].sum()
    R['identity_rules'] = {rn: float(abs(d[..., TB.B_RULE + r * 6:TB.B_RULE + r * 6 + 6, :].sum() + d[..., 1, :].sum() - tot) / tot) for r, rn in enumerate(TB.RULES)}
    R['identity_fam'] = float(abs(d[..., TB.B_FAM:TB.B_FAM + TB.NFAM, :].sum() - tot) / tot)
    R['identity_famrule'] = {rn: float(abs(sum(d[..., TB.B_FAMRULE + (f * TB.NFR + k) * 2 + h, :].sum() for f in range(TB.NFAM) for h in range(2)) + d[..., 1, :].sum() - tot) / tot)
                             for k, rn in enumerate(TB.FAMRULES)}
    R['launch_roi_shape'] = list(o['launch_roi'].shape)
    R['launch_roi_vs_dec'] = float(abs(o['launch_roi'][:, 0, 0, :].sum() / (spp) - d[..., 0, :][rois['receiver']].sum() / 1.0) / max(d[..., 0, :][rois['receiver']].sum(), 1e-30))
    R['reads_cls_counts'] = {int(k): int(v) for k, v in zip(*np.unique(o['reads']['cls'], return_counts=True))}
    R['reads_zneg_frac'] = float(o['reads']['zneg'][o['reads']['cls'] == 2].mean()) if (o['reads']['cls'] == 2).any() else None
    rd = o['reads']
    var = [('pt', 1, 1, 'pt', 2), ('S_c', 1, 1, 'S', 2), ('A_c1', 1, 1, 'A', 2), ('Aloc_c1', 1, 1, 'Aloc', 2), ('SA_c1', 1, 1, 'SA', 2),
           ('SA_spr1', 4, 1, 'SA', 2), ('SA_c4', 1, 4, 'SA', 2), ('pt1', 1, 1, 'pt1', 1), ('S1_25', 1, 1, 'S1', 1), ('S1_6', 4, 1, 'S1', 1)]
    pr = ctx.probe_reads(rd, var, 99, K=1)
    h2 = d[..., TB.B_ADDR + 3 + 1, :].sum(); h1 = d[..., TB.B_ADDR + 3 + 0, :].sum()
    R['probe_sum_over_class_HIGH'] = {k: float(v['img'].sum() / (h2 if v['n'] and k[-1] != '1' and not k.startswith(('pt1', 'S1')) else h1)) for k, v in pr.items()}
    R['probe_exhausted'] = {k: v['exhausted'] for k, v in pr.items()}
    R['probe_blk_vs_img'] = {k: float(abs(v['blk'].sum() - v['img'].sum()) / max(v['img'].sum(), 1e-30)) for k, v in pr.items()}
    tick('walk')
if step in ('all', 'lens'):
    for f, cam in (('LZ_P', 'VTL'), ('LZ', 'VTL'), ('LZ_M', 'VTL'), ('S', 'VCS'), ('S', 'VCC')):
        ctx = TB.Ctx(CB.FIX[f], cam, 64, root=str(root / 'C'))
        cls, P = ctx.masks()
        th = ctx.through_floor() if CB.FIX[f]['object']['shape'] == 'lens' else None
        rois = CB.rois(cls, P, CB.FIX[f], th)
        o = ctx.camera_b(8, 4242)
        d = o['dec']; t = d[..., 0, :].sum()
        fam = {TB.FAMS[i]: float(d[..., TB.B_FAM + i, :].sum() / t) for i in range(TB.NFAM)}
        rr = {}
        for k in ('through_focal', 'through_annulus', 'object', 'floor_caustic', 'ceiling'):
            if k in rois and rois[k].sum():
                m = rois[k]
                rr[k] = {'pix': int(m.sum()), 'F4c_share': float(d[..., TB.B_FAM + TB.F_F4C, :][m].sum() / max(d[..., 0, :][m].sum(), 1e-30))}
        R[f'{f}_{cam}'] = {'families': fam, 'rois': rr, 'cls': {int(k): int(v) for k, v in zip(*np.unique(cls, return_counts=True))}}
    tick('lens')
if step in ('all', 'eprep'):
    import eprep_b as EP
    EP.M_F2O = {'coarse': 64, 'spr': 16}
    EP.job_state(root, 'coarse', 'diel'); EP.job_state(root, 'coarse', 'opaque'); tick('state')
    z = np.load(root / 'E' / 'state_diel_coarse.npz'); g0 = np.load(root / 'wl119a' / 'C2_S' / 'lt_0000_r0.npz')
    R['state'] = {'valid_free': int((z['hit'] >= 0).sum()), 'valid_g0': int((g0['hit'] >= 0).sum()), 'blocked_pairs': int(len(z['blk_ray'])),
                  'blocked_per_light_median': float(np.median(np.bincount(z['blk_light'], minlength=160)))}
    EP.job_r2o(root, 'coarse', 0); tick('r2o')
    zr = np.load(root / 'E' / 'r2o_coarse_r0.npz'); R['r2o'] = {'glass_rays': int(len(zr['glass_rays'])), 'sum': float(zr['r2o'].sum())}
    EP.job_f2o(root, 'coarse', 0); EP.job_f2o(root, 'coarse', 1); tick('f2o')
    zf = np.load(root / 'E' / 'f2o_coarse_r0.npz'); R['f2o'] = {'sum': float(zf['f2o'].sum()), 'shape': list(zf['f2o'].shape)}
    EP.job_exc2(root); tick('exc2')
if step in ('all', 'srcan'):
    import srcan_b as SA
    SA.SAMPLES[('sph', 1)] = 256
    SA.N_DICT_LADDER = 64
    SA.main(root, 'sph', 1); tick('srcan')
    z = json.loads((root / 'C' / 'srcan_sph_L1.json').read_text())
    R['srcan'] = {'C1_qualified': z.get('C1_qualified'), 'C1': z.get('C1_qualification', {}).get('bin'), 'S2': z.get('S2_selection'),
                  'factorial_exc1_s16r0_om': z['C2_factorial'].get('exc1|s16r0|om', {}).get('all', {}).get('bin'),
                  't': z['t_total_s']}
    import infofloor_b as IF
    IF.job_ridge(root, 'sph'); tick('ridge')
    IF.job_collide(root, 'sph'); tick('collide')
if step in ('all', 'fit'):
    import fit_b as FB
    FB.equiv(root); tick('equiv')
    R['equiv'] = json.loads((root / 'E' / 'equiv.json').read_text())
    for sset, arm in (('S', 'full@g0'), ('S', 'full'), ('S', 'exc1a'), ('S', 'x1a'), ('S', 'orc1a'), ('S', 'orcF'), ('S', 'orcFG'),
                      ('S', 'orcXs'), ('S', 'exc'), ('S', 'excg'), ('S', 'orcg'), ('S', 'fine1a'), ('O', 'full'), ('O', 'fullG')):
        try:
            FB.fit(root, sset, arm, 1, 400)
        except Exception as e:
            R.setdefault('fit_errors', {})[f'{sset}_{arm}'] = repr(e)[:300]
    tick('fits')
if step in ('all', 'f2'):
    import f2_b as F2
    F2.M_CHAIN = 64; F2.M_GDIR = 16; F2.N_PATCH_PTS = 64
    F2.main(root); tick('f2')
    z = json.loads((root / 'C' / 'f2_sph.json').read_text())
    for v in z.get('rungs', {}).values():
        v.pop('per_light_bin', None)
    R['f2'] = z
print(json.dumps(R, indent=1))
