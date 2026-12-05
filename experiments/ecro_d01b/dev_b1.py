"""WL119B development check 1 (not evidence): tracer_b against the WL119A tracer and its own identities at small budgets.
  python dev_b1.py OUTDIR"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa
import common_b as CB  # noqa
import tracer_b as TB  # noqa
import tracer_d01 as T0  # noqa

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
R = {}
t0 = time.time()
# 1) reproduction of the WL119A buckets with the same seed (S, V0, 64^2, 8 spp)
res, spp, seed = 64, 8, 1234567
ctxA = T0.Ctx(C.FIXTURES['S'], 'V0', res)
decA = ctxA.camera(spp, seed)
ctxB = TB.Ctx(CB.FIX['S'], 'V0', res, root=str(out))
ob = ctxB.camera_b(spp, seed)
decB = ob['dec']
names = TB.bucket_names()
pairs = {0: 'total', 1: 'EMITVIS'}
mapA = {}
for r in range(3):
    for fam in range(2):
        for ev in range(3):
            mapA[2 + r * 6 + fam * 3 + ev] = TB.B_RULE + r * 6 + fam * 3 + ev
for ev in range(3):
    mapA[20 + ev] = TB.B_BCOV + ev; mapA[23 + ev] = TB.B_DMED + ev
for r in range(3):
    for c in range(3):
        mapA[26 + r * 3 + c] = TB.B_ADDR + r * 3 + c
mapA[0] = TB.B_TOTAL; mapA[1] = TB.B_EMITVIS
diff = {}
for a, b in mapA.items():
    x, y = decA[..., a, :].sum(), decB[..., b, :].sum()
    diff[names[b]] = (float(x), float(y), float(abs(x - y) / max(abs(x), 1e-12)))
R['repro_max_rel'] = max(v[2] for v in diff.values())
R['repro_pix_max_abs'] = float(max(np.abs(decA[..., a, :] - decB[..., b, :]).max() for a, b in mapA.items()))
# identities
tot = decB[..., TB.B_TOTAL, :].sum()
idr = {}
for r, rn in enumerate(TB.RULES):
    s = decB[..., TB.B_RULE + r * 6:TB.B_RULE + r * 6 + 6, :].sum() + decB[..., TB.B_EMITVIS, :].sum()
    idr[rn] = float(abs(s - tot) / tot)
R['identity_rules'] = idr
R['identity_families'] = float(abs(decB[..., TB.B_FAM:TB.B_FAM + TB.NFAM, :].sum() - tot) / tot)
for k, rn in enumerate(TB.FAMRULES):
    s = sum(decB[..., TB.B_FAMRULE + (f * 3 + k) * 2 + h, :].sum() for f in range(TB.NFAM) for h in range(2)) + decB[..., TB.B_EMITVIS, :].sum()
    R[f'identity_famrule_{rn}'] = float(abs(s - tot) / tot)
R['family_shares_S_V0'] = {TB.FAMS[f]: float(decB[..., TB.B_FAM + f, :].sum() / tot) for f in range(TB.NFAM)}
R['raycount_mean_S_V0'] = {f'seg_{rn}': float(ob['rc'][..., r].mean()) for r, rn in enumerate(TB.RULES)}
R['t_repro_s'] = round(time.time() - t0, 1)
# 2) null fixture M vs N under R1 and R1n (LOW shares)
for f in ('M', 'N'):
    o = TB.Ctx(CB.FIX[f], 'V0', res, root=str(out)).camera_b(spp, seed + 1)['dec']
    t = o[..., 0, :].sum()
    R[f'{f}_LOW_share'] = {rn: float(o[..., TB.B_RULE + r * 6:TB.B_RULE + r * 6 + 6, :][..., [0, 1, 3, 4], :].sum() / t) for r, rn in enumerate(TB.RULES)}
# 3) lens fixtures: masks + small decompositions on V0 / VCL / VTL
for f, cam in (('LZ', 'V0'), ('LZ', 'VCL'), ('LZ', 'VTL'), ('LZ_M', 'VTL'), ('LZ_O', 'VCL')):
    ctx = TB.Ctx(CB.FIX[f], cam, res, root=str(out))
    cls, P = ctx.masks()
    o = ctx.camera_b(spp, seed + 2)['dec']
    t = o[..., 0, :].sum()
    rois = CB.rois(cls, P, CB.FIX[f])
    R[f'{f}_{cam}'] = {'cls_counts': {int(k): int(v) for k, v in zip(*np.unique(cls, return_counts=True))},
                       'roi_pixels': {k: int(v.sum()) for k, v in rois.items()},
                       'family_shares': {TB.FAMS[i]: float(o[..., TB.B_FAM + i, :].sum() / t) for i in range(TB.NFAM)},
                       'R1_class3_HIGH': float(o[..., TB.B_ADDR + 3 + 2, :].sum() / max(o[..., TB.B_ADDR + 3:TB.B_ADDR + 6, :].sum(), 1e-30))}
R['t_lens_s'] = round(time.time() - t0, 1)
# 4) class-2 reads and probes (S, V0)
ob = ctxB.camera_b(16, seed + 3, record_c2=True)
rd = ob['reads']; rd['spp'] = 16
R['reads'] = int(len(rd['pix']))
variants = [('pt', 1, 1, 'pt'), ('SA_c1', 1, 1, 'SA'), ('S_c', 1, 1, 'S'), ('A_c1', 1, 1, 'A'), ('SA_spr1', 4, 1, 'SA')]
img, inval = ctxB.probe_reads(rd, variants, seed + 4)
h2 = ob['dec'][..., TB.B_ADDR + 3 + 1, :]                     # R1 HIGH with event-2 address class 2
R['probe_vs_class2_HIGH'] = {k: float(v.sum() / max(h2.sum(), 1e-30)) for k, v in img.items()}
R['probe_invalid'] = inval
R['t_probe_s'] = round(time.time() - t0, 1)
# 5) small chain set vs WL119A EXC semantics (row throughput)
cs = TB.chain_set(C.sphere_cfg('diel', [0.0, 0.45, 0.0]), 1, 64, 99)
R['chain'] = {'n': int(len(cs['tau'])), 'tau_mean': float(cs['tau'].mean()), 'valid_frac': float(cs['cnt'].sum() / (cs['ncell'] * 64 * cs['samples'])),
              'inside_after_maxd': int((cs['flags'] & 8).sum()), 'first_trans_frac': float((cs['flags'] & 1).mean()), 'any_ir_frac': float(((cs['flags'] >> 1) & 1).mean())}
csl = TB.chain_set(CB.FIX['LZ']['object'], 1, 32, 98, root=str(out))
R['chain_lens'] = {'n': int(len(csl['tau'])), 'tau_mean': float(csl['tau'].mean()), 'ncell': int(csl['ncell']), 'tir_frac': float(((csl['flags'] >> 2) & 1).mean())}
R['t_chain_s'] = round(time.time() - t0, 1)
# 6) floor photons (lens focal)
fp = TB.floor_photons(CB.FIX['LZ'], 1 << 22, 7, (0.45, -0.60), root=str(out))
fn = TB.floor_photons(CB.FIX['N'], 1 << 22, 8, (0.45, -0.60), root=str(out))
ng = fp['grid']['ng']
R['focal'] = {'object_peak': float(fp['object'].max()), 'direct_N_centre': float(fn['direct'][ng // 2 - 5:ng // 2 + 5, ng // 2 - 5:ng // 2 + 5].mean()),
              'object_total_flux': float(fp['object'].sum() * 0.005 ** 2)}
np.savez(out / 'dev_b1_focal.npz', obj=fp['object'], direct=fp['direct'], N=fn['direct'])
# 7) small glass table (coarse, m = 4)
gt = ctxB.build_glass_table(1, 4, 8, 77)
R['glass_table'] = {'shape': list(gt['T'].shape), 'mean': float(gt['T'].mean()), 'valid_mean': float(gt['cnt'].mean())}
R['t_total_s'] = round(time.time() - t0, 1)
(out / 'dev_b1.json').write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
