"""WL119A (D01) Stage A / B analysis and the Stage C0 workload qualification (CPU, process pool over fixtures).
  python analyzeA_d01.py ROOT     -> ROOT/A/stageA_metrics.json, ROOT/A/stageA_decisions.json
Frozen rules: protocol/d01.json (stage_A, stage_B, stage_C0)."""
import json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import metrics_d01 as Mx  # noqa: E402

RULES = ('R0', 'R1', 'R1x')
# ROIs where the light tracer has zero probability by construction (the camera sees a smooth = delta dielectric surface first; a light
# path cannot connect to the camera through a delta vertex): these are qualified by the camera-side pair only (Mitsuba path half-noise
# and the independent Q implementation agreeing with path); fixed before evidence (development observation 2026-12-04, -99 %).
PTRACER_NA = {('S', 'object'), ('M', 'object'), ('L', 'object'), ('S_moved', 'object')}
TOL = {'ref_noise': 0.01, 'path_ptracer_abs': 0.03, 'path_ptracer_sig': 2.0, 'q_vs_p_abs': 0.01, 'q_vs_p_sig': 3.0,
       'b_vs_bcov_abs': 0.01, 'b_vs_bcov_sig': 3.0, 'addr_c3_max': 0.001, 'identity_max': 1e-5, 'null_iface_pts': 0.01,
       'null_total_rel': 0.005}
C0 = {'high_share_min': 0.10, 'dmed_high_share_min': 0.01, 'dmed_high_rel_noise_max': 0.10, 'edit_resp_min': 0.03, 'edit_resp_se_frac_max': 1 / 3}


def rb(r, fam, ev):
    return 2 + r * 6 + fam * 3 + ev


def load_rois(A, fix, cam):
    src = C.ROI_SOURCE[fix] if cam == 'V0' else fix
    z = np.load(A / f'masks_{src}_{cam}.npz')
    return C.rois(z['cls'], z['P'], C.FIXTURES[src])


def share(dec, b, m, tot):
    return float(Mx.lum(dec[..., b, :])[m].sum() / tot) if tot > 0 else float('nan')


def two_mean(a, b, m):
    ma, mb = Mx.roi_mean(a, m), Mx.roi_mean(b, m)
    return 0.5 * (ma + mb), abs(ma - mb) / 2


def fixture_metrics(args):
    root, fix, cam = args
    A = Path(root) / 'A'
    R = {'fix': fix, 'cam': cam}
    rois = load_rois(A, fix, cam)
    p0, p1 = np.load(A / f'ref_{fix}_{cam}_path_h0.npy'), np.load(A / f'ref_{fix}_{cam}_path_h1.npy')
    t0, t1 = np.load(A / f'ref_{fix}_{cam}_ptracer_h0.npy'), np.load(A / f'ref_{fix}_{cam}_ptracer_h1.npy')
    d0, d1 = np.load(A / f'dec_{fix}_{cam}_s0.npy').astype(np.float64), np.load(A / f'dec_{fix}_{cam}_s1.npy').astype(np.float64)
    dec = 0.5 * (d0 + d1)
    hasb = cam == 'V0'
    if hasb:
        b0, b1 = np.load(A / f'barm_{fix}_V0_s0.npy').astype(np.float64), np.load(A / f'barm_{fix}_V0_s1.npy').astype(np.float64)
        barm = 0.5 * (b0 + b1)
    ident = {}
    for r in range(3):
        s = dec[..., 2 + r * 6: 8 + r * 6, :].sum(2) + dec[..., 1, :]
        ident[RULES[r]] = float(np.abs(Mx.lum(s - dec[..., 0, :])).max() / max(Mx.lum(dec[..., 0, :]).mean(), 1e-30))
    R['accounting_identity_max_rel'] = ident
    R['rules_total_equal'] = ident
    R['rois'] = {}
    for name, m in rois.items():
        if m.sum() < 64:
            continue
        x = {'npix': int(m.sum())}
        pm, ps = two_mean(p0, p1, m); tm, ts = two_mean(t0, t1, m)
        x['P_path'] = pm; x['P_path_noise_rel'] = ps / pm if pm > 0 else float('nan')
        x['P_ptracer'] = tm; x['P_ptracer_noise_rel'] = ts / tm if tm > 0 else float('nan')
        sig = math.hypot(ps, ts)
        x['path_vs_ptracer_rel'] = (tm - pm) / pm
        qm, qs = two_mean(d0[..., 0, :], d1[..., 0, :], m)
        x['Q_total'] = qm; x['Q_vs_P_rel'] = (qm - pm) / pm
        x['Q_qualified'] = bool(abs(qm - pm) <= TOL['q_vs_p_abs'] * pm + TOL['q_vs_p_sig'] * math.hypot(qs, ps))
        x['ptracer_structurally_na'] = (fix, name) in PTRACER_NA
        x['path_ptracer_agree'] = bool(abs(tm - pm) <= TOL['path_ptracer_abs'] * pm + TOL['path_ptracer_sig'] * sig)
        x['ref_qualified'] = bool(x['P_path_noise_rel'] <= TOL['ref_noise'] and
                                  (x['Q_qualified'] if x['ptracer_structurally_na'] else x['path_ptracer_agree']))
        tot = Mx.lum(dec[..., 0, :])[m].sum()
        x['EMITVIS'] = share(dec, 1, m, tot)
        for r, rn in enumerate(RULES):
            x[rn] = {f'{fn}_e{e + 1}': share(dec, rb(r, fi, e), m, tot) for fi, fn in enumerate(('REACH', 'UNREACH')) for e in range(3)}
            x[rn]['LOW'] = sum(x[rn][f'{f}_e{e}'] for f in ('REACH', 'UNREACH') for e in (1, 2))
            x[rn]['HIGH'] = x[rn]['REACH_e3'] + x[rn]['UNREACH_e3']
            hm = x[rn]['HIGH']
            x[rn]['addr'] = {f'c{c + 1}': share(dec, 26 + r * 3 + c, m, tot) for c in range(3)}
            x[rn]['addr_c3_over_HIGH'] = x[rn]['addr']['c3'] / hm if hm > 0 else 0.0
        x['UNREACH_all'] = sum(x['R0'][f'UNREACH_e{e}'] for e in (1, 2, 3))
        x['Bcov'] = {f'e{e + 1}': share(dec, 20 + e, m, tot) for e in range(3)}
        x['Bcov_total'] = sum(x['Bcov'].values())
        x['dmed_R1'] = {f'e{e + 1}': share(dec, 23 + e, m, tot) for e in range(3)}
        # dielectric-mediated HIGH share and its seed noise
        dh0, dh1 = Mx.roi_mean(d0[..., 25, :], m), Mx.roi_mean(d1[..., 25, :], m)
        x['dmed_HIGH_rel_noise'] = abs(dh0 - dh1) / max(dh0 + dh1, 1e-30)
        if hasb:
            bm, bs = two_mean(b0[..., 3, :], b1[..., 3, :], m)
            cm, cs = two_mean(d0[..., 20:23, :].sum(2), d1[..., 20:23, :].sum(2), m)
            x['B_total'] = bm; x['B_share_of_P'] = bm / pm
            x['B_vs_Bcov_rel'] = (bm - cm) / cm if cm > 0 else float('nan')
            x['B_emulation_ok'] = bool(abs(bm - cm) <= TOL['b_vs_bcov_abs'] * cm + TOL['b_vs_bcov_sig'] * math.hypot(bs, cs))
            x['B_per_event_vs_Bcov_rel'] = [(Mx.roi_mean(barm[..., e, :], m) - Mx.roi_mean(dec[..., 20 + e, :], m)) / max(Mx.roi_mean(dec[..., 20 + e, :], m), 1e-30) for e in range(3)]
            x['missing_share_of_P'] = (pm - bm) / pm
            reach_tot = sum(x['R0'][f'REACH_e{e}'] for e in (1, 2, 3))
            x['missing_parts'] = {'UNREACH_light_side_delta': x['UNREACH_all'], 'EMITVIS': x['EMITVIS'],
                                  'REACH_not_Bcov': reach_tot - x['Bcov_total']}
        R['rois'][name] = x
    if hasb:
        R['B_events_whole_image'] = [float(Mx.lum(barm[..., e, :]).mean()) for e in range(4)]
    return R


def c0(root):
    """Stage C0 workload materiality (fixture S; edit S -> S_moved; receivers that are receivers in both)."""
    A = Path(root) / 'A'
    rS = load_rois(A, 'S', 'V0'); rM = load_rois(A, 'S_moved', 'V0')
    d = {k: [np.load(A / f'dec_{k}_V0_s{i}.npy').astype(np.float64) for i in (0, 1)] for k in ('S', 'S_moved', 'O', 'O_moved')}
    H = lambda x: x[..., 10, :] + x[..., 13, :]
    out = {}
    for name in ('receiver', 'floor_caustic', 'floor_near', 'floor_far', 'walls', 'ceiling'):
        m = rS[name]
        if m.sum() < 64:
            continue
        tot = sum(Mx.lum(x[..., 0, :])[m].sum() for x in d['S'])
        hs = sum(Mx.lum(H(x))[m].sum() for x in d['S']) / tot
        dh = sum(Mx.lum(x[..., 25, :])[m].sum() for x in d['S']) / tot
        dh0, dh1 = Mx.roi_mean(d['S'][0][..., 25, :], m), Mx.roi_mean(d['S'][1][..., 25, :], m)
        mm = m & rM[name] if name in rM else m
        er = {}
        for a, b in (('S', 'S_moved'), ('O', 'O_moved')):
            dl1 = H(d[a][0]) - H(d[b][0]); dl2 = H(d[a][1]) - H(d[b][1])
            # debiased relative RMS of the HIGH change, normalised by the HIGH level
            a1, w = Mx.blocks(dl1, mm); a2, _ = Mx.blocks(dl2, mm); h1, _ = Mx.blocks(H(d[a][0]), mm); h2, _ = Mx.blocks(H(d[a][1]), mm)
            den = (w * h1 * h2).sum()
            val = math.sqrt(max((w * a1 * a2).sum(), 0) / den) if den > 0 else float('nan')
            rng = np.random.default_rng(0); bs = []
            for _ in range(200):
                ii = rng.integers(0, len(w), len(w)); dd = (w[ii] * h1[ii] * h2[ii]).sum()
                bs.append(math.sqrt(max((w[ii] * a1[ii] * a2[ii]).sum(), 0) / dd) if dd > 0 else float('nan'))
            er[f'{a}_to_{b}'] = {'rel_rms_dHIGH_debiased': val, 'se': float(np.nanstd(bs)), 'blocks': int(len(w))}
        out[name] = {'HIGH_share': hs, 'dmed_HIGH_share': dh, 'dmed_HIGH_rel_noise': abs(dh0 - dh1) / max(dh0 + dh1, 1e-30), 'edit_response': er}
    rec = out['receiver']
    e = rec['edit_response']['S_to_S_moved']
    q = {'material_HIGH': rec['HIGH_share'] >= C0['high_share_min'],
         'measurable_dmed_HIGH': rec['dmed_HIGH_share'] >= C0['dmed_high_share_min'] and rec['dmed_HIGH_rel_noise'] <= C0['dmed_high_rel_noise_max'],
         'measurable_edit_response': e['rel_rms_dHIGH_debiased'] >= C0['edit_resp_min'] and e['se'] <= C0['edit_resp_se_frac_max'] * e['rel_rms_dHIGH_debiased']}
    q['workload_qualified'] = bool(all(q.values()))
    return {'per_roi': out, 'criteria': C0, 'checks': {k: bool(v) for k, v in q.items()}}


def deploy(root):
    A = Path(root) / 'A'
    out = {}
    for fix in ('S', 'O'):
        rois = load_rois(A, fix, 'V0')
        ref = 0.5 * sum(np.load(A / f'dec_{fix}_V0_s{i}.npy').astype(np.float64) for i in (0, 1))
        for spp in (1, 4, 16):
            reps = [np.load(A / f'deploy_{fix}_spp{spp}_r{r}.npy').astype(np.float64) for r in range(16) if (A / f'deploy_{fix}_spp{spp}_r{r}.npy').exists()]
            if len(reps) < 2:
                continue
            X = np.stack(reps)               # [R, H, W, 5, 3]: REACH e1, e2, UNREACH e1, e2, EMITVIS
            for name in ('receiver', 'floor_caustic', 'floor_near', 'walls'):
                m = rois[name]
                if m.sum() < 64:
                    continue
                for part, sl in (('LOW_REACH', [0, 1]), ('LOW_UNREACH', [2, 3]), ('LOW_all', [0, 1, 2, 3])):
                    img = Mx.lum(X[..., sl, :].sum(-2))           # [R, H, W]
                    refm = Mx.lum(ref[..., [8 + (s_ if s_ < 2 else s_ + 1) for s_ in sl], :].sum(-2))
                    roim = img[:, m].mean(1)
                    bl = np.stack([Mx.blocks(img[r], m)[0] for r in range(len(reps))])
                    blref, _ = Mx.blocks(refm, m)
                    okb = blref > 0
                    out[f'{fix}_spp{spp}_{name}_{part}'] = {
                        'roi_mean_rel_std': float(roim.std(ddof=1) / max(abs(refm[m].mean()), 1e-30)),
                        'block_rel_std_median': float(np.median(bl[:, okb].std(0, ddof=1) / blref[okb])) if okb.any() else float('nan'),
                        'pixel_rel_std_median': float(np.median(img[:, m].std(0, ddof=1) / np.maximum(refm[m], 1e-30))),
                        'ref_share': float(refm[m].sum() / Mx.lum(ref[..., 0, :])[m].sum()), 'reps': len(reps)}
    return out


def main(root):
    root = Path(root); A = root / 'A'
    jobs = [(str(root), f, 'V0') for f in C.FIXTURES] + [(str(root), f, 'V1') for f in ('S', 'R')]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 4)) as ex:
        res = list(ex.map(fixture_metrics, jobs))
    M = {f"{r['fix']}_{r['cam']}": r for r in res}
    # null-interface invariance (M vs N, same ROIs from S): R1 shares per (family, event)
    nul = {}
    for name in M['M_V0']['rois']:
        if name in M['N_V0']['rois']:
            a, b = M['M_V0']['rois'][name], M['N_V0']['rois'][name]
            nul[name] = {k: a['R1'][k] - b['R1'][k] for k in a['R1'] if isinstance(a['R1'][k], float)}
            nul[name]['total_rel'] = a['P_path'] / b['P_path'] - 1
    out = {'fixtures': M, 'null_interface_M_minus_N': nul, 'C0': c0(root), 'deployable_LOW': deploy(root), 'tolerances': TOL}
    # decisions
    dec = {}
    dec['references_qualified'] = {k: all(x['ref_qualified'] for x in v['rois'].values()) for k, v in M.items()}
    dec['Q_qualified'] = {k: all(x['Q_qualified'] for x in v['rois'].values()) for k, v in M.items()}
    dec['B_emulation_ok'] = {k: all(x.get('B_emulation_ok', True) for x in v['rois'].values()) for k, v in M.items()}
    dec['accounting_identity_ok'] = {k: all(x <= TOL['identity_max'] for x in v['accounting_identity_max_rel'].values()) for k, v in M.items()}
    dec['address_consistent'] = {k: {rn: all(x[rn]['addr_c3_over_HIGH'] <= TOL['addr_c3_max'] for x in v['rois'].values()) for rn in RULES}
                                 for k, v in M.items()}
    # index-matched null: the physical total must be invariant (gate); the event-ownership shift that a physically invisible interface
    # causes under a counting rule is a contract measurement (reported, flagged when any R1 share moves by more than 1 point)
    dec['null_interface_total_invariant'] = {n: abs(d['total_rel']) <= TOL['null_total_rel'] for n, d in nul.items()}
    dec['null_interface_R1_ownership_shift_flag'] = {n: any(abs(v) > TOL['null_iface_pts'] for k, v in d.items() if k != 'total_rel') for n, d in nul.items()}
    dec['C0'] = out['C0']['checks']
    out['decisions'] = dec
    tmp = A / 'stageA_metrics.json.tmp'; tmp.write_text(json.dumps(out, indent=1, default=float)); os.replace(tmp, A / 'stageA_metrics.json')
    (A / 'stageA_decisions.json').write_text(json.dumps(dec, indent=1))
    print(json.dumps(dec, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
