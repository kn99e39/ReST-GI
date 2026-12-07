"""WL120 (OCQ v1) analysis (CPU only: no Mitsuba / CUDA import).
  python analyze120.py ROOT gate1     gated sphere views -> ROOT/GATE1.json; markers STOP_B / STOP_INPUT (the chain stops) and STOP_MAP
                                      (the compressed maps stop as candidates; the chain continues with the exact-traversal configuration)
  python analyze120.py ROOT final     every available view, E1, costs, contract -> ROOT/analysis.json, ROOT/verdicts.json; markers
                                      STOP_ORACLE / STOP_REUSE when those stop conditions hold (labels only; the chain has ended)
Metric (unchanged WL119B Stage D statistics, analyzeD_b): debiased block metric of an arm X against a reference H on the full 8 x 8
blocks of a ROI, the two camera seeds as replicas, delete-one-launch jackknife SE (masked-pixel block bootstrap when < 20 full blocks or
< 2 launches per seed), three-state verdict at tol 0.05 with SE <= 0.015 for ADEQUATE and the D1 support gate; a non-finite eps (a ROI
without signal) is NOT_EVALUABLE.  References: pt120 for every OCQ-family arm, WL119B pt for every G arm (SA_*; WL119B common random
numbers with pt), pt for pt120 ('pt120_vs_pt'), c1_pt1 for the class-1 arms.  pt120 and the OCQ arms use independent random streams
(common random numbers exist among the OCQ arms only).  Reference contracts: pt120 vs the camera's own R1 class-2 HIGH on the same reads
('pt120_vs_cam'; WL119B v_pt_contract form) on every material ROI and c1_pt1 vs the camera's R1 class-1 HIGH ('c1_pt1_vs_cam') on the
through-lens ROIs, at familywise z; for the new fixture-view LZ_rot_VCL also Q vs its path reference P (WL119B Stage A rule on the ROI's
full blocks).  Paired differences (H_MAP, H_EFF frontier): metric_diff of two arms against the common reference pt120 on the same
camera launches.  Storage: unique stored values x 4 bytes (G: cells x 64 m x RGB; maps: their arrays; the refined external room field at
level l: (l^2 - 1) x 576 cells x 64 bins x RGB in the ECRO slot form (the H_EFF storage), the isotropic Lambert form reported too).
Descriptive per arm row: eps_cam (the arm's class-2 error relative to the complete camera image: the E_cam estimand, the complete
transport with the arm's class-2 HIGH substituted) and var_ratio (per-block launch variance of the arm / of its reference at the same
camera paths: the sampling-variance cost at equal sample budget)."""
import json, math, os, re, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import analyzeD_b as ADB  # noqa: E402
import common_b as CB  # noqa: E402
import common_d01 as C  # noqa: E402
import lens_b as LB  # noqa: E402
import verdicts120 as VD  # noqa: E402
import views120 as VW  # noqa: E402

NROOM = 576
P_TOT, P_C1, P_C2, P_C3, P_TIR, P_F4C = range(6)      # positions of the kept camera buckets (jobs120.KEEP order)
QP_TOL = {'q_vs_p_abs': 0.01, 'q_vs_p_sig': 3.0, 'ref_noise': 0.01}    # WL119B analyzeA_b.TOL (Stage A Q vs P rule)


def load(root, view):
    fs = [Path(root) / 'P' / f'cp_{view}_s{k}.npz' for k in (0, 1)]
    if not all(f.exists() for f in fs):
        return None
    zs = [np.load(f) for f in fs]
    names = [str(x) for x in zs[0]['names']]
    assert names == [str(x) for x in zs[1]['names']], f'{view}: seed variant lists differ'
    keep = [int(x) for x in zs[0]['dec_keep']]
    assert keep[2] == ADB.B2, f'{view}: camera bucket order differs from jobs120.KEEP'
    cfg = json.loads(str(zs[0]['cfg']))
    th = np.asarray(zs[0]['through'])
    R = CB.rois(np.asarray(zs[0]['cls']), np.asarray(zs[0]['P'], np.float64), cfg, th if np.isfinite(th).any() else None)
    if 'receiver' in R and 'floor_caustic' in R:
        R['receiver_minus_caustic'] = R['receiver'] & ~R['floor_caustic']
    sp = [float(z['spp']) for z in zs]
    L = [int(np.asarray(z['launch_blk']).shape[0]) for z in zs]
    aux = {}
    if 'aux_names' in zs[0].files:
        an = [str(x) for x in zs[0]['aux_names']]
        aux = {a: [np.asarray(z['aux_img'])[i].astype(np.float64) for z in zs] for i, a in enumerate(an)}
    return {'view': view, 'names': names, 'rois': R, 'cfg': cfg, 'img': [np.asarray(z['img']) for z in zs], 'keep': keep,
            'blk': [ADB.pad_launch(z['blk'], L[k]) for k, z in enumerate(zs)], 'dec': [np.asarray(z['dec'], np.float64) for z in zs],
            'lblk': [np.asarray(z['launch_blk'], np.float64) / sp[k] for k, z in enumerate(zs)], 'aux': aux,
            'diag': [json.loads(str(z['diag'])) for z in zs], 'timing': [json.loads(str(z['timing'])) for z in zs],
            'n_reads': [np.asarray(z['n_reads']).tolist() for z in zs], 'rc': [np.asarray(z['rc']) for z in zs],
            'seed': [int(z['seed']) for z in zs], 'dev': [int(z['dev']) if 'dev' in z.files else None for z in zs], 'spp': sp}


def imgsum(V, k, name):
    return V['img'][k][V['names'].index(name)].astype(np.float64).sum(2)


def blksum(V, k, name):
    return V['blk'][k][V['names'].index(name)].astype(np.float64).sum((-2, -1))


def cam_img(V, k, pos):
    return V['dec'][k][..., pos, :]


def cam_blk(V, k, pos):
    return V['lblk'][k][:, :, pos, :].sum(-1)


def judged(m, Xb, Hb, Xi, Hi):
    r = ADB.judge(ADB.metric([ADB.lpart(m, Xb, Hb)], [ADB.ipart(m, Xi, Hi)]))
    r['state'] = r['verdict']
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items() if k not in ('n_launch',)}


def parts(V, roi, x, h):
    m = V['rois'][roi]
    lp = [ADB.lpart(m, [blksum(V, 0, x), blksum(V, 1, x)], [blksum(V, 0, h), blksum(V, 1, h)])]
    ip = [ADB.ipart(m, [imgsum(V, 0, x), imgsum(V, 1, x)], [imgsum(V, 0, h), imgsum(V, 1, h)])]
    return lp, ip


def ref_of(name):
    if name.startswith('SA_') or name == 'pt120_vs_pt':
        return 'pt'
    if name.startswith('c1_'):
        return 'c1_pt1'
    return 'pt120'


def _cam_ratio(V, roi, h):
    """sqrt(sum_b w Hbar1 Hbar2 / sum_b w Tbar1 Tbar2) over the ROI's full blocks: H = the arm's reference, T = the complete camera image."""
    ok, cs = ADB.full_blocks(V['rois'][roi])
    if not ok.any():
        return float('nan')
    hb = [blksum(V, k, h).sum(0)[ok] for k in (0, 1)]; tb = [cam_blk(V, k, P_TOT).sum(0)[ok] for k in (0, 1)]
    w = cs[ok]
    num = float((w * hb[0] * hb[1]).sum()); den = float((w * tb[0] * tb[1]).sum())
    return math.sqrt(num / den) if den > 0 and num >= 0 else float('nan')


def _var_ratio(V, roi, x, h):
    ok, _ = ADB.full_blocks(V['rois'][roi])
    if not ok.any() or V['blk'][0].shape[1] < 2:
        return float('nan')
    vx = np.mean([blksum(V, k, x)[:, ok].var(0, ddof=1).mean() for k in (0, 1)])
    vh = np.mean([blksum(V, k, h)[:, ok].var(0, ddof=1).mean() for k in (0, 1)])
    return float(vx / vh) if vh > 0 else float('nan')


def row(V, roi, x, h):
    lp, ip = parts(V, roi, x, h)
    r = ADB.judge(ADB.metric(lp, ip))
    r['state'] = r['verdict']
    r = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items() if k not in ('n_launch',)}
    if VD.jackknife_row(r):                       # the full-block quantities match the jackknife eps; not defined on bootstrap rows
        rc = _cam_ratio(V, roi, h)
        r['eps_cam'] = r['eps'] * rc if (r.get('eps') is not None and math.isfinite(r['eps']) and math.isfinite(rc)) else None
        r['var_ratio'] = _var_ratio(V, roi, x, h)
    else:
        r['eps_cam'] = None; r['var_ratio'] = None
    return r


def cam_contract_row(V, roi, x, pos):
    """x (an exact-read probe) vs the camera's own kept bucket `pos` on the same reads (WL119B v_pt_contract form)."""
    m = V['rois'][roi]
    return judged(m, [blksum(V, k, x) for k in (0, 1)], [cam_blk(V, k, pos) for k in (0, 1)],
                  [imgsum(V, k, x) for k in (0, 1)], [cam_img(V, k, pos) for k in (0, 1)])


def shares(V, roi):
    m = V['rois'][roi]
    d = [V['dec'][k] for k in (0, 1)]
    s = lambda pos: float(sum(d[k][..., pos, :][m].sum() for k in (0, 1)))
    hi = s(P_C1) + s(P_C2) + s(P_C3); tot = s(P_TOT)
    out = {'_class2_share_of_HIGH': s(P_C2) / hi if hi > 0 else float('nan'),
           '_class1_share_of_HIGH': s(P_C1) / hi if hi > 0 else float('nan'),
           '_HIGH_share_of_total': hi / tot if tot > 0 else float('nan')}
    if len(V['keep']) > P_F4C:
        out['_cam_TIR_share_of_total'] = s(P_TIR) / tot if tot > 0 else float('nan')
        out['_cam_F4c_share_of_total'] = s(P_F4C) / tot if tot > 0 else float('nan')
    A = V['aux']
    if 'ocq_x_tir' in A and 'ocq_x' in V['names']:
        a = sum(A['ocq_x_tir'][k][m].sum() for k in (0, 1)); b = sum(imgsum(V, k, 'ocq_x')[m].sum() for k in (0, 1))
        out['_ocq_TIR_share_of_class2'] = float(a / b) if b > 0 else float('nan')
    if 'drop' in A and 'thr' in A:
        a = sum(A['drop'][k][m].sum() for k in (0, 1)); b = sum(A['thr'][k][m].sum() for k in (0, 1))
        out['_unrouted_throughput_share'] = float(a / b) if b > 0 else float('nan')
    return out


def view_rows(V, min_px=64, only=None):
    out = {}
    for roi, m in V['rois'].items():
        if int(m.sum()) < min_px or (only is not None and roi not in only):
            continue
        rr = {}
        for x in V['names']:
            if x in ('pt120', 'c1_pt1'):
                continue
            h = ref_of(x)
            if h not in V['names'] or x.startswith('c1_') != h.startswith('c1_'):
                continue
            try:
                rr[x] = row(V, roi, x, h)
            except Exception as e:                       # an arm without reads on this ROI
                rr[x] = {'eps': None, 'state': VD.NEV, 'error': str(e)[:120]}
        if 'pt' in V['names'] and 'pt120' in V['names']:
            rr['pt120_vs_pt'] = row(V, roi, 'pt120', 'pt')
        if 'pt120' in V['names']:
            rr['pt120_vs_cam'] = cam_contract_row(V, roi, 'pt120', P_C2)
        if 'c1_pt1' in V['names']:
            rr['c1_pt1_vs_cam'] = cam_contract_row(V, roi, 'c1_pt1', P_C1)
        rr.update(shares(V, roi))
        rr['_px'] = int(m.sum())
        out[roi] = rr
    return out


def _rows_job(args):
    """Process-pool worker: rows of one view (optionally restricted to some ROIs) and its run metadata."""
    root, view, only = args
    V = load(root, view)
    if V is None:
        return view, None, None
    meta = {'n_reads': V['n_reads'], 'diag': V['diag'], 'timing_under_contention': V['timing'], 'seed': V['seed'], 'dev': V['dev'],
            'spp': V['spp']}
    return view, view_rows(V, only=only), meta


def rows_parallel(root, views, only=None, workers=None):
    """view_rows of several views in a process pool (CPU-only stage on every core; this module imports no CUDA library)."""
    from concurrent.futures import ProcessPoolExecutor
    workers = workers or max(1, min(len(views), (os.cpu_count() or 4)))
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for view, rr, meta in ex.map(_rows_job, [(str(root), v, (only or {}).get(v)) for v in views]):
            if rr is not None:
                out[view] = (rr, meta)
    return out


def pdiff(V, roi, a, b, h='pt120'):
    lpa, ipa = parts(V, roi, a, h); lpb, ipb = parts(V, roi, b, h)
    return ADB.metric_diff(lpa, ipa, lpb, ipb)


def storage_table(root):
    S = {}
    for lay, (lev, m) in {'coarse_m1': (1, 1), 'coarse_m4': (1, 4), 'spr_m1': (4, 1), 'spr_m4': (4, 4), 'f8_m1': (8, 1), 'f8_m4': (8, 4),
                          'coarse_m16': (1, 16), 'spr_m16': (4, 16)}.items():
        S[f'SA_{lay}'] = C.SPH_NPHI * C.SPH_NZ * lev * lev * C.NB * m * 3 * 4
    for lay, (lev, m) in {'L72_m1': (1, 1), 'L72_m4': (1, 4), 'L72x4_m1': (4, 1), 'L72x4_m4': (4, 4)}.items():
        S[f'SA_{lay}'] = LB.n_patches(lev) * C.NB * m * 3 * 4
    maps = {}
    for f in sorted((Path(root) / 'M').glob('map_*.npz')):
        mm = re.fullmatch(r'map_(sph|lens)_(.+)_o([01])\.npz', f.name)
        if not mm:                               # reuse-control maps rebuilt in a translated scene ('_at_'), temporaries
            continue
        z = np.load(f)
        nm = f'm{mm.group(3)}_{mm.group(2)}'
        maps[nm] = int(z['nbytes']); S[nm] = int(z['nbytes'])
    room_iso = {l: (l * l - 1) * NROOM * 3 * 4 for l in VD.LEVELS}
    room_slot = {l: (l * l - 1) * NROOM * C.NB * 3 * 4 for l in VD.LEVELS}
    for l in VD.LEVELS:
        S[f'ocq_S{l}'] = room_slot[l]
        for mn, b in maps.items():
            S[f'{mn}_S{l}'] = b + room_slot[l]
    return S, {'room_ecro_slot_form (H_EFF)': room_slot, 'room_isotropic_lambert (descriptive)': room_iso, 'maps': maps,
               'H_MAP storage': 'object-local values only (map / grid); the external field and query work are accounted in H_EFF'}


def contract_groups(contract):
    """Pass flags of the Stage B test groups (stageB120.job_contract 'groups'; recomputed from the test keys for older files)."""
    if not contract:
        return {'sphere': False, 'lens': False, 'slab': False}
    if 'groups' in contract:
        return {g: bool(contract.get(f'pass_{g}')) for g in contract['groups']}
    fixg = {'S': 'sphere', 'S105': 'sphere', 'M': 'sphere', 'LZ': 'lens', 'LZ_rot': 'lens', 'LZ_M': 'lens', 'L': 'slab'}
    testg = {'T7': 'lens', 'T8': 'sphere', 'T11': 'sphere'}
    grp = {'sphere': [], 'lens': [], 'slab': []}
    for k, v in contract.items():
        if isinstance(v, dict) and 'pass' in v:
            g = testg.get(k) or fixg.get(k.split('_', 1)[1] if '_' in k else '')
            if g:
                grp[g].append(k)
    return {g: bool(ks) and all(contract[k].get('pass') for k in ks) for g, ks in grp.items()}


def h_map_diffs(Vc, storage):
    diffs = {}
    for c in VD.MAP_ARMS:
        for g in VD.G_ARMS:
            if c in Vc['names'] and g in Vc['names'] and g in storage and c in storage:
                try:
                    diffs[(g, c)] = pdiff(Vc, 'floor_caustic', g, c)
                except Exception:
                    pass
    return diffs


PRIMARY_SPP = 512                # plan120.SPP: the frozen camera-pass budget per seed


def regime(root, views_meta):
    """The run's regime: ROOT/DEV and ROOT/SCALE (written by the chain), every camera pass's stored seed against seed120 of that regime
    (views120.view_key), and for the evidence regime (DEV 0) every camera pass at the frozen PRIMARY_SPP."""
    f = Path(root) / 'DEV'; fs = Path(root) / 'SCALE'
    dev = (f.read_text().strip() == '1') if f.exists() else None
    scale = int(fs.read_text().strip()) if fs.exists() else None
    bad = []
    for v, meta in views_meta.items():
        for k, s in enumerate(meta.get('seed') or []):
            exp = VW.seed_of('cam', VW.view_key(v), k, bool(dev))
            if s != exp:
                bad.append(f'{v} s{k}: seed {s} != {exp}')
        if dev is False:
            for k, sp in enumerate(meta.get('spp') or []):
                if int(sp) != PRIMARY_SPP:
                    bad.append(f'{v} s{k}: spp {sp} != {PRIMARY_SPP}')
    for obj in ('sph', 'lens'):                 # E1 results: the regime's dev flag and light set
        fj = Path(root) / 'C' / f'e1_{obj}.json'
        if fj.exists():
            jj = json.loads(fj.read_text())
            exp_l = list(range(96, 128)) if dev else list(range(128, 160))
            if jj.get('dev') is not bool(dev) or jj.get('lights') != exp_l:
                bad.append(f'e1_{obj}: dev {jj.get("dev")} lights {(jj.get("lights") or [None])[:1]}... != regime dev {dev}')
    return {'dev': dev, 'scale': scale, 'seeds_ok': not bad, 'mismatch': bad}


def gate1(root):
    root = Path(root)
    rows = {}
    gated_roi = {v: r for v, r in VD.GATED}
    for v, (vr, _) in rows_parallel(root, list(VW.GATED_VIEWS), only={v: {gated_roi[v]} for v in VW.GATED_VIEWS}).items():
        for roi, rr in vr.items():
            rows[(v, roi)] = rr
    cj = root / 'B' / 'contract.json'
    contract = json.loads(cj.read_text()) if cj.exists() else {}
    grp = contract_groups(contract)
    bg = VD.b_gate(bool(contract.get('all_pass')), rows)
    storage, sinfo = storage_table(root)
    Vc = load(root, 'S_VCS')
    diffs = h_map_diffs(Vc, storage) if Vc is not None else {}
    hm, hm_why = VD.h_map(rows, storage, diffs)
    inp, l_star, inp_states = VD.input_sufficiency(rows)
    stops = []
    if not bg['pass']:
        stops.append('STOP_B')
    else:
        if hm == VD.NSUP:
            stops.append('STOP_MAP')
        if inp == VD.NSUP:
            stops.append('STOP_INPUT')
    chain_stop = next((s for s in stops if s in ('STOP_B', 'STOP_INPUT')), None)
    out = {'b_gate': bg, 'contract_groups': grp, 'H_MAP': hm, 'H_MAP_why': hm_why, 'input': inp, 'l_star': l_star,
           'input_states': inp_states, 'stops': stops, 'stop': chain_stop,
           'rows': {f'{k[0]}:{k[1]}': v for k, v in rows.items()}, 'storage': storage, 'storage_info': sinfo,
           'diffs': {f'{g}-{c}': d for (g, c), d in diffs.items()}}
    (root / 'GATE1.json.tmp').write_text(json.dumps(out, indent=1, default=str)); os.replace(root / 'GATE1.json.tmp', root / 'GATE1.json')
    for s in ('STOP_B', 'STOP_MAP', 'STOP_INPUT'):
        if (root / s).exists():
            os.remove(root / s)
    for s in stops:
        (root / s).write_text(json.dumps({'stop': s, 'chain_stops': s in ('STOP_B', 'STOP_INPUT'), 'b_gate': bg['pass'], 'H_MAP': hm,
                                          'input': inp}, default=str))
    print('GATE1', json.dumps({'b_gate': bg['pass'], 'H_MAP': hm, 'input': inp, 'l_star': l_star, 'stops': stops}), flush=True)
    return out


def qp_rows(root, view):
    """Q (the camera's complete image) vs the new path references P (A/ref_<view>_p*.npy) per ROI on the ROI's full blocks: Q's SE by
    the delete-one-launch jackknife per seed (the two seeds averaged), P's SE over the passes; WL119B Stage A rule
    |Q - P| <= 0.01 P + 3 hypot(SE_Q, SE_P) and SE_P / P <= 0.01."""
    files = sorted(f for f in (Path(root) / 'A').glob(f'ref_{view}_p*.npy') if re.fullmatch(rf'ref_{view}_p\d+\.npy', f.name))
    V = load(root, view)
    if V is None or not files:
        return None
    P = [np.load(f).astype(np.float64).sum(-1) for f in files]
    out = {}
    for roi, m in V['rois'].items():
        ok, cs = ADB.full_blocks(m)
        if int(m.sum()) < 64 or not ok.any():
            continue
        w = cs[ok]
        qs, qv = [], []
        for k in (0, 1):
            lb = cam_blk(V, k, P_TOT)[:, ok]                       # [L, nb] per-launch contributions to the image block sums
            tot = lb.sum(0); L = lb.shape[0]
            q = float((w * tot).sum() / (w.sum() * 64))           # ROI mean radiance (RGB sum) over the full blocks
            jk = np.array([(w * (tot - lb[i]) * L / (L - 1)).sum() / (w.sum() * 64) for i in range(L)]) if L > 1 else np.array([q])
            qs.append(q); qv.append(float((L - 1) / L * ((jk - jk.mean()) ** 2).sum()) if L > 1 else float('nan'))
        q = float(np.mean(qs)); qse = math.sqrt(sum(qv)) / 2
        bm = np.repeat(np.repeat(ok.reshape(32, 32), 8, 0), 8, 1) & m
        pv = [float(p[bm].mean()) for p in P]
        p = float(np.mean(pv)); pse = float(np.std(pv, ddof=1) / math.sqrt(len(pv))) if len(pv) > 1 else float('nan')
        okq = bool(abs(q - p) <= QP_TOL['q_vs_p_abs'] * p + QP_TOL['q_vs_p_sig'] * math.hypot(qse, pse))
        okn = bool(pse / p <= QP_TOL['ref_noise']) if p > 0 else False
        out[roi] = {'Q': q, 'Q_se': qse, 'P': p, 'P_se': pse, 'rel': (q - p) / p if p > 0 else float('nan'), 'Q_qualified': okq,
                    'P_noise_ok': okn, 'ok': bool(okq and okn), 'n_pass': len(P)}
    return out


def cost_decomposition(bench, storage, sinfo, e1info):
    """Brief Stage E record: reused parameters, reused object-local state, recomputed scene-dependent input, recomputed external
    transport, per-query optical computation (measured / estimate / not measured)."""
    B = (bench or {}).get('views', {})
    q = {v: {k: b.get(k) for k in ('OCQ_x_room1_ms', 'OCQ_x_net_room1_ms', 'rays_per_read_OCQ_x', 'rays_per_read_OCQ_map',
                                    'internal_hits_per_read_mean') if k in b} for v, b in B.items()}
    return {
        'reused_representation_parameters': {'value': 0, 'status': 'measured', 'note': 'OCQ v1 has no fitted or learned parameters'},
        'reused_object_local_state': {'map_bytes': sinfo.get('maps'), 'map_build_s_alone': (bench or {}).get('map_build_s'),
                                      'status': 'measured (bench, GPU alone); reuse validity: H_REUSE'},
        'recomputed_scene_dependent_input': {'room_field_slot_bytes': sinfo.get('room_ecro_slot_form (H_EFF)'),
                                             'room_field_build_estimate_s': (bench or {}).get('room_field_build_estimate_s'),
                                             'status': 'storage measured; construction: analytic estimate from a measured rate (bench)'},
        'recomputed_external_transport': {'Cpush_per_light_s_alone': (bench or {}).get('cpush_s_per_light'),
                                          'Cpush_seconds_in_e1_under_contention': e1info,
                                          'ecro_external_operator': 'not measured (ECRO Phase 2; unchanged)'},
        'per_query_optical_computation': {'per_view': q, 'status': 'measured (bench wall time incl. host overhead, GPU alone)'}}


def final(root):
    root = Path(root)
    g1 = json.loads((root / 'GATE1.json').read_text())
    rows, views = {}, {}
    for v, (vr, meta) in rows_parallel(root, list(VW.VIEWS)).items():
        views[v] = meta
        for roi, rr in vr.items():
            rows[(v, roi)] = rr
    reg = regime(root, views)
    if not reg['seeds_ok'] or reg['dev'] is None:
        raise SystemExit(f'seed regime check failed: {json.dumps(reg)}')
    contract = json.loads((root / 'B' / 'contract.json').read_text()) if (root / 'B' / 'contract.json').exists() else {}
    grp = contract_groups(contract)
    # reference contracts at familywise z: pt120 vs camera class-2 on every material ROI; c1_pt1 vs camera class-1 on the through ROIs
    k2 = [k for k in rows if VD.material(rows, k) and VD.contract(rows[k].get('pt120_vs_cam'), 1.0) is not None
          and str(rows[k]['pt120_vs_cam'].get('se_kind', '')).startswith('launch_jackknife')]
    z2 = VD.z_fw(2 * len(k2))
    for k in rows:
        rows[k]['_ref_ok'] = VD.contract(rows[k].get('pt120_vs_cam'), z2) if k in k2 else None
    k1 = [k for k in VD.THROUGH_ROIS if k in rows and VD.material(rows, k, 1) and VD.jackknife_row(rows[k].get('c1_pt1_vs_cam'))
          and VD.contract(rows[k].get('c1_pt1_vs_cam'), 1.0) is not None]
    ref1_excluded = sorted(f'{v}:{r}' for (v, r) in VD.THROUGH_ROIS if (v, r) in rows and VD.material(rows, (v, r), 1)
                           and rows[(v, r)].get('c1_pt1_vs_cam') and not VD.jackknife_row(rows[(v, r)]['c1_pt1_vs_cam']))
    z1 = VD.z_fw(2 * max(len(k1), 1))
    for k in k1:
        rows[k]['_ref1_ok'] = VD.contract(rows[k].get('c1_pt1_vs_cam'), z1)
    qp = {}
    for v in sorted(VW.NEW_FV):
        qp[v] = qp_rows(root, v)
        for (vv, roi), rr in rows.items():
            if vv == v:
                q = (qp[v] or {}).get(roi)
                rr['_QP'] = q
                if rr.get('_ref_ok') is True and not (q and q['ok']):
                    rr['_ref_ok'] = False if q else None
    ref_excluded = sorted(f'{v}:{r}' for (v, r) in rows if VD.material(rows, (v, r)) and (v, r) not in k2 and rows[(v, r)].get('pt120_vs_cam'))
    storage, sinfo = storage_table(root)
    bg = VD.b_gate(bool(contract.get('all_pass')), rows)
    oscan = VD.o_contract_scan(rows)
    diffs = {tuple(k.split('-', 1)): v for k, v in g1.get('diffs', {}).items()}
    hm, hm_why = VD.h_map(rows, storage, diffs)
    maps_stopped = 'STOP_MAP' in (g1.get('stops') or [])
    hmp, hmp_why = VD.h_map_practical(rows, storage, hm_why.get('decisive_map'))
    inp, l_star, inp_states = VD.input_sufficiency(rows)
    outp, outp2 = VD.output_sufficiency(inp, rows)
    bench = json.loads((root / 'E' / 'bench.json').read_text()) if (root / 'E' / 'bench.json').exists() else None
    costs = {'ray_ratio': None, 'ray_ok': {'exact': None, 'map': None}}
    if bench:
        rr = {}
        for v, B in bench['views'].items():
            cam = B['camera_rays_per_pixel_sample_R1']['segments'] + B['camera_rays_per_pixel_sample_R1']['shadow']
            rr[v] = {'exact': B['rays_per_read_OCQ_x'] * B['class2_reads_per_camera_sample'] / max(cam, 1e-30),
                     'map': B['rays_per_read_OCQ_map'] * B['class2_reads_per_camera_sample'] / max(cam, 1e-30)}
        costs = {'ray_ratio': rr, 'ray_ok': {kd: all(x[kd] <= VD.RAY_BUDGET for x in rr.values()) for kd in ('exact', 'map')},
                 'gpu_exclusive': bench.get('gpu_exclusive')}
    # practical frontier vs G on the floor caustic (paired differences against pt120)
    Vc = load(root, 'S_VCS'); frontier = {'pairs': {}, 'dominates': None}
    if Vc is not None:
        prac = [a for a, _ in VD.practical_arms(storage, maps_stopped) if a in Vc['names']]
        dom = True
        for g in VD.G_ARMS:
            if g not in Vc['names'] or g not in storage:
                continue
            ok = False
            for p in prac:
                if storage.get(p, float('inf')) <= storage[g]:
                    try:
                        d = pdiff(Vc, 'floor_caustic', g, p)
                    except Exception as e:
                        frontier['pairs'][f'{g}-{p}'] = {'error': str(e)[:120]}; continue
                    frontier['pairs'][f'{g}-{p}'] = d
                    ok = ok or d['ci95'][0] > 0
            dom = dom and ok
        frontier['dominates'] = dom
    he, he_why = VD.h_eff(rows, storage, costs, frontier, maps_stopped)
    e1, e1sec = {}, {}
    for obj in ('sph', 'lens'):
        f = root / 'C' / f'e1_{obj}.json'
        if f.exists():
            jj = json.loads(f.read_text())
            e1[obj] = dict(jj['metrics'], **jj.get('diffs', {}))
            e1sec[obj] = jj.get('push_seconds_under_contention')
    reuse_pairs = {}
    for v, fix in (('S_moved_V0', 'S_moved'), ('LZ_moved_VCL', 'LZ_moved')):
        Vm = load(root, v)
        if Vm is None:
            continue
        for order, lay in VW.MAPS_REBUILT.get(fix, ()):
            a_, b_ = f'{order}_{lay}', f'rb_{order}_{lay}'
            if a_ not in Vm['names'] or b_ not in Vm['names']:
                continue
            for roi in Vm['rois']:
                k = (v, roi)
                if k in rows and VD.material(rows, k) and rows[k].get('_ref_ok') is True:
                    try:
                        reuse_pairs[(v, roi, a_)] = pdiff(Vm, roi, a_, b_)
                    except Exception as e:
                        reuse_pairs[(v, roi, a_)] = {'error': str(e)[:120]}
    hr, hr_why = VD.h_reuse(rows, l_star, contract, reuse_pairs)
    hc, hc_why = VD.h_compose(inp, e1)
    lens, lens_why = VD.lens_transfer(rows, l_star, storage, oscan, maps_stopped)
    opt = VD.label_optical(bg, oscan, hm, rows)
    L = {'optical': opt, 'H_MAP': hm, 'H_MAP_practical': hmp, 'input': inp, 'output': outp, 'H_EFF': he, 'H_REUSE': hr,
         'H_COMPOSE': hc, 'lens': lens, 'rough': VD.NRUN, 'ecro_compatibility': VD.NRUN, 'learned_integration': VD.NRUN}
    stop = g1.get('stop')
    if stop == 'STOP_B':          # semantics not established: nothing else is evaluable
        L.update({k: VD.NEVL for k in ('H_MAP', 'H_MAP_practical', 'input', 'output', 'H_EFF', 'H_REUSE', 'H_COMPOSE', 'lens')})
        L['optical'] = VD.label_optical(bg, oscan, hm, rows)      # NOT_SUPPORTED for semantics or a measured O failure, else NOT_EVALUABLE
    elif stop == 'STOP_INPUT':    # the candidate stopped at GATE1: the later stages did not run
        L.update({k: VD.NRUN for k in ('output', 'H_EFF', 'H_REUSE', 'H_COMPOSE', 'lens')})
        L['H_MAP'], L['input'] = g1['H_MAP'], g1['input']
    if maps_stopped and stop is None:   # STOP_MAP: the stored maps stopped as candidates; H_REUSE concerns them
        L['H_REUSE'] = VD.NRUN
    ph = VD.phase1(L, {'H_REUSE_causes': hr_why.get('causes'), 'lens_cause': lens_why.get('cause'), 'l_star': l_star,
                       'H_EFF_cause': he_why.get('cause') if stop is None else None, 'optical_cause': bg.get('cause'),
                       'decisive_map': hm_why.get('decisive_map')})
    # final stop markers (labels only; the chain has ended), derived from the final labels after the stop overrides
    prac_adq = [a for a in (he_why.get('adequate_practical') or [])]
    stops = list(g1.get('stops') or [])
    if stop is None and not prac_adq and L['H_EFF'] != VD.NRUN:
        stops.append('STOP_ORACLE')
    if L['H_REUSE'] == VD.NSUP:
        stops.append('STOP_REUSE')
    for s in ('STOP_ORACLE', 'STOP_REUSE'):
        if (root / s).exists():
            os.remove(root / s)
        if s in stops:
            (root / s).write_text(json.dumps({'stop': s, 'chain_stops': False}))
    out = {'labels': L, 'phase1': ph, 'stops': stops, 'regime': reg, 'b_gate': bg, 'contract_groups': grp, 'O_contract_scan': oscan,
           'reference_contracts': {'z_class2': z2, 'n_class2': len(k2), 'z_class1': z1, 'n_class1': len(k1),
                                   'material_below_jackknife_support (not qualified, descriptive)': ref_excluded,
                                   'class1_material_below_jackknife_support (not qualified, descriptive)': ref1_excluded,
                                   'failed_class2': [f'{v}:{r}' for (v, r) in k2 if rows[(v, r)]['_ref_ok'] is False],
                                   'class1': {f'{v}:{r}': rows[(v, r)].get('_ref1_ok') for (v, r) in VD.THROUGH_ROIS if (v, r) in rows},
                                   'Q_vs_P_new_fixture_views': qp},
           'H_MAP_why': hm_why, 'H_MAP_practical_why': hmp_why, 'l_star': l_star, 'input_states': inp_states, 'output_part2': outp2, 'H_EFF_why': he_why,
           'H_REUSE_why': hr_why, 'H_COMPOSE_why': hc_why, 'lens_why': lens_why, 'costs': costs, 'frontier': frontier, 'e1': e1,
           'storage': storage, 'storage_info': sinfo, 'contract': contract, 'gate1_stops': g1.get('stops'), 'views': views,
           'cost_decomposition': cost_decomposition(bench, storage, sinfo, e1sec),
           'rows': {f'{k[0]}:{k[1]}': v for k, v in rows.items()}, 'bench': bench}
    (root / 'analysis.json.tmp').write_text(json.dumps(out, indent=1, default=str)); os.replace(root / 'analysis.json.tmp', root / 'analysis.json')
    (root / 'verdicts.json.tmp').write_text(json.dumps({'labels': L, 'phase1': ph, 'stops': stops, 'regime': reg}, indent=1))
    os.replace(root / 'verdicts.json.tmp', root / 'verdicts.json')
    print('FINAL', json.dumps(L), json.dumps(ph), json.dumps(stops), flush=True)


if __name__ == '__main__':
    import multiprocessing as mp
    mp.set_start_method('fork', force=True) if hasattr(os, 'fork') else None
    r, mode = sys.argv[1], sys.argv[2]
    gate1(r) if mode == 'gate1' else final(r)
