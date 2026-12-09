"""WL122 Stage A analysis: pooled debiased errors with cluster-bootstrap CIs over the held-out lights, matched-budget paired
comparisons, byte / state / cost accounting and the frozen verdicts (verdicts122). Writes table.json and verdicts.json (CPU only).

usage: analyze122.py run=<run dir>   (reads <run>/obj/<obj>_heldout_*.npz, <run>/obj/meta_<obj>_heldout.json, <run>/tests/tests.json)
"""
import glob, json, math, re, sys, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import verdicts122 as V

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ecro_rc121'))
import eval121 as E  # noqa: E402

B_BOOT = 2000
LADDER = [(1, 1, 2), (1, 1, 4), (2, 2, 2), (2, 2, 4)]
SKIP = ('REF', 'neg', 'time', 'img', 'q', 'cls')


def nb(dim, d):
    return math.comb(dim + d, d)


def n_room_cells(lev):
    cs = {1: 0.25, 2: 0.125, 4: 0.0625, 8: 0.03125}[lev]
    return sum(int(round(su / cs)) * int(round(sv / cs)) for su, sv in ((3, 3), (3, 2), (3, 2), (3, 2), (3, 3)))


def cname(k):
    return f'C{k[0]}{k[1]}_{k[2]}'


def load(run, obj, split='heldout'):
    files = sorted(glob.glob(f'{run}/obj/{obj}_{split}_*.npz'))
    parts = defaultdict(list); extra = defaultdict(list)
    for fn in files:
        z = np.load(fn)
        keys = sorted({k.rsplit('/', 1)[0] for k in z.files if k.endswith('/A') and k.split('/')[0] not in SKIP})
        for k in keys:
            arm, est = k.split('/', 1)
            if f'REF/{est}/A' not in z.files:
                continue
            e, num, den, vr, va = E.debiased((z[f'{k}/A'], z[f'{k}/B']), (z[f'REF/{est}/A'], z[f'REF/{est}/B']))
            parts[(est, arm)].append((num, den, vr, va))
        for k in z.files:
            if k.startswith('neg/') and k.endswith('/A'):
                extra['neg/' + k.split('/')[1]].append(z[k].tolist())
            if k.startswith('time/') and k.endswith('/A'):
                extra['time/' + k.split('/')[1]].append(z[k].tolist())
        extra['ref_flux'].append(z['ref_flux'].tolist()); extra['src_flux'].append(z['src_flux'].tolist())
        extra['src_rays'].append(z['src_rays'].tolist())
    return parts, extra, len(files)


def row(parts, seed):
    e = E.stats_from_parts(parts)
    lo, hi = E.bootstrap(parts, B_BOOT, seed)
    den = sum(p[1] for p in parts)
    return {'eps': e, 'lo': lo, 'hi': hi, 'state': V.three_state(lo, hi), 'ref_noise': math.sqrt(sum(p[2] for p in parts) / den),
            'arm_noise': math.sqrt(sum(p[3] for p in parts) / den), 'n_lights': len(parts)}


def paired(pa, pb, seed):
    lo, hi = E.bootstrap(pa, B_BOOT, seed, paired=pb)
    return {'d': E.stats_from_parts(pa) - E.stats_from_parts(pb), 'dlo': lo, 'dhi': hi}


def arm_geom(arm, ncell):
    """(persistent-bytes key, per-source state bytes: float32 input coefficients + output coefficients)."""
    m = re.match(r'(?:cr_)?G_(\w+?)_(\d)_[pd]$', arm)
    if m:
        lv, lev = m.group(1), int(m.group(2))
        return f'G_{lv}_{lev}', 4 * ncell[lv] + 4 * n_room_cells(lev)
    m = re.match(r'(?:cr_)?C(\d)(\d)_(\d)_[pd]$', arm)
    if m:
        din, dout, lev = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f'C{din}{dout}_{lev}', None                     # input level filled by the caller (primary level)
    return None, None


def seed_of(s):
    return zlib.crc32(s.encode()) % 100003


def main(run):
    run = Path(run)
    tests = json.loads((run / 'tests' / 'tests.json').read_text()) if (run / 'tests' / 'tests.json').exists() else {}
    tests_ok = bool(tests) and tests.get('all_ok', False)
    T, allparts, BYTES, NCELL, EXTRA = {}, {}, {}, {}, {}
    import layout121 as LY  # noqa: E402  (cell counts)
    for obj in E.OBJECTS:
        parts, extra, nf = load(run, obj)
        if nf == 0:
            continue
        meta = json.loads((run / 'obj' / f'meta_{obj}_heldout.json').read_text())
        shape, c, kind, levels, prim = E.OBJECTS[obj]
        NCELL[obj] = {lv: LY.ObjectLayout(shape, c, lv).NCELL for lv in levels}
        BYTES[obj] = {}
        for key, m in meta['construct'].items():
            if key.endswith('/A'):
                BYTES[obj].update(m['bytes'])
        allparts[obj] = parts
        EXTRA[obj] = extra
        lvE = levels[0]
        for (est, arm), p in parts.items():
            if arm.startswith(('Gstar', 'R_')):
                bk, sb = None, None
            else:
                bk, sb = arm_geom(arm, NCELL[obj])
            r = row(p, seed_of(f'{obj}/{est}/{arm}'))
            r['bytes'] = BYTES[obj].get(bk) if bk else None
            if bk and bk.startswith('C'):
                din, dout, lev = int(bk[1]), int(bk[2]), int(bk[4])
                sb = 4 * NCELL[obj][lvE] * nb(4, din) + 4 * n_room_cells(lev) * nb(2, dout)
            r['state_bytes'] = sb
            T[f'{obj}|{est}|{arm}'] = r

    def g_rows(obj, est, s):
        out = []
        for (e, a) in allparts[obj]:
            if e == est and re.match(rf'G_\w+?_\d_{s}$', a):
                out.append((T[f'{obj}|{est}|{a}']['eps'], T[f'{obj}|{est}|{a}']['bytes'], a))
        return out

    def compare(obj, est, arm_c, s, tag):
        c_bytes = T[f'{obj}|{est}|{arm_c}']['bytes']
        g = V.matched_grid(g_rows(obj, est, s), c_bytes)
        pr = paired(allparts[obj][(est, arm_c)], allparts[obj][(est, g)], seed_of(f'{tag}/{obj}/{est}/{arm_c}/{g}'))
        gbest = min(g_rows(obj, est, s))[2]
        pb = paired(allparts[obj][(est, arm_c)], allparts[obj][(est, gbest)], seed_of(f'{tag}b/{obj}/{est}/{arm_c}/{gbest}'))
        return dict(est=f'{obj}|{est}', c_arm=arm_c, matched_g=g, eps_c=T[f'{obj}|{est}|{arm_c}']['eps'],
                    eps_g=T[f'{obj}|{est}|{g}']['eps'], c_bytes=c_bytes, g_bytes=T[f'{obj}|{est}|{g}']['bytes'],
                    c_state=T[f'{obj}|{est}|{arm_c}']['state'], **pr,
                    best_g_any_bytes=gbest, eps_gbest=T[f'{obj}|{est}|{gbest}']['eps'],
                    gbest_bytes=T[f'{obj}|{est}|{gbest}']['bytes'], d_vs_best=pb['d'], dlo_vs_best=pb['dlo'], dhi_vs_best=pb['dhi'])
    per_rung = {'p': {}, 'd': {}}
    desc_rows = {'p': {}, 'd': {}}
    for s in 'pd':
        for k in LADDER:
            rn = cname(k)
            per_rung[s][rn] = [compare(obj, est, f'{rn}_{s}', s, 'conc') for obj, est in V.GATED_CONC if obj in allparts]
            desc_rows[s][rn] = [compare(obj, est, f'{rn}_{s}', s, 'desc') for obj, est in V.DESC_CONC if obj in allparts]
    dist_rows = {}; dist = {}
    if 'O' in allparts:
        for k in LADDER:
            rn = cname(k)
            dist_rows[rn] = [compare(obj, est, f'{rn}_p', 'p', 'dist') for obj, est in V.DIST]
            dist[rn] = V.h_dist(dist_rows[rn])
    eff_p = V.h_eff(per_rung['p']); eff_d = V.h_eff(per_rung['d'])
    src = V.h_src(eff_p, eff_d)
    bytes_by_rung = {cname(k): {obj: BYTES[obj].get(cname(k), 0) for obj in BYTES} for k in LADDER}
    gate = V.stage_b_gate(per_rung['p'], dist, bytes_by_rung)
    stage = V.stage_a(eff_p, eff_d, gate)
    # descriptive: continuous readout vs painted histogram field; candidate vs WL121 relation arm; negativity; timings
    cont = {}
    for obj in allparts:
        for (est, arm) in allparts[obj]:
            if arm.startswith('cr_') and (est, arm[3:]) in allparts[obj]:
                cont[f'{obj}|{est}|{arm[3:]}'] = {'eps_painted': T[f'{obj}|{est}|{arm[3:]}']['eps'], 'eps_continuous': T[f'{obj}|{est}|{arm}']['eps'],
                                                  **paired(allparts[obj][(est, arm)], allparts[obj][(est, arm[3:])], seed_of(f'cr/{obj}/{est}/{arm}'))}
    neg = {}; timing = {}
    for obj, ex in EXTRA.items():
        for k, v in ex.items():
            if k.startswith('neg/'):
                a = np.array(v)                                        # per light: neg_flux, abs_flux, sum_flux
                neg[f'{obj}|{k[4:]}'] = {'neg_frac_of_abs_median': float(np.median(a[:, 0] / np.maximum(a[:, 1], 1e-300))),
                                         'neg_frac_of_abs_max': float(np.max(a[:, 0] / np.maximum(a[:, 1], 1e-300)))}
            if k.startswith('time/'):
                a = np.array(v)
                timing[f'{obj}|{k[5:]}'] = {'median_s': np.median(a, 0).tolist(),
                                            'fields': ['encode', 'apply', 'paint', 'continuous readout'][:a.shape[1]]}
    D = {'tests_ok': tests_ok, 'H_EFF_practical': eff_p, 'H_EFF_dense': eff_d, 'H_DIST_by_rung': dist, 'H_SRC': src,
         'STAGE_B_GATE': {'passed': gate[0], 'rung': gate[1], 'reasons': gate[2]}, 'STAGE_A': stage,
         'rows_gated': per_rung, 'rows_descriptive': desc_rows, 'rows_distributed': dist_rows, 'bytes': BYTES, 'ncell': NCELL,
         'continuous_readout': cont, 'negativity': neg, 'timing': timing}
    (run / 'table.json').write_text(json.dumps(T, indent=1, default=str))
    (run / 'verdicts.json').write_text(json.dumps(D, indent=1, default=str))
    for k in ('tests_ok', 'H_EFF_practical', 'H_EFF_dense', 'H_DIST_by_rung', 'H_SRC', 'STAGE_A'):
        print(k, D[k])
    print('gate', D['STAGE_B_GATE'])
    for s in 'pd':
        for rn, rows in per_rung[s].items():
            for r in rows:
                print(f"{s} {r['est']:18s} {r['c_arm']:10s} {r['eps_c']:.4f} ({r['c_bytes']}) vs {r['matched_g']:12s} {r['eps_g']:.4f} ({r['g_bytes']})"
                      f"  d [{r['dlo']:+.4f}, {r['dhi']:+.4f}]  best G {r['best_g_any_bytes']} {r['eps_gbest']:.4f}")


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'])
