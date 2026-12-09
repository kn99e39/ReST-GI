"""WL121 analysis: pooled debiased errors with cluster-bootstrap CIs over the held-out lights, paired differences, storage / state
accounting and the frozen verdicts. Writes table.json and verdicts.json (CPU only).

usage: analyze121.py run=<run dir>   (reads <run>/obj/*.npz, <run>/obj/meta_*.json, <run>/bench/bench.json, <run>/tests/tests.json,
                                      <run>/fit/gfit_*.npz)
"""
import glob, json, math, re, sys, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import eval121 as E
import verdicts121 as V

B_BOOT = 2000


def n_room_cells(lev):
    cs = {1: 0.25, 2: 0.125, 4: 0.0625, 8: 0.03125}[lev]
    return sum(int(round(su / cs)) * int(round(sv / cs)) for su, sv in ((3, 3), (3, 2), (3, 2), (3, 2), (3, 3)))


def load(run, obj, split='heldout'):
    files = sorted(glob.glob(f'{run}/obj/{obj}_{split}_*.npz'))
    parts = defaultdict(list); extra = defaultdict(list)
    for fn in files:
        z = np.load(fn)
        keys = sorted({k.rsplit('/', 1)[0] for k in z.files if k.endswith('/A') and not k.startswith('img/')})
        for k in keys:
            arm, est = k.split('/', 1)
            e, num, den, vr, va = E.debiased((z[f'{k}/A'], z[f'{k}/B']), (z[f'REF/{est}/A'], z[f'REF/{est}/B']))
            parts[(est, arm)].append((num, den, vr, va))
        extra['ref_flux'].append(z['ref_flux'].tolist()); extra['src_flux'].append(z['src_flux'].tolist())
        extra['src_rays'].append(z['src_rays'].tolist()); extra['secs'].append(float(z['secs'][0]))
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


def persistent_bytes(meta, obj, arm):
    shape, c, kind, levels, prim = E.OBJECTS[obj]
    m = re.match(r'G_(\w+?)_(\d)_[pd]$', arm)
    if m:
        return meta['construct'][f'{m.group(1)}/A']['g_bytes'][m.group(2)]
    m = re.match(r'C(1?)_(\w+?)_[pd]$', arm)
    if m:
        return meta['construct'][f'{m.group(2)}/A']['rel_bytes_K1' if m.group(1) else 'rel_bytes']
    if arm.startswith('Gfit'):
        ncell = {'S': 2048, 'LZ': 4608, 'O': 32}[obj]
        return 4 * ncell * n_room_cells(8)
    return None


def state_bytes(meta, obj, arm, bench):
    """Per-source state: G = binned s + room table; G_fit = s_E + level-8 table; C = its practical ray list."""
    ncell = {lv: None for lv in ()}
    m = re.match(r'G_(\w+?)_(\d)_[pd]$', arm)
    if m:
        lv, lev = m.group(1), int(m.group(2))
        nc = meta['ncell'][lv]
        return 4 * nc + 4 * n_room_cells(lev)
    if arm.startswith('Gfit'):
        return 4 * meta['ncell'][E.OBJECTS[obj][3][0]] + 4 * n_room_cells(8)
    if arm.startswith('C_') or arm.startswith('C1_'):
        return bench[obj]['C_' + E.OBJECTS[obj][4]]['ray_state_bytes'] if bench else None
    return None


def main(run):
    run = Path(run)
    bench = json.loads((run / 'bench' / 'bench.json').read_text()) if (run / 'bench' / 'bench.json').exists() else None
    tests = json.loads((run / 'tests' / 'tests.json').read_text()) if (run / 'tests' / 'tests.json').exists() else {}
    tests_ok = bool(tests) and all(v.get('ok', True) for v in tests.values())
    T = {}; D = {}
    metas = {}
    allparts = {}
    for oi, obj in enumerate(E.OBJECTS):
        parts, extra, nf = load(run, obj)
        if nf == 0:
            continue
        meta = json.loads((run / 'obj' / f'meta_{obj}.json').read_text())
        shape, c, kind, levels, prim = E.OBJECTS[obj]
        import layout121 as LY  # noqa: E402  (torch import only for the cell counts)
        meta['ncell'] = {lv: LY.ObjectLayout(shape, c, lv).NCELL for lv in levels}
        metas[obj] = meta
        allparts[obj] = parts
        for (est, arm), p in parts.items():
            if arm == 'REF':
                continue
            r = row(p, 1000 * oi + zlib.crc32(f'{est}/{arm}'.encode()) % 997)
            r['persistent_bytes'] = persistent_bytes(meta, obj, arm)
            r['state_bytes'] = state_bytes(meta, obj, arm, bench)
            T[f'{obj}|{est}|{arm}'] = r
        T[f'{obj}|_extra'] = {k: v for k, v in extra.items()}
    # ---- concentrated: C* (practical) vs the best practical G per estimand
    def best_g(obj, est, suffix):
        cands = [(T[f'{obj}|{est}|{a}']['eps'], a) for (e, a) in allparts[obj] if e == est and
                 (re.match(r'G_\w+_\d_' + suffix + '$', a) or a == 'Gfit_' + suffix)]
        return min(cands)[1] if cands else None

    def compare(obj, est, arm_c, suffix, seed):
        g = best_g(obj, est, suffix)
        pr = paired(allparts[obj][(est, arm_c)], allparts[obj][(est, g)], seed)
        rc, rg = T[f'{obj}|{est}|{arm_c}'], T[f'{obj}|{est}|{g}']
        return dict(est=f'{obj}|{est}', c_arm=arm_c, best_g=g, eps_c=rc['eps'], eps_g=rg['eps'], c_state=rc['state'],
                    c_bytes=rc['persistent_bytes'], g_bytes=rg['persistent_bytes'], c_state_bytes=rc['state_bytes'],
                    g_state_bytes=rg['state_bytes'], **pr)
    conc_rows = {}
    for sfx in ('p', 'd'):
        rows = []
        for i, (obj, est) in enumerate(sorted(E.CONCENTRATED)):
            if obj in allparts:
                rows.append(compare(obj, est, f'C_{E.OBJECTS[obj][4]}_{sfx}', sfx, 5000 + i))
        conc_rows[sfx] = rows
    ctrl_rows = []
    for i, (obj, est) in enumerate(sorted(E.CONTROL)):
        if obj in allparts:
            ctrl_rows.append(compare(obj, est, f'C_{E.OBJECTS[obj][4]}_p', 'p', 6000 + i))
    # ---- attribution at the same input level (practical): C vs best G of that level, C vs C_bin
    attr = []
    for i, (obj, est) in enumerate(sorted(E.CONCENTRATED)):
        if obj not in allparts:
            continue
        for lv in E.OBJECTS[obj][3]:
            gs = [(T[f'{obj}|{est}|{a}']['eps'], a) for (e, a) in allparts[obj] if e == est and re.match(rf'G_{lv}_\d_p$', a)]
            g = min(gs)[1]
            pg = paired(allparts[obj][(est, f'C_{lv}_p')], allparts[obj][(est, g)], 7000 + i)
            pb = paired(allparts[obj][(est, f'C_{lv}_p')], allparts[obj][(est, f'Cb_{lv}_p')], 7100 + i)
            po = paired(allparts[obj][(est, f'C_{lv}_p')], allparts[obj][(est, 'O_p')], 7200 + i) if (est, 'O_p') in allparts[obj] else None
            attr.append(dict(est=f'{obj}|{est}', level=lv, best_g=g, dhi_g=pg['dhi'], dlo_g=pg['dlo'], d_g=pg['d'], dhi_bin=pb['dhi'],
                             dlo_bin=pb['dlo'], d_bin=pb['d'], c_minus_O=po))
    conc_p = V.h_conc(conc_rows['p'])
    conc_d = V.h_conc(conc_rows['d']) if conc_rows['d'] else None
    dist = V.h_dist(ctrl_rows) if ctrl_rows else None
    src = V.h_src(conc_p, conc_d)
    reloc = V.h_reloc(conc_p, [r['c_state_bytes'] or 0 for r in conc_rows['p']], [r['g_state_bytes'] or 0 for r in conc_rows['p']])
    prim_attr = [a for a in attr if a['level'] == E.OBJECTS[a['est'].split('|')[0]][4]]
    mat = V.material(prim_attr)
    arch = V.architecture(tests_ok, conc_p, dist, src, reloc)
    D = {'tests_ok': tests_ok, 'H_MATERIAL': mat, 'H_CONC_practical': conc_p, 'H_CONC_dense': conc_d, 'H_DIST': dist, 'H_SRC': src,
         'H_RELOC': reloc, 'ARCHITECTURE': arch, 'conc_rows': conc_rows, 'ctrl_rows': ctrl_rows, 'attribution': attr}
    (run / 'table.json').write_text(json.dumps(T, indent=1, default=str))
    (run / 'verdicts.json').write_text(json.dumps(D, indent=1, default=str))
    for k in ('tests_ok', 'H_MATERIAL', 'H_CONC_practical', 'H_CONC_dense', 'H_DIST', 'H_SRC', 'H_RELOC', 'ARCHITECTURE'):
        print(k, D[k])
    for r in conc_rows['p'] + ctrl_rows:
        print(f"{r['est']:22s} {r['c_arm']:8s} {r['eps_c']:.4f} vs {r['best_g']:10s} {r['eps_g']:.4f}  d [{r['dlo']:+.4f}, {r['dhi']:+.4f}]"
              f"  bytes C {r['c_bytes']} G {r['g_bytes']}")


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['run'])
