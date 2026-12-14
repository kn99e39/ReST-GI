"""WL132 regression helper: native-stack replay of the WL126D Stage D cohort tables (legacy stack, subprocess of regress132.py).

The local legacy stack (external/8dna26/.venv-cu128, Mitsuba 3.5.1 / Dr.Jit 0.4.6, torch 2.8, RTX 5080) is the exact environment of
the WL126D primary evidence. This replays, per Stage D view, what render126d.run_view computes before any readout (no image is
rendered): render126d.build (cohort, C0 group, dense / native couplings, frozen C1 chain), Chain.inputs, Chain.physical (half A / B
tables), Chain.run (every D arm, both seeds) and Chain.oracles, plus the E2_T1 stale tables as render126d loads them (copies of the
stored E2_T0 tables). It is the same-stack counterpart of WL131's auth126d_131.py (a LabServer69 / Mitsuba 3.8 port, which is NOT
imported here: WL131 may still amend ecro_gr131). Nothing is trained; no frozen file is written.

Rules (the WL126D protocol freezes no replay tolerance; nothing new is introduced):
  * every table vs results/dft126d/stageD/tables/<view>.npz: bitwise, or max |d| within the WL130 same-path rerun-control rule of
    the frozen opaque H2 regression (experiments/ecro_mch130/opaque130.py:258-259: <= 4 x max(rerun, 1e-9) for T), with the rerun
    measured here (each stage evaluated twice in this process; WL126D's CUDA sparse projection is not run-to-run deterministic);
  * recv / patches arrays equal (as auth126d_131 and render126d assert);
  * build contracts equal to the stored view record (booleans / dicts exact; floats within protocol130 gate_opaque
    max_metric_rel_diff 1e-5, the rule WL130 applied to reproduced WL126D metrics);
  * the view record's table metrics (render126d.table_errors vs physical half B; per receiver class for E2) within the same 1e-5.
  python regress132_auth126d.py OUT.json [VIEW ...]
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
D126 = REPO / 'experiments' / 'ecro_dft126d'
STAGED = REPO / 'results' / 'dft126d' / 'stageD'
GATE_OPAQUE = json.loads((REPO / 'experiments' / 'ecro_mch130' / 'protocol' / 'protocol130.json').read_text())['stageA']['gate_opaque']
REL_METRIC = GATE_OPAQUE['max_metric_rel_diff']            # 1e-5
RERUN_FLOOR = 1e-9                                          # opaque130.py:259 (T)

import numpy as np  # noqa: E402
import torch  # noqa: E402

_frac = os.environ.get('INT132_TORCH_MEM_FRACTION')
if _frac and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(_frac))   # a cap does not change computed values
sys.path.insert(0, str(D126))
import render126d as R  # noqa: E402


def maxabs(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max()) if a.size else 0.0


def npy(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def leaves(o, pre=''):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(leaves(v, f'{pre}.{k}' if pre else str(k)))
    elif isinstance(o, (bool, str)) or o is None:
        out[pre] = o
    elif isinstance(o, (int, float)):
        out[pre] = float(o)
    return out


def compare_values(cur, ref):
    """booleans / strings exact, numbers within REL_METRIC (relative to |ref|)."""
    a, b = leaves(cur), leaves(ref)
    worst, bad = 0.0, []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            bad.append(f'{k}: missing')
            continue
        x, y = a[k], b[k]
        if isinstance(x, float) and isinstance(y, float):
            r = abs(x - y) / max(abs(y), 1e-30) if x != y else 0.0
            worst = max(worst, r)
            if r > REL_METRIC:
                bad.append(f'{k}: {x} vs {y} (rel {r:.3g})')
        elif x != y:
            bad.append(f'{k}: {x!r} vs {y!r}')
    return {'n': len(b), 'max_rel_diff': worst, 'failures': bad[:20], 'n_failures': len(bad), 'pass': not bad}


def table_check(cur, rerun, stored):
    d, r = maxabs(cur, stored), maxabs(cur, rerun)
    bit = bool(np.array_equal(np.asarray(cur), np.asarray(stored)))
    return {'max_abs_vs_stored': d, 'max_abs_rerun': r, 'stored_max_abs': float(np.abs(stored).max()) if stored.size else 0.0,
            'bitwise': bit, 'pass': bit or d <= 4 * max(r, RERUN_FLOOR)}


def view_tables(ch, co, kind, cfgd, x, seed, draws):
    halves, TP, subP = ch.physical(kind, cfgd, seed, draws)
    Tarm, deliver = ch.run(x)
    orc = ch.oracles(halves[0], deliver)
    return {'TP': npy(torch.stack(TP)), 'subP': npy(torch.stack(subP))}, {**Tarm, **orc}, TP


def run(out_path, want):
    out_path = Path(out_path).resolve()
    os.chdir(REPO)                                         # WL126D protocol paths are repository-relative
    full = json.loads((D126 / 'protocol126D.json').read_text())
    proto = full['stageD']
    c0p = dict(full['stageC0'], dev_banks=0)
    c0_root = Path(full['stageC1']['c0_root'])
    specs = proto['views']
    order = [s['view'] for s in specs]
    want = want or order
    unknown = sorted(set(want) - set(order))
    if unknown:
        raise SystemExit(f'unknown views {unknown}')
    R.configure()                                          # RTX 5080 assert, TF32 off, matmul 'highest' (as WL126D)
    res = {'rules': {'tables': 'bitwise or max|d| <= 4 x max(rerun, 1e-9) (opaque130.py:258-259)',
                     'metrics_and_contracts': f'rel <= {REL_METRIC} (protocol130 stageA.gate_opaque.max_metric_rel_diff)'},
           'env': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'mitsuba': R.mi.__version__,
                   'drjit': R.dr.__version__, 'memory_fraction': _frac, 'python': sys.version.split()[0]},
           'views': {}, 'checks': {}}
    cache = {}
    for s in specs:
        if s['view'] not in want:
            continue
        view = s['view']
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        ix = order.index(view)
        E = R.build(s, c0p, c0_root, cache, None)
        co, g, ch = E['co'], E['g'], E['ch']
        er = s['family'] == 'er'
        v = None if er else dict(R.registry()[s['registry']])
        cfg = R.view_light(s, g, v)
        kind = 'light' if er else 'sss'
        cfgd = {'lights': cfg}
        x, atoms = ch.inputs(kind, cfgd)
        seed = proto['physical_seed_base'] + ix * 104729
        phys, T, TP = view_tables(ch, co, kind, cfgd, x, seed, c0p['sss_draws'])
        phys_r, T_r, _ = view_tables(ch, co, kind, cfgd, x, seed, c0p['sss_draws'])      # same-path rerun control
        stale = {}
        if s.get('stale_from'):
            with np.load(STAGED / 'tables' / f"{s['stale_from']}.npz") as z:
                for name in ('D1_SS', 'D3_FF'):
                    for sd in R.SEEDS:
                        stale[f'STALE_{name}/{sd}'] = R.t(z[f'T|{name}/{sd}'])
        stored = np.load(STAGED / 'tables' / f'{view}.npz')
        rec = json.loads((STAGED / 'views' / f'{view}.json').read_text())
        row = {'atoms': int(len(atoms[0])), 'seed': seed, 'tables': {}}
        row['recv_patches_equal'] = bool(np.array_equal(stored['recv'], co.recv) and np.array_equal(stored['patches'], co.patches))
        for k in ('TP', 'subP'):
            row['tables'][k] = table_check(phys[k], phys_r[k], stored[k])
        for k, Tk in T.items():
            key = f'T|{k}'
            row['tables'][key] = (table_check(npy(Tk), npy(T_r[k]), stored[key]) if key in stored.files
                                  else {'pass': False, 'reason': 'not in the stored table file'})
        stored_T = sorted(f for f in stored.files if f.startswith('T|') and not f.startswith('T|STALE_'))
        row['stored_tables_not_recomputed'] = sorted(set(stored_T) - {f'T|{k}' for k in T})
        row['stale_tables'] = 'copied from the stored stale_from tables (as render126d), not recomputed' if stale else None
        # build contracts (render126d.build) vs the stored view record
        sc = {k: rec['contracts'][k] for k in E['contracts'] if k in rec['contracts']}
        row['contracts'] = compare_values(E['contracts'], sc)
        row['contracts']['missing_in_record'] = sorted(set(E['contracts']) - set(rec['contracts']))
        # reverse direction (wave-1 review): a contract the stored record has but the current build no longer emits is a change.
        # binned_subcell_mean_equals_patch is reported separately below (float-rounding contract, not gated).
        row['contracts']['missing_in_build'] = sorted(set(rec['contracts']) - set(E['contracts']) - {'binned_subcell_mean_equals_patch'})
        pB = R.rows_from_T(TP[1])[0]
        sp = torch.as_tensor(phys['subP'][1], device=pB.device)
        row['binned_subcell_mean_equals_patch'] = {
            'current': float((sp.mean(1) - pB).abs().max() / pB.abs().max().clamp_min(1e-30)),
            'stored': rec['contracts'].get('binned_subcell_mean_equals_patch'), 'note': 'reported, not gated (float-rounding level contract)'}
        # view-record table metrics (render126d.run_view) vs the stored record
        allT = {**T, **stale}
        tb = {k: R.table_errors(Tk, TP[1]) for k, Tk in allT.items()}
        tb['O_phys_halfA'] = R.table_errors(TP[0], TP[1])
        mt = {'tables': tb}
        ref = {'tables': rec['tables']}
        if er:
            cls = R.receiver_classes(co)
            mt['tables_class'] = {}
            for c, m in cls.items():
                mm = R.t(m, torch.bool)
                r_ = {k: R.table_errors(Tk[mm], TP[1][mm]) for k, Tk in allT.items()}
                r_['O_phys_halfA'] = R.table_errors(TP[0][mm], TP[1][mm])
                r_['physical_patch_sum_B'] = float(R.lum(R.rows_from_T(TP[1][mm])[0].sum(0).cpu().numpy()))
                mt['tables_class'][c] = r_
            ref['tables_class'] = rec['tables_class']
        row['metrics'] = compare_values(mt, ref)
        row['seconds'] = time.time() - t0
        row['peak_torch_bytes'] = torch.cuda.max_memory_allocated()
        row['stored_view_seconds_incl_render'] = rec.get('seconds')
        res['views'][view] = row
        ck = res['checks']
        ck[f'{view}.recv_patches_equal'] = row['recv_patches_equal']
        for k, r_ in row['tables'].items():
            ck[f'{view}.{k}'] = bool(r_['pass'])
        ck[f'{view}.all_stored_tables_recomputed'] = not row['stored_tables_not_recomputed']
        ck[f'{view}.contracts'] = bool(row['contracts']['pass'] and not row['contracts']['missing_in_record']
                                       and not row['contracts']['missing_in_build'])
        ck[f'{view}.metrics'] = bool(row['metrics']['pass'])
        res['all_pass'] = all(ck.values())
        print(view, f"{row['seconds']:.0f}s", 'tables bitwise', sum(r_.get('bitwise', False) for r_ in row['tables'].values()), '/',
              len(row['tables']), 'pass', all(ck[k] for k in ck if k.startswith(view + '.')), 'metrics max rel',
              row['metrics']['max_rel_diff'], flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    res['all_pass'] = bool(res['checks']) and all(res['checks'].values())
    out_path.write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
    return res['all_pass']


def plumbing(out_path):
    """Development check of this helper only (NOT the regression; no table is recomputed, no GPU work beyond the imports): every
    render126d name used above exists, every view has its stored table file and record, and the comparison functions accept the
    stored records against themselves and reject mutated copies."""
    names = ('configure', 'build', 'registry', 'view_light', 'SEEDS', 't', 'lum', 'rows_from_T', 'table_errors', 'receiver_classes', 'mi', 'dr')
    ck = {f'render126d.{n}': hasattr(R, n) for n in names}
    full = json.loads((D126 / 'protocol126D.json').read_text())
    for s in full['stageD']['views']:
        v = s['view']
        p, j = STAGED / 'tables' / f'{v}.npz', STAGED / 'views' / f'{v}.json'
        ck[f'{v}.stored_files'] = p.is_file() and j.is_file()
        if not ck[f'{v}.stored_files']:
            continue
        z = np.load(p)
        rec = json.loads(j.read_text())
        ck[f'{v}.identity_tables'] = all(table_check(z[k], z[k], z[k])['bitwise'] for k in z.files if k not in ('recv', 'patches'))
        k0 = next(k for k in z.files if k.startswith('T|'))
        m = z[k0].copy()
        m.flat[0] += 1e-3 * max(float(np.abs(m).max()), 1e-6)
        ck[f'{v}.mutated_table_rejected'] = not table_check(m, m, z[k0])['pass']   # rerun bitwise, stored differs
        ref = {'tables': rec['tables'], **({'tables_class': rec['tables_class']} if 'tables_class' in rec else {})}
        ck[f'{v}.identity_metrics'] = compare_values(ref, json.loads(json.dumps(ref)))['pass']
        mut = json.loads(json.dumps(ref))
        kk = next(iter(mut['tables']))
        mut['tables'][kk]['patch'] *= 1 + 1e-4
        ck[f'{v}.mutated_metric_rejected'] = not compare_values(mut, ref)['pass']
        ck[f'{v}.stale_source_present'] = (not s.get('stale_from')) or (STAGED / 'tables' / f"{s['stale_from']}.npz").is_file()
    res = {'plumbing': True, 'checks': ck, 'all_pass': all(ck.values()), 'note': 'helper self-check only; not a regression result'}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('plumbing', sum(ck.values()), '/', len(ck), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--plumbing':
        plumbing(sys.argv[2])
        sys.stdout.flush()
        os._exit(0)
    ok = run(sys.argv[1], sys.argv[2:])
    sys.stdout.flush()
    os._exit(0)                     # Dr.Jit 0.4.6 shutdown precaution; the verdict is in the JSON
