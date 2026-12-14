"""WL132 historical regression harness (plan section 9: "historical regression suites run as subprocesses in their own stacks with
their frozen tolerances"; Stage A critic: "the frozen per-lineage scripts, run as subprocesses in their own environments ... do not add
a layer that re-opens the frozen tolerances").

What it does
  * A registry (SUITES) of the existing frozen per-lineage regression scripts: command, stack, working directory, expected output,
    tolerance source (file + LF sha256), historical reference record, documented known failures, historical run time, local data.
  * --run <suite|quick|all>: runs each suite as ONE subprocess in its own stack (new = rest_rt117_venv / Mitsuba 3.9.1; legacy =
    external/8dna26/.venv-cu128 / Mitsuba 3.5.1), with outputs redirected to results/int132/regress/raw/<suite>/<stamp>/ (never into a
    historical evidence folder), and writes results/int132/regress/<suite>.json.
  * Verdict per suite. The suite's OWN pass flags are authoritative (no threshold is re-applied or changed here). The harness compares
    the pattern of those flags with the stored historical record of the same suite:
        PASS        every historically passing check passes, every documented historical failure still fails, same check set
        REGRESSION  a historically passing check fails now
        CHANGED     a historical failure now passes, or the check set differs (needs a human reading; not a pass)
        ERROR       non-zero exit / no output / unparsable output
        BLOCKED     required local data or interpreter missing (nothing run)
    Numeric drift of the common numeric leaves (current vs historical record) is reported, never gated.
  * Device memory: nvidia-smi memory.used polled every 0.5 s (device level; WDDM has no per-process figure, other processes included).
  * --deps-write / --deps-check: the affected dependency set of ecro_int132 (historical modules it imports or plans to import, plus
    their static import closure) with LF-normalised sha256 at HEAD and in the working tree -> results/int132/regress/dependency_set.json;
    the check mode fails if any recorded file changed (HEAD or working tree) since the record.
  * --selftest: numeric checks of this harness (registry, parsers on the stored records, verdict logic on mutated copies, drift metric,
    dependency hashing / change detection, stack interpreters) -> results/int132/dev/regress132_selftest.json.

Stdlib only at import (numpy is imported lazily by the XRI R4 parser, which reuses analyze_xri.test_flags verbatim).
  python regress132.py --list
  python regress132.py --run quick            (suites marked quick; each <= ~2 min, device memory measured)
  python regress132.py --run tests86          (any single suite, also deferred ones; deferred suites belong to the Stage B chain)
  python regress132.py --deferred             (exact command lines of the deferred suites)
  python regress132.py --deps-write | --deps-check
  python regress132.py --selftest
"""
from __future__ import annotations

import argparse
import ast
import copy
import datetime as _dt
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / 'experiments'
OUT = REPO / 'results' / 'int132' / 'regress'
DEV_OUT = REPO / 'results' / 'int132' / 'dev'
XRI_ROOT = Path(os.environ.get('INT132_XRI_OUTROOT', r'C:\Projects\recon_xri\int132'))   # XRI scripts refuse any folder in the repo
XRI_ART = Path(r'C:\Projects\restgi_artifacts\ecro_recon_xri')
XRI_HIST = Path(r'C:\Projects\recon_xri\out')
LR3_XML = r'C:\Users\dna10\TransGI-Reproduction-data\scenes\living-room-3\scene_transgi.xml'
MI39 = str(REPO / 'external' / 'mi39_dyn101')

STACKS = {
    'new': {
        'python': r'C:\Users\dna10\rest_rt117_venv\Scripts\python.exe',
        'desc': 'rest_rt117_venv: Python 3.11.9, torch 2.8.0+cu128, triton-windows; Mitsuba 3.9.1 / Dr.Jit 1.5.0 from external/mi39_dyn101 '
                'via env117 (sitecustomize TerminateProcess exit wrapper installed)',
        'env': {'RT117_MI_DIR': MI39, 'DYN101_MI_DIR': MI39, 'DYN101_MI_VERSION': '3.9.1', 'WL117_LR3_XML': LR3_XML,
                'REP115_LR3_XML': LR3_XML, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'},
    },
    'legacy': {
        'python': str(REPO / 'external' / '8dna26' / '.venv-cu128' / 'Scripts' / 'python.exe'),
        'desc': 'external/8dna26/.venv-cu128: Python 3.11.9, torch 2.8.0+cu128, Mitsuba 3.5.1 / Dr.Jit 0.4.6 (D01_LOOP_RECORD=0 on the 5080)',
        'env': {'D01_LOOP_RECORD': '0', 'PYTHONUNBUFFERED': '1', 'PYTHONIOENCODING': 'utf-8'},
    },
}
BASE_ENV = {'PYTHONDONTWRITEBYTECODE': '1'}
# XRI wrapper environment (copy of experiments/ecro_recon_xri/main/pyxri.cmd lines 9-25; sha256 recorded in each suite record)
PYXRI = EXP / 'ecro_recon_xri' / 'main' / 'pyxri.cmd'


def xri_env(run_dir):
    return {'RT117_REP_STACK': 'new', 'XRI_ART': str(XRI_ART), 'RESTGI_RECON_STORE': str(XRI_ART / 'store'),
            'REP114_OUT': str(XRI_ART / 'store' / 'ecro_rep114'), 'REP115_OUT': str(XRI_ART / 'store' / 'ecro_rep115'),
            'REP116_OUT': str(XRI_ART / 'store' / 'ecro_rep116'), 'XRI_OUT': str(run_dir), 'REP117_OUT': str(Path(run_dir) / 'rep117'),
            'REP116A_OUT': str(Path(run_dir) / 'rep116a'), 'MPLCONFIGDIR': str(XRI_ROOT / 'mpl')}


# ------------------------------------------------------------------------------------------------------------------------- hashing
def sha256_bytes(b, normalise_eol=True):
    if normalise_eol:
        b = b.replace(b'\r\n', b'\n')
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, normalise_eol=True):
    p = Path(path)
    return sha256_bytes(p.read_bytes(), normalise_eol) if p.is_file() else None


def git(*args, binary=False):
    r = subprocess.run(['git', *args], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        return None
    return r.stdout if binary else r.stdout.decode('utf-8', 'replace').strip()


def head_commit():
    return git('rev-parse', 'HEAD')


def sha256_at_head(rel):
    b = git('show', f'HEAD:{rel}', binary=True)
    return None if b is None else sha256_bytes(b)


# ------------------------------------------------------------------------------------------------------------------ JSON helpers
def jload(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.is_file() else None


def jdump(obj, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding='utf-8')
    os.replace(tmp, p)
    return p


TIMING_KEY = re.compile(r'(second|_s$|_ms|^ms|time|wall|readout_s|smi|host|_mb$|mb_|alloc|reserved|memory|clock|util|pid|date|ckpt|'
                        r'mi_dir|path|sha|hash|digest|version|torch|python|head|gpu|vram|cpu|bytes|stamp)', re.I)


def numeric_leaves(obj, pre=''):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(numeric_leaves(v, f'{pre}.{k}' if pre else str(k)))
    elif isinstance(obj, list):
        if len(obj) <= 4096:
            for i, v in enumerate(obj):
                out.update(numeric_leaves(v, f'{pre}[{i}]'))
    elif isinstance(obj, bool) or obj is None:
        pass
    elif isinstance(obj, (int, float)):
        out[pre] = float(obj)
    return out


def drift(cur, ref, top=8):
    """Reporting only: relative differences of the common numeric leaves (timing / environment keys excluded)."""
    a, b = numeric_leaves(cur), numeric_leaves(ref)
    common = [k for k in a if k in b and not TIMING_KEY.search(k.split('.')[-1].split('[')[0]) and not TIMING_KEY.search(k)]
    rows, equal = [], 0
    for k in common:
        x, y = a[k], b[k]
        if (x == y) or (math.isnan(x) and math.isnan(y)):
            equal += 1
            continue
        d = abs(x - y)
        rows.append((d / max(abs(y), 1e-30), d, k, x, y))
    rows.sort(reverse=True)
    return {'n_common_numeric': len(common), 'n_bitwise_equal': equal, 'n_differ': len(rows),
            'max_rel_diff': rows[0][0] if rows else 0.0,
            'largest': [{'key': k, 'current': x, 'reference': y, 'rel': r, 'abs': d} for r, d, k, x, y in rows[:top]],
            'note': 'reporting only; the suite verdict uses the suite\'s own pass flags'}


# ------------------------------------------------------------------------------------------------------------------- parsers
# Each parser maps a suite output JSON to {check_name: bool} using the suite's OWN pass flags (aggregation by all() only where the
# suite stores per-item flags without a top-level flag). No tolerance is applied here, except where noted as the frozen gate expression
# copied verbatim from the owning lineage (opaque130: stage130.stage_a; XRI R4: analyze_xri.test_flags / r4).
def p_suffix(sfx, exclude):
    def f(d):
        return {k: bool(v) for k, v in d.items() if k.endswith(sfx) and k not in exclude and v is not None}
    return f


def p_testlist(d):
    t = d.get('tests', d)
    if isinstance(t, dict) and 'tests' in t:
        t = t['tests']
    out = {}
    for r in t:
        k = r['test']
        while k in out:                     # duplicated test names (not expected) are kept apart
            k += '#'
        out[k] = bool(r['pass'])
    return out


def p_compile(d):
    return {'pass': bool(d['pass'])}


def p_tests130a(d):
    t = d.get('tests', d)
    out = {}
    for k, v in t.items():
        if not isinstance(v, dict):
            continue
        if 'pass' in v:
            out[k] = bool(v['pass'])
        else:                               # nsplit / texture store per-item flags only
            for kk, vv in v.items():
                if isinstance(vv, dict) and 'pass' in vv:
                    out[f'{k}.{kk}'] = bool(vv['pass'])
    return out


def opaque_gate():
    pr = jload(EXP / 'ecro_mch130' / 'protocol' / 'protocol130.json')
    return pr['stageA']['gate_opaque']


def p_opaque130(d):
    """stage130.stage_a (experiments/ecro_mch130/stage130.py:114-116) gate expression, verbatim, split into its terms."""
    sm = d.get('summary', {})
    po = opaque_gate()
    if not sm:
        return {'summary_present': False}
    return {'summary_present': True, 'all_bitwise_b_y_T_given_e': bool(sm['all_bitwise_b_y_T_given_e']),
            'all_end_to_end_within_rerun_control': bool(sm['all_end_to_end_within_rerun_control']),
            'all_params_unchanged': bool(sm['all_params_unchanged']), 'all_digests_match_stored': bool(sm['all_digests_match_stored']),
            'max_metric_rel_diff_le_gate': bool(sm['max_metric_rel_diff'] <= po['max_metric_rel_diff'])}


def p_xri_checks(d):
    out = {k: bool(v) for k, v in d['checks'].items()}
    out['all_checks_pass'] = bool(d['all_checks_pass'])
    prov = d.get('provenance') or {}
    if 'ecro_modules_outside_root' in prov:
        out['no_ecro_modules_outside_root'] = not prov['ecro_modules_outside_root']
    return out


def p_r4(d):
    """analyze_xri.r4 (experiments/ecro_recon_xri/validation/analyze_xri.py:198-216) on one tree: test_flags verbatim; the rule's
    C-vs-D flag equality is replaced by the comparison with the stored tree-C record (verdict logic)."""
    sys.path.insert(0, str(EXP / 'ecro_recon_xri' / 'validation'))
    import analyze_xri as AX                     # noqa: E402  (numpy only)
    flags, nat = AX.test_flags(d)
    out = {f'exec.{k}': bool(v) for k, v in flags.items() if k != 'E_lgt1_geometry_equals_F0'}
    for case, r in nat.items():
        out[f'native.{case}.within_process_bitwise'] = bool(r['frame_repeat_current_bitwise'] and r['frame_frozen_vs_eager_bitwise'])
    return out


def p_r5a(d):
    """analyze_xri.r5a rule verbatim."""
    return {'all_bitwise': bool(d.get('all_bitwise')), 'n_cases_96': d.get('n_cases') == 96}


def p_helper(d):
    return {k: bool(v) for k, v in d['checks'].items()}


# ------------------------------------------------------------------------------------------------------------------ registry
def T117(tag, ckpt_dir, spp_hq, ref, hist_s, quick=True):
    args = ['{RAW}/test117_lr3.json', '--ckpt', str(REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / ckpt_dir / 'model.pt'),
            '--tag', tag, '--spp-hq', str(spp_hq)]
    return dict(
        lineage='WL117 (Main native LR3 runtime, ecro_rt117)', stack='new', cwd='experiments/ecro_rt117', script='test117_lr3.py',
        args=args, output='{RAW}/test117_lr3.json', parser=p_suffix('_pass', ('all_pass',)), suite_flag='all_pass',
        tolerance_source=['experiments/ecro_rt117/protocol/wl117.json#correctness.tolerances'],
        reference=str(REPO / 'results' / 'ecro_rt117' / 'local' / 'dev' / ref),
        reference_desc='WL117 Amendment 1 local RTX 5080 dev chain (deployed commit bb8868c5, 2026-12-01)',
        known_failures={'T3_pass': 'source rel L1 vs the WL114C (3090) stored source 1.7e-4 > 1e-4: cross-device nondeterminism (WL117; '
                                   'Stage A audit_env known_failures; xri_validation N2 "failing tests fail in both")',
                        'T8_pass': 'converged readout e1 1.4e-3 vs the WL114C server readouts (cross-device; same sources)'},
        hist_runtime_s=hist_s, hist_runtime_src='C:/Users/dna10/rest_rt117/out/chain_dev.log (t_lr3 47 s, t_lr3_s03 30 s, t_lr3_s08 29 s)',
        gpu_hist='not recorded in the WL117 record (XRI N2 ran it inside a <= ~12 GB chain)',
        data=[REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / ckpt_dir / 'model.pt', REPO / 'results' / 'ecro_lr3_114c' / 'eval',
              REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data' / 'geometry.npz', Path(LR3_XML)],
        quick=quick)


SUITES = {
    'test117_lr3_F10202': T117('VDEN_F_10202', 'F_10202', 512, 'test117_lr3_F10202.json', 47),
    'test117_lr3_F10203': T117('VDEN_F_10203', 'F_10203', 0, 'test117_lr3_F10203.json', 30),
    'test117_lr3_F10208': T117('VDEN_F_10208', 'F_10208', 0, 'test117_lr3_F10208.json', 29),
    'test117_compile': dict(
        lineage='WL117 (torch.compile generator vs model86)', stack='new', cwd='experiments/ecro_rt117', script='test117_compile.py',
        args=['{RAW}/test117_compile.json'], output='{RAW}/test117_compile.json', parser=p_compile, suite_flag='pass',
        tolerance_source=['experiments/ecro_rt117/protocol/wl117.json#correctness.tolerances'],
        reference=str(REPO / 'results' / 'ecro_rt117' / 'local' / 'dev' / 'test117_compile.json'),
        reference_desc='WL117 Amendment 1 local dev chain', known_failures={}, hist_runtime_s=19,
        hist_runtime_src='C:/Users/dna10/rest_rt117/out/chain_dev.log (t_compile 19 s)', gpu_hist='not recorded',
        data=[REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt', Path(LR3_XML)], quick=True),
    'xri_rawonly_sss': dict(
        lineage='WL118A XRI (N6 raw-only)', stack='new', cwd='experiments/ecro_recon_xri/validation', script='v_rawonly_xri.py',
        args=['--scene', 'sss'], output='{XRI}/rawonly_sss.json', parser=p_xri_checks, suite_flag='all_checks_pass', xri=True,
        tolerance_source=['experiments/ecro_recon_xri/protocol/xri_validation.json#rules', 'experiments/ecro_recon_xri/validation/rules_xri.py'],
        reference=str(XRI_HIST / 'n6_sss' / 'rawonly_sss.json'), reference_desc='WL118A evidence chain 2026-12-05 (tree C aa26f5c6)',
        known_failures={}, hist_runtime_s=8, hist_runtime_src='C:/Projects/recon_xri/xri.status', gpu_hist='device memory.used 5508 MiB (chain, incl. desktop)',
        data=[XRI_ART / 'store', REPO / 'results' / 'ecro_sr115' / 'primary' / 'stageC' / 'CAR1' / 'model.pt'], quick=True),
    'xri_rawonly_lr3': dict(
        lineage='WL118A XRI (N6 raw-only)', stack='new', cwd='experiments/ecro_recon_xri/validation', script='v_rawonly_xri.py',
        args=['--scene', 'lr3'], output='{XRI}/rawonly_lr3.json', parser=p_xri_checks, suite_flag='all_checks_pass', xri=True,
        tolerance_source=['experiments/ecro_recon_xri/protocol/xri_validation.json#rules', 'experiments/ecro_recon_xri/validation/rules_xri.py'],
        reference=str(XRI_HIST / 'n6_lr3' / 'rawonly_lr3.json'), reference_desc='WL118A evidence chain 2026-12-05',
        known_failures={}, hist_runtime_s=22, hist_runtime_src='C:/Projects/recon_xri/xri.status', gpu_hist='device memory.used 5080 MiB (chain)',
        data=[XRI_ART / 'store', REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt', Path(LR3_XML)], quick=True),
    'xri_focused_sss': dict(
        lineage='WL118A XRI (N3 N4 R5b-R11 focused)', stack='new', cwd='experiments/ecro_recon_xri/validation', script='v_focused_xri.py',
        args=['--scene', 'sss'], output='{XRI}/focused_sss.json', parser=p_xri_checks, suite_flag='all_checks_pass', xri=True,
        tolerance_source=['experiments/ecro_recon_xri/protocol/xri_validation.json#rules', 'experiments/ecro_recon_xri/validation/rules_xri.py'],
        reference=str(XRI_HIST / 'f_sss' / 'focused_sss.json'), reference_desc='WL118A evidence chain 2026-12-05',
        known_failures={}, hist_runtime_s=21, hist_runtime_src='C:/Projects/recon_xri/xri.status', gpu_hist='device memory.used <= 5035 MiB; torch peak alloc 1045 MB',
        data=[XRI_ART / 'store', REPO / 'results' / 'ecro_sr115' / 'primary' / 'stageC' / 'CAR1' / 'model.pt'], quick=True),
    'xri_focused_lr3': dict(
        lineage='WL118A XRI (N3 N4 R5b-R11 focused)', stack='new', cwd='experiments/ecro_recon_xri/validation', script='v_focused_xri.py',
        args=['--scene', 'lr3'], output='{XRI}/focused_lr3.json', parser=p_xri_checks, suite_flag='all_checks_pass', xri=True,
        tolerance_source=['experiments/ecro_recon_xri/protocol/xri_validation.json#rules', 'experiments/ecro_recon_xri/validation/rules_xri.py'],
        reference=str(XRI_HIST / 'f_lr3' / 'focused_lr3.json'), reference_desc='WL118A evidence chain 2026-12-05',
        known_failures={}, hist_runtime_s=21, hist_runtime_src='C:/Projects/recon_xri/xri.status', gpu_hist='device memory.used <= 5772 MiB; torch peak alloc 1126 MB',
        data=[XRI_ART / 'store', REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt', Path(LR3_XML)], quick=True),
    'test_r117_sss': dict(
        lineage='WL117 DR (ecro_rep117 test_r117, XRI R4)', stack='new', cwd='experiments/ecro_rep117', script='test_r117.py',
        args=['--scene', 'sss'], output='{XRI}/rep117/tests/test_sss.json', parser=p_r4, suite_flag=None, xri=True, prep='r4',
        tolerance_source=['experiments/ecro_rep117/protocol (rep117.json)', 'experiments/ecro_recon_xri/validation/analyze_xri.py#test_flags/r4',
                          'experiments/ecro_recon_xri/validation/rules_xri.py#TOL'],
        reference=str(XRI_HIST / 'r4_C_sss' / 'rep117' / 'tests' / 'test_sss.json'), reference_desc='WL118A R4, tree C (2026-12-05)',
        known_failures={}, hist_runtime_s=35, hist_runtime_src='C:/Projects/recon_xri/xri.status (r4_C_sss)', gpu_hist='not recorded',
        data=[XRI_ART / 'inputs' / 'ecro_rep117' / 'native', XRI_ART / 'store'], quick=True),
    'test_r117_lr3': dict(
        lineage='WL117 DR (ecro_rep117 test_r117, XRI R4)', stack='new', cwd='experiments/ecro_rep117', script='test_r117.py',
        args=['--scene', 'lr3'], output='{XRI}/rep117/tests/test_lr3.json', parser=p_r4, suite_flag=None, xri=True, prep='r4',
        tolerance_source=['experiments/ecro_rep117/protocol (rep117.json)', 'experiments/ecro_recon_xri/validation/analyze_xri.py#test_flags/r4',
                          'experiments/ecro_recon_xri/validation/rules_xri.py#TOL'],
        reference=str(XRI_HIST / 'r4_C_lr3' / 'rep117' / 'tests' / 'test_lr3.json'), reference_desc='WL118A R4, tree C (2026-12-05)',
        known_failures={}, hist_runtime_s=37, hist_runtime_src='C:/Projects/recon_xri/xri.status (r4_C_lr3)', gpu_hist='not recorded',
        data=[XRI_ART / 'inputs' / 'ecro_rep117' / 'native', XRI_ART / 'store', Path(LR3_XML)], quick=True),
    'xri_r5a_equiv': dict(
        lineage='WL118A XRI R5a (WL116A synthetic equivalence)', stack='new', cwd='experiments/ecro_rep116a', script='equiv_r116a.py',
        args=['synthetic', '--tag', '_xri'], output='{XRI}/rep116a/stageB/equiv_synthetic_xri.json', parser=p_r5a, suite_flag=None, xri=True,
        tolerance_source=['experiments/ecro_recon_xri/validation/analyze_xri.py#r5a (all_bitwise, n_cases 96)'],
        reference=str(XRI_HIST / 'r5a_C' / 'rep116a' / 'stageB' / 'equiv_synthetic_xri.json'), reference_desc='WL118A R5a tree C',
        known_failures={}, hist_runtime_s=16, hist_runtime_src='C:/Projects/recon_xri/xri.status (r5a_C)', gpu_hist='not recorded',
        data=[XRI_ART / 'store'], quick=True),
    'tests128': dict(
        lineage='WL128 (optics128 / ports128 analytic + closure tests)', stack='legacy', cwd='experiments/ecro_opt128', script='tests128.py',
        args=['{RAW}/tests128.json'], output='{RAW}/tests128.json', parser=p_testlist, suite_flag=None,
        tolerance_source=['experiments/ecro_opt128/tests128.py (per-check tolerances in code)'],
        reference=str(REPO / 'results' / 'opt128' / 'stageA' / 'stageA.json'), reference_desc='WL128 Stage A primary (85/85; same functions in process)',
        known_failures={}, hist_runtime_s=11, hist_runtime_src='results/opt128/dev/results_tests_dev.json seconds 10.5 (70-test dev version)',
        gpu_hist='not recorded', data=[], quick=True),
    'tests130': dict(
        lineage='WL130 (state / response / coupling / composition / linearity / ownership / rigid reuse)', stack='legacy',
        cwd='experiments/ecro_mch130', script=str(HERE / 'regress132_t130.py'), args=['{RAW}/tests130.json'], output='{RAW}/tests130.json',
        parser=p_testlist, suite_flag=None, env={'MCH130_GPU_MEM_FRACTION': '0.25'},
        tolerance_source=['experiments/ecro_mch130/tests130.py (per-check tolerances in code; linearity <= 1e-12 declared)'],
        reference=str(REPO / 'results' / 'mch130' / 'stageA' / 'stageA.json'),
        reference_desc='WL130 Stage A primary 192/192 (regress132_t130.py replays stage130.stage_a lines 103-105: test nets seed '
                       'protocol130 stageA.test_net_seed + r; the tests130.py CLI would use seeds 4242/4243)',
        known_failures={}, hist_runtime_s=None, hist_runtime_src='results/mch130/stageA/log.txt (Stage A start not logged; tests + 2 x 1500-step nets)',
        gpu_hist='not recorded (WL130 torch cap 0.85 at import; set to 0.25 here, a cap does not change computed values: common128.py:7-9)',
        data=[], quick=True),
    'opaque130': dict(
        lineage='WL130 V9 / WL126D opaque H2 FLOOR-group regression (opaque130)', stack='legacy', cwd='.', script='experiments/ecro_mch130/opaque130.py',
        args=['{RAW}/opaque_regression.json'], output='{RAW}/opaque_regression.json', parser=p_opaque130, suite_flag=None,
        tolerance_source=['experiments/ecro_mch130/protocol/protocol130.json#stageA.gate_opaque', 'experiments/ecro_mch130/stage130.py:114-116',
                          'experiments/ecro_mch130/opaque130.py:257-259 (end-to-end rerun-control rule)'],
        reference=str(REPO / 'results' / 'mch130' / 'stageA' / 'opaque_regression.json'), reference_desc='WL130 Stage A primary (local 5080)',
        known_failures={}, hist_runtime_s=89, hist_runtime_src='results/mch130/stageA/log.txt ("opaque regression True 89s")',
        gpu_hist='peak 2.52 GB (torch, opaque_regression.json); torch cap 0.4 set by the script',
        data=[REPO / 'results' / 'dft126d' / 'stageC1' / 'checkpoints', REPO / 'results' / 'dft126d' / 'stageC0' / 'c0_BEAMD.npz'], quick=True),
    'tests130a': dict(
        lineage='WL130A (contract / convention / accounting focused tests)', stack='legacy', cwd='experiments/ecro_cam130a', script='tests130a.py',
        args=['{RAW}/tests130a.json'], output='{RAW}/tests130a.json', parser=p_tests130a, suite_flag=None,
        env={'MCH130_GPU_MEM_FRACTION': '0.25'},
        tolerance_source=['experiments/ecro_cam130a/tests130a.py (pass expressions in code)'],
        reference=str(REPO / 'results' / 'cam130a' / 'tests' / 'tests.json'), reference_desc='WL130A primary chain (stage130a.py tests, 2026-12-14)',
        known_failures={}, hist_runtime_s=24, hist_runtime_src='results/cam130a/chain.log (tests 10:40:34-10:40:58)', gpu_hist='not recorded',
        data=[], quick=True),
    'wl126d_stageD_E2_T0_fix': dict(
        lineage='WL126D Stage D cohort tables, native legacy stack (H2 historical regression)', stack='legacy', cwd='.',
        script=str(HERE / 'regress132_auth126d.py'), args=['{RAW}/auth126d.json', 'E2_T0_fix'], output='{RAW}/auth126d.json', parser=p_helper,
        suite_flag='all_pass', env={'INT132_TORCH_MEM_FRACTION': '0.25'},
        tolerance_source=['tables: bitwise or within the WL130 same-path rerun rule (opaque130.py:258-259, 4 x max(rerun, 1e-9) max abs) - '
                          'the WL126D protocol freezes no replay tolerance; Stage D metrics: protocol130 gate_opaque max_metric_rel_diff 1e-5'],
        reference=str(REPO / 'results' / 'dft126d' / 'stageD' / 'tables'), reference_desc='WL126D Stage D primary tables (local 5080, Mitsuba 3.5.1)',
        expected_all_true=True, known_failures={}, hist_runtime_s=43, hist_runtime_src='results/dft126d/stageD/views/E2_T0_fix.json seconds (incl. render)',
        gpu_hist='not recorded', data=[REPO / 'results' / 'dft126d' / 'stageC1' / 'checkpoints', REPO / 'results' / 'dft126d' / 'stageC0'], quick=True),
    # ------------------------------------------------------------------------------------------------ deferred to the Stage B chain
    'wl126d_stageD_all': dict(
        lineage='WL126D Stage D cohort tables, all 7 views, native legacy stack', stack='legacy', cwd='.',
        script=str(HERE / 'regress132_auth126d.py'), args=['{RAW}/auth126d.json'], output='{RAW}/auth126d.json', parser=p_helper,
        suite_flag='all_pass', env={},
        tolerance_source=['as wl126d_stageD_E2_T0_fix'], reference=str(REPO / 'results' / 'dft126d' / 'stageD' / 'tables'),
        reference_desc='WL126D Stage D primary tables', expected_all_true=True, known_failures={}, hist_runtime_s=820,
        hist_runtime_src='results/dft126d/stageD/views/*.json seconds sum 820 s (incl. rendering; SSS views ~200 s each)',
        gpu_hist='not recorded', data=[REPO / 'results' / 'dft126d' / 'stageC1' / 'checkpoints', REPO / 'results' / 'dft126d' / 'stageC0'],
        quick=False, deferred='~10-15 min; SSS views 190-204 s each with physical rerun control'),
    'tests86': dict(
        lineage='WL86 (pt86 transport module V1-V8)', stack='legacy', cwd='experiments/ecro86', script='tests86.py', args=['{RAW}'],
        output='{RAW}/results/tests/tests86.json', parser=p_suffix('_PASS', ('PASS',)), suite_flag='PASS',
        tolerance_source=['experiments/ecro86/tests86.py (stage0.validation V1-V8; spp 1024, tol 0.025 full mode)'],
        reference=str(REPO / 'results' / 'ecro86' / 'results' / 'tests' / 'tests86.json'),
        reference_desc='WL86 S0_tests (run 1) + Amendment 1 V3 re-run (amended record, all PASS)', known_failures={},
        hist_runtime_s=2677, hist_runtime_src='results/ecro86/chain.status.run1 (S0_tests 01:27:46-02:12:23, 6 concurrent processes)',
        gpu_hist='not recorded', data=[EXP / 'ecro86' / 'data' / 'mats86.npz', EXP / 'fnto_compiled83' / 'render83.py'],
        quick=False, deferred='full mode 1024 spp; 45 min in the historical contended chain'),
}

NOT_LOCAL = {
    'auth126d_131': {'what': 'WL131 cross-stack authentication of the frozen WL126D consumer (Mitsuba 3.8 / Dr.Jit 1.3.1 on LabServer69)',
                     'command': 'python experiments/ecro_gr131/auth126d_131.py OUT.json  (LabServer69 env131 stack)',
                     'status': 'not applicable on the local 5080: the native stack here is the legacy venv; wl126d_stageD_* is the native replay'},
    'xri_full_chain': {'what': 'WL118A complete evidence chain (S identity, N1 A/C, N2, N6, focused, R4 C/D, R5a, R8, replay, T1/T2 timing, analysis)',
                       'command': r'powershell -File C:\Projects\recon_xri\launch.ps1 (runs C:\Projects\recon_xri\job_xri.cmd) after main/deploy_xri.sh A C D',
                       'status': 'deferred: needs fresh deployment trees A/C/D (deploy_xri.sh is Mac-side over ssh host Main) and an exclusive GPU for '
                                 'the T1/T2 timing; the working-tree subset (N6, focused, R4, R5a) is in this registry'},
    'testsB_d01': {'what': 'WL119A D01 Stage B rough-dielectric BSDF analytic tests (legacy stack)',
                   'command': 'python experiments/ecro_d01/testsB_d01.py OUT_DIR (legacy venv)',
                   'status': 'no stored local record (D01 ran on LabServer69); BSDF-only, does not exercise tracer_d01'},
}


# ------------------------------------------------------------------------------------------------------------- verdict logic
def verdict(cur, ref, known, expected_all_true=False):
    """cur / ref: {check: bool}. known: documented historical failures. Returns (label, detail)."""
    if cur is None:
        return 'ERROR', {'reason': 'no parsable output'}
    if ref is None:
        if expected_all_true:
            ref = {k: True for k in cur}
        else:
            return 'CHANGED', {'reason': 'no historical reference record'}
    missing = sorted(set(ref) - set(cur))
    added = sorted(set(cur) - set(ref))
    regress = sorted(k for k in ref if k in cur and ref[k] and not cur[k])
    fixed = sorted(k for k in ref if k in cur and not ref[k] and cur[k])
    hist_fail = sorted(k for k in ref if not ref[k])
    undocumented = sorted(k for k in hist_fail if k not in known)
    detail = {'n_checks': len(cur), 'n_pass_now': sum(cur.values()), 'n_pass_ref': sum(ref.values()), 'regressed': regress,
              'historical_failures': hist_fail, 'historical_failures_undocumented': undocumented, 'now_passing_historical_failures': fixed,
              'missing_checks': missing, 'added_checks': added,
              'failing_now': sorted(k for k, v in cur.items() if not v)}
    if regress:
        return 'REGRESSION', detail
    if fixed or missing or added:
        return 'CHANGED', detail
    return 'PASS', detail


# ------------------------------------------------------------------------------------------------------------------ runner
class SmiPoll:
    """Device memory.used (MiB) every dt seconds while a suite runs (WDDM: device level, includes other processes)."""

    def __init__(self, dt=0.5):
        self.dt, self.samples, self._stop = dt, [], threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def query():
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=10)
            u, t, g = [float(x) for x in r.stdout.strip().splitlines()[0].split(',')]
            return {'used': u, 'total': t, 'util': g}
        except Exception:                                   # noqa: BLE001
            return None

    def _run(self):
        while not self._stop.is_set():
            q = self.query()
            if q:
                self.samples.append(q['used'])
            self._stop.wait(self.dt)

    def __enter__(self):
        self.base = self.query()
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join(5)

    def summary(self):
        b = self.base['used'] if self.base else None
        pk = max(self.samples) if self.samples else None
        return {'baseline_used_mib': b, 'peak_used_mib': pk, 'peak_minus_baseline_mib': (pk - b) if (pk is not None and b is not None) else None,
                'n_samples': len(self.samples), 'note': 'device level (WDDM: no per-process figure); concurrent processes included'}


def fmt(s, raw, xri):
    return s.replace('{RAW}', str(raw)).replace('{XRI}', str(xri) if xri else '')


def suite_command(name, raw='<RAW>', xri='<XRI_OUT>'):
    s = SUITES[name]
    st = STACKS[s['stack']]
    script = s['script'] if Path(s['script']).is_absolute() else s['script']
    argv = [st['python'], '-B', script] + [fmt(a, raw, xri) for a in s['args']]
    env = dict(BASE_ENV, **st['env'], **(xri_env(xri) if s.get('xri') else {}), **s.get('env', {}))
    return argv, env, str(REPO / s['cwd'])


def data_missing(s):
    return [str(p) for p in s.get('data', []) if not Path(p).exists()]


def prep_r4(xri_dir):
    """XRI job_xri.cmd :r4 (lines 101-106): REP117_OUT/native = copies of the store's hist inputs (hard links when possible)."""
    src = XRI_ART / 'inputs' / 'ecro_rep117' / 'native'
    dst = Path(xri_dir) / 'rep117' / 'native'
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src.glob('*.npz')):
        t = dst / f.name
        if not t.exists():
            try:
                os.link(f, t)
            except OSError:
                shutil.copy2(f, t)
        n += 1
    return n


def run_suite(name, timeout=900, min_free_mib=6000):
    s = SUITES[name]
    stamp = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    raw = OUT / 'raw' / name / stamp
    raw.mkdir(parents=True, exist_ok=True)
    xri = (XRI_ROOT / f'{name}_{stamp}') if s.get('xri') else None
    rec = {'suite': name, 'lineage': s['lineage'], 'stack': s['stack'], 'stack_desc': STACKS[s['stack']]['desc'],
           'harness': {'file': str(Path(__file__).relative_to(REPO)), 'sha256_lf': sha256_file(__file__)}, 'head': head_commit(),
           'started': stamp, 'raw_dir': str(raw), 'xri_out': str(xri) if xri else None,
           'tolerance_source': [{'ref': t, 'sha256_lf': sha256_file(REPO / t.split('#')[0].split(' ')[0].split(':')[0])
                                 if (REPO / t.split('#')[0].split(' ')[0].split(':')[0]).is_file() else None} for t in s['tolerance_source']],
           'reference': s['reference'], 'reference_desc': s['reference_desc'], 'known_failures': s['known_failures'],
           'hist_runtime_s': s['hist_runtime_s'], 'hist_runtime_src': s['hist_runtime_src'], 'gpu_hist': s['gpu_hist'],
           'quick': s.get('quick', False), 'deferred': s.get('deferred')}
    if s.get('xri'):
        rec['pyxri_cmd_sha256_lf'] = sha256_file(PYXRI)
        rec['label'] = 'WL132 working-tree regression run (not WL118A evidence; XRI dev_smoke rule)'
    st = STACKS[s['stack']]
    miss = data_missing(s) + ([st['python']] if not Path(st['python']).is_file() else [])
    if miss:
        rec.update(verdict='BLOCKED', missing=miss)
        return jdump(rec, OUT / f'{name}.json'), rec
    q = SmiPoll.query()
    if q and q['total'] - q['used'] < min_free_mib:
        rec.update(verdict='BLOCKED', missing=[f'GPU free {q["total"] - q["used"]:.0f} MiB < {min_free_mib} MiB (busy device; rerun later)'])
        return jdump(rec, OUT / f'{name}.json'), rec
    if xri:
        xri.mkdir(parents=True, exist_ok=True)
    if s.get('prep') == 'r4':
        rec['prep'] = {'hist_inputs_linked': prep_r4(xri)}
    argv, env_add, cwd = suite_command(name, raw, xri)
    env = dict(os.environ, **env_add)
    rec['command'] = {'argv': argv, 'cwd': cwd, 'env': env_add}
    log = raw / 'log.txt'
    t0 = time.perf_counter()
    with SmiPoll() as sp, open(log, 'w', encoding='utf-8', errors='replace') as lf:
        try:
            cp = subprocess.run(argv, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            rc = cp.returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    rec['seconds'] = time.perf_counter() - t0
    rec['returncode'] = rc
    rec['gpu'] = sp.summary()
    rec['log_tail'] = log.read_text(encoding='utf-8', errors='replace').splitlines()[-12:]
    outp = Path(fmt(s['output'], raw, xri))
    rec['output'] = str(outp)
    cur_doc = jload(outp)
    if cur_doc is not None and xri:                     # keep a copy of the XRI output next to the harness record
        shutil.copy2(outp, raw / outp.name)
    ref_doc = jload(s['reference']) if Path(s['reference']).is_file() else None
    try:
        cur = s['parser'](cur_doc) if cur_doc is not None else None
    except Exception as e:                              # noqa: BLE001
        cur, rec['parse_error'] = None, repr(e)
    try:
        ref = s['parser'](ref_doc) if ref_doc is not None else None
    except Exception as e:                              # noqa: BLE001
        ref, rec['reference_parse_error'] = None, repr(e)
    if cur_doc is not None and s.get('suite_flag'):
        rec['suite_own_flag'] = {s['suite_flag']: cur_doc.get(s['suite_flag'])}
    lab, det = verdict(cur, ref, s['known_failures'], s.get('expected_all_true', False))
    if lab == 'PASS' and rc not in (0,):
        lab, det['reason'] = 'ERROR', f'returncode {rc} although the output parsed'
    rec['verdict'] = lab
    rec['detail'] = det
    rec['checks'] = cur
    if cur_doc is not None and ref_doc is not None:
        rec['numeric_drift_vs_reference'] = drift(cur_doc, ref_doc)
    return jdump(rec, OUT / f'{name}.json'), rec


# --------------------------------------------------------------------------------------------------------- dependency set
PLANNED = ['model86', 'scene86', 'pt114a', 'mesh102', 'rt117_lr3', 'env117', 'gen117', 'tracer_d01', 'common_d01', 'optics128', 'scene128',
           'render128', 'response130', 'compose130', 'couple130', 'camopt130a', 'walk130a', 'scene130a', 'learn126d', 'render126d',
           'recon_xri', 'pipe_r117', 'rtlr3_r117']


def tracked_py():
    out = git('ls-files', 'experiments/*.py')
    files = [f for f in (out or '').splitlines() if f.endswith('.py')]
    by = {}
    for f in files:
        by.setdefault(Path(f).stem, []).append(f)
    return by


def imports_of(path):
    try:
        tree = ast.parse(Path(path).read_bytes())
    except (SyntaxError, ValueError):
        return set()
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                names.add(a.name.split('.')[0])
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names.add(n.module.split('.')[0])
        elif isinstance(n, ast.Call) and getattr(n.func, 'attr', None) == 'import_module' and n.args and isinstance(n.args[0], ast.Constant) \
                and isinstance(n.args[0].value, str):
            names.add(n.args[0].value.split('.')[0])
    return names


def resolve(name, importer, by):
    """experiments/*/<name>.py by unique stem; with several candidates prefer the importer's directory; else all (conservative)."""
    c = by.get(name, [])
    if len(c) <= 1:
        return c, False
    same = [f for f in c if Path(f).parent == Path(importer).parent]
    return (same, False) if same else (sorted(c), True)


def dependency_set():
    by = tracked_py()
    own = sorted(f for f in by_all(by) if f.startswith('experiments/ecro_int132/'))
    direct = {}
    for f in own:
        for nm in imports_of(REPO / f):
            for r in resolve(nm, f, by)[0]:
                if not r.startswith('experiments/ecro_int132/'):
                    direct.setdefault(r, set()).add(f'import in {Path(f).name}')
    for nm in PLANNED:
        for r in by.get(nm, []):
            direct.setdefault(r, set()).add('planned backend (WL132 work packages)')
    closure, ambiguous, frontier = {}, {}, list(direct)
    while frontier:
        f = frontier.pop()
        if f in closure:
            continue
        closure[f] = sorted(direct.get(f, {'transitive'}))
        for nm in imports_of(REPO / f):
            rs, amb = resolve(nm, f, by)
            if amb:
                ambiguous.setdefault(nm, sorted(rs))
            for r in rs:
                if r not in closure and not r.startswith('experiments/ecro_int132/'):
                    frontier.append(r)
    rows = []
    for f in sorted(closure):
        h, w = sha256_at_head(f), sha256_file(REPO / f)
        rows.append({'path': f, 'role': 'direct' if f in direct else 'transitive', 'why': closure[f], 'sha256_lf_head': h,
                     'sha256_lf_worktree': w, 'worktree_equals_head': h == w})
    return {'schema': 'int132-dependency-set-1', 'head': head_commit(), 'created': _dt.datetime.now().isoformat(timespec='seconds'),
            'own_modules_scanned': own, 'planned': PLANNED, 'n_direct': sum(r['role'] == 'direct' for r in rows), 'n_total': len(rows),
            'ambiguous_stems_included_conservatively': ambiguous,
            'method': 'own ecro_int132 modules + planned backends; static import closure by AST (import / from / importlib.import_module '
                      'literal) resolved to git-tracked experiments/*/<stem>.py (unique stem; importer directory preferred; otherwise every '
                      'candidate); sha256 of CRLF->LF normalised bytes at HEAD (git show) and in the working tree',
            'files': rows}


def by_all(by):
    return [f for v in by.values() for f in v]


def deps_check(path=None):
    path = Path(path or OUT / 'dependency_set.json')
    rec = jload(path)
    if rec is None:
        return {'ok': False, 'reason': f'{path} missing'}
    changed = []
    for r in rec['files']:
        h, w = sha256_at_head(r['path']), sha256_file(REPO / r['path'])
        if h != r['sha256_lf_head'] or w != r['sha256_lf_worktree']:
            changed.append({'path': r['path'], 'head_recorded': r['sha256_lf_head'], 'head_now': h, 'worktree_recorded': r['sha256_lf_worktree'],
                            'worktree_now': w})
    dirty = [r['path'] for r in rec['files'] if not r['worktree_equals_head']]
    return {'ok': not changed, 'record': str(path), 'record_head': rec['head'], 'head_now': head_commit(), 'n_files': len(rec['files']),
            'changed': changed, 'worktree_differs_from_head_at_record': dirty}


# ------------------------------------------------------------------------------------------------------------------ selftest
def selftest():
    T = []

    def chk(name, value, ok, **info):
        T.append({'test': name, 'value': value, 'pass': bool(ok), **info})
        print(f"{'PASS' if ok else 'FAIL'} {name}: {value} {info if info else ''}", flush=True)

    # 1 registry integrity
    req = ('lineage', 'stack', 'cwd', 'script', 'args', 'output', 'parser', 'tolerance_source', 'reference', 'reference_desc', 'known_failures',
           'hist_runtime_s', 'hist_runtime_src', 'gpu_hist', 'data')
    bad = [n for n, s in SUITES.items() if any(k not in s for k in req)]
    chk('registry_required_fields', len(bad), not bad, bad=bad)
    noscript = [n for n, s in SUITES.items() if not ((REPO / s['cwd'] / s['script']).is_file() or Path(s['script']).is_file())]
    chk('registry_scripts_exist', len(noscript), not noscript, missing=noscript)
    tol_missing = [t for s in SUITES.values() for t in s['tolerance_source']
                   if (REPO / t.split('#')[0].split(' ')[0].split(':')[0]).suffix and not (REPO / t.split('#')[0].split(' ')[0].split(':')[0]).is_file()]
    chk('registry_tolerance_files_exist', len(tol_missing), not tol_missing, missing=tol_missing)
    data_miss = {n: data_missing(s) for n, s in SUITES.items() if data_missing(s)}
    chk('registry_local_data_present', len(data_miss), not data_miss, missing=data_miss)
    # 2 parsers on stored historical records; verdict(ref, ref) == PASS with zero drift
    nref, ok_id, drift0 = 0, [], []
    pattern = {}
    for n, s in SUITES.items():
        if not Path(s['reference']).is_file():
            continue
        d = jload(s['reference'])
        try:
            c = s['parser'](d)
        except Exception as e:                          # noqa: BLE001
            ok_id.append((n, f'parse error {e!r}'))
            continue
        nref += 1
        lab, det = verdict(c, copy.deepcopy(c), s['known_failures'])
        if lab != 'PASS':
            ok_id.append((n, lab))
        dd = drift(d, copy.deepcopy(d))
        drift0.append(dd['max_rel_diff'])
        pattern[n] = {'n_checks': len(c), 'n_pass': sum(c.values()), 'failing': sorted(k for k, v in c.items() if not v),
                      'undocumented_failures': det['historical_failures_undocumented']}
    chk('parsers_on_references_identity_PASS', nref, not ok_id, problems=ok_id)
    chk('drift_identity_zero', max(drift0) if drift0 else None, bool(drift0) and max(drift0) == 0.0)
    undoc = {n: p['undocumented_failures'] for n, p in pattern.items() if p['undocumented_failures']}
    chk('reference_failures_all_documented', len(undoc), not undoc, undocumented=undoc, patterns=pattern)
    # 3 verdict logic on mutated copies
    base = {'a': True, 'b': True, 'k': False}
    cases = [('regression', {'a': False, 'b': True, 'k': False}, 'REGRESSION'), ('known_failure_fixed', {'a': True, 'b': True, 'k': True}, 'CHANGED'),
             ('missing_check', {'a': True, 'k': False}, 'CHANGED'), ('added_check', {'a': True, 'b': True, 'k': False, 'z': True}, 'CHANGED'),
             ('identical', dict(base), 'PASS'), ('no_output', None, 'ERROR')]
    got = {c: verdict(cur, base, {'k': 'doc'})[0] for c, cur, _ in cases}
    chk('verdict_logic_mutations', got, all(got[c] == e for c, _, e in cases))
    chk('verdict_expected_all_true_without_reference', verdict({'x': True, 'y': False}, None, {}, True)[0], verdict({'x': True, 'y': False}, None, {}, True)[0] == 'REGRESSION')
    # real record mutation: flip the first passing check of each parsed reference
    flips = {}
    for n, s in SUITES.items():
        if not Path(s['reference']).is_file():
            continue
        c = s['parser'](jload(s['reference']))
        k = next((k for k, v in c.items() if v), None)
        if k is None:
            continue
        m = dict(c); m[k] = False
        flips[n] = verdict(m, c, s['known_failures'])[0]
    chk('verdict_flip_on_real_records_REGRESSION', sorted(set(flips.values())), set(flips.values()) == {'REGRESSION'}, n=len(flips))
    # 4 drift metric numerics
    a = {'x': 1.0, 'y': {'z': [2.0, 3.0]}, 'seconds': 5.0}
    b = {'x': 1.0 + 1e-6, 'y': {'z': [2.0, 3.0]}, 'seconds': 9.0}
    dd = drift(a, b)
    chk('drift_metric_rel', dd['max_rel_diff'], abs(dd['max_rel_diff'] - 1e-6 / (1 + 1e-6)) < 1e-15 and dd['n_common_numeric'] == 3 and dd['n_bitwise_equal'] == 2)
    # 5 hashing: LF normalisation and HEAD hash of an unchanged committed file
    h1, h2 = sha256_bytes(b'a\r\nb\r\n'), sha256_bytes(b'a\nb\n')
    chk('sha256_lf_normalisation', h1 == h2, h1 == h2)
    m86 = 'experiments/ecro86/model86.py'
    hh, hw = sha256_at_head(m86), sha256_file(REPO / m86)
    chk('sha256_head_equals_worktree_model86', hh == hw, hh is not None and hh == hw, sha=hh)
    # 6 dependency set: build, record to a temp file, check = no change; mutation detected
    ds = dependency_set()
    tmp = DEV_OUT / 'regress132_selftest_depset.json'
    jdump(ds, tmp)
    c0 = deps_check(tmp)
    chk('deps_check_no_change_after_write', len(c0['changed']), c0['ok'], n_files=ds['n_total'], n_direct=ds['n_direct'])
    planned_found = sorted({Path(r['path']).stem for r in ds['files']} & set(PLANNED))
    chk('deps_all_planned_modules_resolved', len(planned_found), len(planned_found) == len(PLANNED), missing=sorted(set(PLANNED) - set(planned_found)))
    mut = copy.deepcopy(ds)
    mut['files'][0]['sha256_lf_worktree'] = '0' * 64
    jdump(mut, tmp)
    c1 = deps_check(tmp)
    chk('deps_check_detects_mutation', len(c1['changed']), (not c1['ok']) and len(c1['changed']) == 1)
    tmp.unlink()
    # 7 stack interpreters: version probe (CPU only, no CUDA initialisation)
    probes = {}
    for k, st in STACKS.items():
        code = ('import sys, os; sys.path.insert(0, r"%s"); ' % str(EXP / 'ecro_rt117')) + ('import env117; ' if k == 'new' else '') + \
               'import mitsuba as mi, drjit as dr, torch; print(mi.__version__, dr.__version__, torch.__version__)'
        try:
            r = subprocess.run([st['python'], '-B', '-c', code], cwd=str(REPO), env=dict(os.environ, **BASE_ENV, **st['env']), capture_output=True,
                               text=True, timeout=180)
            probes[k] = (r.stdout.strip().splitlines() or [''])[-1] if r.returncode in (0,) else f'rc {r.returncode}: {r.stderr.strip()[-200:]}'
        except Exception as e:                          # noqa: BLE001
            probes[k] = repr(e)
    exp_v = {'new': '3.9.1 1.5.0', 'legacy': '3.5.1 0.4.6'}
    chk('stack_versions', probes, all(str(probes.get(k, '')).startswith(v) for k, v in exp_v.items()))
    res = {'file': str(Path(__file__).relative_to(REPO)), 'sha256_lf': sha256_file(__file__), 'head': head_commit(),
           'n': len(T), 'n_pass': sum(t['pass'] for t in T), 'tests': T}
    jdump(res, DEV_OUT / 'regress132_selftest.json')
    print(f"{res['n_pass']}/{res['n']} pass -> {DEV_OUT / 'regress132_selftest.json'}")
    return res['n_pass'] == res['n']


# ------------------------------------------------------------------------------------------------------------------- CLI
def registry_doc():
    rows = {}
    for n, s in SUITES.items():
        argv, env, cwd = suite_command(n, raw=str(OUT / 'raw' / n / '<stamp>'), xri=str(XRI_ROOT / f'{n}_<stamp>') if s.get('xri') else None)
        rows[n] = {'lineage': s['lineage'], 'stack': s['stack'], 'cwd': cwd, 'command': argv, 'env': env,
                   'driver_command': [STACKS['new']['python'], '-B', str(Path(__file__)), '--run', n],
                   'expected_output': fmt(s['output'], '<RAW>', '<XRI_OUT>'), 'tolerance_source': s['tolerance_source'],
                   'reference': s['reference'], 'reference_desc': s['reference_desc'], 'known_failures': s['known_failures'],
                   'hist_runtime_s': s['hist_runtime_s'], 'hist_runtime_src': s['hist_runtime_src'], 'gpu_hist': s['gpu_hist'],
                   'data_local': not data_missing(s), 'data_missing': data_missing(s),
                   'mode': 'quick' if s.get('quick') else 'deferred to Stage B chain', 'deferred_reason': s.get('deferred')}
    return {'schema': 'int132-regress-registry-1', 'head': head_commit(), 'suites': rows, 'not_local': NOT_LOCAL,
            'verdict_labels': ['PASS', 'REGRESSION', 'CHANGED', 'ERROR', 'BLOCKED'],
            'rule': 'suite\'s own pass flags vs the stored historical record of the same suite; no tolerance re-applied'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--run', nargs='+')
    ap.add_argument('--deferred', action='store_true')
    ap.add_argument('--deps-write', action='store_true')
    ap.add_argument('--deps-check', nargs='?', const='', default=None)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--min-free-mib', type=int, default=6000)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.list or a.deferred:
        doc = registry_doc()
        jdump(doc, OUT / 'registry.json')
        for n, r in doc['suites'].items():
            if a.deferred and r['mode'] == 'quick':
                continue
            print(f"{n:28s} {r['stack']:7s} {r['mode']:26s} hist {r['hist_runtime_s']} s data_local={r['data_local']}")
            if a.deferred:
                print('   ', ' '.join(r['driver_command']))
                print('   ', 'cwd', r['cwd'], '::', ' '.join(r['command']))
        return
    if a.deps_write:
        ds = dependency_set()
        jdump(ds, OUT / 'dependency_set.json')
        print(f"{ds['n_total']} files ({ds['n_direct']} direct) -> {OUT / 'dependency_set.json'}; dirty: "
              f"{[r['path'] for r in ds['files'] if not r['worktree_equals_head']]}")
        return
    if a.deps_check is not None:
        r = deps_check(a.deps_check or None)
        jdump(r, OUT / 'dependency_check.json')
        print(json.dumps({k: v for k, v in r.items() if k != 'changed'}, indent=1), '\nchanged:', [c['path'] for c in r['changed']])
        sys.exit(0 if r['ok'] else 1)
    if a.run:
        names = []
        for n in a.run:
            names += [k for k, s in SUITES.items() if s.get('quick')] if n == 'quick' else (list(SUITES) if n == 'all' else [n])
        summ = {}
        for n in names:
            print(f'[{time.strftime("%H:%M:%S")}] run {n}', flush=True)
            _, rec = run_suite(n, a.timeout, a.min_free_mib)
            summ[n] = {'verdict': rec['verdict'], 'seconds': rec.get('seconds'), 'gpu_peak_minus_baseline_mib': (rec.get('gpu') or {}).get('peak_minus_baseline_mib'),
                       'detail': {k: rec.get('detail', {}).get(k) for k in ('n_checks', 'n_pass_now', 'regressed', 'historical_failures',
                                                                             'now_passing_historical_failures', 'missing_checks', 'added_checks')},
                       'drift_max_rel': (rec.get('numeric_drift_vs_reference') or {}).get('max_rel_diff'), 'missing': rec.get('missing')}
            print(f'   -> {rec["verdict"]} {rec.get("seconds", 0) or 0:.1f} s gpu {summ[n]["gpu_peak_minus_baseline_mib"]} MiB', flush=True)
        prev = jload(OUT / 'summary.json') or {'runs': {}}
        prev['runs'].update(summ)
        prev['updated'] = _dt.datetime.now().isoformat(timespec='seconds')
        jdump(prev, OUT / 'summary.json')
        return
    ap.print_help()


if __name__ == '__main__':
    main()
