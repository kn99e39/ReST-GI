"""WL118L predeclared decision rules (frozen with the protocol; applied mechanically to stats118l and the training probes).

Training probe (train118c base arm, OWN loss, k rule, 12 items, 600 steps of the 24,000-step schedule), per seed:
  MISSING         no result.json with status "completed" (crash, OOM, timeout, non-finite gradient stop): a technical
                  outcome, reported with its status, never a scientific class
  COLLAPSED       max prediction / target over steps 401..600 < 0.2
  NOT_COLLAPSED   median prediction / target over steps 401..600 >= 0.5
  INTERMEDIATE    otherwise, also when a value in the window is not finite or the window is incomplete
Arm probe outcome over the two seeds: INCOMPLETE (any seed MISSING), COLLAPSE (both COLLAPSED), NO_COLLAPSE (both
NOT_COLLAPSED), MIXED otherwise.

Loss-level statistic G = median over the 16 validation items of the OWN-optimal scale gamma* of p = h0 against t = h1.
An arm without stats, with fewer than 16 validation items, or with a non-finite G is INCOMPLETE.

Baseline reproduction (gate for every attribution): B0 probe COLLAPSE and G(B0) <= 0.05; L0 probe NO_COLLAPSE and G(L0) >= 0.8.
  B0 or L0 INCOMPLETE: every verdict INCOMPLETE. Otherwise not met: BASELINE_NOT_REPRODUCED, arm outcomes reported, no verdict.

BMW27 arm a (necessity direction, against B0); an INCOMPLETE arm gets the verdict INCOMPLETE:
  REMOVES_COLLAPSE   probe NO_COLLAPSE and G(a) >= 0.5
  NO_EFFECT          probe COLLAPSE and G(a) < 10 G(B0)
  DISSOCIATED        probe NO_COLLAPSE and G(a) < 0.5, or probe COLLAPSE and G(a) >= 0.5
  PARTIAL            probe MIXED, or probe COLLAPSE with 10 G(B0) <= G(a) < 0.5
LR3 arm a (sufficiency direction, against L0):
  INDUCES_COLLAPSE   probe COLLAPSE and G(a) <= 0.1
  DISSOCIATED        probe COLLAPSE and G(a) > 0.1, or probe NO_COLLAPSE and G(a) <= 0.1
  NO_EFFECT          probe NO_COLLAPSE and G(a) > 0.1
  PARTIAL            probe MIXED
Factor families, each pairing the arms that change the same factor in the two directions:
  GLOSS              necessity B1 (floor diffuse), B2 (all opaque diffuse), B3 (roughen); sufficiency L2 (glossy floor + walls)
  ALBEDO             necessity B4 (albedo up); sufficiency L1 (dark floor + walls)
  GLOSS_AND_ALBEDO   necessity B5 (all opaque diffuse + albedo up); sufficiency L3 (BMW27 floor BSDF on floor + walls)
  GLASS              necessity B6 (no sufficiency arm)
  LIGHT_PLACEMENT    necessity B7 (no sufficiency arm)
  IDENTIFIED: a necessity arm REMOVES_COLLAPSE and a sufficiency arm INDUCES_COLLAPSE; NECESSARY_ONLY: only the first;
  SUFFICIENT_ONLY: only the second; INCOMPLETE: neither, and an arm of the family is INCOMPLETE; NOT_IDENTIFIED otherwise.
Patch partition, scale and openness have no arm; strat118l reports them descriptively.

Reproduction record (descriptive, no rule): target unit k of B0 seed 10202 (12 items) against WL118C A1_bmw12_s10202
(k 122.90607559580425, from the WL118B data generated on Mitsuba 3.9.1; this batch generates on 3.8.0), and B0's
prediction / target at steps 1 and 100 against 0.6681540 and 0.0054279.

    python decide118l.py <results_root> <out.json>      (reads <root>/arms/<arm>/stats.json and <root>/runs/<arm>_s<seed>/)
"""
import json, math, sys
from pathlib import Path

import numpy as np

SEEDS = (10202, 10203)
WINDOW = (401, 600)
N_VAL = 16
FAMILIES = {'GLOSS': (('B1', 'B2', 'B3'), ('L2',)), 'ALBEDO': (('B4',), ('L1',)), 'GLOSS_AND_ALBEDO': (('B5',), ('L3',)),
            'GLASS': (('B6',), ()), 'LIGHT_PLACEMENT': (('B7',), ())}
REF_118C = {'k': 122.90607559580425, 'pt_step1': 0.6681540012359619, 'pt_step100': 0.005427889991551638}


def classify_run(series, window=WINDOW):
    """series: list of (step, pred_over_target)."""
    w = [p for s, p in series if window[0] <= s <= window[1]]
    if not series or max(s for s, _ in series) < window[1] or not w or not all(math.isfinite(p) for p in w):
        return 'INTERMEDIATE'
    if max(w) < 0.2:
        return 'COLLAPSED'
    if float(np.median(w)) >= 0.5:
        return 'NOT_COLLAPSED'
    return 'INTERMEDIATE'


def arm_probe(cls):
    if any(c == 'MISSING' for c in cls):
        return 'INCOMPLETE'
    if all(c == 'COLLAPSED' for c in cls):
        return 'COLLAPSE'
    if all(c == 'NOT_COLLAPSED' for c in cls):
        return 'NO_COLLAPSE'
    return 'MIXED'


def bmw_verdict(probe, g, g0):
    if probe == 'INCOMPLETE' or g is None:
        return 'INCOMPLETE'
    if probe == 'NO_COLLAPSE' and g >= 0.5:
        return 'REMOVES_COLLAPSE'
    if probe == 'COLLAPSE' and g < 10 * g0:
        return 'NO_EFFECT'
    if (probe == 'NO_COLLAPSE' and g < 0.5) or (probe == 'COLLAPSE' and g >= 0.5):
        return 'DISSOCIATED'
    return 'PARTIAL'


def lr3_verdict(probe, g):
    if probe == 'INCOMPLETE' or g is None:
        return 'INCOMPLETE'
    if probe == 'COLLAPSE':
        return 'INDUCES_COLLAPSE' if g <= 0.1 else 'DISSOCIATED'
    if probe == 'NO_COLLAPSE':
        return 'NO_EFFECT' if g > 0.1 else 'DISSOCIATED'
    return 'PARTIAL'


def families(v):
    out = {}
    for fam, (bs, ls) in FAMILIES.items():
        nb = any(v.get(a) == 'REMOVES_COLLAPSE' for a in bs)
        sl = any(v.get(a) == 'INDUCES_COLLAPSE' for a in ls)
        inc = any(v.get(a, 'INCOMPLETE') == 'INCOMPLETE' for a in bs + ls)
        out[fam] = ('IDENTIFIED' if nb and sl else 'NECESSARY_ONLY' if nb else 'SUFFICIENT_ONLY' if sl
                    else 'INCOMPLETE' if inc else 'NOT_IDENTIFIED')
    return out


def run_class(d):
    """-> (class, trainer status or None)."""
    r = d / 'result.json'
    if not r.exists():
        return 'MISSING', None
    st = json.loads(r.read_text()).get('status')
    if st != 'completed' or not (d / 'steps.jsonl').exists():
        return 'MISSING', st
    ser = [(x['step'], x['pred_over_target']) for x in map(json.loads, open(d / 'steps.jsonl')) if 'pred_over_target' in x]
    return classify_run(ser), st


def decide(arm_data):
    """arm_data: {arm: {'G': float | None, 'runs': {seed: class}}} -> verdict dict."""
    res = {'arms': {}}
    for a, d in arm_data.items():
        pr = 'INCOMPLETE' if d['G'] is None else arm_probe(list(d['runs'].values()))
        res['arms'][a] = {'G': d['G'], 'runs': d['runs'], 'probe': pr}
    b0, l0 = res['arms'].get('B0'), res['arms'].get('L0')
    others = sorted(a for a in res['arms'] if a not in ('B0', 'L0'))
    if b0 is None or l0 is None or 'INCOMPLETE' in (b0['probe'], l0['probe']):
        res['baseline_reproduced'] = None
        res['verdicts'] = {a: 'INCOMPLETE' for a in others}
        res['families'] = {f: 'INCOMPLETE' for f in FAMILIES}
        return res
    ok = b0['probe'] == 'COLLAPSE' and b0['G'] <= 0.05 and l0['probe'] == 'NO_COLLAPSE' and l0['G'] >= 0.8
    res['baseline_reproduced'] = bool(ok)
    v = {}
    for a in others:
        d = res['arms'][a]
        if not ok:
            v[a] = 'BASELINE_NOT_REPRODUCED'
        else:
            v[a] = bmw_verdict(d['probe'], d['G'], b0['G']) if a.startswith('B') else lr3_verdict(d['probe'], d['G'])
    res['verdicts'] = v
    res['families'] = families(v) if ok else {f: 'BASELINE_NOT_REPRODUCED' for f in FAMILIES}
    return res


def reproduction(root):
    d = root / 'runs' / 'B0_s10202'
    if not (d / 'result.json').exists() or not (d / 'steps.jsonl').exists():
        return {'available': False}
    k = json.loads((d / 'result.json').read_text())['k']
    pts = {x['step']: x.get('pred_over_target') for x in map(json.loads, open(d / 'steps.jsonl')) if x['step'] in (1, 100)}
    return {'available': True, 'k': k, 'k_118c': REF_118C['k'], 'k_rel_diff': abs(k - REF_118C['k']) / REF_118C['k'],
            'pt_step1': pts.get(1), 'pt_step1_118c': REF_118C['pt_step1'],
            'pt_step100': pts.get(100), 'pt_step100_118c': REF_118C['pt_step100']}


def main(root, out, expected_arms=None):
    root = Path(root)
    arms = sorted(p.name for p in (root / 'arms').iterdir() if p.is_dir())
    if expected_arms:
        arms = sorted(set(arms) | set(expected_arms.split(',')))
    data, notes = {}, {}
    for a in arms:
        sp = root / 'arms' / a / 'stats.json'
        G = None
        if sp.exists():
            st = json.loads(sp.read_text())
            g = st.get('median_gamma_star')
            if (st['items'] >= N_VAL or st.get('dev')) and g is not None and math.isfinite(g):
                G = g
            else:
                notes[a] = f"stats rejected: items {st['items']}, G {g}"
        else:
            notes[a] = 'no stats'
        runs, sts = {}, {}
        for s in SEEDS:
            runs[str(s)], sts[str(s)] = run_class(root / 'runs' / f'{a}_s{s}')
        data[a] = {'G': G, 'runs': runs}
        data[a]['trainer_status'] = sts
    res = decide({a: {'G': d['G'], 'runs': d['runs']} for a, d in data.items()})
    for a in res['arms']:
        res['arms'][a]['trainer_status'] = data[a]['trainer_status']
    res['incomplete_notes'] = notes
    res['reproduction_vs_118c'] = reproduction(root)
    res['rules'] = __doc__
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'rules'}), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
