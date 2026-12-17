"""WL132 Amendment 4: corrected central (protocol/amendment4_132.json, key corrected_central_after_phase_2).
Evaluated after all WL132 evidence exists. It reuses verdict132's rules and changes three verdicts only:
  V1' : B3 / B6 parity replaced by A4-B6 (SUPPORTED -> pass, CONDITIONALLY_SUPPORTED -> V1 CONDITIONALLY_SUPPORTED, else NOT_SUPPORTED)
  V2' : the sidecar_ztest clause replaced by A4-V2 (same mapping)
  V4' : 'B6 passes' replaced by A4-B6 in {SUPPORTED, CONDITIONALLY_SUPPORTED}
It never replaces ORIGINAL_FROZEN_VERDICT. usage: python a4_central132.py
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import verdict132 as W  # noqa: E402

S, C, N, I, T = W.S, W.C, W.N, W.I, W.T


def replaced(clauses, drop, a4):
    """Label of a verdict whose clauses `drop` are replaced by the Amendment 4 label `a4`."""
    rest = {k: v for k, v in clauses.items() if k not in drop}
    if a4 not in (S, C) or any(v is False for v in rest.values()):
        return N, rest
    if any(v is None for v in rest.values()):
        return T, rest
    return (S if a4 == S else C), rest


def corrected(out, L, a4b6, a4v2):
    L2 = dict(L)
    L2['V1'], r1 = replaced(out['V1']['clauses'], ('B3', 'B6'), a4b6)
    L2['V2'], r2 = replaced(out['V2']['clauses'], ('sidecar_group_z_sd_in_0p9_1p1',), a4v2)
    core = [a4b6 in (S, C), out['V4']['clauses']['C2_eq_C1_B1'], out['V4']['clauses']['nonbroadcast_sender_frac_gt_0p5']]
    c4m = out['V4']['clauses']['C4_measured']
    L2['V4'] = I if any(v is False for v in core) else T if any(v is None for v in core) else (S if c4m else C)
    return L2, r1, r2


def main():
    root = W.REPO / 'results' / 'int132'
    X = W.Inputs(root)
    out, L, cen, inc = W.decide(X)
    stored = json.loads((root / 'primary' / 'verdict132.json').read_text(encoding='utf-8'))
    assert stored['labels'] == L and stored['central'] == cen, 'recomputed original verdict differs from the stored one'
    pb = root / 'amendment4' / 'phaseB' / 'verdict_a4.json'
    q = json.loads(pb.read_text(encoding='utf-8'))['AMENDMENT_4_QUALIFICATION_VERDICT']
    a4 = {k: q[k]['verdict'] for k in ('A4-B6', 'A4-V2', 'A4-DOWNSTREAM')}
    L2, r1, r2 = corrected(out, L, a4['A4-B6'], a4['A4-V2'])
    b3_other = [k for k in out['V1']['note']['regress_failed'] if k != 'wl126d_stageD_all']
    # sensitivity (descriptive): what the central rule gives if both A4 items had been SUPPORTED
    L3, _, _ = corrected(out, L, S, S)
    res = {'module': 'a4_central132', 'label': 'AMENDMENT_4 corrected central', 'ORIGINAL_FROZEN_VERDICT_unchanged': {'labels': L, 'central': cen},
           'amendment4_qualification': a4, 'corrected_labels': L2, 'corrected_central': W.central(L2),
           'changed': {k: [L[k], L2[k]] for k in L if L[k] != L2[k]}, 'remaining_clauses': {'V1': r1, 'V2': r2},
           'B3_failures_other_than_the_WL126D_suite': b3_other, 'incomplete': inc,
           'descriptive_counterfactual_both_A4_items_SUPPORTED': {'V1': L3['V1'], 'V2': L3['V2'], 'V4': L3['V4'], 'central': W.central(L3)},
           'amendment4_sha256': W.sha(HERE.parent / 'protocol' / 'amendment4_132.json'), 'phaseB_sha256': W.sha(pb),
           'verdict132_json_sha256': W.sha(root / 'primary' / 'verdict132.json'), 'script_sha256': W.sha(__file__)}
    p = root / 'amendment4' / 'corrected_central.json'
    p.write_text(json.dumps(res, indent=1), encoding='utf-8', newline='\n')
    print(json.dumps({k: res[k] for k in ('amendment4_qualification', 'changed', 'corrected_central', 'remaining_clauses',
                                          'B3_failures_other_than_the_WL126D_suite',
                                          'descriptive_counterfactual_both_A4_items_SUPPORTED')}, indent=1))


if __name__ == '__main__':
    main()
