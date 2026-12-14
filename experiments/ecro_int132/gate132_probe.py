"""WL132 Stage C probe gate (protocol int132_v1, stages.C.training.probe.qualify_rule). No discretion.
PROCEED iff both seed-13201 runs (h2, scalar) reached step 3000 with a checkpoint (TEST_STOP; no nonfinite / dead stop),
h2 val whole rel L1 at step 3000 <= 1.25 x scalar at step 3000, and the h2 head_phi gradient norm is > 0 at steps 1 and 3000.
  python gate132_probe.py --h2 DIR --scalar DIR --out JSON     (exit 0 = PROCEED, 1 = STOP, 2 = error)
"""
import argparse, json, sys
from pathlib import Path


def run_state(d):
    d = Path(d)
    ck = d / 'ckpt_03000.pt'
    st = {'dir': str(d), 'ckpt_03000': ck.exists(), 'training_json': (d / 'training.json').exists()}
    if (d / 'training.json').exists():                    # a finished / stopped run (failure) writes training.json
        tj = json.loads((d / 'training.json').read_text(encoding='utf-8'))
        st['status'] = tj.get('status'); st['last_step'] = tj.get('last_step')
    rows = {}
    with open(d / 'steps.jsonl', encoding='utf-8') as f:
        for ln in f:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if r.get('step') in (1, 3000):
                rows[r['step']] = r
    st['rows'] = sorted(rows)
    import torch
    if ck.exists():
        c = torch.load(ck, map_location='cpu', weights_only=False)
        vh = {v['step']: v for v in c['vhist']}
        st['val3000'] = vh[3000]['rel_l1']['whole'] if 3000 in vh else None
        st['pred_over_target3000'] = vh[3000]['pred_over_target']['whole'] if 3000 in vh else None
    first = rows.get(1)
    last = rows.get(3000)
    st['phi_grad_first'] = (first or {}).get('gmod', {}).get('head_phi')
    st['phi_grad_last'] = (last or {}).get('gmod', {}).get('head_phi')
    st['step_index_note'] = 'steps.jsonl step field is 1-based (row step s = update s)'
    return st


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--h2', required=True); ap.add_argument('--scalar', required=True); ap.add_argument('--out', required=True)
    A = ap.parse_args()
    try:
        h, s = run_state(A.h2), run_state(A.scalar)
        c = {'h2_reached_3000': bool(h['ckpt_03000'] and not h['training_json']),
             'scalar_reached_3000': bool(s['ckpt_03000'] and not s['training_json']),
             'val_ratio_ok': bool(h.get('val3000') is not None and s.get('val3000') is not None and h['val3000'] <= 1.25 * s['val3000']),
             'phi_grad_nonzero': bool((h['phi_grad_first'] or 0) > 0 and (h['phi_grad_last'] or 0) > 0)}
        dec = 'PROCEED' if all(c.values()) else 'STOP'
        res = {'rule': __doc__.split('\n')[1:4], 'h2': h, 'scalar': s, 'clauses': c, 'decision': dec,
               'val_ratio': (h['val3000'] / s['val3000']) if h.get('val3000') and s.get('val3000') else None}
        Path(A.out).write_text(json.dumps(res, indent=1, default=str), encoding='utf-8')
        print('GATE', dec, json.dumps(c))
        return 0 if dec == 'PROCEED' else 1
    except Exception as e:  # noqa: BLE001
        import traceback
        Path(A.out).write_text(json.dumps({'error': traceback.format_exc(), 'decision': 'STOP'}, indent=1), encoding='utf-8')
        print('GATE ERROR', e)
        return 2


if __name__ == '__main__':
    sys.exit(main())
