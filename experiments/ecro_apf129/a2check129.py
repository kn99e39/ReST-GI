"""WL129 Amendment 2 checks (execution gates, not evidence).

  python a2check129.py same OLD.npz NEW.npz OUT.json      arrays that do not read the projected reference (ref, refnoise,
                                                           total, relation, signed) must agree to 1e-12 relative; readout /
                                                           projection arrays are reported (they are expected to change)
  python a2check129.py lr3diag DIAG.json OUT.json         reduced LR3 run with the fix: B1 / A1 physical and lobe projection_l1
                                                           and readout_l1 below 0.5 (they were 0.99-1.09 before the fix)
Exit status 1 if a check fails.
"""
import json
import sys

import numpy as np

UNCHANGED = ('__ref_q', '__refnoise_q', '__total_q', '__relation_q', '__signed_q')
CHANGED = ('__readout_q', '__projection_q')


def same(old, new, out):
    a, b = np.load(old), np.load(new)
    assert sorted(a.files) == sorted(b.files)
    rep = {'unchanged_max_rel': 0.0, 'changed_max_rel': 0.0, 'n_unchanged': 0, 'n_changed': 0}
    for k in a.files:
        d = float(np.abs(a[k] - b[k]).max() / max(np.abs(a[k]).max(), 1e-30))
        if k.endswith(UNCHANGED):
            rep['unchanged_max_rel'] = max(rep['unchanged_max_rel'], d); rep['n_unchanged'] += 1
        elif k.endswith(CHANGED):
            rep['changed_max_rel'] = max(rep['changed_max_rel'], d); rep['n_changed'] += 1
    rep['pass'] = rep['unchanged_max_rel'] < 1e-12
    return rep


def lr3diag(p, out):
    s = json.loads(open(p).read())['summary']
    rep = {}
    ok = True
    for f in ('physical', 'lobe'):
        for arm in ('B1', 'A1'):
            d = s[f][arm]
            rep[f'{f}_{arm}'] = {k: d[k] for k in ('total_l1', 'relation_l1', 'readout_l1', 'projection_l1')}
            ok &= d['projection_l1'] < 0.5 and d['readout_l1'] < 0.5
    rep['pass'] = bool(ok)
    return rep


if __name__ == '__main__':
    mode = sys.argv[1]
    rep = same(*sys.argv[2:5]) if mode == 'same' else lr3diag(*sys.argv[2:4])
    out = sys.argv[-1]
    open(out, 'w').write(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    sys.exit(0 if rep['pass'] else 1)
