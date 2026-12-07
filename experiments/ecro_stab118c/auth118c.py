"""WL118C authentication: a train118c LR3 run vs the historical WL114C run of the same seed (same stack).
Compares the three OWN terms and the pre-clip gradient norm at every overlapping logged step.
    python auth118c.py <new steps.jsonl> <historical steps.jsonl> <out.json>"""
import json, sys

new = {r['step']: r for r in map(json.loads, open(sys.argv[1]))}
old = {r['step']: r for r in map(json.loads, open(sys.argv[2]))}
common = sorted(set(new) & set(old))
rel = lambda x, y: abs(x - y) / max(abs(y), 1e-30)
dl = max(rel(x, y) for s in common for x, y in zip(new[s]['losses'], old[s]['losses']))
dg = max(rel(new[s]['gnorm_pre'], old[s]['gnorm_pre']) for s in common)
res = {'steps_compared': len(common), 'first': common[0], 'last': common[-1], 'max_rel_diff_losses': dl, 'max_rel_diff_gnorm_pre': dg,
       'equal_within_1e-6': bool(dl <= 1e-6 and dg <= 1e-6), 'bitwise_losses': bool(dl == 0.0)}
json.dump(res, open(sys.argv[3], 'w'), indent=1)
print(json.dumps(res))
