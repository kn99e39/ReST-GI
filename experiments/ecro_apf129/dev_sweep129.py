"""WL129 development-only A1 calibration sweep on D1 / D2 (designated development fixtures). Selection rule fixed before the
run: minimum mean over D1, D2 of the Physical-field total L1; tie (within 0.002) -> smaller ell_power; ell_power 0 is a
labelled diagnostic and not eligible.

  python dev_sweep129.py OUT
"""
import json
import sys
from pathlib import Path

import carrier129 as C
import common129 as CM
import ctx129 as X
import dev129 as D
import eval129 as E

CONFIGS = [dict(ell_power=p, ell_min=lm) for p in (0.5, 1.0, 2.0) for lm in (0.01, 0.05)] + [dict(ell_power=0.0, ell_min=0.01)]


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for name in ('D1', 'D2'):
        sc, objs, meta = D.build(name, out / 'scenes')
        Q = E.make_queries(objs, 4096, 129100)
        fields = [E.Uniform(), E.Spot(Q['x'][0], 0.1), E.Physical()]
        b1 = C.B1(objs)
        rep[name] = {'B1': D.evaluate(sc, objs, b1, 'B1', fields, Q, 1024, 512, 512, 129200)}
        for cf in CONFIGS:
            cfg = C.A1Config(**cf)
            a1 = C.A1(objs, b1.tab.N, lambda so, sx, sn: X.coupling_length(sc, so, sx, sn, objs, cfg), cfg)
            key = f"p{cf['ell_power']}_lmin{cf['ell_min']}"
            r = D.evaluate(sc, objs, a1, 'A1', fields, Q, 1024, 512, 512, 129200)
            r['per_object'] = {objs[k].sid: int((a1.tab.POBJ == k).sum()) for k in range(len(objs))}
            rep[name][key] = r
            CM.log(name, key, json.dumps({f: round(r[f]['total_l1'], 4) for f in ('diffuse', 'spot', 'physical')}))
        CM.save_json(out / 'sweep.json', rep)
    score = {}
    for cf in CONFIGS:
        key = f"p{cf['ell_power']}_lmin{cf['ell_min']}"
        score[key] = sum(rep[n][key]['physical']['total_l1'] for n in ('D1', 'D2')) / 2
    elig = sorted((k for k in score if not k.startswith('p0.0')), key=lambda k: score[k])
    best = elig[0]
    ties = [k for k in elig if score[k] <= score[best] + 0.002]
    sel = min(ties, key=lambda k: float(k[1:].split('_')[0]))
    rep['selection'] = dict(score=score, B1=sum(rep[n]['B1']['physical']['total_l1'] for n in ('D1', 'D2')) / 2, selected=sel)
    CM.save_json(out / 'sweep.json', rep)
    CM.log('SELECTED', sel, json.dumps(rep['selection']))


if __name__ == '__main__':
    main(sys.argv[1])
