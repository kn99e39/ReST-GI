"""Development only (pre-freeze probe; not evidence): Stage D view block of one view at the probe budget, with n_eff, full blocks, SE kind
and SE of every candidate on the view's ROIs (the gated-ROI evaluability check of the frozen budget).
    python dev_neff_b.py ROOT VIEW OUT.json"""
import json, sys, warnings
from pathlib import Path
import analyzeD_b as AD

root, view, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    vb = AD.view_block(root, view)
out.write_text(json.dumps(vb, indent=1, default=float))
for roi, r in (vb or {}).get('rois', {}).items():
    for k, e in r.items():
        if isinstance(e, dict) and 'n_eff' in e:
            print(roi, k, {q: e.get(q) for q in ('eps', 'se', 'se_kind', 'n_eff', 'blocks', 'blocks_full', 'verdict')}, flush=True)
