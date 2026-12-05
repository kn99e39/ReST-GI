"""Development only (functional test of the Stage D validation path; never evidence): in a COPY of a development root, force the Stage D
selection to FIRST and mark SECOND as the adequate fallback, so that analyzeD_b.py validate and the chain's two-attempt validation loop
run end to end (a development chain whose candidates are all INADEQUATE never reaches them).
    python dev_forcesel_b.py ROOT FIRST SECOND"""
import json, os, sys
from pathlib import Path

root, first, second = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
if (root / 'SCALE').exists() and (root / 'SCALE').read_text().strip() == '1':
    raise SystemExit('refused: SCALE 1 root (a frozen run is never modified)')
fn = root / 'D' / 'stageD.json'
d = json.loads(fn.read_text())
c = d['candidates']
for k in (first, second):
    c[k]['adequate_all_gated_with_margin'] = True
    c[k]['dev_forced'] = True
d['selection']['candidate'] = {'name': first, 'level': c[first]['level'], 'm': c[first]['m']}
d['selection']['tried'] = [first]
d['validation'] = {}
d['validation_done'] = False
d['dev_forced_selection'] = {'first': first, 'second': second, 'note': 'development functional test of the validation path; not evidence'}
tmp = fn.with_suffix('.json.tmp')
tmp.write_text(json.dumps(d, indent=1))
os.replace(tmp, fn)
print('forced selection', first, 'fallback', second, flush=True)
