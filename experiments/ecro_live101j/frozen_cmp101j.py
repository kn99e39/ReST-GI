"""WL101J cross-stack check: the live run's dumped frames vs the ORIGINAL frozen ECRO lifecycle (WL101 arm A).

Runs in the frozen venv WITHOUT the Mitsuba 3.9.1 target dir (Mitsuba 3.5.1 / Dr.Jit 0.4.6) through common101.FrozenECRO
(production pt86 / pt100 / ecro86 / model86 call sequence, unchanged). The dumps are visited in order through the frozen
selective edit chain; for each: relation state, table B and the same-seed frame (pt86 render, b = spp) are compared with the
live B-stack dump. WL101 predeclared cross-stack tolerances: state mismatch fraction <= 1e-4, table rel L1 <= 1e-4 and
max rel <= 1e-2, same-seed frame mean relative difference <= 1e-4.
  python frozen_cmp101j.py <run tag> [--max=N] [--runs=DIR]
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
tag = sys.argv[1]
opt = {x.split('=')[0]: x.split('=')[1] for x in sys.argv[2:] if '=' in x}
sys.path.insert(0, str(EXP / 'ecro_dyn101'))
sys.path.insert(0, str(HERE))
import common101 as K  # noqa: E402  (frozen stack)
import anim101j as A  # noqa: E402
np = K.np
assert K.mi.__version__ == '3.5.1', K.mi.__version__
runs = Path(opt.get('--runs', str(REPO / 'results' / 'ecro_live101j' / 'runs')))
meta = json.loads((runs / f'{tag}_meta.json').read_text())
args = meta['args']
case = args['case']
anim = A.Animation(case, args['anim'], args['move'], args['hold'])
files = sorted((runs / f'{tag}_dumps').glob('f*.npz'))[: int(opt.get('--max', 1000))]
model, ck = K.load_model(case)
assert ck == meta['checkpoint_sha256']
cam = K.cam_of(case, args['res'])
first = json.loads(str(np.load(files[0])['meta']))['geom']
Af = K.FrozenECRO(case, first, model)
rep = {'tag': tag, 'stack': {'mitsuba': K.mi.__version__, 'drjit': K.dr.__version__, 'torch': K.torch.__version__},
       'frozen_sha256': K.frozen_hashes(), 'tolerances': {'state_mismatch_fraction': 1e-4, 'table_rel_l1': 1e-4, 'table_rel_max': 1e-2,
                                                            'frame_mean_rel': 1e-4}, 'dumps': []}
for f in files:
    Z = np.load(f)
    m = json.loads(str(Z['meta']))
    d = Af.edit(m['geom'], anim.light, K.Timer())
    r = {'file': f.name, 'k': m['k'], 'dirty_A': d['dirty_rays']}
    hit = Af.st.hit.astype(np.int64); dbin = Af.st.dbin.astype(np.int64)
    r['state_mismatch_fraction'] = float(((hit != Z['hit']) | (dbin != Z['dbin'])).mean())
    Ba = np.asarray(d['B'], np.float64).reshape(-1); Bb = Z['table'].astype(np.float64).reshape(-1)
    r['table_rel_l1'] = float(np.abs(Bb - Ba).sum() / np.abs(Ba).sum())
    r['table_rel_max'] = float(np.abs(Bb - Ba).max() / np.abs(Ba).max())
    acc, _ = Af.frame(d['lt'], d['Bd'], cam, args['res'], args['spp'], m['seed'], K.Timer())
    keys = sorted(acc)
    ch = [np.asarray(acc[k_], np.float64).reshape(-1) for k_ in keys]
    rawA = np.stack([(ch[i] + ch[i + 3] + ch[i + 6]) / args['spp'] for i in range(3)])
    rawB = Z['raw'].astype(np.float64)
    r['frame_keys'] = keys
    r['frame_mean_rel'] = float(np.abs(rawB - rawA).mean() / np.abs(rawA).mean())
    r['frame_channel_mean_rel'] = [float(np.abs(rawB[c] - rawA[c]).mean() / np.abs(rawA[c]).mean()) for c in range(3)]
    r['pass'] = (r['state_mismatch_fraction'] <= 1e-4 and r['table_rel_l1'] <= 1e-4 and r['table_rel_max'] <= 1e-2 and r['frame_mean_rel'] <= 1e-4)
    rep['dumps'].append(r)
    print(json.dumps(r), flush=True)
rep['summary'] = {'n': len(rep['dumps']), 'all_pass': all(r['pass'] for r in rep['dumps']),
                  'max': {k: max(r[k] for r in rep['dumps']) for k in ('state_mismatch_fraction', 'table_rel_l1', 'table_rel_max', 'frame_mean_rel')}}
json.dump(rep, open(runs / f'{tag}_frozen_cmp.json', 'w'), indent=1)
print('SUMMARY', json.dumps(rep['summary']), flush=True)
os._exit(0)
