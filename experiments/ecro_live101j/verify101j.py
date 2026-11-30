"""WL101J verification of a live run's dumped frames in a FRESH process (WL101 arm B stack, rt101 unchanged).

For every dump written by live101j.py --dump-every K:
  * animation determinism: anim101j pose(t_sim) == the dumped geometry (exact)
  * independent re-render: rt.set_geom(geom) + rt.rebuild_state() (FULL rebuild, not the live selective chain) + source +
    respond + frame(seed) through the original WL101 entry points; compare relation state (exact), table B and raw HDR frame
  * reconstruction (dumps from SVGF frames whose revision changed at that frame, i.e. history reset): fresh WL101B SVGF with
    reset=True on the re-rendered raw frame == dumped shown image
  python verify101j.py <run tag> [--runs DIR] [--out JSON]
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
tag = sys.argv[1]
opt = {x.split('=')[0]: x.split('=')[1] for x in sys.argv[2:] if '=' in x}
import live101j as L  # noqa: E402  (same environment set-up; main() not run)
R, A, np, torch = L.R, L.A, L.np, L.torch
runs = Path(opt.get('--runs', str(L.REPO / 'results' / 'ecro_live101j' / 'runs')))
meta = json.loads((runs / f'{tag}_meta.json').read_text())
args = meta['args']
case = args['case']
anim = A.Animation(case, args['anim'], args['move'], args['hold'])
files = sorted((runs / f'{tag}_dumps').glob('f*.npz'))
assert files, 'no dumps'
ck = R.ROOT100 / case / 'model.pt'
assert L.sha_file(ck) == meta['checkpoint_sha256']
model = R.load_model(case)
cam = dict(R.C100.P['datasets'][case]['camera'], res=args['res'])
d0 = np.load(files[0])
rt = R.RT(json.loads(str(d0['meta']))['geom'], case, model, anim.light)
for w in range(3):   # the first executions of a dr.freeze program run while it is being recorded; compare replays only
    rt.frame(R.t2d(rt.respond(rt.source())[0].view(-1)), cam, args['res'], args['spp'], 999 + w)
rec = None
rep = {'tag': tag, 'checkpoint_sha256': meta['checkpoint_sha256'], 'stack': {'mitsuba': R.mi.__version__, 'drjit': R.dr.__version__},
       'method': 'fresh process; full relation rebuild per dump (independent of the live selective chain); same seed', 'dumps': []}
for f in files:
    Z = np.load(f)
    m = json.loads(str(Z['meta']))
    g = m['geom']
    gp, _ = anim.pose(m['t_sim'])
    r = {'file': f.name, 'k': m['k'], 't_sim': m['t_sim'], 'pose_equals_animation': gp == g}
    rt.set_geom(g)
    rt.rebuild_state()
    r['hit_equal'] = bool(np.array_equal(rt.hit.cpu().numpy(), Z['hit']))
    r['dbin_equal'] = bool(np.array_equal(rt.dbin.cpu().numpy(), Z['dbin']))
    B, _ = rt.respond(rt.source())
    Bn = B.cpu().numpy()
    Ta = Z['table'].astype(np.float64)
    r['table_rel_l1'] = float(np.abs(Bn - Ta).sum() / np.abs(Ta).sum())
    r['table_rel_max'] = float(np.abs(Bn - Ta).max() / np.abs(Ta).max())
    r['table_bit_equal'] = bool(np.array_equal(Bn, Z['table']))
    ch = rt.frame(R.t2d(B.view(-1)), cam, args['res'], args['spp'], m['seed'])
    c = [x.torch() for x in ch]
    raw = torch.stack([(c[i] + c[i + 3] + c[i + 6]) / args['spp'] for i in range(3)])
    rn = raw.cpu().numpy(); ra = Z['raw']
    r['raw_bit_equal'] = bool(np.array_equal(rn, ra))
    r['raw_rel_l1'] = float(np.abs(rn - ra).sum() / np.abs(ra).sum())
    r['raw_max_abs'] = float(np.abs(rn - ra).max())
    if m['recon'] and Z['shown'].size:
        if rec is None:
            rec = L.Recon(rt, cam)
        # reset-frame equivalence: only frames at which the geometry changed (WL101B: history reset -> count 1 everywhere)
        is_edit = bool(m['moved'])
        r['recon_frame_is_edit'] = is_edit
        if is_edit:
            out, count, _ = rec.cold.apply(raw, rec.g.guide(cam), cam, -1, reset=True)
            r['recon_reset_bit_equal'] = bool(np.array_equal(out.cpu().numpy(), Z['shown']))
            r['recon_reset_rel_l1'] = float(np.abs(out.cpu().numpy() - Z['shown']).sum() / np.abs(Z['shown']).sum())
    rep['dumps'].append(r)
    print(json.dumps(r), flush=True)
D = rep['dumps']
rep['summary'] = {'n': len(D), 'pose_all_equal': all(d['pose_equals_animation'] for d in D),
                  'state_all_equal': all(d['hit_equal'] and d['dbin_equal'] for d in D),
                  'table_rel_l1_max': max(d['table_rel_l1'] for d in D), 'table_bit_equal_count': sum(d['table_bit_equal'] for d in D),
                  'raw_rel_l1_max': max(d['raw_rel_l1'] for d in D), 'raw_bit_equal_count': sum(d['raw_bit_equal'] for d in D),
                  'recon_reset_checked': sum('recon_reset_bit_equal' in d for d in D),
                  'recon_reset_bit_equal_count': sum(d.get('recon_reset_bit_equal', False) for d in D)}
out = Path(opt.get('--out', str(runs / f'{tag}_verify.json')))
json.dump(rep, open(out, 'w'), indent=1)
print('SUMMARY', json.dumps(rep['summary']), flush=True)
os._exit(0)
