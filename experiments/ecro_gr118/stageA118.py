"""WL118 Stage A: dependency and change attribution of the ECRO generator under ACTUAL geometry edits (descriptive; no decision role).

  python stageA118.py s86 <WL101 workload> OUT_JSON [--scale=s] [--frames=1]      scene86 tours / animation (coarse model86, WL100 ckpts)
  python stageA118.py sss <sequence> <arm> OUT_JSON                                SSS sphere sequences (OB1 coarse / B1 dense / CAR1 CAR-16)

For every edit (consecutive states of the workload, in workload order, no reset) it records, against the previous state:
  * patch classes: moved patches, relation-changed rows (hit or dbin), directed relation-graph hop distance 1..3 to them, far;
  * per round: relative change of the global mean gm_l, per-patch relative change of the token t_l and of the relation aggregate mm_l;
  * per-patch relative change of the head factors c, a, Q, P (and a_sub / a_ch), of the source s and of the full-recompute output tables;
  * diagnostic counterfactuals, scored against the fresh full recompute F of the new state (same source, same relation):
      stale        all factors of the previous state (S arm),
      gm_frozen    tokens recomputed exactly except that each round's global mean is the previous state's (global path removed),
      hop<h>       heads recomputed only for patches within h relation hops of the moved / relation-changed patches,
      tau<x>       heads recomputed only for those patches plus the patches whose final token changed by more than x (relative L2);
      tauonly<x>   heads recomputed only for the patches whose final token changed by more than x (a_sub / a_ch rows also when their
                   geometry descriptors changed or the CAR cell is new);
    (counterfactuals use the full-recompute factors of the new state for the recomputed rows, i.e. they equal evaluating the heads on
    those rows only; they are diagnostics, not runtime arms);
  * optional paired frames (scene86): same seed, F vs counterfactual tables, 512^2 x 4 spp (LOW identical by construction).
Generator arithmetic: gen117 (split heads, uncompiled, eager); `check_capture` verifies the capture against gen117 at the first event.
"""
import hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / 'ecro_rt117')); sys.path.insert(0, str(EXP / 'ecro_dyn101'))

mode = sys.argv[1]
opt = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[2:] if a.startswith('--') and '=' in a}
pos = [a for a in sys.argv[2:] if not a.startswith('--')]
if mode == 's86':
    os.environ['FREEZE'] = '1'
    import seq101 as Q  # noqa: E402
    import rt117_sss as RS  # noqa: E402
    R = RS.R
    torch = R.torch
else:
    import rt117_rep as RP  # noqa: E402
    torch = RP.torch
import numpy as np  # noqa: E402
import gen117 as G  # noqa: E402
import common118 as CM  # noqa: E402

MAXEV = int(opt.get('--max_events', 0))       # smoke tests only
FRAME_CF = ('stale', 'gm_frozen', 'hop1', 'tauonly0.001', 'tauonly0.003', 'tauonly0.01')


def snap(gs):
    o = type('GS', (), {})()
    for k in ('N', 'cen', 'nrm', 'tan', 'area', 'mat', 'hit', 'dbin', 'sup', 'desc', 'act_pid', 'act_sub', 'cdesc'):
        v = getattr(gs, k, None)
        setattr(o, k, v.clone() if torch.is_tensor(v) else v)
    return o


def frame_img(rt, B, cam, res, spp, seed):
    f = rt.frame(R.t2d(B.contiguous().view(-1)), cam, res, spp, seed)
    a = torch.stack([x.torch().double() for x in f])               # [9, n]: e1 rgb, e2 rgb, hl rgb
    return a


def img_diff(a, b):
    tot_a, tot_b = a.view(3, 3, -1).sum(0), b.view(3, 3, -1).sum(0)
    hl_a, hl_b = a[6:9], b[6:9]
    d = (tot_a - tot_b).abs()
    fl = 1e-3 * float(tot_b.mean())
    pix = (d.sum(0) / tot_b.sum(0).clamp(min=fl))
    return {'image_rel_l1': float(d.sum() / tot_b.sum().clamp(min=1e-300)), 'hl_rel_l1': float((hl_a - hl_b).abs().sum() / hl_b.abs().sum().clamp(min=1e-300)),
            'pixel_rel_p99': float(torch.quantile(pix, 0.99)), 'pixel_rel_max': float(pix.max())}


@torch.no_grad()
def analyse_edit(gen, prev, cur, frames=None):
    """prev / cur: dict(gs (snapshot), s, rec, f, o). Returns the per-edit record."""
    gs0, gs1 = prev['gs'], cur['gs']
    pc = CM.patch_classes(gs0, gs1, prev['rec']['c']['Ft'], cur['rec']['c']['Ft'])
    masks = CM.class_masks(pc)
    e = {'counts': {k: int(v.sum()) for k, v in masks.items()}}
    r0, r1 = prev['rec'], cur['rec']
    e['gm_rel_change'] = [float((a - b).norm() / b.norm()) for a, b in zip(r1['gm'], r0['gm'])]
    e['token_rel_change'] = [CM.by_class(CM.per_row_rel_l2(a, b), masks) for a, b in zip(r1['t'], r0['t'])]
    e['mm_rel_change'] = [CM.by_class(CM.per_row_rel_l2(a, b), masks) for a, b in zip(r1['mm'], r0['mm'])]
    f0, f1 = prev['f'], cur['f']
    e['factor_rel_change'] = {k: CM.by_class(CM.per_row_rel_l1(f1[k], f0[k]), masks) for k in ('c', 'a', 'Q', 'P')}
    s_rel = CM.per_row_rel_l1(cur['s'][0], prev['s'][0])
    e['source_rel_change'] = CM.by_class(s_rel, masks)
    e['source_changed_patches'] = int((s_rel > 0).sum())
    o0, o1 = prev['o'], cur['o']
    e['response_change'] = {n: {'rel_l1': CM.rel_l1(a, b), 'by_class': CM.by_class(CM.per_row_rel_l1(a[0], b[0]), masks) if n == 'B' else None}
                            for n, a, b in zip(('B', 'B_sub', 'B_ch'), o1, o0) if a is not None and b is not None and a.shape == b.shape}
    tfin = CM.per_row_rel_l2(r1['t'][-1], r0['t'][-1])
    e['token_final_frac_above'] = {f'{t:g}': float((tfin > t).float().mean()) for t in CM.TAUS}
    # ---- counterfactuals vs F (new state)
    c1, s1 = r1['c'], cur['s']
    cf = {}
    cf_out = {}
    o_st = CM.outputs(gen, f0, gs1, s1, c1) if all(f0[k].shape == f1[k].shape for k in ('c', 'a')) and _sub_same(f0, f1) else None
    if o_st is not None:
        cf['stale'] = {'err': CM.out_errors(o_st, o1), 'frac': 0.0}; cf_out['stale'] = o_st
    rg = CM.capture(gen, gs1, gm_override=r0['gm'])
    fg = CM.heads(gen, rg['t'][-1], gs1)
    og = CM.outputs(gen, fg, gs1, s1, c1)
    cf['gm_frozen'] = {'err': CM.out_errors(og, o1), 'frac': 1.0, 'token_rel_vs_F': CM.qstats(CM.per_row_rel_l2(rg['t'][-1], r1['t'][-1]))}
    cf_out['gm_frozen'] = og
    del rg, fg
    sels = {f'hop{h}': pc['hop'] <= h for h in CM.HOPS}
    sels.update({f'tau{t:g}': pc['seed'] | (tfin > t) for t in CM.TAUS})
    sels.update({f'tauonly{t:g}': tfin > t for t in CM.TAUS})          # heads c / a / Q / P are functions of the final token only
    for name, sel in sels.items():
        fm, frac = CM.mix_factors(f1, f0, sel, gs1, gs0)
        om = CM.outputs(gen, fm, gs1, s1, c1)
        cf[name] = {'err': CM.out_errors(om, o1), 'frac': frac}
        if name in FRAME_CF:
            cf_out[name] = om
        del fm, om
    e['counterfactual'] = cf
    if frames is not None:
        rt, cam, seed = frames
        fF = frame_img(rt, o1[0], cam, 512, 4, seed)
        e['frames'] = {n: img_diff(frame_img(rt, o[0], cam, 512, 4, seed), fF) for n, o in cf_out.items()}
        fP = frame_img(rt, o0[0], cam, 512, 4, seed)          # previous table on the new geometry: "how much the frame should change"
        e['frames']['previous_table_on_new_state'] = img_diff(fP, fF)
    return e


def _sub_same(f0, f1):
    if 'a_ch' in f0 or 'a_ch' in f1:
        return False                    # stale CAR child rows are not addressable on a new active set; reported via tau / hop only
    return all(f0[k].shape == f1[k].shape for k in f1)


def digest(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]


@torch.no_grad()
def state_pack(gen, gs, s):
    rec = CM.capture(gen, gs)
    f = CM.heads(gen, rec['t'][-1], gs)
    o = CM.outputs(gen, f, gs, s, rec['c'])
    return {'gs': snap(gs), 's': s.clone(), 'rec': rec, 'f': f, 'o': o}


def run_s86(wl, out, scale, frames):
    Q.refine(R.S, scale)
    case, start, ev = Q.workload(wl)
    ev = ev[:MAXEV] if MAXEV else ev
    model = R.load_model(case)
    rt = RS.RT117(start[0], case, model, start[1], graph=False, gen_opts={'compile': False})
    gen = rt._gen
    cam = dict(R.C100.P['datasets'][case]['camera'], res=512)
    res = {'mode': 's86', 'workload': wl, 'case': case, 'scale': scale, 'N': int(rt.N), 'gpu': torch.cuda.get_device_name(),
           'versions': {'torch': torch.__version__, 'mitsuba': R.mi.__version__, 'drjit': R.dr.__version__},
           'checkpoint_sha256': hashlib.sha256(open(R.ROOT100 / case / 'model.pt', 'rb').read()).hexdigest(), 'events': []}

    def cur_state():
        rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
        s = rt.source()
        return state_pack(gen, rt.gs, s)
    prev = cur_state()
    res['capture_check'] = CM.check_capture(gen, rt.gs, prev['s'])
    prev_id = start[2]
    digests = {}
    t0 = time.perf_counter()
    for i, (g, L, sid) in enumerate(ev):
        moved, _ = rt.set_geom(g)
        rt.rebuild_state(); rt.set_light(L)
        cur = cur_state()
        e = analyse_edit(gen, prev, cur, (rt, cam, 7100 + i) if frames else None)
        e.update({'i': i, 'state': sid, 'prev_state': prev_id, 'moved_objects': moved, 'warm': i < Q.WARM, 'table_digest': digest(cur['o'][0])})
        e['revisit_table_equal'] = (digests[sid] == e['table_digest']) if sid in digests else None
        digests.setdefault(sid, e['table_digest'])
        res['events'].append(e)
        print('A', wl, scale, i, sid, e['counts'], 'gm', [round(x, 5) for x in e['gm_rel_change']],
              'stale', round(e['counterfactual'].get('stale', {}).get('err', {}).get('B', {}).get('rel_l1', -1), 5),
              'hop3', round(e['counterfactual']['hop3']['err']['B']['rel_l1'], 6), round(e['counterfactual']['hop3']['frac']['c'], 3), flush=True)
        prev, prev_id = cur, sid
    res['seconds'] = time.perf_counter() - t0
    res['peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('DONE', out, flush=True)


ARMS_EXTRA = {'B2': ('fd114', 'B2', 'dense'), 'CAR2': ('sr115', 'CAR2', 'car')}


def load_arm(arm):
    if arm in RP.ARMS:
        return RP.load_model(arm)
    src, name, kind = ARMS_EXTRA[arm]
    root = RP.C.WL114_ROOT if src == 'fd114' else EXP.parent / 'results' / 'ecro_sr115' / 'primary'
    RP.ARMS[arm] = (root / 'stageC' / name / 'model.pt', kind)
    return RP.load_model(arm)


def run_sss(seqname, arm, out):
    model, kind = load_arm(arm)
    gen = G.Gen117(model, kind)
    seq = RP.C.sequences()[seqname]
    light = RP.PT.Lights(seq['light'])
    res = {'mode': 'sss', 'sequence': seqname, 'arm': arm, 'kind': kind, 'gpu': torch.cuda.get_device_name(),
           'versions': {'torch': torch.__version__, 'mitsuba': RP.mi.__version__, 'drjit': RP.dr.__version__},
           'checkpoint_sha256': hashlib.sha256(open(RP.ARMS[arm][0], 'rb').read()).hexdigest(), 'events': [], 'prepare_ms': []}
    prev = None
    digests = {}
    t0 = time.perf_counter()
    for t, g in enumerate(seq['states'][:MAXEV + 1] if MAXEV else seq['states']):
        Tp = {}
        rep = RP.Rep(g, model, kind, light, Tp)
        res['prepare_ms'].append(Tp)
        gs = rep.gs
        gs.hit = gs.hit.long(); gs.dbin = gs.dbin.long()
        cur = state_pack(gen, gs, rep.src)
        if t == 0:
            res['capture_check'] = CM.check_capture(gen, gs, rep.src)
        rd = digest(cur['o'][1] if cur['o'][1] is not None else cur['o'][0])
        if prev is not None:
            e = analyse_edit(gen, prev, cur)
            e.update({'i': t, 'state': t, 'prev_state': t - 1, 'label': seq['label'][t], 'table_digest': rd,
                      'revisit_table_equal': (digests[seq['label'][t]] == rd) if seq['label'][t] in digests else None})
            res['events'].append(e)
            print('A', seqname, arm, t, seq['label'][t], e['counts'], 'gm', [round(x, 5) for x in e['gm_rel_change']],
                  'hop3', {k: round(v['rel_l1'], 6) for k, v in e['counterfactual']['hop3']['err'].items()}, flush=True)
        digests.setdefault(seq['label'][t], rd)
        del rep
        prev = cur
    res['seconds'] = time.perf_counter() - t0
    res['peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    G.assert_fp32_matmul()
    if mode == 's86':
        run_s86(pos[0], pos[1], float(opt.get('--scale', 1.0)), opt.get('--frames', '0') == '1')
    else:
        run_sss(pos[0], pos[1], pos[2])
    sys.stdout.flush()
    os._exit(0)
