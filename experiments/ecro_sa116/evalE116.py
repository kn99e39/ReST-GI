"""WL116 Stage E / F readouts of the learned arms (protocol stage_E / stage_F, frozen).

  python evalE116.py streams ROOT [PREFIX ...]  readout-only streams (reference seeds) of B1, B2 (WL114), CAR1, CAR2 (WL115), CAM1, CAM2
                                                (WL116) at every HELD_SEEN / FRESH / FRESH2 / SELECTION view; inside a sequence the
                                                previous state's tables are kept (stale_B1 / stale_CAR1 / stale_CAM1) and every state's
                                                tables saved (rebuild / revisit checks)
  python evalE116.py rebuild ROOT               fresh-process rebuild of every saved sequence state (CAM1 incl. support / activation /
                                                modulation coefficients, CAR1, B1)
No reference, camera or radiance input enters any learned table; the camera only selects the readout.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_fd114', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro86', HERE.parent / 'ecro_material100'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import candidate115 as CA  # noqa: E402
import geomdesc115 as GD  # noqa: E402
import evalD115 as E5  # noqa: E402
import stageA116 as SA  # noqa: E402
import stageC116 as SC  # noqa: E402
import stageB115 as SB5  # noqa: E402

T, PT = T6.T, T6.PT
SPP = C.dv(4096, 64)
N, NB = 1270, T6.NB
CHILD = CA.child_index_maps()


def arms(root):
    w = C.WL114_ROOT / 'stageC'; w5 = C.WL115_ROOT / 'stageC'
    return {'B1': w / 'B1' / 'model.pt', 'B2': w / 'B2' / 'model.pt', 'CAR1': w5 / 'CAR1' / 'model.pt', 'CAR2': w5 / 'CAR2' / 'model.pt',
            'CAM1': root / 'stageD' / 'CAM1' / 'model.pt', 'CAM2': root / 'stageD' / 'CAM2' / 'model.pt'}


def learned_carm(path, geom, light_cfg, rung, return_factors=False):
    """(T4 [N,16,NB,3], T16 [P,256,NB,3], w [N,16], pids, G [P,256,NB,3,J]) of a trained ECRO-CARM at the current geometry / source."""
    import torch
    import model86 as M
    import model116 as MM
    ctx = T6.Ctx116(geom, 'C')
    hit, bn, _ = ctx.state_rays()
    gs = M.GeoState(ctx.G, hit, bn, torch.device('cuda'))
    src = torch.as_tensor(ctx.source(PT.Lights(light_cfg)), device='cuda').unsqueeze(0)
    gs.sup = torch.as_tensor(np.arange(N), device='cuda'); gs.desc = torch.as_tensor(ctx.vhs(), device='cuda')
    w, pids, m = CA.support(ctx)
    cd = np.concatenate([GD.vhs_k(ctx, 16, pids), GD.prox_other(ctx, 16, pids=pids, ells=(CA.ELL,))], -1)
    loc = -np.ones(N, np.int64); loc[pids] = np.arange(len(pids))
    ap, asub = np.nonzero(w > 0)
    gs.act_pid = torch.as_tensor(ap, device='cuda'); gs.act_sub = torch.as_tensor(asub, device='cuda')
    gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], CHILD[asub]], device='cuda')
    model = MM.ECROCARM(rung).cuda()
    model.mat_states = torch.as_tensor(T.C100.materials('sss'), device='cuda')
    model.load_state_dict(torch.load(path, map_location='cuda')); model.eval()
    with torch.no_grad():
        f = model.factors(gs)
        B, Bs, Bc = model.outputs_car(f, gs, src)
    T4 = Bs[0].float().cpu().numpy()
    T16 = T.upsample(T4[pids], 4, 16).copy()
    Bc = Bc[0].float().cpu().numpy(); gch = f['g_ch'].float().cpu().numpy()
    J = model.J
    A_, _, _ = T6.subbin_design(rung, 8)
    ident = np.linalg.lstsq(A_, np.ones(A_.shape[0]), rcond=None)[0].astype(np.float32)
    G = np.broadcast_to(ident, (len(pids), 256, NB, 3, J)).copy()
    for a_, (p, s) in enumerate(zip(ap, asub)):
        T16[loc[p], CHILD[s]] = Bc[a_]
        G[loc[p], CHILD[s]] = gch[a_]
    fac = None
    if return_factors:
        fac = {k: v.float().cpu().numpy() for k, v in f.items()}
    del ctx, model
    out = (T4.astype(np.float32), T16.astype(np.float32), w, pids, G.astype(np.float32))
    return out + (fac,) if return_factors else out


def carm_rep(T4, T16, w, pids, G, rung):
    return T6.mod_rep(T4, T16, w[pids], pids, G, rung)


def all_views(root):
    out = {}
    for tag, v in SB5.eval_views().items():
        out[tag] = dict(v)
    for tag, v in SC.fresh2_views().items():
        out[tag] = dict(v)
    for tag, (key, dg, g, l, cam, seeds) in SA.views().items():
        out[tag] = {'key': key, 'cls': 'SELECTION', 'g': g, 'l': l, 'cam': cam, 'seeds': seeds}
    seqs = list(C.sequences())
    for v in out.values():
        v['seq'] = next((s for s in seqs if v['key'].startswith(s + '_')), None)
    return out


def streams(root, only=None):
    d = root / 'stageE'; d.mkdir(parents=True, exist_ok=True)
    A = arms(root); rung = SC.selection()
    V = all_views(root)
    keys = []
    for tag, v in V.items():
        if v['key'] not in keys:
            keys.append(v['key'])
    prev = {}
    for key in keys:
        tags = [t for t, v in V.items() if v['key'] == key and (not only or any(t.startswith(o) for o in only))]
        if not tags:
            prev = {}
            continue
        v0 = V[tags[0]]; seq = v0['seq']
        if all((d / f'stream_{t}_{j}.npz').exists() for t in tags for j in range(2)):
            if seq is not None:
                prev = {'seq': seq, 'B1': np.load(d / f'table_{key}_B1.npy'), 'CAR1': dict(np.load(d / f'table_{key}_CAR1.npz')),
                        'CAM1': dict(np.load(d / f'table_{key}_CAM1.npz'))}
            continue
        t0 = time.perf_counter()
        tabs = {}; cur = {}
        for a in ('B1', 'B2'):
            Bt = E5.learned_dense(A[a], v0['g'], v0['l']); tabs[a] = T.pc_uniform(Bt, 4); cur[a] = Bt
        for a in ('CAR1', 'CAR2'):
            T4, T16, w, pids = E5.learned_car(A[a], v0['g'], v0['l'])
            tabs[a] = CA.rep(T4, T16, w, pids); cur[a] = {'T4': T4, 'T16': T16, 'w': w, 'pids': pids}
        for a in ('CAM1', 'CAM2'):
            T4, T16, w, pids, G = learned_carm(A[a], v0['g'], v0['l'], rung)
            tabs[a] = carm_rep(T4, T16, w, pids, G, rung); cur[a] = {'T4': T4, 'T16': T16, 'w': w, 'pids': pids, 'G': G}
        tg = time.perf_counter() - t0
        if seq is not None:
            np.save(d / f'table_{key}_B1.npy', cur['B1']); np.savez(d / f'table_{key}_CAR1.npz', **cur['CAR1']); np.savez(d / f'table_{key}_CAM1.npz', **cur['CAM1'])
            if prev.get('seq') == seq:
                tabs['stale_B1'] = T.pc_uniform(prev['B1'], 4)
                p_ = prev['CAR1']; tabs['stale_CAR1'] = CA.rep(p_['T4'], p_['T16'], p_['w'], p_['pids'])
                p_ = prev['CAM1']; tabs['stale_CAM1'] = carm_rep(p_['T4'], p_['T16'], p_['w'], p_['pids'], p_['G'], rung)
            prev = {'seq': seq, 'B1': cur['B1'], 'CAR1': cur['CAR1'], 'CAM1': cur['CAM1']}
        else:
            prev = {}
        import torch, gc                     # release the torch cache before the Dr.Jit readout (WL115 execution fix)
        gc.collect(); torch.cuda.empty_cache()
        ctx = T6.Ctx116(v0['g'], 'C'); light = PT.Lights(v0['l'])
        for tag in tags:
            v = V[tag]
            for j, s in enumerate(v['seeds']):
                p = d / f'stream_{tag}_{j}.npz'
                if p.exists():
                    continue
                t1 = time.perf_counter()
                img = ctx.readout_multi(light, dict(v['cam'], res=C.RES), C.RES, SPP, s, tabs, b=64, group=5)
                rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32), **{f'hl|{n}': img[n].astype(np.float32) for n in tabs}}
                tmp = p.with_name(p.stem + '.tmp.npz')
                np.savez_compressed(tmp, meta=json.dumps({'tag': tag, 'seed': s, 'reps': list(tabs), 'tables_s': tg, 'seconds': time.perf_counter() - t1}), **rec)
                os.replace(tmp, p)
                print('STREAME', tag, j, round(tg, 1), round(time.perf_counter() - t1, 1), flush=True)
        del ctx, tabs
        import gc; gc.collect(); T.dr.flush_malloc_cache()             # execution fix: release Dr.Jit memory between geometries (VRAM)


def rebuild(root):
    d = root / 'stageE'; A = arms(root); rung = SC.selection(); res = {}
    V = {v['key']: v for v in all_views(root).values()}
    rel = lambda a, b: float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)) if a.shape == b.shape else float('inf')
    for f in sorted(d.glob('table_*_CAM1.npz')):
        key = f.name[len('table_'):-len('_CAM1.npz')]
        v = V[key]
        T4, T16, w, pids, G = learned_carm(A['CAM1'], v['g'], v['l'], rung)
        z = np.load(f)
        T4c, T16c, wc, pidc = E5.learned_car(A['CAR1'], v['g'], v['l']); zc = np.load(d / f'table_{key}_CAR1.npz')
        Bt = E5.learned_dense(A['B1'], v['g'], v['l']); Bref = np.load(d / f'table_{key}_B1.npy')
        import torch, gc
        gc.collect(); torch.cuda.empty_cache()
        res[key] = {'CAM1_T4': rel(T4, z['T4']), 'CAM1_T16': rel(T16, z['T16']), 'CAM1_G': rel(G, z['G']), 'CAM1_w': float(np.abs(w - z['w']).max()),
                    'CAM1_pids_equal': bool(np.array_equal(pids, z['pids'])), 'CAR1_T16': rel(T16c, zc['T16']), 'B1': rel(Bt, Bref)}
        print('REBUILD', key, res[key], flush=True)
    C.jd(res, d / 'rebuild_check.json')


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    if cmd == 'streams':
        streams(Path(root), rest or None)
    else:
        rebuild(Path(root))
    sys.stdout.flush(); os._exit(0)
