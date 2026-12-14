"""WL130A stage driver.
  python stage130a.py tests                 focused tests -> results/cam130a/tests/tests.json
  python stage130a.py maps <scene>          receiver maps per emitting light (FIX + BOUNCE; B0, C2 both seeds) -> scenes/<scene>/maps.pt
  python stage130a.py render <scene>        references (Q, QD), native split N, room-first OPT, EMIT + CAM per arm, both views
  python stage130a.py resource              bounded semantics-preserving optimisation (before / after) and component timings
Development mode (non-evidence): CAM130A_DEV=1, CAM130A_PROTOCOL=<json>, outputs under results/cam130a/dev/<CAM130A_DEVTAG>.
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

import scene130a as SC
import walk130a as W
import camopt130a as CA

CM, O, S, R, TD = SC.CM, SC.O, SC.S, SC.R, SC.TD
import response130 as RS  # noqa: E402
import couple130 as CP  # noqa: E402
import eval130 as EV  # noqa: E402
import stage130 as ST  # noqa: E402

DT, DEV = O.DT, O.DEV
HERE = Path(__file__).resolve().parent
DEV_MODE = os.environ.get('CAM130A_DEV') == '1'
PROTOCOL = Path(os.environ['CAM130A_PROTOCOL']) if DEV_MODE else HERE / 'protocol' / 'protocol130a.json'
OUT = CM.REPO / 'results' / 'cam130a' / (('dev/' + os.environ.get('CAM130A_DEVTAG', 'pipeline')) if DEV_MODE else '')
MAP_ARMS = ['B0', 'C2_s13001', 'C2_s13002']
CAM_SRC = {'B2': 'B0', 'B3_s13001': 'C2_s13001', 'B3_s13002': 'C2_s13002', 'B4': 'B0'}


def protocol():
    return json.loads(PROTOCOL.read_text(encoding='utf8'))


def env():
    e = CM.env()
    e['protocol130a_sha256'] = CM.sha_file(PROTOCOL) if PROTOCOL.exists() else None
    e['modules130a_sha256'] = {p.name: CM.sha_file(p) for p in sorted(HERE.glob('*.py'))}
    e['dev_mode130a'] = DEV_MODE
    return e


def scenes(pr):
    cat = SC.catalogue()
    if DEV_MODE:
        dl = S.dev_lights()[0]
        cat['DEV_SPH'] = SC.Scene('DEV_SPH', 'SPH', 'chk', [SC.light(dl['pos'], (60.0, 60.0, 60.0))])
        cat['DEV_RSPH'] = SC.Scene('DEV_RSPH', 'RSPH', 'chk', [SC.light(dl['pos'], (60.0, 60.0, 60.0))])
        cat['DEV_TSPH'] = SC.Scene('DEV_TSPH', 'TSPH', 'cchk', [SC.light(dl['pos'], (40.0, 60.0, 20.0))])
        cat['DEV_TSPHW'] = SC.Scene('DEV_TSPHW', 'TSPH', 'chk', [SC.light(dl['pos'], (60.0, 60.0, 60.0))])   # matched to DEV_SPH (absorption pair)
    return cat


def scene_seed(pr, name):
    return pr['seeds']['scene_base'] + 1000 * sorted(scenes(pr)).index(name)


def frozen_nets(pr, rough):
    nets, hashes = ST.load_nets(CM.protocol(), rough)
    return nets, hashes


# ------------------------------------------------------------------------------------------------ maps
def wl130_maps(fx):
    mc = torch.load(CM.REPO / 'results' / 'mch130' / 'stageC' / fx / 'maps_C.pt')
    return {f'{k}:{a}': {'maps': mc[f'{k}:{a}']['maps'].mean(0)} for k in ('FIX', 'BOUNCE') for a in MAP_ARMS}, \
        {'source': f'results/mch130/stageC/{fx}/maps_C.pt', 'sha256': CM.sha_file(CM.REPO / 'results' / 'mch130' / 'stageC' / fx / 'maps_C.pt')}


def map_diff(maps):
    """Receiver maps of each learned arm vs the oracle maps: sum |C2_s - B0| / sum |B0| per kind (evidence that B3 reads its own maps)."""
    out = {}
    for kind in ('FIX', 'BOUNCE'):
        b0 = maps[f'{kind}:B0']['maps'].double()
        for a in MAP_ARMS[1:]:
            out[f'{kind}:{a}'] = float((maps[f'{kind}:{a}']['maps'].double() - b0).abs().sum() / b0.abs().sum().clamp_min(1e-300))
    return out


def stage_maps(pr, name):
    sc = scenes(pr)[name]; SC.activate(sc)
    out = OUT / 'scenes' / name; log = CM.Log(out / 'log.txt')
    pm = pr['maps']
    if sc.room == 'plain':
        maps, src = wl130_maps(sc.fx)
        torch.save(maps, out / 'maps.pt')
        CM.jd({'env': env(), 'scene': sc.ident(), 'reused': src, 'map_relL1_vs_B0': map_diff(maps)}, out / 'maps.json')
        log('maps reused', src)
        return
    rough = sc.pl.dom.alpha > 0
    nets, hashes = frozen_nets(pr, rough)
    acc = {}
    rep = {'env': env(), 'scene': sc.ident(), 'nets': {str(k): v for k, v in hashes.items()}, 'lights': {}}
    seed0 = scene_seed(pr, name) + pm['seed_offset']
    for j in sc.emitting():
        lt = sc.lights[j]
        g = torch.Generator(device=DEV); g.manual_seed(seed0 + 17 * j)
        t0 = time.time()
        room = SC.RoomStateTex(sc.pl, lt, pm['m_per_cell'], g)
        t_room = time.time() - t0
        ctx = {'lt': lt, 'room': room, 'nets': nets}
        lr = {'room_state_seconds': t_room}
        for kind, src in (('FIX', 'light'), ('BOUNCE', 'bounce')):
            t0 = time.time()
            res, info = EV.run_config(sc.pl, src, lt, pm['n_half'], seed0 + 100 * j + (0 if kind == 'FIX' else 50), MAP_ARMS, ctx)
            lr[kind] = {'seconds': time.time() - t0, 'arm_seconds': {a: info[a]['seconds'] for a in MAP_ARMS},
                        'ledger': {a: info[a]['ledger'] for a in MAP_ARMS}}
            for a in MAP_ARMS:
                k = f'{kind}:{a}'
                m = res[a]['maps'].mean(0)
                acc[k] = acc[k] + m if k in acc else m
            log(name, 'light', j, kind, f'{time.time() - t0:.0f}s')
            CM.throttle()
        rep['lights'][j] = lr
    torch.save({k: {'maps': v} for k, v in acc.items()}, out / 'maps.pt')
    nets2, hashes2 = frozen_nets(pr, rough)
    rep['nets_unchanged'] = hashes == hashes2
    rep['map_relL1_vs_B0'] = map_diff({k: {'maps': v} for k, v in acc.items()})
    CM.jd(rep, out / 'maps.json')


# ------------------------------------------------------------------------------------------------ render
def wl128_reference(sc, cam):
    if sc.room != 'plain':
        return None
    d = CM.OPT128 / 'stageD' / sc.fx
    f = d / f'images_{cam}.npz'
    if not f.exists():
        return None
    j = json.loads((d / 'stageD.json').read_text())
    if j['placement'] != json.loads(json.dumps(sc.pl.ident())):
        return None
    return f


def arms_for(sc, nets):
    dom = sc.pl.dom
    return {'B2': RS.PhysK(dom), 'B3_s13001': RS.LearnK(dom, nets[13001]), 'B3_s13002': RS.LearnK(dom, nets[13002]),
            'B4': RS.LearnK(dom, nets[13001])}


def stage_render(pr, name):
    sc = scenes(pr)[name]; SC.activate(sc)
    out = OUT / 'scenes' / name; log = CM.Log(out / 'log.txt')
    pd = pr['render']
    res = pd['res']
    rough = sc.pl.dom.alpha > 0
    nets, hashes = frozen_nets(pr, rough)
    maps = torch.load(out / 'maps.pt')
    E = {a: {'fix': CA.irradiance({'maps': maps[f'FIX:{a}']['maps'][None]}), 'bounce': CA.irradiance({'maps': maps[f'BOUNCE:{a}']['maps'][None]})}
         for a in MAP_ARMS}
    arms = arms_for(sc, nets)
    Es_cam = {a: E[s] for a, s in CAM_SRC.items()}
    base = scene_seed(pr, name)
    rep = {'env': env(), 'scene': sc.ident(), 'nets': {str(k): v for k, v in hashes.items()}, 'views': {}}
    for vi, cam in enumerate(pd['views']):
        v = rep['views'].setdefault(cam, {'seconds': {}})
        arrays = {}
        ctx = TD.Ctx(sc.cfg(), cam, res)
        f128 = None if DEV_MODE else wl128_reference(sc, cam)
        # reference Q (Mitsuba path / volpath)
        t0 = time.time()
        if f128 is not None:
            z = np.load(f128)
            Qh = [z['Q0'], z['Q1']]
            Nseeds = [pr['wl128_n_seed'] + 10 * vi + h for h in range(2)]
            v['reference'] = {'source': str(f128.relative_to(CM.REPO)), 'sha256': CM.sha_file(f128)}
        else:
            Qh = [R.TD.reference(sc.cfg(), cam, res, pd['spp_q_half'], base + 10 * vi + h, sc.integrator(), chunk=R.chunk_for(res, R.Q_CHUNK))
                  for h in range(2)]
            Nseeds = [base + 100 + 10 * vi + h for h in range(2)]
            v['reference'] = {'source': 'rendered', 'integrator': sc.integrator(), 'spp_half': pd['spp_q_half']}
        v['seconds']['Q'] = time.time() - t0
        # native split
        t0 = time.time()
        Nh = [W.render_n_split(ctx, pd['spp_n_half'], s, chunk=R.chunk_for(res, R.N_CHUNK)) for s in Nseeds]
        v['seconds']['N_split'] = time.time() - t0
        if f128 is not None:
            v['N_identity_vs_wl128'] = float(max(np.abs(Nh[h][0][..., 3, :] + Nh[h][1] - z[f'N{h}'][..., 3, :]).max() / max(np.abs(z[f'N{h}'][..., 3, :]).max(), 1e-30)
                                                 for h in range(2)))
        # component reference QD
        t0 = time.time()
        QDh = [W.qd_camera(ctx, pd['spp_qd_half'], base + 200 + 10 * vi + h, sigma=sc.pl.dom.sigma_a.tolist()) for h in range(2)]
        v['seconds']['QD'] = time.time() - t0
        # room-first OPT
        t0 = time.time()
        OPh = [CA.opt_readout_ml(sc.pl, cam, res, E, pd['opt_spp1'], pd['opt_spp2'], base + 300 + 10 * vi + h) for h in range(2)]
        v['seconds']['OPT_room_first'] = time.time() - t0
        # EMIT + CAM
        t0 = time.time()
        CAh = [CA.camera_half(sc, ctx, cam, res, pd['spp_cam_half'], base + 400 + 10 * vi + h, arms, Es_cam, smooth_group=True) for h in range(2)]
        v['seconds']['camera_side'] = time.time() - t0
        v['camera'] = [{k: c[k] for k in ('truncated', 'invocations', 'diag')} for c in CAh]
        for h in range(2):
            arrays[f'Q{h}'] = Qh[h].astype(np.float32)
            arrays[f'Nroom{h}'] = Nh[h][0].astype(np.float32); arrays[f'Nobj{h}'] = Nh[h][1].astype(np.float32)
            arrays[f'QD{h}'] = QDh[h].astype(np.float32)
            for a in MAP_ARMS:
                for k in ('fix', 'bounce'):
                    arrays[f'OPT{h}_{a}_{k}'] = OPh[h][0][a][k].astype(np.float32)
            arrays[f'EMIT{h}'] = CAh[h]['emit'].astype(np.float32)
            for a in arms:
                arrays[f'CAM{h}_{a}'] = CAh[h]['cam'][a].astype(np.float32)
            arrays[f'cover{h}'] = CAh[h]['cover'].astype(np.float32)
            arrays[f'cls{h}'] = OPh[h][1].astype(np.float32)
        arrays['t0_len'] = CAh[0]['t0_len'].astype(np.float32); arrays['t0_room_frac'] = CAh[0]['t0_room_frac'].astype(np.float32)
        np.savez_compressed(out / f'images_{cam}.npz', **arrays)
        log(name, cam, {k: round(x, 1) for k, x in v['seconds'].items()})
        CM.throttle()
    nets2, hashes2 = frozen_nets(pr, rough)
    rep['nets_unchanged'] = hashes == hashes2
    CM.jd(rep, out / 'render.json')


# ------------------------------------------------------------------------------------------------ resource / bounded optimisation
def stage_resource(pr):
    """Smooth chains: per-arm chains (before) vs one shared chain with every arm's weights (after); identical values required.
    Plus per-component timings of one view (warm)."""
    out = OUT / 'resource'; log = CM.Log(out / 'log.txt')
    pdr = pr['resource']
    rep = {'env': env(), 'cases': {}}
    for name in pdr['scenes']:
        sc = scenes(pr)[name]; SC.activate(sc)
        rough = sc.pl.dom.alpha > 0
        nets, _ = frozen_nets(pr, rough)
        maps = torch.load(OUT / 'scenes' / name / 'maps.pt')
        E = {a: {'fix': CA.irradiance({'maps': maps[f'FIX:{a}']['maps'][None]}), 'bounce': CA.irradiance({'maps': maps[f'BOUNCE:{a}']['maps'][None]})}
             for a in MAP_ARMS}
        arms = arms_for(sc, nets)
        Es_cam = {a: E[s] for a, s in CAM_SRC.items()}
        res, cam, spp = pdr['res'], pdr['view'], pdr['spp']
        ctx = TD.Ctx(sc.cfg(), cam, res)
        CA.camera_half(sc, ctx, cam, res, 4, 1, arms, Es_cam)                 # warm-up
        case = {}
        for mode, grp in (('after_shared_chain', True), ('before_per_arm', False)):
            if rough and grp:
                continue
            torch.cuda.synchronize(); t0 = time.time()
            if grp:
                r = CA.camera_half(sc, ctx, cam, res, spp, pdr['seed'], arms, Es_cam, smooth_group=True)
            else:
                r = {'cam': {}}
                for a in arms:                                              # one arm at a time (its own chain)
                    ra = CA.camera_half(sc, ctx, cam, res, spp, pdr['seed'], {a: arms[a]}, {a: Es_cam[a]}, smooth_group=True)
                    r['cam'][a] = ra['cam'][a]; r.setdefault('diag', {})[a] = ra['diag']
            torch.cuda.synchronize()
            case[mode] = {'seconds': time.time() - t0, 'diag': r['diag']}
            case[mode]['_img'] = r['cam']
        if 'after_shared_chain' in case:
            a_img, b_img = case['after_shared_chain'].pop('_img'), case['before_per_arm'].pop('_img')
            case['max_abs_diff'] = {a: float(np.abs(a_img[a] - b_img[a]).max()) for a in arms}
            case['max_abs_value'] = {a: float(np.abs(b_img[a]).max()) for a in arms}
            case['speedup'] = case['before_per_arm']['seconds'] / case['after_shared_chain']['seconds']
        else:
            case['before_per_arm'].pop('_img')
        # component timings (warm, one half, production-like split)
        tm = {}
        torch.cuda.synchronize(); t0 = time.time()
        W.render_n_split(ctx, 64, 5, chunk=R.chunk_for(res, R.N_CHUNK)); tm['N_split_64spp'] = time.time() - t0
        t0 = time.time(); CA.opt_readout_ml(sc.pl, cam, res, E, 16, 256, 6); torch.cuda.synchronize(); tm['OPT_room_first_3maps'] = time.time() - t0
        for a in arms:
            t0 = time.time(); r = CA.camera_half(sc, ctx, cam, res, spp, 7, {a: arms[a]}, {a: Es_cam[a]}); torch.cuda.synchronize()
            tm[f'camera_side_{a}'] = {'seconds': time.time() - t0, 'k_seconds': r['diag']['k_seconds'][a], 'continuation_seconds': r['diag']['cont_seconds'],
                                      'invocations': r['invocations'][a], 'exits': r['diag']['exits']}
        case['timings'] = tm
        case['spp'] = spp; case['res'] = res
        rep['cases'][name] = case
        log(name, json.dumps({k: (v if not isinstance(v, dict) else '...') for k, v in case.items()}, default=str)[:400])
    CM.jd(rep, out / 'resource.json')


if __name__ == '__main__':
    pr = protocol()
    what = sys.argv[1]
    if what == 'tests':
        import tests130a as T
        res = {}
        for k, f in T.TESTS.items():
            t0 = time.time(); res[k] = f(); res[k]['seconds'] = time.time() - t0
        CM.jd({'env': env(), 'tests': res}, OUT / 'tests' / 'tests.json')
    elif what == 'maps':
        stage_maps(pr, sys.argv[2])
    elif what == 'render':
        stage_render(pr, sys.argv[2])
    elif what == 'resource':
        stage_resource(pr)
    else:
        raise SystemExit(f'unknown stage {what}')
