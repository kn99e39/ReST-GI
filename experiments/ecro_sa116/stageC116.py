"""WL116 Stage C - independent compact-oracle qualification (HELD_SEEN + FRESH + FRESH2; protocol stage_C, frozen before any of these
WL116 streams). Requires the committed Stage B selection (protocol/stageB_selection.json).

  python stageC116.py refs    ROOT [PREFIX ...]  FRESH2 full-depth references: two 4,096-spp deep passes to K* = 24 per view (tracer114
                                                 deep_pass = the WL114 / WL115 reference estimator), g-buffer, silhouette coverage, sha256
  python stageC116.py dense   ROOT               FRESH2 dense 4 x 4 U base (construct_k, n = 2,048, all patches)
  python stageC116.py con     ROOT [KEY ...]     joint construction J on the support of every evaluation geometry (as Stage A)
  python stageC116.py probes  ROOT               N9 / N12: J under one independent probe light; camera-conditioned capture of N9_W0 /
                                                 N12_W0 (query weights for the C6 transfer test only)
  python stageC116.py streams ROOT [PREFIX ...]  readout of PC4_O, CAR_O, FINE_O (CARA8), J16_8_O, CMP_O with the reference seeds
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115')); sys.path.insert(0, str(HERE.parent / 'ecro_fd114'))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import stageA116 as SA  # noqa: E402
import stageB116 as SB  # noqa: E402
import stageB115 as SB5  # noqa: E402
import candidate115 as CA  # noqa: E402

T, PT = T6.T, T6.PT
SPP = C.dv(4096, 64)
N_DENSE = C.dv(2048, 2)


def selection():
    if C.DEV and os.environ.get('WL116_DEV_RUNG'):                     # DEV only: exercise the Stage C-F code paths before a selection
        return os.environ['WL116_DEV_RUNG']
    p = HERE / 'protocol' / 'stageB_selection.json'
    if not p.exists() and C.DEV:
        p = C.ROOT / 'analysis' / 'stageB_decision.json'
    return json.loads(p.read_text())['SELECTED']


def fresh2_views():
    """tag -> dict(key, cls, g, l, cam, seeds)"""
    out = {}
    for fi, f in enumerate(C.FRESH2_SUPPORT):
        g, l = C.fresh2_fixture(f)
        for vi, (vn, cam) in enumerate(C.fresh2_views(f).items()):
            out[f'{f}_{vn}'] = {'key': f, 'cls': 'FRESH2', 'g': g, 'l': l, 'cam': cam, 'seeds': [C.SEED_REF_F2 + 100 * fi + 10 * vi + j + C.SO for j in range(2)]}
    q = C.seq_F(); cams = C.seq_views(q)
    for t, g in enumerate(q['states']):
        for vi, vn in enumerate(q['views']):
            out[f'SEQ_F_fresh2_{t}_{vn}'] = {'key': f'SEQ_F_fresh2_{t}', 'cls': 'FRESH2', 'g': g, 'l': q['light'], 'cam': cams[vn],
                                             'seeds': [C.SEED_REF_F2 + 5000 + 10 * t + 2 * vi + j + C.SO for j in range(2)]}
    return out


def eval_views():
    out = {}
    for tag, v in SB5.eval_views().items():
        out[tag] = dict(v, ref_root=(C.WL115_ROOT if v['cls'] == 'FRESH' else None))
    for tag, v in fresh2_views().items():
        out[tag] = dict(v, ref_root=C.ROOT)
    return out


def geoms():
    seen = {}
    for tag, v in eval_views().items():
        d = C.gdigest(v['g'])
        if d not in seen:
            seen[d] = (v['key'], v['cls'], v['g'], v['l'])
    return sorted(((k, d, c, g, l) for d, (k, c, g, l) in seen.items()), key=lambda x: (x[2], x[0]))


def refs(root, only=None):
    d = root / 'refs'; d.mkdir(parents=True, exist_ok=True)
    cur = None; ctx = None
    for tag, v in fresh2_views().items():
        if only and not any(tag.startswith(o) for o in only):
            continue
        cam = dict(v['cam'], res=C.RES)
        if cur != v['key']:
            ctx = T6.Ctx116(v['g'], 'C'); cur = v['key']
        light = PT.Lights(v['l'])
        gp = d / f'gbuffer_{tag}.npz'
        if not gp.exists():
            gb = ctx.gbuffer(cam, C.RES); gb['coverage'] = T.T113.silhouette_coverage(ctx, cam)
            np.savez_compressed(gp, **gb)
        for j, s in enumerate(v['seeds']):
            p = d / f'ref_{tag}_{j}.npz'
            if p.exists():
                continue
            t0 = time.perf_counter()
            img, dg = ctx.deep_pass(light, cam, C.RES, SPP, s, 24, b=64)
            tmp = p.with_name(p.stem + '.tmp.npz')
            np.savez_compressed(tmp, meta=json.dumps({'seed': s, 'spp': SPP, 'K_star': 24, 'seconds': time.perf_counter() - t0, 'diag': dg}),
                                **{f'phys_{k}': x.astype(np.float32) for k, x in img.items()})
            os.replace(tmp, p)
            print('REF', tag, j, round(time.perf_counter() - t0, 1), flush=True)
    C.jd({p.name: C.sha(p) for p in sorted(d.glob('*.npz')) if '.tmp' not in p.name}, d / 'ref_manifest.json')


def dense(root):
    d = root / 'stageC' / 'dense'; d.mkdir(parents=True, exist_ok=True)
    for i, (key, dg, cls, g, l) in enumerate(geoms()):
        if cls != 'FRESH2' or (d / f'{dg}.npz').exists():
            continue
        ctx = T6.Ctx116(g, 'C')
        acc, dgD = ctx.construct_k(PT.Lights(l), N_DENSE, C.SEED_DENSE_F2 + 100 * i + C.SO, 23, 4, b=C.dv(8, 1))
        tmp = d / f'{dg}.tmp.npz'
        np.savez_compressed(tmp, meta=json.dumps({'key': key, 'seed': C.SEED_DENSE_F2 + 100 * i + C.SO, 'n': N_DENSE, 'diag': dgD}),
                            d_w=(acc['w0'] + acc['w1']).astype(np.float32), **{f'd_HF{c}': (acc[f'HF0{c}'] + acc[f'HF1{c}']).astype(np.float32) for c in range(3)})
        os.replace(tmp, d / f'{dg}.npz')
        print('DENSE', key, round(dgD['seconds'], 1), flush=True)
        del ctx, acc


def con(root, only=None):
    for i, (key, dg, cls, g, l) in enumerate(geoms()):
        if only and not any(key.startswith(o) for o in only):
            continue
        d = SA.jdir(root, dg, 'stageC/conJ')
        if (d / 'DONE').exists():
            continue
        ctx = T6.Ctx116(g, 'C')
        meta = SA.construct_geometry(ctx, PT.Lights(l), C.SEED_J_EVAL + 100 * i + C.SO, d, {'key': key, 'cls': cls, 'digest': dg, 'light': l})
        print('CONJC', key, cls, meta['support_patches'], meta['support_cells'], round(meta['seconds'], 1), 'mismatch',
              meta['diag']['mismatch'] / max(meta['diag']['counted'], 1), flush=True)
        del ctx


def probes(root):
    V = fresh2_views()
    for i, key in enumerate(C.PROBE_F2_KEYS):
        v = V[f'{key}_W0']; g = v['g']; dg = C.gdigest(g)
        pl = C.probe_lights(g, 1, 100 + i)[0]
        d = root / 'stageC' / 'probeJ' / f'{dg}_L1'
        ctx = T6.Ctx116(g, 'C')
        if not (d / 'DONE').exists():
            meta = SA.construct_geometry(ctx, PT.Lights(pl), C.SEED_J_PROBE + 5000 + 100 * i + C.SO, d, {'key': key, 'digest': dg, 'probe_light': 1, 'light': pl})
            print('PROBEJC', key, round(meta['seconds'], 1), flush=True)
        p = root / 'stageC' / 'capture' / f'capj_{key}_W0.npz'
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            pids = np.asarray(json.loads((SA.jdir(root, dg, 'stageC/conJ') / 'meta.json').read_text())['pids'], np.int64)
            img, cells = ctx.capture_j(PT.Lights(v['l']), dict(v['cam'], res=C.RES), C.RES, SPP, C.SEED_CAP + 500 + 10 * i + C.SO, pids, 16, 4, b=16)
            tmp = p.with_name(p.stem + '.tmp.npz')
            np.savez(tmp, meta=json.dumps({'tag': f'{key}_W0', 'seed': C.SEED_CAP + 500 + 10 * i + C.SO, 'spp': SPP}), pids=pids,
                     **{k: x.astype(np.float32) for k, x in cells.items()})
            os.replace(tmp, p)
            print('CAPJC', key, flush=True)
        del ctx


def dense_T4(root, v, dg):
    if v['cls'] == 'HELD_SEEN':
        import eval114 as EV
        return EV.oracle_dense(C.WL114_ROOT, v['key'])['S4_F']
    src = (C.WL115_ROOT / 'stageB' / 'con' / f'car_{dg}.npz') if v['cls'] == 'FRESH' else (root / 'stageC' / 'dense' / f'{dg}.npz')
    with np.load(src) as z:
        return T.table_from_sums(z['d_w'].astype(np.float64), np.stack([z[f'd_HF{c}'] for c in range(3)], -1).astype(np.float64), 4)


def oracle_reps(T4, Ft, rung):
    pids, w4 = Ft['pids'], Ft['w4']
    T16 = Ft['J16_1']
    reps = {'PC4_O': T.pc_uniform(T4, 4),
            'CAR_O': T6.pca_rep(T4, T6.blend_fine(T4[pids], T16, w4[pids]), 16, 1, pids),
            'FINE_O': T6.pca_rep(T4, T6.blend_fine(T4[pids], Ft['J16_8'], w4[pids]), 16, 8, pids),
            'J16_8_O': T6.pca_rep(T4, Ft['J16_8'], 16, 8, pids)}
    reps['CMP_O'] = SB.compact_reps(T4, Ft, [rung])[f'CMP_{rung}']
    return reps


def streams(root, only=None):
    d = root / 'stageC' / 'streams'; d.mkdir(parents=True, exist_ok=True)
    rung = selection()
    V = eval_views()
    bykey = {}
    for tag, v in V.items():
        if only and not any(tag.startswith(o) for o in only):
            continue
        bykey.setdefault(v['key'], []).append(tag)
    for key, tags in bykey.items():
        v0 = V[tags[0]]; dg = C.gdigest(v0['g'])
        todo = [(tag, j, s) for tag in tags for j, s in enumerate(V[tag]['seeds']) if not (d / f'stream_{tag}_{j}.npz').exists()]
        if not todo:
            continue
        ctx = T6.Ctx116(v0['g'], 'C'); light = PT.Lights(v0['l'])
        T4 = dense_T4(root, v0, dg); Ft = SA.fine_tables(root, dg, sub='stageC/conJ')
        reps = oracle_reps(T4, Ft, rung)
        for tag, j, s in todo:
            t0 = time.perf_counter()
            img = ctx.readout_multi(light, dict(V[tag]['cam'], res=C.RES), C.RES, SPP, s, reps, b=64, group=5)
            rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32), **{f'hl|{n}': img[n].astype(np.float32) for n in reps}}
            tmp = d / f'stream_{tag}_{j}.tmp.npz'
            np.savez_compressed(tmp, meta=json.dumps({'tag': tag, 'seed': s, 'reps': list(reps), 'rung': rung, 'seconds': time.perf_counter() - t0}), **rec)
            os.replace(tmp, d / f'stream_{tag}_{j}.npz')
            print('STREAMC', tag, j, round(time.perf_counter() - t0, 1), flush=True)
        del ctx, reps, Ft
        import gc; gc.collect(); T.dr.flush_malloc_cache()             # execution fix: release Dr.Jit memory between geometries (VRAM)


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    fn = {'refs': refs, 'dense': dense, 'con': con, 'probes': probes, 'streams': streams}[cmd]
    fn(Path(root), rest or None) if cmd in ('refs', 'con', 'streams') else fn(Path(root))
    sys.stdout.flush(); os._exit(0)
