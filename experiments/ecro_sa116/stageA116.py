"""WL116 Stage A - joint spatial-angular physical adequacy (SELECTION configurations only).

  python stageA116.py con     ROOT [KEY ...]   joint U construction J on the CAR-16 support of every unique SELECTION geometry:
                                               16 x 16 cells x 64 bins x 8 x 8 sub-bins, n = 64 per slot (nested: every coarser
                                               spatial / angular level is an exact sum-pooling of the same samples)
  python stageA116.py capture ROOT [TAG ...]   camera-conditioned diagnostic capture (16 x 16 x 64 bins x 4 x 4 sub-bins on the support)
                                               at the 8 WL115 capture views (diagnostic upper bound only)
  python stageA116.py streams ROOT [TAG ...]   readout-only streams (WL114 reference seeds, paired with the WL114 full-depth references) of
                                               the arms below for every SELECTION view
Arms (dense 4 x 4 base PC4 = the WL115 Stage A nested 8 x 8 construction pooled, unchanged elsewhere):
  PC4            dense 4 x 4 oracle (A)
  CAR            WL115 CAR-16 blend (1 - w) T4 + w T16, T16 = J pooled to Ka = 1 (B)
  J4_1/4/8       support patches at 4 x 4 cells with Ka = 1 / 4 / 8 sub-bins (angular only; C)
  J16_1/4/8      support patches at 16 x 16 cells with Ka = 1 / 4 / 8 (joint; D; J16_1 = spatial only)
  CARA4 / CARA8  CAR blend with the Ka sub-bins (deployable-form joint)
  capture views: Q16_1 / Q16_4 (camera-conditioned 16 x 16, Ka = 1 / 4; E) and J16_8h0 / J16_8h1 (parity half tables: estimator noise)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common116 as C  # noqa: E402
import tracer116 as T6  # noqa: E402
import stageA115 as SA5  # noqa: E402
import candidate115 as CA  # noqa: E402

T, PT, dr = T6.T, T6.PT, T6.dr
N, NB = 1270, T6.NB
SPP = C.dv(4096, 64)


def geoms():
    return SA5.geoms()


def views():
    return SA5.views()


def jdir(root, dg, sub='stageA/conJ'):
    return root / sub / dg


def save_j(d, W, Sm, meta):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'W.npy', W); np.save(d / 'S.npy', Sm)
    C.jd(meta, d / 'meta.json')
    (d / 'DONE').write_text('DONE')


def load_j(d, mmap=True):
    m = 'r' if mmap else None
    return np.load(d / 'W.npy', mmap_mode=m), np.load(d / 'S.npy', mmap_mode=m), json.loads((d / 'meta.json').read_text())


def construct_geometry(ctx, light, seed, d, extra_meta):
    w4, pids, m = CA.support(ctx)
    t0 = time.perf_counter()
    W, Sm, diag = ctx.construct_j(light, C.N_J, seed, C.K_FINE, C.KA_FINE, pids, C.CHUNK, b=C.CON_B)
    meta = dict(extra_meta, seed=seed, n=C.N_J, K=C.K_FINE, Ka=C.KA_FINE, pids=pids.tolist(), support_cells=int((w4 > 0).sum()),
                support_patches=int(len(pids)), diag=diag, seconds=time.perf_counter() - t0)
    d.mkdir(parents=True, exist_ok=True); np.save(d / 'w4.npy', w4); np.save(d / 'm.npy', m)
    save_j(d, W, Sm, meta)
    return meta


def con(root, only=None):
    for i, (key, dg, g, l) in enumerate(geoms()):
        if only and key not in only:
            continue
        d = jdir(root, dg)
        if (d / 'DONE').exists():
            continue
        ctx = T6.Ctx116(g, 'C')
        meta = construct_geometry(ctx, PT.Lights(l), C.SEED_J_SEL + 100 * i + C.SO, d, {'key': key, 'digest': dg, 'light': l})
        print('CONJ', key, meta['support_patches'], meta['support_cells'], round(meta['seconds'], 1), 'mismatch',
              meta['diag']['mismatch'] / max(meta['diag']['counted'], 1), flush=True)
        del ctx


def capture(root, only=None):
    d = root / 'stageA' / 'capture'; d.mkdir(parents=True, exist_ok=True)
    V = views()
    for vi, tag in enumerate(C.CAPTURE_VIEWS):
        if only and tag not in only:
            continue
        p = d / f'capj_{tag}.npz'
        if p.exists():
            continue
        key, dg, g, l, cam, _ = V[tag]
        ctx = T6.Ctx116(g, 'C')
        pids = np.asarray(json.loads((jdir(root, dg) / 'meta.json').read_text())['pids'], np.int64)
        t0 = time.perf_counter()
        img, cells = ctx.capture_j(PT.Lights(l), dict(cam, res=C.RES), C.RES, SPP, C.SEED_CAP + 10 * vi + C.SO, pids, 16, 4, b=16)
        tmp = p.with_name(p.stem + '.tmp.npz')
        np.savez(tmp, meta=json.dumps({'tag': tag, 'seed': C.SEED_CAP + 10 * vi + C.SO, 'spp': SPP, 'seconds': time.perf_counter() - t0}),
                 pids=pids, **{f'img_{k}': v.astype(np.float32) for k, v in img.items()}, **{k: v.astype(np.float32) for k, v in cells.items()})
        os.replace(tmp, p)
        print('CAPJ', tag, round(time.perf_counter() - t0, 1), flush=True)
        del ctx


# ---------------------------------------------------------------------------------------------------- representations
def dense_T4(dg):
    z = SA5.load_c8(C.WL115_ROOT, dg)
    w, L = SA5.sums(z)
    return T.table_from_sums(T.pool(w, 8, 4), T.pool(L, 8, 4), 4)


def fine_tables(root, dg, parity=None, sub='stageA/conJ'):
    """Nested U tables from J: {'w4': [N,16], 'pids', 'J{K}_{Ka}': [P, K^2, NB, Ka^2, 3]} for K in (4, 16), Ka in (1, 4, 8)."""
    d = jdir(root, dg, sub)
    W, Sm, meta = load_j(d)
    w, L = T6.jsums(np.asarray(W), np.asarray(Sm), parity)
    out = {'w4': np.load(d / 'w4.npy'), 'pids': np.asarray(meta['pids'], np.int64)}
    w4_, L4_ = T6.pool_sp(w, 16, 4), T6.pool_sp(L, 16, 4)
    for Ka in (1, 4, 8):
        out[f'J16_{Ka}'] = T6.tables_ka(w, L, 16, Ka, 8)
        out[f'J4_{Ka}'] = T6.tables_ka(w4_, L4_, 4, Ka, 8)
    return out


def arms_common(T4, Ft):
    pids, w4 = Ft['pids'], Ft['w4']
    reps = {'PC4': T.pc_uniform(T4, 4)}
    for Ka in (1, 4, 8):
        reps[f'J4_{Ka}'] = T6.pca_rep(T4, Ft[f'J4_{Ka}'], 4, Ka, pids)
        reps[f'J16_{Ka}'] = T6.pca_rep(T4, Ft[f'J16_{Ka}'], 16, Ka, pids)
    reps['CAR'] = T6.pca_rep(T4, T6.blend_fine(T4[pids], Ft['J16_1'], w4[pids]), 16, 1, pids)
    for Ka in (4, 8):
        reps[f'CARA{Ka}'] = T6.pca_rep(T4, T6.blend_fine(T4[pids], Ft[f'J16_{Ka}'], w4[pids]), 16, Ka, pids)
    return reps


def query_fine(cap, U16_4, U16_1):
    """Camera-conditioned (16 x 16, Ka) tables on the support; a slot without a query takes the U value."""
    n = cap['n'].astype(np.float64); t = np.stack([cap[f't{c}'] for c in range(3)], -1).astype(np.float64)
    h = np.stack([cap[f'h{c}'] for c in range(3)], -1).astype(np.float64)
    q = lambda nn, tt, hh, Ufb: np.where((nn > 0)[..., None] & (tt > 0), hh / np.maximum(tt, 1e-30), Ufb).astype(np.float32)
    Q4 = q(n, t, h, U16_4)
    Q1 = q(n.sum(3, keepdims=True), t.sum(3, keepdims=True), h.sum(3, keepdims=True), U16_1)
    return Q1, Q4


def streams(root, only=None):
    d = root / 'stageA' / 'streams'; d.mkdir(parents=True, exist_ok=True)
    V = views()
    bykey = {}
    for tag, v in V.items():
        if only and not any(tag.startswith(o) for o in only):
            continue
        bykey.setdefault(v[0], []).append(tag)
    for key, tags in bykey.items():
        g, l, dg = V[tags[0]][2], V[tags[0]][3], V[tags[0]][1]
        todo = [(tag, j, s) for tag in tags for j, s in enumerate(V[tag][5]) if not (d / f'stream_{tag}_{j}.npz').exists()]
        if not todo:
            continue
        ctx = T6.Ctx116(g, 'C'); light = PT.Lights(l)
        T4 = dense_T4(dg); Ft = fine_tables(root, dg)
        common = arms_common(T4, Ft)
        cap_reps = {}
        if any(tag in C.CAPTURE_VIEWS for tag, _, _ in todo):
            for p_ in (0, 1):
                Fh = fine_tables(root, dg, parity=p_)
                cap_reps[f'J16_8h{p_}'] = T6.pca_rep(T4, Fh['J16_8'], 16, 8, Ft['pids'])
                del Fh
        for tag, j, s in todo:
            _, _, _, _, cam, _ = V[tag]
            t0 = time.perf_counter()
            img = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, common, b=64, group=4)
            rec = {'ro_e1': img['e1'].astype(np.float32), 'ro_e2': img['e2'].astype(np.float32)}
            rec.update({f'hl|{nm}': img[nm].astype(np.float32) for nm in common})
            if tag in C.CAPTURE_VIEWS:
                with np.load(root / 'stageA' / 'capture' / f'capj_{tag}.npz') as zc:
                    cap = {k: zc[k] for k in zc.files}
                assert np.array_equal(cap['pids'], Ft['pids'])
                Q1, Q4 = query_fine(cap, Ft['J16_4'], Ft['J16_1'])
                reps2 = dict(cap_reps, Q16_1=T6.pca_rep(T4, Q1, 16, 1, Ft['pids']), Q16_4=T6.pca_rep(T4, Q4, 16, 4, Ft['pids']))
                img2 = ctx.readout_multi(light, dict(cam, res=C.RES), C.RES, SPP, s, reps2, b=64, group=4)
                assert np.abs(img2['e1'] - img['e1']).max() <= 1e-4 * max(np.abs(img['e1']).max(), 1e-9) + 1e-6, 'LOW pairing across readout passes'
                rec.update({f'hl|{nm}': img2[nm].astype(np.float32) for nm in reps2})
                del reps2
            tmp = d / f'stream_{tag}_{j}.tmp.npz'
            np.savez_compressed(tmp, meta=json.dumps({'tag': tag, 'seed': s, 'spp': SPP, 'reps': [k[3:] for k in rec if k.startswith('hl|')],
                                                      'seconds': time.perf_counter() - t0}), **rec)
            os.replace(tmp, d / f'stream_{tag}_{j}.npz')
            print('STREAMA', tag, j, round(time.perf_counter() - t0, 1), flush=True)
        del ctx, common, cap_reps, Ft
        import gc; gc.collect(); T.dr.flush_malloc_cache()             # execution fix: release Dr.Jit memory between geometries (VRAM)


if __name__ == '__main__':
    cmd, root, *rest = sys.argv[1:]
    {'con': con, 'capture': capture, 'streams': streams}[cmd](Path(root), rest or None)
    sys.stdout.flush(); os._exit(0)
