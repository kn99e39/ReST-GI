"""WL121 jobs (atomic outputs; an object job skips lights whose file exists).

  objectjob <obj> <split>   per light: reference halves, every arm's 1 cm disk field read at the ROI queries and through the camera
                            reads (fixture light: matched-exposure renders); constructions A / B one input level at a time.
  fitjob <obj>              G_fit: ridge map from the ECRO-binned dense source s_E (dictionary lights) to the level-8 room-cell flux.
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import geom121 as G
import layout121 as LY
import rep121 as R
import eval121 as E
from geom121 import DT, DEV

# budgets (protocol constants)
BUD = {
    'NREF': 1 << 26,          # reference rays per half per light
    'NOR': 1 << 20,           # dense constructible source rays (arm suffix _d)
    'M': {'E': 8192, 'S': 1024, 'F': 256, 'E1': 65536, 'S1': 8192},   # cell-uniform samples per input cell per construction
    'NFP_P': 64, 'NFP_O': 8,  # footprint samples per (ray, relation): practical / dense source
    'G_LEVELS': {'E': (1, 2, 4, 8), 'S': (1, 4, 8), 'F': (1, 4, 8), 'E1': (1, 2, 4, 8), 'S1': (1, 4, 8)},
    'NDICT': 1536, 'NREF_DICT': 1 << 23, 'NOR_DICT': 1 << 20,
}


def scaled(scale):
    b = json.loads(json.dumps(BUD))
    if scale != 1:
        b['NREF'] = max(1 << 16, int(b['NREF'] * scale)); b['NOR'] = max(1 << 14, int(b['NOR'] * scale))
        b['M'] = {k: max(16, int(v * scale)) for k, v in b['M'].items()}
        b['NDICT'] = max(64, int(b['NDICT'] * scale)); b['NREF_DICT'] = max(1 << 16, int(b['NREF_DICT'] * scale))
    b['G_LEVELS'] = {k: tuple(v) for k, v in b['G_LEVELS'].items()}
    return b


def atomic_savez(path, **kw):
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def compact(op):
    r, c, v = op
    return (r.to(torch.int32), c.to(torch.int32), v.to(torch.float32))


def apply_G32(op, phi, lev):
    r, c, v = op
    flux = torch.zeros(R.n_room_cells(lev), dtype=DT, device=DEV).index_add_(0, c.long(), v.to(DT) * phi[r.long()])
    return R.paint_cells(flux, lev)


def build_level(obj, lv, lay, b, log):
    """Constructions A and B of one input level (only one level is resident at a time: GPU memory)."""
    body = E.body_of(obj)
    cons = {}; meta = {}
    for rep in 'AB':
        t0 = time.time()
        con = R.construct(body, lay, b['M'][lv], E.seed121('cons', f'{obj}/{lv}/{rep}', 0), levels=b['G_LEVELS'][lv])
        torch.cuda.synchronize() if DEV.type == 'cuda' else None
        gops = {lev: compact(op) for lev, op in con['G'].items()}
        rts = {K: R.RelTable(con['C'][K], lay.NCELL) for K in con['C']}
        rt = rts[R.KMIX]
        cons[rep] = (gops, rts)
        meta[f'{lv}/{rep}'] = {'secs': time.time() - t0, 'nsamp': con['nsamp'], 'nrel': rt.n, 'rel_bytes': rt.nbytes(),
                               'nrel_K1': rts[1].n, 'rel_bytes_K1': rts[1].nbytes(),
                               'g_nnz': {str(k): int(v[0].numel()) for k, v in gops.items()},
                               'g_bytes': {str(k): int(v[0].numel()) * 12 for k, v in gops.items()},
                               'g_dense_bytes': {str(k): 4 * R.n_room_cells(k) * lay.NCELL for k in gops},
                               'rel_fit_full': float((rt.R['cnt'] >= R.N_FIT_MIN).float().mean())}
        log(f'{obj} construct {lv}/{rep}: {meta[f"{lv}/{rep}"]}')
        del con
    return cons, meta


def _to(src, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in src.items()}


def object_job(obj, split, out, scale=1.0, nlights=None):
    """Phase 1 (per light): queries, camera reads, sources (kept on the host), REF, G*, O, G_fit. Phase 2 (per input level, outer):
    constructions A / B of that level, then every light's G / C / C1 / Cb arms; the level is freed before the next. Phase 3: one
    atomic file per light. Seeds depend only on (object, split, arm, level, light), so the loop order does not change any value."""
    b = scaled(scale)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f'log_{obj}_{split}.txt', 'a')

    def log(s):
        line = f'[{time.strftime("%H:%M:%S")}] {s}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    body = E.body_of(obj)
    shape, c, kind, levels, prim = E.OBJECTS[obj]
    lays = {lv: LY.ObjectLayout(shape, c, lv) for lv in levels}
    layE = lays[levels[0]]
    Ls = E.lights(split)
    if nlights:
        Ls = Ls[:nlights]
    todo = [li for li in range(len(Ls)) if not (out / f'{obj}_{split}_{li:03d}.npz').exists()]
    if not todo:
        log(f'{obj} {split}: all {len(Ls)} light files exist'); logf.close(); return
    gfit = None
    fp = out.parent / 'fit' / f'gfit_{obj}.npz'
    if fp.exists():
        z = np.load(fp)
        gfit = torch.as_tensor(z['W'], device=DEV)            # [NCELL_E, n_room_cells(8)] float32
        log(f'G_fit loaded {tuple(gfit.shape)} lambda {float(z["lam"])}')
    cams = E.cameras()
    renders = split == 'fixture'
    CTX = {}

    def make_record(ctx):
        res, Q, reads, rviews = ctx['res'], ctx['Q'], ctx['reads'], ctx['rviews']

        def record(name, hA, hB, render=False):
            fa, fb = R.field(hA), R.field(hB)
            for roi, (f, u, v) in Q.items():
                res[f'{name}/{roi}/A'] = R.lookup(fa, f, u, v).cpu().numpy()
                res[f'{name}/{roi}/B'] = R.lookup(fb, f, u, v).cpu().numpy()
            for vname, rd in reads.items():
                m = rd['cls'] == 0
                res[f'{name}/read_{vname}/A'] = R.read_image(fa, rd)[m].cpu().numpy()
                res[f'{name}/read_{vname}/B'] = R.read_image(fb, rd)[m].cpu().numpy()
            if render:
                for vname, rd in rviews.items():
                    res[f'img/{vname}/{name}'] = (0.5 * (R.read_image(fa, rd) + R.read_image(fb, rd))).reshape(
                        E.RENDER_RES, E.RENDER_RES).cpu().numpy().astype(np.float32)
            del fa, fb
        return record

    # ---- phase 1: light-only work
    for li in todo:
        light = Ls[li]
        t0 = time.time()
        res = {}
        Q = {roi: E.queries(obj, roi, light, E.NQ, E.seed121('query', f'{obj}/{split}/{roi}', li)) for roi in E.ROIS[obj]
             if E.roi_applies(obj, roi, light)}        # Amendment 2
        for roi, (f, u, v) in Q.items():
            res[f'q/{roi}'] = torch.stack([f.to(DT), u, v], 1).cpu().numpy().astype(np.float32)
        reads = {}
        if obj in E.READS:
            vn, rres = E.READS[obj]
            reads = {vn: R.through_reads(body, E.read_camera(obj, light), rres)}
        rviews = {}
        if renders:
            for vname in E.RENDERS[obj]:
                rviews[vname] = R.through_reads(body, cams[vname], E.RENDER_RES)
                res[f'cls/{vname}'] = rviews[vname]['cls'].reshape(E.RENDER_RES, E.RENDER_RES).cpu().numpy().astype(np.int8)
        ctx = CTX[li] = {'res': res, 'Q': Q, 'reads': reads, 'rviews': rviews}
        record = make_record(ctx)
        hA = R.ref_hist(body, layE, light, b['NREF'], E.seed121('ref', f'{obj}/{split}', 2 * li))
        hB = R.ref_hist(body, layE, light, b['NREF'], E.seed121('ref', f'{obj}/{split}', 2 * li + 1))
        res['ref_flux'] = np.array([float(hA.sum()), float(hB.sum())])
        record('REF', hA, hB, renders)
        for lev in E.ROOM_LEVELS:
            record(f'Gstar_{lev}', R.cell_average(hA, lev), R.cell_average(hB, lev), renders and lev in (1, 8))
        del hA, hB
        srcP = R.source_practical(layE, light, E.seed121('src', f'{obj}/{split}', li))
        srcD = R.source_dense(layE, light, b['NOR'], E.seed121('dense', f'{obj}/{split}', li))
        res['src_rays'] = np.array([srcP['nray'], int(srcP['phi'].numel()), srcD['nray'], int(srcD['phi'].numel())])
        res['src_flux'] = np.array([float(srcP['phi'].sum()), float(srcD['phi'].sum())])
        if kind == 'diel':
            for sname, src in (('p', srcP), ('d', srcD)):
                fpt = R.footprints_O(body, layE, src)
                nfp = b['NFP_P'] if sname == 'p' else b['NFP_O']
                record(f'O_{sname}', R.splat(*fpt, nfp, E.seed121('splat', f'{obj}/{split}/O/{sname}', 2 * li)),
                       R.splat(*fpt, nfp, E.seed121('splat', f'{obj}/{split}/O/{sname}', 2 * li + 1)), renders and sname == 'p')
                del fpt
        if gfit is not None:
            for sname, src in (('p', srcP), ('d', srcD)):
                phi = R.bin_source(layE, src).float()
                flux = (phi[None] @ gfit)[0].to(DT)
                h = R.paint_cells(torch.clamp(flux, min=0.0), 8)
                record(f'Gfit_{sname}', h, h, renders and sname == 'p')
        ctx['src'] = {'p': _to(srcP, 'cpu'), 'd': _to(srcD, 'cpu')}
        ctx['secs'] = time.time() - t0
        del srcP, srcD
        log(f'{obj} {split} light {li} phase 1 done in {ctx["secs"]:.1f} s')
    del gfit
    # ---- phase 2: one input level at a time
    meta = {}
    for lv in levels:
        lay = lays[lv]
        cons, m = build_level(obj, lv, lay, b, log)
        meta.update(m)
        (out / f'meta_{obj}.json').write_text(json.dumps({'construct': meta, 'budget': {k: v for k, v in b.items()}}, indent=1, default=str))
        for li in todo:
            t0 = time.time()
            ctx = CTX[li]; record = make_record(ctx)
            for sname in ('p', 'd'):
                src = _to(ctx['src'][sname], DEV)
                phi = R.bin_source(lay, src)
                for lev in b['G_LEVELS'][lv]:
                    record(f'G_{lv}_{lev}_{sname}', apply_G32(cons['A'][0][lev], phi, lev), apply_G32(cons['B'][0][lev], phi, lev),
                           renders and sname == 'p' and lev in (1, 8))
                nfp = b['NFP_P'] if sname == 'p' else b['NFP_O']
                nfoot = {}
                for K, an in ((R.KMIX, 'C'), (1, 'C1')):
                    hs = []
                    for k, rep in enumerate('AB'):
                        fpt = R.footprints_C(cons[rep][1][K], lay, src)
                        nfoot[(K, rep)] = int(fpt[3].numel())
                        hs.append(R.splat(*fpt, nfp, E.seed121('splat', f'{obj}/{split}/{an}/{lv}/{sname}', 2 * li + k)))
                        del fpt
                    record(f'{an}_{lv}_{sname}', hs[0], hs[1], renders and sname == 'p' and K == R.KMIX)
                if sname == 'p':
                    # C_bin: one pseudo-ray per input cell; its splat gets the same total sample budget as C (nfp x C's footprints),
                    # otherwise its Monte-Carlo noise exceeds its error and the debiased metric is uninformative
                    hs = []
                    for k, rep in enumerate('AB'):
                        fpt = R.footprints_C(cons[rep][1][R.KMIX], lay, src, binned=True)
                        nfb = max(nfp, int(math.ceil(nfp * nfoot[(R.KMIX, rep)] / max(int(fpt[3].numel()), 1))))
                        hs.append(R.splat(*fpt, nfb, E.seed121('splat', f'{obj}/{split}/Cb/{lv}', 2 * li + k)))
                        del fpt
                    record(f'Cb_{lv}_p', hs[0], hs[1], renders)
                del hs, src
            ctx['secs'] += time.time() - t0
        del cons
        torch.cuda.empty_cache() if DEV.type == 'cuda' else None
        log(f'{obj} {split} level {lv} done for {len(todo)} lights')
    # ---- phase 3
    for li in todo:
        ctx = CTX[li]
        ctx['res']['secs'] = np.array([ctx['secs']])
        atomic_savez(out / f'{obj}_{split}_{li:03d}.npz', **ctx['res'])
    log(f'{obj} {split}: {len(todo)} light files written')
    logf.close()


# ------------------------------------------------------------------------------------------------ G_fit
def fit_job(obj, out, scale=1.0):
    """Ridge G_fit on dictionary lights: X = binned s_E (dense source, NOR_DICT rays), Y = reference level-8 cell flux
    (NREF_DICT rays). lambda from a fixed grid by validation on the last 256 dictionary lights, then refit on all."""
    b = scaled(scale)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fn = out / f'gfit_{obj}.npz'
    if fn.exists():
        return
    body = E.body_of(obj); shape, c, kind, levels, prim = E.OBJECTS[obj]
    layE = LY.ObjectLayout(shape, c, levels[0])
    Ls = E.lights('dict')[:b['NDICT']]
    dpath = out / f'gfit_data_{obj}.npz'
    if dpath.exists():
        z = np.load(dpath); X = torch.as_tensor(z['X'], device=DEV); Y = torch.as_tensor(z['Y'], device=DEV)
    else:
        X = torch.zeros((len(Ls), layE.NCELL), dtype=torch.float32, device=DEV)
        Y = torch.zeros((len(Ls), R.n_room_cells(8)), dtype=torch.float32, device=DEV)
        t0 = time.time()
        for i, light in enumerate(Ls):
            src = R.source_dense(layE, light, b['NOR_DICT'], E.seed121('dict', f'{obj}/src', i))
            X[i] = R.bin_source(layE, src).float()
            h = R.ref_hist(body, layE, light, b['NREF_DICT'], E.seed121('dict', f'{obj}/ref', i))
            Y[i] = cells_of_hist(h, 8).float()
            if i % 128 == 0:
                print(f'{obj} dict {i}/{len(Ls)} {time.time() - t0:.0f} s', flush=True)
        atomic_savez(dpath, X=X.cpu().numpy(), Y=Y.cpu().numpy())
    nv = max(16, len(Ls) // 6)
    Xt, Yt, Xv, Yv = X[:-nv].double(), Y[:-nv].double(), X[-nv:].double(), Y[-nv:].double()
    A = Xt.T @ Xt; Bm = Xt.T @ Yt
    sc = float(torch.trace(A)) / A.shape[0]
    errs = {}
    for lam in [10.0 ** k for k in range(-8, 2)]:
        W = torch.linalg.solve(A + lam * sc * torch.eye(A.shape[0], dtype=DT, device=DEV), Bm)
        errs[lam] = float(torch.linalg.norm(Xv @ W - Yv) / torch.linalg.norm(Yv))
    lam = min(errs, key=errs.get)
    # Amendment 1 (execution only): the final refit solves the same system in column chunks of the right-hand side (the
    # single 4608 x 36864 float64 solve ran out of GPU memory for LZ); identical mathematics, rounding-level differences only
    del Xt, Yt, Xv, Yv, Bm, W
    torch.cuda.empty_cache() if DEV.type == 'cuda' else None
    Xa = X.double()
    A = Xa.T @ Xa
    Areg = A + lam * sc * torch.eye(A.shape[0], dtype=DT, device=DEV)
    W = torch.empty((A.shape[0], Y.shape[1]), dtype=torch.float32, device='cpu')
    for c0 in range(0, Y.shape[1], 4096):
        W[:, c0:c0 + 4096] = torch.linalg.solve(Areg, Xa.T @ Y[:, c0:c0 + 4096].double()).float().cpu()
    atomic_savez(fn, W=W.numpy(), lam=lam, errs=json.dumps({str(k): v for k, v in errs.items()}), nfit=len(Ls))
    print(f'{obj} G_fit lambda {lam} val {errs}', flush=True)


def cells_of_hist(h, lev):
    cs = G.LEVELS[lev]; k = int(round(cs / G.HB))
    out = []
    for f in range(5):
        nu, nv = G.FACE_NB[f]
        out.append(h[G.FACE_OFF[f]:G.FACE_OFF[f] + nu * nv].reshape(nv // k, k, nu // k, k).sum((1, 3)).reshape(-1))
    return torch.cat(out)


if __name__ == '__main__':
    cmd = sys.argv[1]
    kw = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
    pos = [a for a in sys.argv[2:] if '=' not in a]
    if cmd == 'objectjob':
        object_job(pos[0], pos[1], kw['out'], float(kw.get('scale', 1)), int(kw['nlights']) if 'nlights' in kw else None)
    elif cmd == 'fitjob':
        fit_job(pos[0], kw['out'], float(kw.get('scale', 1)))
