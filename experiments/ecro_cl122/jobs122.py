"""WL122 Stage A object job (atomic per-light outputs; a job skips lights whose file exists).
  python jobs122.py object <obj> <split> <out dir> [scale]
Per light (held-out / fixture): the WL121 reference halves and query points are read from the WL121 run (LabServer69 evidence,
copied unchanged; the reference is the WL121 physical estimator); development lights compute their own reference. Both source
regimes are generated here (WL121 seeds) and every arm consumes the SAME rays: the grid family G (input levels E / S / F, room levels
1-8; WL121 construct) and the candidate ladder C (op122, input level E / E1). WL121's relation arm R (C_<lv>_<s>) is copied from the
WL121 files for the descriptive comparison (its rays were generated on LabServer69: identical for the sphere's practical source,
not bitwise for the lens and the dense source)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import op122 as P
import eval121 as E, layout121 as LY, rep121 as R, geom121 as G
from geom121 import DEV, DT

HERE = Path(__file__).resolve().parent
WL121_RUN = Path(os.environ.get('WL121_OBJ', HERE.parent.parent / 'results' / 'rc121' / 'primary' / 'run_obj'))
BUD = {'NREF_DEV': 1 << 24, 'NOR': 1 << 20,
       'M': {'E': 8192, 'S': 1024, 'F': 256, 'E1': 65536, 'S1': 8192},
       'G_LEVELS': {'E': (1, 2, 4, 8), 'S': (1, 4, 8), 'F': (1, 4, 8), 'E1': (1, 2, 4, 8), 'S1': (1, 4, 8)}}
LADDER = [(1, 1, 2), (1, 1, 4), (2, 2, 2), (2, 2, 4)]       # (input degree, output degree, room level); frozen in the protocol


def cname(k):
    return f'C{k[0]}{k[1]}_{k[2]}'


def atomic_savez(path, **kw):
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


def scaled(scale):
    b = json.loads(json.dumps(BUD))
    if scale != 1:
        b['NOR'] = max(1 << 14, int(b['NOR'] * scale)); b['NREF_DEV'] = max(1 << 18, int(b['NREF_DEV'] * scale))
        b['M'] = {k: max(16, int(v * scale)) for k, v in b['M'].items()}
    b['G_LEVELS'] = {k: tuple(v) for k, v in b['G_LEVELS'].items()}
    return b


def chunk_for(Mc, lev=8):
    return max(1, min((1 << 19) // Mc, (1 << 24) // R.n_room_cells(lev)))


def object_job(obj, split, out, scale=1.0, nlights=None):
    b = scaled(scale)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f'log_{obj}_{split}.txt', 'a')

    def log(s):
        line = f'[{time.strftime("%H:%M:%S")}] {s}'; print(line, flush=True); logf.write(line + '\n'); logf.flush()
    body = E.body_of(obj)
    shape, c, kind, levels, prim = E.OBJECTS[obj]
    lays = {lv: LY.ObjectLayout(shape, c, lv) for lv in levels}
    lvE = levels[0]; layE = lays[lvE]
    Ls = E.lights(split)[:nlights] if nlights else E.lights(split)
    todo = [li for li in range(len(Ls)) if not (out / f'{obj}_{split}_{li:03d}.npz').exists()]
    if not todo:
        log(f'{obj} {split}: all light files exist'); logf.close(); return
    cams = E.cameras()
    renders = split == 'fixture'
    CTX = {}
    # ---- phase 1: per light: queries, reads, reference, sources
    for li in todo:
        light = Ls[li]
        t0 = time.time()
        res = {}
        Q = {roi: E.queries(obj, roi, light, E.NQ, E.seed121('query', f'{obj}/{split}/{roi}', li)) for roi in E.ROIS[obj]
             if E.roi_applies(obj, roi, light)}
        reads = {}
        if obj in E.READS:
            vn, rres = E.READS[obj]
            reads = {vn: R.through_reads(body, E.read_camera(obj, light), rres)}
        rviews = {}
        if renders:
            for vname in E.RENDERS[obj]:
                rviews[vname] = R.through_reads(body, cams[vname], E.RENDER_RES)
                res[f'cls/{vname}'] = rviews[vname]['cls'].reshape(E.RENDER_RES, E.RENDER_RES).cpu().numpy().astype(np.int8)
        if split in ('heldout', 'fixture'):
            z = np.load(WL121_RUN / f'{obj}_{split}_{li:03d}.npz')
            for roi, (f, u, v) in Q.items():
                q = torch.stack([f.to(DT), u, v], 1).cpu().numpy().astype(np.float32)
                if not np.array_equal(q, z[f'q/{roi}']):
                    raise RuntimeError(f'query mismatch {obj} {split} {li} {roi}')
            for k in z.files:
                if k.startswith(('REF/', 'q/', 'Gstar_')) or k == 'ref_flux' or (k.startswith('img/') and k.endswith('/REF')):
                    res[k] = z[k]
                elif k.startswith('C_') or (k.startswith('img/') and '/C_' in k):
                    res[k.replace('C_', 'R_', 1)] = z[k]                # WL121 relation arm (K = 4) -> R_<lv>_<s>
            for vname, rd in reads.items():
                n_loc = int((rd['cls'] == 0).sum())
                if n_loc != z[f'REF/read_{vname}/A'].shape[0]:
                    raise RuntimeError(f'read pixel mismatch {obj} {li} {vname}: {n_loc} vs {z[f"REF/read_{vname}/A"].shape[0]}')
        else:
            for roi, (f, u, v) in Q.items():
                res[f'q/{roi}'] = torch.stack([f.to(DT), u, v], 1).cpu().numpy().astype(np.float32)
            hA = R.ref_hist(body, layE, light, b['NREF_DEV'], E.seed121('ref', f'{obj}/{split}', 2 * li))
            hB = R.ref_hist(body, layE, light, b['NREF_DEV'], E.seed121('ref', f'{obj}/{split}', 2 * li + 1))
            res['ref_flux'] = np.array([float(hA.sum()), float(hB.sum())])
            fa, fb = R.field(hA), R.field(hB)
            for roi, (f, u, v) in Q.items():
                res[f'REF/{roi}/A'] = R.lookup(fa, f, u, v).cpu().numpy(); res[f'REF/{roi}/B'] = R.lookup(fb, f, u, v).cpu().numpy()
            for vname, rd in reads.items():
                m = rd['cls'] == 0
                res[f'REF/read_{vname}/A'] = R.read_image(fa, rd)[m].cpu().numpy(); res[f'REF/read_{vname}/B'] = R.read_image(fb, rd)[m].cpu().numpy()
            del hA, hB, fa, fb
        srcP = R.source_practical(layE, light, E.seed121('src', f'{obj}/{split}', li))
        srcD = R.source_dense(layE, light, b['NOR'], E.seed121('dense', f'{obj}/{split}', li))
        res['src_rays'] = np.array([srcP['nray'], int(srcP['phi'].numel()), srcD['nray'], int(srcD['phi'].numel())])
        res['src_flux'] = np.array([float(srcP['phi'].sum()), float(srcD['phi'].sum())])
        CTX[li] = {'res': res, 'Q': Q, 'reads': reads, 'rviews': rviews,
                   'src': {'p': {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in srcP.items()},
                           'd': {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in srcD.items()}}}
        log(f'{obj} {split} light {li} phase 1 {time.time() - t0:.1f} s')

    def record(ctx, name, rep, h, render=False):
        res = ctx['res']
        f = R.field(h)
        for roi, (fq, u, v) in ctx['Q'].items():
            res[f'{name}/{roi}/{rep}'] = R.lookup(f, fq, u, v).cpu().numpy()
        for vname, rd in ctx['reads'].items():
            m = rd['cls'] == 0
            res[f'{name}/read_{vname}/{rep}'] = R.read_image(f, rd)[m].cpu().numpy()
        if render:
            for vname, rd in ctx['rviews'].items():
                key = f'img/{vname}/{name}'
                img = R.read_image(f, rd).reshape(E.RENDER_RES, E.RENDER_RES).cpu().numpy().astype(np.float32)
                res[key] = img if rep == 'A' else 0.5 * (res[key] + img)
        ns = P.neg_stats(h)
        res[f'neg/{name}/{rep}'] = np.array([ns['neg_flux'], ns['abs_flux'], ns['sum_flux']])
    # ---- phase 2: candidate ladder (+ the d = 0 grid at input level E), then the refinement grid at S / F
    meta = {}
    cfgs = [(0, 0, lev) for lev in b['G_LEVELS'][lvE]] + LADDER
    for rep in 'AB':
        torch.cuda.reset_peak_memory_stats()
        ops, m = P.construct(body, layE, b['M'][lvE], E.seed121('cons', f'{obj}/{lvE}/{rep}', 0), cfgs, cell_chunk=chunk_for(b['M'][lvE]))
        m['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        m['bytes'] = {cname(k) if k[0] > 0 else f'G_{lvE}_{k[2]}': op.nbytes() for k, op in ops.items()}
        m['nnz'] = {cname(k) if k[0] > 0 else f'G_{lvE}_{k[2]}': op.nnz() for k, op in ops.items()}
        meta[f'{lvE}/{rep}'] = m
        log(f'{obj} construct {lvE}/{rep}: {json.dumps(m)}')
        for k in list(ops):
            opd = ops.pop(k).to(DEV)                                            # one configuration on the GPU at a time
            nm0 = f'G_{lvE}_{k[2]}' if k[0] == 0 else cname(k)
            for li in todo:
                ctx = CTX[li]
                for sn in 'pd':
                    src = {kk: (v.to(DEV) if torch.is_tensor(v) else v) for kk, v in ctx['src'][sn].items()}
                    torch.cuda.synchronize(); t0 = time.time()
                    cc = P.encode(layE, src, opd.din)
                    torch.cuda.synchronize(); t1 = time.time()
                    bb = P.apply(opd, cc)
                    torch.cuda.synchronize(); t2 = time.time()
                    h = P.paint(bb, opd.lev, opd.dout)
                    torch.cuda.synchronize(); t3 = time.time()
                    nm = nm0 + f'_{sn}'
                    record(ctx, nm, rep, h, renders and sn == 'p' and (k[0] > 0 or k[2] in (1, 8)))
                    torch.cuda.synchronize(); t4 = time.time()
                    for roi, (fq, u, v) in ctx['Q'].items():                 # continuous disk readout of the coefficient field
                        ctx['res'][f'cr_{nm}/{roi}/{rep}'] = P.disk_readout(bb, opd.lev, opd.dout, fq, u, v).cpu().numpy()
                    torch.cuda.synchronize()
                    ctx['res'][f'time/{nm}/{rep}'] = np.array([t1 - t0, t2 - t1, t3 - t2, time.time() - t4])
                    del src, cc, bb, h
            del opd
            torch.cuda.empty_cache()
        del ops
        torch.cuda.empty_cache()
    for lv in levels[1:]:                                                     # refinement grid: d = 0 at finer input levels
        lay = lays[lv]
        for rep in 'AB':
            torch.cuda.reset_peak_memory_stats()
            ops, m = P.construct(body, lay, b['M'][lv], E.seed121('cons', f'{obj}/{lv}/{rep}', 0), [(0, 0, lev) for lev in b['G_LEVELS'][lv]],
                                 cell_chunk=chunk_for(b['M'][lv]))
            m['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
            m['bytes'] = {f'G_{lv}_{k[2]}': op.nbytes() for k, op in ops.items()}
            m['nnz'] = {f'G_{lv}_{k[2]}': op.nnz() for k, op in ops.items()}
            meta[f'{lv}/{rep}'] = m
            log(f'{obj} construct {lv}/{rep}: {json.dumps(m)}')
            for k in list(ops):
                opd = ops.pop(k).to(DEV)
                for li in todo:
                    ctx = CTX[li]
                    for sn in 'pd':
                        src = {kk: (v.to(DEV) if torch.is_tensor(v) else v) for kk, v in ctx['src'][sn].items()}
                        h = P.paint(P.apply(opd, P.encode(lay, src, 0)), opd.lev, 0)
                        record(ctx, f'G_{lv}_{k[2]}_{sn}', rep, h, renders and sn == 'p' and k[2] == 8)
                        del src, h
                del opd
                torch.cuda.empty_cache()
    (out / f'meta_{obj}_{split}.json').write_text(json.dumps({'construct': meta, 'budget': b, 'ladder': LADDER}, indent=1, default=str))
    for li in todo:
        atomic_savez(out / f'{obj}_{split}_{li:03d}.npz', **CTX[li]['res'])
    log(f'{obj} {split}: wrote {len(todo)} light files')
    logf.close()


if __name__ == '__main__':
    if sys.argv[1] == 'object':
        object_job(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 1.0,
                   int(sys.argv[6]) if len(sys.argv) > 6 else None)
