"""WL121 cost measurements (run alone on the GPU; wall times are unoptimised PyTorch, synchronised, median of 5 repeats).

Per object, at the fixture light with the practical source:
  construction   trace + fit seconds and samples of each input level (from the object job's meta file; not re-measured here)
  persistent     G: sparse COO bytes at the construction budget (12 B / entry) and dense bytes; C: RelTable.nbytes (parent relation 38 B, per mixture component 24 B);
                 G_fit: dense float32 bytes
  per source     acquisition: NEE rays traced (identical for G and C); state: G = binned s (4 B / cell) + room table at its level
                 (4 B / cell); C = practical ray list (cell id + dz + phi + S diag: 4 + 16 + 4 + 8 = 32 B / ray) and its footprint list
                 (face + mean + cov + flux: 1 + 8 + 12 + 4 = 25 B / footprint); apply time (G: bin + matvec + paint-free cell
                 vector; C: footprint generation)
  query          time per 2^20 point queries: G = cell lookup in the room table; C = exact mixture evaluation by brute force over
                 the footprints on the query's face with a 4-sigma box prefilter (also: mean number of footprints inside the box per
                 query = the work of an ideal spatial index)
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import geom121 as G
import layout121 as LY
import rep121 as R
import eval121 as E
import jobs121 as J
from geom121 import DT, DEV


def sync():
    if DEV.type == 'cuda':
        torch.cuda.synchronize()


def timed(fn, rep=5):
    ts = []
    for _ in range(rep):
        sync(); t0 = time.time(); out = fn(); sync(); ts.append(time.time() - t0)
    return float(np.median(ts)), out


def mixture_eval(face, mean, cov, flux, qf, qu, qv, chunk_q=4096, chunk_f=1 << 15):
    """Exact Gaussian-mixture irradiance at points (flux density, W / m^2). Returns (values, mean box hits per query)."""
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] * cov[:, 1, 0]          # analytic 2x2 (batched cuSOLVER / cuBLAS limits)
    inv = torch.stack([torch.stack([cov[:, 1, 1], -cov[:, 0, 1]], 1), torch.stack([-cov[:, 1, 0], cov[:, 0, 0]], 1)], 1) / det[:, None, None]
    norm = flux / (2 * math.pi * torch.sqrt(det))
    sd = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2))
    out = torch.zeros(qu.shape[0], dtype=DT, device=DEV); hits = 0
    for f in range(5):
        mf = face == f; mq = qf == f
        if not mf.any() or not mq.any():
            continue
        M, I, N, S = mean[mf], inv[mf], norm[mf], sd[mf]
        qi = torch.nonzero(mq, as_tuple=True)[0]
        for s in range(0, qi.shape[0], chunk_q):
            q = qi[s:s + chunk_q]
            x = torch.stack([qu[q], qv[q]], 1)
            acc = torch.zeros(q.shape[0], dtype=DT, device=DEV)
            for t in range(0, M.shape[0], chunk_f):
                d = x[:, None, :] - M[None, t:t + chunk_f]
                box = (d.abs() <= 4 * S[None, t:t + chunk_f]).all(-1)
                hits += int(box.sum())
                e = torch.einsum('qfi,fij,qfj->qf', d, I[t:t + chunk_f], d)
                acc += (torch.where(box, torch.exp(-0.5 * e), torch.zeros_like(e)) * N[None, t:t + chunk_f]).sum(1)
            out[q] = acc
    return out, hits / max(qu.shape[0], 1)


def main(out, objs=('S', 'LZ', 'O'), scale=1.0):
    b = J.scaled(scale)
    res = {}
    light = G.C.FIX_LIGHT
    for obj in objs:
        body = E.body_of(obj); shape, c, kind, levels, prim = E.OBJECTS[obj]
        layE = LY.ObjectLayout(shape, c, levels[0]); lay = LY.ObjectLayout(shape, c, prim)
        con = R.construct(body, lay, b['M'][prim], E.seed121('bench', obj, 0), levels=(1, 8))
        rt = R.RelTable(con['C'][R.KMIX], lay.NCELL)
        conE = R.construct(body, layE, b['M'][levels[0]], E.seed121('bench', obj, 1), levels=(1, 8))
        src = R.source_practical(layE, light, E.seed121('bench', obj, 2))
        r = {'nee_rays': src['nray'], 'rays_nonzero': int(src['phi'].numel())}
        t_src, _ = timed(lambda: R.source_practical(layE, light, E.seed121('bench', obj, 2)))
        r['t_source_acquisition'] = t_src
        for nm, L_, cc in (('G_' + levels[0], layE, conE), ('G_' + prim, lay, con)):
            for lev in (1, 8):
                op = cc['G'][lev]
                t_app, cells = timed(lambda: torch.zeros(R.n_room_cells(lev), dtype=DT, device=DEV).index_add_(
                    0, op[1], op[2] * R.bin_source(L_, src)[op[0]]))
                r[f'{nm}_{lev}'] = {'t_apply': t_app, 'state_bytes': 4 * L_.NCELL + 4 * R.n_room_cells(lev),
                                    'persistent_bytes': R.g_bytes(op)}
        t_fp, fp = timed(lambda: R.footprints_C(rt, lay, src))
        r['C_' + prim] = {'t_apply': t_fp, 'n_footprints': int(fp[0].numel()), 'ray_state_bytes': 32 * int(src['phi'].numel()),
                          'footprint_state_bytes': 25 * int(fp[0].numel()), 'persistent_bytes': rt.nbytes()}
        # queries: 2^16 uniform points on every face (area-uniform over the room), time scaled to 2^20
        g = R.gen(E.seed121('bench', obj, 3))
        nq = 1 << 16
        area = torch.as_tensor([su * sv for su, sv in G.FACE_SIZE], dtype=DT, device=DEV)
        qf = LY.LY_choice(area, nq, g)
        su = torch.as_tensor([s[0] for s in G.FACE_SIZE], dtype=DT, device=DEV)[qf]
        sv = torch.as_tensor([s[1] for s in G.FACE_SIZE], dtype=DT, device=DEV)[qf]
        qu = torch.rand(nq, generator=g, dtype=DT, device=DEV) * su; qv = torch.rand(nq, generator=g, dtype=DT, device=DEV) * sv
        table = torch.rand(R.n_room_cells(8), dtype=DT, device=DEV)
        t_g, _ = timed(lambda: table[R.room_cell(qf, qu, qv, 8)])
        r['query_G_per_2e20'] = t_g * 16
        t_c, (vals, hits) = timed(lambda: mixture_eval(*fp, qf, qu, qv), rep=1)
        r['query_C_per_2e20'] = t_c * 16; r['query_C_box_hits_per_query'] = hits
        if kind == 'diel':
            t_o, fo = timed(lambda: R.footprints_O(body, layE, src), rep=3)
            r['O_apply'] = {'t_apply': t_o, 'n_footprints': int(fo[0].numel())}
        res[obj] = r
        print(obj, json.dumps(r), flush=True)
        del con, conE, rt
        torch.cuda.empty_cache() if DEV.type == 'cuda' else None
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'bench.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[1:] if '=' in a)
    main(kw['out'], scale=float(kw.get('scale', 1.0)))
