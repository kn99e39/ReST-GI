"""WL122 development probe (development lights only: c2[96:128] and the fixture light; not evidence).
  python dev122.py <obj> <nlights> <scale> <out json> [configs]"""
import json, math, sys, time
import numpy as np
import torch
import op122 as P
import jobs122 as J
import eval121 as E, layout121 as LY, rep121 as R
from geom121 import DEV, DT


def main(obj, nl, scale, outp, cfgs=None):
    shape, c, kind, levels, prim = E.OBJECTS[obj]
    lvE = levels[0]
    layE = LY.ObjectLayout(shape, c, lvE)
    body = E.body_of(obj)
    Mc = {'E': 8192, 'E1': 65536, 'S': 1024, 'S1': 8192, 'F': 256}
    configs = cfgs or [(0, 0, 1), (0, 0, 2), (0, 0, 4), (0, 0, 8), (1, 1, 2), (1, 1, 4), (2, 2, 2), (2, 2, 4)]
    Ls = E.lights('dev')[:nl]
    res = {'configs': [list(x) for x in configs], 'cons': {}, 'eps': {}}
    lights = []
    for li, light in enumerate(Ls):
        Q = {roi: E.queries(obj, roi, light, E.NQ, E.seed121('query', f'{obj}/dev/{roi}', li)) for roi in E.ROIS[obj] if E.roi_applies(obj, roi, light)}
        nref = max(1 << 18, int((1 << 26) * scale))
        hA = R.ref_hist(body, layE, light, nref, E.seed121('ref', f'{obj}/dev', 2 * li))
        hB = R.ref_hist(body, layE, light, nref, E.seed121('ref', f'{obj}/dev', 2 * li + 1))
        fA, fB = R.field(hA), R.field(hB)
        ref = {roi: (R.lookup(fA, *q).cpu().numpy(), R.lookup(fB, *q).cpu().numpy()) for roi, q in Q.items()}
        srcs = {'p': R.source_practical(layE, light, E.seed121('src', f'{obj}/dev', li)),
                'd': R.source_dense(layE, light, 1 << 20, E.seed121('dense', f'{obj}/dev', li))}
        lights.append(dict(Q=Q, ref=ref, srcs=srcs))
    vals = {}
    for rep in 'AB':
        torch.cuda.reset_peak_memory_stats()
        mc = max(16, int(Mc[lvE] * scale))
        ops, meta = P.construct(body, layE, mc, E.seed121('cons', f'{obj}/{lvE}/{rep}', 0), configs, cell_chunk=J.chunk_for(mc))
        meta['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        meta['bytes'] = {str(k): v.nbytes() for k, v in ops.items()}
        res['cons'][rep] = meta
        print(rep, json.dumps(meta), flush=True)
        tim = {}
        for k in list(ops):
            op = ops.pop(k).to(DEV)
            for li, L in enumerate(lights):
                for sn, src in L['srcs'].items():
                    torch.cuda.synchronize(); t0 = time.time()
                    cc = P.encode(layE, src, op.din)
                    b = P.apply(op, cc)
                    h = P.paint(b, op.lev, op.dout)
                    torch.cuda.synchronize(); tim.setdefault(str(k), []).append(time.time() - t0)
                    f = R.field(h)
                    for roi, q in L['Q'].items():
                        vals.setdefault((str(k), sn, roi), {}).setdefault(li, {})[rep] = R.lookup(f, *q).cpu().numpy()
            res['cons'][rep].setdefault('gpu_peak_after_apply_gb', {})[str(k)] = torch.cuda.max_memory_allocated() / 1e9
            del op
            torch.cuda.empty_cache()
        res['cons'][rep]['apply_secs'] = {k: float(np.median(v)) for k, v in tim.items()}
        del ops
        torch.cuda.empty_cache()
    # refinement grid: G at finer input levels (WL121 construct, identical exact transport)
    for lv in levels[1:]:
        lay = LY.ObjectLayout(shape, c, lv)
        for rep in 'AB':
            mc = max(16, int(Mc[lv] * scale))
            torch.cuda.reset_peak_memory_stats()
            ops, meta = P.construct(body, lay, mc, E.seed121('cons', f'{obj}/{lv}/{rep}', 0), [(0, 0, 1), (0, 0, 4), (0, 0, 8)], cell_chunk=J.chunk_for(mc))
            meta['peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
            meta['bytes'] = {f'G_{lv}_{k[2]}': op.nbytes() for k, op in ops.items()}
            res['cons'][f'{lv}/{rep}'] = meta
            print(lv, rep, json.dumps(meta), flush=True)
            for k in list(ops):
                op = ops.pop(k).to(DEV)
                for li, L in enumerate(lights):
                    for sn, src in L['srcs'].items():
                        f = R.field(P.paint(P.apply(op, P.encode(lay, src, 0)), op.lev, 0))
                        for roi, q in L['Q'].items():
                            vals.setdefault((f'G_{lv}_{k[2]}', sn, roi), {}).setdefault(li, {})[rep] = R.lookup(f, *q).cpu().numpy()
                del op
                torch.cuda.empty_cache()
    for (k, sn, roi), d in vals.items():
        parts = [E.debiased((d[li]['A'], d[li]['B']), lights[li]['ref'][roi])[1:] for li in d]
        res['eps'][f'{k}|{sn}|{roi}'] = E.stats_from_parts(parts)
    with open(outp, 'w') as fo:
        json.dump(res, fo, indent=1)


if __name__ == '__main__':
    cf = [tuple(int(y) for y in x.split(',')) for x in sys.argv[5].split(';')] if len(sys.argv) > 5 else None
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], cf)
