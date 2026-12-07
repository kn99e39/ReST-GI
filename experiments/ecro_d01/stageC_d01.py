"""WL119A (D01) Stage C / D / E GPU jobs on the ECRO interface (one job per call; atomic outputs; existing outputs skipped).

  python stageC_d01.py ROOT table   FIX SUB REP NLAMB NGLASS          oracle HIGH table (R1, complete Q estimator)  C/tab_*.npz
  python stageC_d01.py ROOT state   FIX                                ECRO geometry state (state rays) + layout       C/state_*.npz
  python stageC_d01.py ROOT exc     NSAMP                              EXC excursion operator of the smooth sphere    C/exc.npz
  python stageC_d01.py ROOT readout NAME FIX SEEDIDX SPP TAB [TAB ...]  camera decomposition + table readouts       C/ro_NAME_s*.npz
  python stageC_d01.py ROOT readoutcfg NAME CFGJSON IDX SEEDIDX SPP TAB [TAB ...]      the same for a configuration from a JSON list
          TAB = path (relative to ROOT) of an .npz holding 'T' [ncell, NB, 3] (+ 'sub'), or a lighttab file ('f' summed over lights);
                suffix '#k' selects light k of a lighttab file; suffix '@CFGJSON:IDX' marks a table of ANOTHER configuration's layout
                (stale controls), remapped to the current layout by patch-centre lookup (common_d01.remap_table)
  python stageC_d01.py ROOT lighttab SET CFGJSON IDX REP NLAMB NGLASS    per-light source + oracle table of a config  <SET>/lt_*.npz
          (CFGJSON: path relative to ROOT of a JSON list of configurations; IDX indexes it; every light of the config separately)
"""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402

RES = 256
KEEP = [0, 8, 9, 11, 12, 10, 13, 25, 29, 30, 31]
K_TOT, K_LOW, K_HIGH, K_DMEDH, K_ADDR = 0, [1, 2, 3, 4], [5, 6], 7, [8, 9, 10]


def seed_of(kind, a, b=0, c=0):
    base = {'table': 21, 'readout': 22, 'lighttab': 23, 'exc': 24}[kind]
    return 1190000000 + base * 1000000 + (int(a) % 1000) * 1000 + int(b) * 10 + int(c)


def savez(fn, **kw):
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


def fix_cfg(fix):
    """Fixture configuration; suffix '_spr' = the same fixture on the SPR layout (32 x 16 sphere patches)."""
    if fix.endswith('_spr'):
        cfg = json.loads(json.dumps(C.FIXTURES[fix[:-4]])); cfg['layout'] = 'spr'
        return cfg
    return C.FIXTURES[fix]


def fix_index(fix):
    return list(C.FIXTURES).index(fix[:-4]) + 50 if fix.endswith('_spr') else list(C.FIXTURES).index(fix)


def load_table(root, spec, L_cur):
    """Table spec -> (T flat float32, sub)."""
    src = None
    if '@' in spec:
        spec, src = spec.split('@')
    k = None
    if '#' in spec:
        spec, k = spec.split('#'); k = int(k)
    z = np.load(root / spec)
    if 'T' in z.files:
        TT = z['T']
    else:
        TT = z['f'][k] if k is not None else z['f'].sum(0)
    sub = int(z['sub']) if 'sub' in z.files else 1
    if src is not None:
        cj, ci = src.split(':')
        L_src = C.Layout(json.loads((root / cj).read_text())[int(ci)])
        TT = C.remap_table(TT, L_src, L_cur)
    return np.ascontiguousarray(TT, np.float32).ravel(), sub


def main():
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    import tracer_d01 as T
    t0 = time.perf_counter(); info = {}
    if job == 'table':
        fix, sub, rep, nl, ng = a[0], int(a[1]), int(a[2]), int(a[3]), int(a[4])
        out = root / 'C'; out.mkdir(parents=True, exist_ok=True)
        fn = out / f'tab_{fix}_sub{sub}_r{rep}.npz'
        if fn.exists():
            return
        ctx = T.Ctx(fix_cfg(fix), 'V0', RES)
        tab = ctx.build_table(nl, seed_of('table', fix_index(fix), sub, rep), sub=sub, glass_samples=ng)
        savez(fn, T=tab['T'], D=tab['D'], F1=tab['F1'], cnt=tab['cnt'], sub=sub)
    elif job == 'state':
        fix = a[0]
        out = root / 'C'; out.mkdir(parents=True, exist_ok=True)
        fn = out / f'state_{fix}.npz'
        if fn.exists():
            return
        ctx = T.Ctx(fix_cfg(fix), 'V0', RES)
        hit, dbin, cz = ctx.state_rays()
        s = ctx.source(fix_cfg(fix)['lights'])
        L = ctx.L
        savez(fn, hit=hit, dbin=dbin, cz=cz, s=s, pc=L.PC.astype(np.float32), pn=L.PN.astype(np.float32), pt=L.PT.astype(np.float32),
              parea=L.PAREA.astype(np.float32), pmat=L.PMAT.astype(np.int64), nrect=L.NRECT)
    elif job == 'exc':
        ns = int(a[0])
        out = root / 'C'; out.mkdir(parents=True, exist_ok=True)
        fn = out / 'exc.npz'
        if fn.exists():
            return
        Te, info = T.build_exc('diel', samples=ns, seed=seed_of('exc', 0))
        savez(fn, T=Te, info=json.dumps(info))
    elif job in ('readout', 'readoutcfg'):
        if job == 'readout':
            name, fix, k, spp = a[0], a[1], int(a[2]), int(a[3]); tabs = a[4:]; cfg = fix_cfg(fix)
        else:
            name, cfgjson, idx, k, spp = a[0], a[1], int(a[2]), int(a[3]), int(a[4]); tabs = a[5:]
            cfg = json.loads((root / cfgjson).read_text())[idx]
        out = root / 'C'; out.mkdir(parents=True, exist_ok=True)
        fn = out / f'ro_{name}_s{k}.npz'
        if fn.exists():
            return
        ctx = T.Ctx(cfg, 'V0', RES)
        tl = []
        for tp in tabs:
            TT, sb = load_table(root, tp, ctx.L)
            tl.append({'T': TT, 'sub': sb})
        dec, rd, miss = ctx.camera(spp, seed_of('readout', zlib.crc32(name.encode()) % 997, k), tables=tl)
        # total, R1 LOW (REACH e1, e2, UNREACH e1, e2), R1 HIGH (REACH, UNREACH), dmed HIGH, R1 HIGH address classes 1-3
        cls, P = ctx.masks()
        savez(fn, dec=dec[..., KEEP, :].astype(np.float32), rd=rd.astype(np.float32), miss=miss, tabs=np.array(tabs), cls=cls, P=P,
              cfg=json.dumps(cfg))
    elif job == 'lighttab':
        sset, cfgjson, idx, rep, nl, ng = a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5])
        out = root / sset; out.mkdir(parents=True, exist_ok=True)
        fn = out / f'lt_{idx:04d}_r{rep}.npz'
        cfg = json.loads((root / cfgjson).read_text())[idx]
        if fn.exists():
            # an existing output is reused only for the identical configuration (layout included)
            if json.loads(str(np.load(fn)['cfg'])) != cfg:
                raise RuntimeError(f'{fn} holds another configuration')
            return
        ctx = T.Ctx(cfg, 'V0', 32)
        S, TT, F1 = [], [], []
        for li, l in enumerate(cfg['lights']):
            c1 = dict(cfg); c1['lights'] = [l]
            ctx1 = T.Ctx(c1, 'V0', 32)
            S.append(ctx1.source([l]))
            tab = ctx1.build_table(nl, seed_of('lighttab', zlib.crc32(sset.encode()) % 997, idx * 8 + li, rep), sub=1, glass_samples=ng)
            TT.append(tab['T']); F1.append(tab['F1'][ctx1.L.NRECT:] if ctx1.L.has_sphere else np.zeros((0, C.NB, 3), np.float32))
            del ctx1
        extra = {}
        if rep == 0:
            hit, dbin, cz = ctx.state_rays()
            L = ctx.L
            extra = dict(hit=hit, dbin=dbin, cz=cz, nrect=L.NRECT, pc=L.PC.astype(np.float32), pn=L.PN.astype(np.float32), pt=L.PT.astype(np.float32),
                         parea=L.PAREA.astype(np.float32), pmat=L.PMAT.astype(np.int64))
        savez(fn, s=np.stack(S).astype(np.float32), f=np.stack(TT).astype(np.float32), f1=np.stack(F1).astype(np.float32), cfg=json.dumps(cfg), **extra)
    else:
        raise ValueError(job)
    with open(root / 'jobs_C.jsonl', 'a') as f:
        f.write(json.dumps({'job': job, 'args': a, 's': round(time.perf_counter() - t0, 2), 'info': info, 't': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
