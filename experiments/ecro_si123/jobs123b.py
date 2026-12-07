"""WL123 Stage B jobs (one job per call; atomic outputs; existing outputs skipped). ROOT is the Stage A root (its A/gtab_* incident tables
are reused unchanged: the ideal arms of Stage B consume the same oracle tables, no new oracle rays).

  python jobs123b.py ROOT src WL                  practical direct-source tables of WL (existing ECRO recipe: SRC_NPTS points per
                                                  level-1 cell x SRC_NLS light samples; c1 and c16 from the same samples)      B/src_<WL>.npz
  python jobs123b.py ROOT exc FAM PLAN            EXC chain realisations A (used by every fitted arm) and B (first-object metric only)
                                                  of the family's object (S sphere / L lens; tracer_b.chain_chunks unchanged, level 1,
                                                  the WL119B sample budget) -> aggregated operators at input m 1 / 16, and the
                                                  first-object (F1) tables of every workload of the family in PLAN              B/exc_<FAM>.npz,
                                                                                                                                 B/first_<FAM>.npz
  python jobs123b.py ROOT cost FAM PLAN           state sizes, operator entries and measured encode / apply / readout times      B/cost_<FAM>.json
  python jobs123b.py ROOT probe WL VIEW K SPP     camera pass + the Stage B factorial probes (input x output; table replica K)  B/prB_<WL>_<VIEW>_s<K>.npz

Inputs (keys of the probe G): X exact; c1 / c16 the Stage A oracle tables (replica K); cd16 the candidate (G_R c1, G_S c16, oracle);
p1 / pd16 practical (G_R oracle c1 replica K, G_S from B/src_<WL> at c1 / c16: ONE realisation shared by both camera seeds, so its noise
enters the debiased metric). Fitted arms read T = EXC_A x G (one operator realisation shared by both seeds).
Seeds: 1230000000 + base * 1e6 + (crc32(key) % 997) * 1000 + index; bases cam 62, probe 63, src 64, chain 65 (index 0 = realisation A,
1 = B); keys the workload (src), the family (chain), '<WL>|<VIEW>' (cam, probe); $SI123_DEV prefixes the key in development passes."""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402
import jobs123 as J  # noqa: E402

RES, K_PROBE = J.RES, J.K_PROBE
SRC_NPTS, SRC_NLS = 16, 64                      # the existing ECRO source recipe (WL119A s16 / WL119B s_dep at m 1)
EXC_SAMPLES = {'S': 8192, 'L': 4096}            # chain samples per output slot at level 1 (WL119B srcan_b.SAMPLES)
IN_ALL = ('X', 'c1', 'c16', 'cd16', 'p1', 'pd16')
IN_TAB = ('c1', 'c16', 'cd16', 'p1', 'pd16')
IN_ORC = ('X', 'c1', 'c16', 'cd16')


def seed_of(kind, key, b=0):
    base = {'cam': 62, 'probe': 63, 'src': 64, 'chain': 65}[kind]
    key = os.environ.get('SI123_DEV', '') + key
    return 1230000000 + base * 1000000 + (zlib.crc32(key.encode()) % 997) * 1000 + int(b)


def fam_obj(fam):
    return C.sphere_cfg('diel', C.FIX_SPHERE_C) if fam == 'S' else json.loads(json.dumps(CB.FIX['LZ']['object']))


def variants(wl):
    """(name, level, m, mode, cls, inp, out). Names '<class>_<out>_<inp>': out pt (exact), ec (Stage A ECRO output: SA / S1), es (class 1:
    S1 + the object's sender table at the first entry), ef (fitted: class 1 S1 + T1 at the first entry; class 2 T2 at the SA slot)."""
    I = lambda i: None if i == 'X' else i
    v = []
    opaque = wl.startswith('O')
    if not opaque:
        v += [(f'c2_pt_{i}', 1, 1, 'pt', 2, I(i), None) for i in IN_ORC]
        v += [(f'c2_ec_{i}', 1, 1, 'SA', 2, I(i), None) for i in IN_ALL]
        v += [(f'c2_ef_{i}', 1, 1, 'SA', 2, i, 'fit') for i in IN_TAB]
    v += [(f'c1_pt_{i}', 1, 1, 'pt1', 1, I(i), None) for i in IN_ORC]
    v += [(f'c1_ec_{i}', 1, 1, 'S1', 1, I(i), None) for i in IN_ORC]
    v += [(f'c1_es_{i}', 1, 1, 'S1', 1, I(i), 'snd') for i in IN_ALL]
    if not opaque:
        v += [(f'c1_ef_{i}', 1, 1, 'S1', 1, i, 'fit') for i in IN_TAB]
    return v


def load_exc(root, fam):
    z = np.load(Path(root) / 'B' / f'exc_{fam}.npz')
    ops = {(s, m): (z[f'{s}{m}_o'], z[f'{s}{m}_i'], z[f'{s}{m}_v']) for s in 'AB' for m in (1, 16)}
    return ops, int(z['nout'])


def tables(root, wl, k, ops=None, nout=None):
    """Input variants (numpy) of workload wl for camera seed index k: {inp: (R, S, lR, mR, lS, mS, T1, T2)}."""
    gt = J.load_gtab(Path(root) / 'A' / f'gtab_{wl}_r{k}.npz')
    sp = np.load(Path(root) / 'B' / f'src_{wl}.npz')
    R1, S1, R16, S16 = gt['c1']['R'], gt['c1']['S'], gt['c16']['R'], gt['c16']['S']
    Sp1, Sp16 = sp['S_c1'], sp['S_c16']
    spec = {'c1': (R1, S1, 1, 1, 1, 1), 'c16': (R16, S16, 1, 16, 1, 16), 'cd16': (R1, S16, 1, 1, 1, 16),
            'p1': (R1, Sp1, 1, 1, 1, 1), 'pd16': (R1, Sp16, 1, 1, 1, 16)}
    out = {}
    import tracer123b as TBB
    for key, (R, S, lR, mR, lS, mS) in spec.items():
        T1 = T2 = None
        if ops is not None:
            r = TBB.apply_op(ops[('A', mR)], R.reshape(-1, 3).astype(np.float64), nout)
            s = TBB.apply_op(ops[('A', mS)], S.reshape(-1, 3).astype(np.float64), nout)
            T1, T2 = r + s, r
        out[key] = (R, S, lR, mR, lS, mS, T1, T2)
    return out


def job_src(root, wl):
    import tracer123b as TB2
    fn = root / 'B' / f'src_{wl}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    ctx = TB2.Ctx(J.wl_cfg(root, wl), None, 32, root=J.lens_dir(root))
    gt = J.load_gtab(root / 'A' / f'gtab_{wl}_r0.npz')
    W = {e: gt[e]['W'] for e in TB2.ENC_B}
    t1 = time.perf_counter()
    S = ctx.source_tables(SRC_NPTS, SRC_NLS, seed_of('src', wl), W)
    TB2.dr.sync_thread()
    J.savez(fn, S_c1=S['c1'], S_c16=S['c16'], npts=SRC_NPTS, nls=SRC_NLS, seed=seed_of('src', wl), s_trace=time.perf_counter() - t1,
            s=time.perf_counter() - t0)


def fam_workloads(plan, fam):
    P = json.loads(Path(plan).read_text())
    return list(P['families'][fam])


def job_exc(root, fam, plan):
    import tracer123b as TB2
    import tracer_b as TB
    fn = root / 'B' / f'exc_{fam}.npz'; ff = root / 'B' / f'first_{fam}.npz'
    if fn.exists() and ff.exists():
        return
    t0 = time.perf_counter()
    wls = fam_workloads(plan, fam)
    obj = fam_obj(fam)
    ctx0 = TB2.Ctx(J.wl_cfg(root, wls[0]), None, 32, root=J.lens_dir(root))
    assert json.dumps(J.wl_cfg(root, wls[0])['object'], sort_keys=True) == json.dumps(obj, sort_keys=True)
    sets = {}; kw = {}; meta = {}
    for si_, s in enumerate('AB'):
        parts = {k: [] for k in ('cell', 'xe', 'we', 'tau', 'flags')}; cnt = None
        ts = time.perf_counter()
        for ch in TB.chain_chunks(obj, 1, EXC_SAMPLES[fam], seed_of('chain', fam, si_), root=J.lens_dir(root)):
            for k in parts:
                parts[k].append(ch[k].astype(np.float32) if k in ('xe', 'we', 'tau') else ch[k])
            cnt = ch['cnt'] if cnt is None else cnt + ch['cnt']; nout = ch['nslot']
        d = {k: np.concatenate(v) for k, v in parts.items()}
        meta[f's_chain_{s}'] = time.perf_counter() - ts
        ins, okc = ctx0.exit_slots(d['xe'], d['we'])
        meta[f'exit_face_check_{s}'] = okc
        d['cnt'] = cnt; d['in'] = ins
        for m in (1, 16):
            nin = ctx0.n_cells(1) * C.NB * m
            key = d['cell'].astype(np.int64) * nin + ins[m]
            u, inv = np.unique(key, return_inverse=True)
            v = np.bincount(inv, weights=d['tau'].astype(np.float64)) / np.maximum(cnt[u // nin], 1)
            kw[f'{s}{m}_o'] = (u // nin).astype(np.int64); kw[f'{s}{m}_i'] = (u % nin).astype(np.int64); kw[f'{s}{m}_v'] = v
        kw[f'{s}_cnt'] = cnt; kw[f'{s}_tau_mean'] = float(d['tau'].mean())
        kw[f'{s}_trunc'] = np.bincount(d['cell'], weights=((d['flags'] >> 3) & 1).astype(np.float64), minlength=nout)   # still inside after MAXD (tau 0)
        nt_ = ((d['flags'] >> 3) & 1) == 0
        an_ = nt_ & (np.abs(d['tau'].astype(np.float64) - 1) > 1e-4)                 # completed chains with throughput != 1 (amendment 1)
        kw[f'{s}_anom'] = np.bincount(d['cell'], weights=an_.astype(np.float64), minlength=nout)
        kw[f'{s}_anom_tau'] = np.unique(np.round(d['tau'][an_].astype(np.float64), 4)) if an_.any() else np.zeros(0)
        sets[s] = d
    J.savez(fn, **kw, nout=nout, samples=EXC_SAMPLES[fam], seeds=np.array([seed_of('chain', fam, i) for i in (0, 1)]),
            meta=json.dumps(meta), s=time.perf_counter() - t0)
    # first-object tables (WL119B F1 / C.5 analogue on the held-out lights): exact F1 = E[tau L_e(exit)] per output slot (sets A / B) and
    # the predictors EXC_s x G_S for the oracle tables (set A with replica 0, set B with replica 1) and the shared practical tables
    ops, nout = load_exc(root, fam)
    fk = {}
    for wl in wls:
        ctx = TB2.Ctx(J.wl_cfg(root, wl), None, 32, root=J.lens_dir(root))
        sp = np.load(root / 'B' / f'src_{wl}.npz')
        for si_, s in enumerate('AB'):
            d = sets[s]
            le = ctx.light_along(d['xe'], d['we'])
            fk[f'{wl}_F{s}'] = np.stack([np.bincount(d['cell'], weights=d['tau'] * le[:, c], minlength=nout) for c in range(3)], 1) / \
                np.maximum(d['cnt'], 1)[:, None]
            gt = J.load_gtab(root / 'A' / f'gtab_{wl}_r{si_}.npz')
            for nm, S_, m in (('c1', gt['c1']['S'], 1), ('d16', gt['c16']['S'], 16), ('p1', sp['S_c1'], 1), ('pd16', sp['S_c16'], 16)):
                fk[f'{wl}_P{s}_{nm}'] = TB2.apply_op(ops[(s, m)], S_.reshape(-1, 3).astype(np.float64), nout)
        del ctx
    J.savez(ff, **fk, workloads=np.array(wls), s=time.perf_counter() - t0)


def job_cost(root, fam, plan):
    import torch
    import tracer123b as TB2
    fn = root / 'B' / f'cost_{fam}.json'
    if fn.exists():
        return
    wl = fam_workloads(plan, fam)[0]
    ops, nout = load_exc(root, fam)
    gt = J.load_gtab(root / 'A' / f'gtab_{wl}_r0.npz')
    nc = gt['c1']['R'].shape[0]
    R = {'workload': wl, 'n_cells_level1': nc, 'n_out_slots': nout}
    R['state_floats'] = {'c1_input (G_R + G_S)': 2 * nc * C.NB * 3, 'cd16_input (G_R c1 + G_S c16)': nc * C.NB * 3 * (1 + 16),
                         'c16_input (both c16)': 2 * nc * C.NB * 16 * 3, 'output_table (unchanged)': nout * 3}
    R['state_ratio_cd16_vs_c1'] = 17 / 2                # (G_R m1 + G_S m16) / (G_R m1 + G_S m1)
    nn1 = len(ops[('A', 1)][0]); nn16 = len(ops[('A', 16)][0])
    R['operator_entries'] = {'EXC m1 (baseline, G_R + G_S)': nn1, 'EXC m16 (candidate G_S part)': nn16,
                             'candidate total (m1 for G_R + m16 for G_S)': nn1 + nn16}
    R['operator_ratio_cd16_vs_c1'] = (nn1 + nn16) / nn1
    dev = torch.device('cuda')

    def csr(op, nin):
        o, i, v = op
        return torch.sparse_coo_tensor(torch.as_tensor(np.stack([o, i])), torch.as_tensor(v, dtype=torch.float32), (nout, nin),
                                       device=dev).coalesce().to_sparse_csr()
    A1 = csr(ops[('A', 1)], nc * C.NB); A16 = csr(ops[('A', 16)], nc * C.NB * 16)
    g = lambda a: torch.as_tensor(a.reshape(-1, 3), dtype=torch.float32, device=dev)
    R1, S1, S16 = g(gt['c1']['R']), g(gt['c1']['S']), g(gt['c16']['S'])

    def tm(fun, reps=200):
        for _ in range(10):
            fun()
        torch.cuda.synchronize(); ts = []
        for _ in range(reps):
            t = time.perf_counter(); fun(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
        return float(np.median(ts))
    R['apply_s_measured'] = {'baseline EXC_m1 (R + S)': tm(lambda: A1 @ (R1 + S1)),
                             'candidate EXC_m1 R + EXC_m16 S16': tm(lambda: A1 @ R1 + A16 @ S16)}
    T = (A1 @ (R1 + S1)).contiguous()
    idx = torch.randint(0, nout, (1 << 22,), device=dev)
    R['readout_s_measured'] = {'4M random table reads (identical layout for both)': tm(lambda: T[idx], 50)}
    ctx = TB2.Ctx(J.wl_cfg(root, wl), None, 32, root=J.lens_dir(root))
    W = {e: gt[e]['W'] for e in TB2.ENC_B}

    def enc(encs):
        def f():
            ctx.source_tables(SRC_NPTS, SRC_NLS, 12345, W, encs); TB2.dr.sync_thread()
        return f

    def tm2(fun, reps=7):
        fun(); ts = []
        for _ in range(reps):
            t = time.perf_counter(); fun(); ts.append(time.perf_counter() - t)
        return float(np.median(ts))
    R['encode_s_measured'] = {'recipe traced, binned at c1 only (ECRO)': tm2(enc({'c1': (1, 1)})),
                              'recipe traced, binned at c16 only (candidate G_S)': tm2(enc({'c16': (1, 16)})),
                              'recipe traced, binned at c1 and c16 (same samples)': tm2(enc(TB2.ENC_B))}
    R['note'] = ('measured on the local RTX 5080 in one process (median of repeated calls); encode = one source-table construction for '
                 'one light (tracing + binning + host copy); apply = one EXC product for 3 channels (torch CSR, float32); readout = one '
                 'gather of 4M slots from the output table, whose layout the candidate does not change')
    fn.write_text(json.dumps(R, indent=1))


def job_probe(root, wl, view, k, spp):
    import tracer123b as TB2
    import tracer_b as TB
    fn = root / 'B' / f'prB_{wl}_{view}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg = J.wl_cfg(root, wl)
    ctx = TB2.Ctx(cfg, J.view_cam(cfg, view), RES, root=J.lens_dir(root))
    fam = wl[0]
    ops, nout = load_exc(root, fam) if fam in ('S', 'L') else (None, None)
    tb = tables(root, wl, k, ops, nout)
    G = {key: TB2.g_to_dr(*v) for key, v in tb.items()}
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]
    o = ctx.camera_b(spp, seed_of('cam', f'{wl}|{view}', k), record='c12', launch_blocks=bk)
    rd = o['reads']
    t1 = time.perf_counter()
    var = variants(wl)
    pr = {}; tv = {}
    for v in var:
        ts = time.perf_counter()
        pr.update(ctx.probe_reads_b(rd, [v], seed_of('probe', f'{wl}|{view}', k), G, K=K_PROBE))
        TB2.dr.sync_thread(); tv[v[0]] = time.perf_counter() - ts
    t2 = time.perf_counter()
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
    J.savez(fn, dec=o['dec'][..., bk, :].astype(np.float32), dec_keep=np.array(bk), launch_blk=o['launch_blk'].astype(np.float32),
            launch_blk_buckets=np.array(bk), probe_img=np.stack([pr[v[0]]['img'] for v in var]).astype(np.float32),
            probe_blk=np.stack([pr[v[0]]['blk'] for v in var]).astype(np.float32), probe_names=np.array([v[0] for v in var]),
            probe_exhausted=np.array([pr[v[0]]['exhausted'] for v in var]),
            probe_entries=np.array([pr[v[0]]['entries'] for v in var]), probe_entry_exhausted=np.array([pr[v[0]]['entry_exhausted'] for v in var]),
            probe_s=np.array([tv[v[0]] for v in var]),
            n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), cls=cls, P=P, through=th.astype(np.float32),
            cfg=json.dumps(cfg), view=view, spp=spp, seed_cam=seed_of('cam', f'{wl}|{view}', k), seed_probe=seed_of('probe', f'{wl}|{view}', k),
            s_camera=t1 - t0, s_probe=t2 - t1, s=time.perf_counter() - t0)


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    (root / 'B').mkdir(parents=True, exist_ok=True)
    if job == 'src':
        job_src(root, a[0])
    elif job == 'exc':
        job_exc(root, a[0], a[1])
    elif job == 'cost':
        job_cost(root, a[0], a[1])
    elif job == 'probe':
        job_probe(root, a[0], a[1], int(a[2]), int(a[3]))
    else:
        raise SystemExit(f'unknown job {job}')
    print('done', job, *a, flush=True)
