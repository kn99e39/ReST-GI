"""WL123A Stage A jobs (one job per call; atomic outputs; existing outputs skipped). ROOT holds wl119a/ (WL119A C2 configurations) and
lens_cache/ (copied from the WL123 run root; geometry only).

  python jobs123a.py ROOT probe WL VIEW K SPP     camera pass (R1 class-1 / class-2 reads recorded) + the Stage A output factorial with
                                                  the EXACT source                                                   A/prA_<WL>_<VIEW>_s<K>.npz

Workloads / views / ROIs: those of WL123 (jobs123.wl_cfg / view_cam unchanged). Seeds: 1230000000 + base * 1e6 + (crc32(key) % 997) * 1000
+ camera seed index, bases cam 72, probe 73 (new; WL123 used 52 / 53 and 62 / 63), key '<WL>|<VIEW>'; $SI123A_DEV prefixes the key in
development passes.

Arms. Sender specs (the object's outgoing table where it is read): 'x' exact; 'SA<l>m<m>' (table at object grid level l in {1, 2, 4, 8}
and m in {1, 4, 16, 64} angular sub-bins per ECRO bin); 'S<l>' (spatial averaging only, level l); 'A<m>' (angular averaging only, level-1
cell frame). Room readout of class-1 reads: 'pt' (exact point) or 'R<L>' (the L x L sub-cell of the 25 cm patch, L in {1, 2, 4, 8}; R1 =
the ECRO patch). Variant names: class 2 'c2_<snd>' (c2_pt = exact), class 1 'c1_<readout>_<snd>'."""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import jobs123 as J  # noqa: E402

RES, K_PROBE = J.RES, J.K_PROBE
LEVELS, MS = (1, 2, 4, 8), (1, 4, 16, 64)
READOUTS = ('pt', 'R1', 'R2', 'R4', 'R8')


def snd_spec(tok):
    """sender token -> (mode, level, m) or None (exact)."""
    if tok == 'x':
        return None
    if tok.startswith('SA'):
        l, m = tok[2:].split('m')
        return ('SA', int(l), int(m))
    if tok.startswith('S'):
        return ('S', int(tok[1:]), 1)
    if tok.startswith('A'):
        return ('A', 1, int(tok[1:]))
    raise ValueError(tok)


def read_spec(tok):
    return ('pt1', 1, 1) if tok == 'pt' else ('S1', int(tok[1:]), 1)


SND_ALL = ['x'] + [f'SA{l}m{m}' for l in LEVELS for m in MS] + [f'S{l}' for l in LEVELS] + [f'A{m}' for m in MS]
# class-1 combinations: the readout ladder with the exact sender and with the ECRO sender, the sender ladder at the exact readout, and the
# sender ladder subsets at the finest readouts
R1_SND = ('SA4m16', 'SA8m16', 'SA8m64')            # refined sender with the ECRO room readout (class-2-dominated ROIs)
C1_FULL = ([(r, 'x') for r in READOUTS] + [(r, 'SA1m1') for r in READOUTS]
           + [('pt', s) for s in SND_ALL if s not in ('x', 'SA1m1')]
           + [('R8', s) for s in ('S1', 'A1', 'SA1m16', 'SA2m4', 'SA4m4', 'SA2m16', 'SA4m16', 'SA8m64')]
           + [('R4', s) for s in ('SA4m16', 'SA8m64')] + [('R1', s) for s in R1_SND])
C1_SMALL = ([(r, 'x') for r in READOUTS] + [(r, 'SA1m1') for r in READOUTS]
            + [('pt', s) for s in ('S1', 'A1', 'SA4m16', 'SA8m64')] + [('R8', s) for s in ('SA4m16', 'SA8m64')]
            + [('R1', s) for s in R1_SND])


def c1_set(wl, view):
    return C1_FULL if (wl.startswith('L') and view == 'VTLL') else C1_SMALL


def variants(wl, view):
    v = []
    if not wl.startswith('O'):
        v.append(('c2_pt', 2, ('pt', 1, 1), None))
        v += [(f'c2_{s}', 2, snd_spec(s), None) for s in SND_ALL if s != 'x']
    v += [(f'c1_{r}_{s}', 1, read_spec(r), snd_spec(s)) for r, s in c1_set(wl, view)]
    return v


def seed_of(kind, key, b=0):
    base = {'cam': 72, 'probe': 73}[kind]
    key = os.environ.get('SI123A_DEV', '') + key
    return 1230000000 + base * 1000000 + (zlib.crc32(key.encode()) % 997) * 1000 + int(b)


def job_probe(root, wl, view, k, spp, only=None):
    import tracer123a as TA
    import tracer_b as TB
    fn = root / 'A' / f'prA_{wl}_{view}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg = J.wl_cfg(root, wl)
    ctx = TA.Ctx(cfg, J.view_cam(cfg, view), RES, root=J.lens_dir(root))
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]
    o = ctx.camera_b(spp, seed_of('cam', f'{wl}|{view}', k), record='c12', launch_blocks=bk)
    rd = o['reads']
    t1 = time.perf_counter()
    var = variants(wl, view)
    if only is not None:
        var = [v for v in var if v[0] in only]
    pr = {}; tv = {}
    for v in var:
        ts = time.perf_counter()
        pr.update(ctx.probe_reads_a(rd, [v], seed_of('probe', f'{wl}|{view}', k), K=K_PROBE))
        TA.dr.sync_thread(); tv[v[0]] = time.perf_counter() - ts
    t2 = time.perf_counter()
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
    J.savez(fn, dec=o['dec'][..., bk, :].astype(np.float32), dec_keep=np.array(bk), launch_blk=o['launch_blk'].astype(np.float32),
            launch_blk_buckets=np.array(bk), probe_img=np.stack([pr[v[0]]['img'] for v in var]).astype(np.float32),
            probe_blk=np.stack([pr[v[0]]['blk'] for v in var]).astype(np.float32), probe_names=np.array([v[0] for v in var]),
            probe_exhausted=np.array([pr[v[0]]['exhausted'] for v in var]),
            probe_entries=np.array([pr[v[0]]['entries'] for v in var]), probe_entry_exhausted=np.array([pr[v[0]]['entry_exhausted'] for v in var]),
            probe_s=np.array([tv[v[0]] for v in var]), probe_specs=json.dumps([[v[0], v[1], list(v[2]), list(v[3]) if v[3] else None] for v in var]),
            n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), cls=cls, P=P, through=th.astype(np.float32),
            n_room_patches=int(ctx.L.NRECT),
            cfg=json.dumps(cfg), view=view, spp=spp, seed_cam=seed_of('cam', f'{wl}|{view}', k), seed_probe=seed_of('probe', f'{wl}|{view}', k),
            s_camera=t1 - t0, s_probe=t2 - t1, s=time.perf_counter() - t0)


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    (root / 'A').mkdir(parents=True, exist_ok=True)
    if job == 'probe':
        job_probe(root, a[0], a[1], int(a[2]), int(a[3]))
    else:
        raise SystemExit(f'unknown job {job}')
    print('done', job, *a, flush=True)
