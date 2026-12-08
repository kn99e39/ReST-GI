"""WL123A Stage B jobs (one job per call; atomic outputs; existing outputs skipped). ROOT as Stage A (wl119a/, lens_cache/).

  python jobsB123a.py ROOT probe WL VIEW K SPP    selection masks (caustic_flux) + camera pass + the Stage B arms with the EXACT source
                                                  -> B/prB_<WL>_<VIEW>_s<K>.npz

Candidate R (selective two-tier refinement of the existing ECRO output tables; decided after Stage A, before any Stage B evidence):
  selection input  tracerB123a.caustic_flux (light-traced direct-source flux through the object: per ECRO slot at the exits, per 25 cm
                   room patch at the first room hit), N_PHOT photons, seed base 84 (one realisation per workload, shared by both camera
                   seeds);
  selection rule   coverage_mask of the squared flux density at Q: object slots w = (f / A_cell)^2 x A_cell (A_cell: area of the slot's
                   level-1 cell; the 64 bins of a cell have equal solid angle; the sphere cells are equal-area), room patches
                   w = (f / area)^2 x area; the smallest set holding Q of sum w;
  realised table   tracerB123a.realised_fine: the fine entries whose domain meets a flagged slot (fine sub-bins are taken in the fine
                   cell's frame and can straddle ECRO slots), for FINE and FINE0; their count enters the state (analyzeB123a);
  fine tiers       object: FINE[family] (SA16m16 sphere, SA4m256 lens: the 4096-sub-slot block (= the SA8m64 block) with the smallest
                   predicted quadrature error eps_S(l)^2 + eps_A(m)^2 from the Stage A single-factor ladders, one geometric extrapolation
                   step beyond the tested range; see the protocol); room: R16 (16 x 16 sub-cells, one step beyond the tested R8);
  coarse tier      the ECRO tables (SA1m1, R1).
Arms (class 1 'c1_<arm>', class 2 'c2_<arm>'):
  ref   (pt1, exact sender) / c2 pt                  the exact output (reference);
  base  (R1, SA1m1)                                  the ECRO output chain (Stage A (R1, SA1m1));
  sel   (R1 / R16 by room mask, SA1m1 / FINE by slot mask)       candidate R;
  sel0  (R1 / R8, SA1m1 / SA8m64) with the same masks            selective at the Stage A tested maxima (control);
  uni   (R16 uniform, FINE uniform)                               the candidate's fine tiers everywhere (selection-loss control);
  selS  (pt1, selective sender) / c2 sel             sender part of R alone;      selR (selective room, exact sender) / c2 pt;
  uniS  (pt1, FINE uniform) / c2 uni;                uniR (R16 uniform, exact sender) / c2 pt.
Seeds: 1230000000 + base * 1e6 + (crc32(key) % 997) * 1000 + camera seed index, bases cam 82, probe 83, mask 84 (key '<WL>|<VIEW>';
mask key '<WL>'); $SI123A_DEV prefixes the key in development passes."""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import jobs123 as J  # noqa: E402

RES, K_PROBE = J.RES, J.K_PROBE
N_PHOT = 1 << 24
Q = 0.999
FINE = {'S': ('SA', 16, 16), 'L': ('SA', 4, 256), 'O': ('SA', 16, 16)}
FINE0 = ('SA', 8, 64)
R_FINE, R_FINE0 = 16, 8
ECRO = ('SA', 1, 1)
ARMS = ('ref', 'base', 'sel', 'sel0', 'uni', 'selS', 'selR', 'uniS', 'uniR')
C2_OF = {'ref': 'ref', 'base': 'base', 'sel': 'sel', 'sel0': 'sel0', 'uni': 'uni', 'selS': 'sel', 'selR': 'ref', 'uniS': 'uni', 'uniR': 'ref'}


def seed_of(kind, key, b=0):
    base = {'cam': 82, 'probe': 83, 'mask': 84}[kind]
    key = os.environ.get('SI123A_DEV', '') + key
    return 1230000000 + base * 1000000 + (zlib.crc32(key.encode()) % 997) * 1000 + int(b)


def slot_weight(ctx, f):
    A = np.repeat(ctx.cell_areas(1), ctx.n_slots1() // ctx.n_cells(1))
    return (np.asarray(f, np.float64) / A) ** 2 * A


def room_weight(ctx, f):
    area = np.asarray(ctx.L.PAREA[:ctx.L.NRECT], np.float64)
    return (np.asarray(f, np.float64) / area) ** 2 * area


def masks_of(ctx, wl):
    import tracerB123a as T
    a = ctx.caustic_flux(N_PHOT, seed_of('mask', wl))
    ms = T.coverage_mask(slot_weight(ctx, a['slot']), Q)
    mr = T.coverage_mask(room_weight(ctx, a['room']), Q)
    return ms, mr, a


def variants(fam, ms, mr, has_c2):
    F_ = FINE[fam]
    osel = (ms, ECRO, F_); osel0 = (ms, ECRO, FINE0)
    rsel = (mr, 1, R_FINE); rsel0 = (mr, 1, R_FINE0)
    S1 = ('S1', 1, 1); P1 = ('pt1', 1, 1)
    v = [('c1_ref', 1, P1, None, None, None), ('c1_base', 1, S1, ECRO, None, None), ('c1_sel', 1, S1, ECRO, osel, rsel),
         ('c1_sel0', 1, S1, ECRO, osel0, rsel0), ('c1_uni', 1, ('S1', R_FINE, 1), F_, None, None), ('c1_selS', 1, P1, ECRO, osel, None),
         ('c1_selR', 1, S1, None, None, rsel), ('c1_uniS', 1, P1, F_, None, None), ('c1_uniR', 1, ('S1', R_FINE, 1), None, None, None)]
    if has_c2:
        v = [('c2_ref', 2, ('pt', 1, 1), None, None, None), ('c2_base', 2, ECRO, None, None, None), ('c2_sel', 2, ECRO, None, osel, None),
             ('c2_sel0', 2, ECRO, None, osel0, None), ('c2_uni', 2, F_, None, None, None)] + v
    return v


def job_probe(root, wl, view, k, spp):
    import tracerB123a as T
    import tracer_b as TB
    fn = root / 'B' / f'prB_{wl}_{view}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg = J.wl_cfg(root, wl)
    ctx = T.Ctx(cfg, J.view_cam(cfg, view), RES, root=J.lens_dir(root))
    fam = wl[0]
    diel = bool(ctx.obj_diel)
    if diel:
        ms, mr, a = masks_of(ctx, wl)
        tm = time.perf_counter() - t0
        n_real = int(ctx.realised_fine(ms, FINE[fam]).sum()); n_real0 = int(ctx.realised_fine(ms, FINE0).sum())
    else:
        ms = np.zeros(ctx.n_slots1(), np.uint32); mr = np.zeros(ctx.L.NRECT, np.uint32)
        a = {'slot': np.zeros(len(ms)), 'room': np.zeros(len(mr)), 'incident': 0.0, 'exit': 0.0, 'truncated': 0.0, 'n': 0}
        tm = time.perf_counter() - t0; n_real = n_real0 = 0
    t_real = time.perf_counter() - t0 - tm
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]
    o = ctx.camera_b(spp, seed_of('cam', f'{wl}|{view}', k), record='c12', launch_blocks=bk)
    rd = o['reads']
    t1 = time.perf_counter()
    var = variants(fam, ms, mr, diel)
    pr = {}; tv = {}
    for v in var:
        ts = time.perf_counter()
        pr.update(ctx.probe_reads_sel(rd, [v], seed_of('probe', f'{wl}|{view}', k), K=K_PROBE))
        T.dr.sync_thread(); tv[v[0]] = time.perf_counter() - ts
    t2 = time.perf_counter()
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
    J.savez(fn, dec=o['dec'][..., bk, :].astype(np.float32), dec_keep=np.array(bk), launch_blk=o['launch_blk'].astype(np.float32),
            launch_blk_buckets=np.array(bk), probe_img=np.stack([pr[v[0]]['img'] for v in var]).astype(np.float32),
            probe_blk=np.stack([pr[v[0]]['blk'] for v in var]).astype(np.float32), probe_names=np.array([v[0] for v in var]),
            probe_exhausted=np.array([pr[v[0]]['exhausted'] for v in var]),
            probe_entries=np.array([pr[v[0]]['entries'] for v in var]), probe_entry_exhausted=np.array([pr[v[0]]['entry_exhausted'] for v in var]),
            probe_s=np.array([tv[v[0]] for v in var]),
            probe_specs=json.dumps([[v[0], v[1], list(v[2]), list(v[3]) if v[3] else None,
                                     [list(v[4][1]), list(v[4][2])] if v[4] else None, [v[5][1], v[5][2]] if v[5] else None] for v in var]),
            mask_slot=ms, mask_room=mr, flux_slot=a['slot'].astype(np.float32), flux_room=a['room'].astype(np.float32),
            flux_stats=json.dumps({x: a[x] for x in ('incident', 'exit', 'truncated', 'n')}), fine=json.dumps(FINE[fam]),
            n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), cls=cls, P=P, through=th.astype(np.float32),
            n_room_patches=int(ctx.L.NRECT), n_slots1=int(ctx.n_slots1()), n_fine_realised=n_real, n_fine0_realised=n_real0,
            cfg=json.dumps(cfg), view=view, spp=spp, seed_cam=seed_of('cam', f'{wl}|{view}', k), seed_probe=seed_of('probe', f'{wl}|{view}', k),
            seed_mask=seed_of('mask', wl), s_mask=tm, s_realised=t_real, s_camera=t1 - t0 - tm - t_real, s_probe=t2 - t1, s=time.perf_counter() - t0)


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    (root / 'B').mkdir(parents=True, exist_ok=True)
    if job == 'probe':
        job_probe(root, a[0], a[1], int(a[2]), int(a[3]))
    else:
        raise SystemExit(f'unknown job {job}')
    print('done', job, *a, flush=True)
