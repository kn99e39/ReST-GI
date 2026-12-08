"""WL123A Stage C jobs (one job per call; atomic outputs; existing outputs skipped). ROOT as Stage A / B (wl119a/, lens_cache/).

  python jobsC123a.py ROOT probe WL VIEW K SPP    camera pass + the Stage C arms with the EXACT source        -> C/prC_<WL>_<VIEW>_s<K>.npz
  python jobsC123a.py ROOT nonneg WL              table-probe draws of every ECRO slot of the dielectric object and class-1 readout
                                                  draws of every room patch (N_NN each) and the non-negativity summary of the
                                                  candidate's estimator (object class 2 / class 1, room)       -> C/nn_<WL>.npz / .json

Candidate F (tracerC123a): the ECRO output tables (sender SA1m1, room readout R1) plus one first-order term in the slot's own sub-slot
coordinates, zero mean over the slot's valid set (least squares with the geometry-only valid-set moments; sender 4: point (2) x outgoing
direction (2); room 2), on every slot (no selection).
Arms (class 1 'c1_<arm>', class 2 'c2_<arm>'; fun = functional dims of the read / of the sender):
  ref   (pt1, exact sender) / c2 pt                                  exact output (reference);
  base  (R1, SA1m1) / c2 SA1m1                                       the ECRO output chain;
  F     (R1 + lin(0,1), SA1m1 + lin(0..3)) / c2 SA1m1 + lin(0..3)   candidate F;
  FS    (pt1, SA1m1 + lin(0..3)) / c2 F                              sender term alone (exact readout);
  FR    (R1 + lin(0,1), exact sender) / c2 pt                        readout term alone (exact sender);
  Fsp   (R1 + lin(0,1), SA1m1 + lin(0,1)) / c2 SA1m1 + lin(0,1)     spatial sender gradient only (descriptive);
  Fang  (R1 + lin(0,1), SA1m1 + lin(2,3)) / c2 SA1m1 + lin(2,3)     angular sender gradient only (descriptive);
  sel   Stage B candidate R (same masks: jobsB123a.masks_of, mask seed base 84) / c2 sel;   uni   Stage B uniform fine tiers / c2 uni.
Seeds: 1230000000 + base * 1e6 + (crc32(key) % 997) * 1000 + camera seed index; bases cam 92, probe 93, nonneg 94 (key '<WL>|<VIEW>';
nonneg key '<WL>'); $SI123A_DEV prefixes the key in development passes."""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import jobs123 as J  # noqa: E402
import jobsB123a as JB  # noqa: E402

RES, K_PROBE = J.RES, J.K_PROBE
N_NN = 512
ECRO = ('SA', 1, 1)
OBJ4, OBJS, OBJA, ROOM = (0, 1, 2, 3), (0, 1), (2, 3), (0, 1)
ARMS = ('ref', 'base', 'F', 'FS', 'FR', 'Fsp', 'Fang', 'sel', 'uni')
C2_OF = {'ref': 'ref', 'base': 'base', 'F': 'F', 'FS': 'F', 'FR': 'ref', 'Fsp': 'Fsp', 'Fang': 'Fang', 'sel': 'sel', 'uni': 'uni'}


def seed_of(kind, key, b=0):
    base = {'cam': 92, 'probe': 93, 'nonneg': 94}[kind]
    key = os.environ.get('SI123A_DEV', '') + key
    return 1230000000 + base * 1000000 + (zlib.crc32(key.encode()) % 997) * 1000 + int(b)


def variants(fam, ms, mr, has_c2):
    S1, P1 = ('S1', 1, 1), ('pt1', 1, 1)
    FN = JB.FINE[fam]
    osel = (ms, ECRO, FN); rsel = (mr, 1, JB.R_FINE)
    v = [('c1_ref', 1, P1, None, None, None, None),
         ('c1_base', 1, S1, ECRO, None, None, None),
         ('c1_F', 1, S1, ECRO, {'read': ROOM, 'snd': OBJ4}, None, None),
         ('c1_FS', 1, P1, ECRO, {'snd': OBJ4}, None, None),
         ('c1_FR', 1, S1, None, {'read': ROOM}, None, None),
         ('c1_Fsp', 1, S1, ECRO, {'read': ROOM, 'snd': OBJS}, None, None),
         ('c1_Fang', 1, S1, ECRO, {'read': ROOM, 'snd': OBJA}, None, None),
         ('c1_sel', 1, S1, ECRO, None, osel, rsel),
         ('c1_uni', 1, ('S1', JB.R_FINE, 1), FN, None, None, None)]
    if has_c2:
        v = [('c2_ref', 2, ('pt', 1, 1), None, None, None, None),
             ('c2_base', 2, ECRO, None, None, None, None),
             ('c2_F', 2, ECRO, None, {'read': OBJ4}, None, None),
             ('c2_Fsp', 2, ECRO, None, {'read': OBJS}, None, None),
             ('c2_Fang', 2, ECRO, None, {'read': OBJA}, None, None),
             ('c2_sel', 2, ECRO, None, None, osel, None),
             ('c2_uni', 2, FN, None, None, None, None)] + v
    return v


def job_probe(root, wl, view, k, spp):
    import tracerC123a as T
    import tracer_b as TB
    fn = root / 'C' / f'prC_{wl}_{view}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg = J.wl_cfg(root, wl)
    ctx = T.Ctx(cfg, J.view_cam(cfg, view), RES, root=J.lens_dir(root))
    fam = wl[0]
    diel = bool(ctx.obj_diel)
    if diel:
        ms, mr, _ = JB.masks_of(ctx, wl)
    else:
        ms = np.zeros(ctx.n_slots1(), np.uint32); mr = np.zeros(ctx.L.NRECT, np.uint32)
    tm = time.perf_counter() - t0
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]
    o = ctx.camera_b(spp, seed_of('cam', f'{wl}|{view}', k), record='c12', launch_blocks=bk)
    rd = o['reads']
    t1 = time.perf_counter()
    var = variants(fam if fam in JB.FINE else 'O', ms, mr, diel)
    pr = {}; tv = {}
    for v in var:
        ts = time.perf_counter()
        pr.update(ctx.probe_reads_c(rd, [v], seed_of('probe', f'{wl}|{view}', k), K=K_PROBE))
        T.dr.sync_thread(); tv[v[0]] = time.perf_counter() - ts
    t2 = time.perf_counter()
    mom = ctx.ensure_moments() if diel else None
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
    J.savez(fn, dec=o['dec'][..., bk, :].astype(np.float32), dec_keep=np.array(bk), launch_blk=o['launch_blk'].astype(np.float32),
            launch_blk_buckets=np.array(bk), probe_img=np.stack([pr[v[0]]['img'] for v in var]).astype(np.float32),
            probe_blk=np.stack([pr[v[0]]['blk'] for v in var]).astype(np.float32), probe_names=np.array([v[0] for v in var]),
            probe_exhausted=np.array([pr[v[0]]['exhausted'] for v in var]),
            probe_entries=np.array([pr[v[0]]['entries'] for v in var]), probe_entry_exhausted=np.array([pr[v[0]]['entry_exhausted'] for v in var]),
            probe_s=np.array([tv[v[0]] for v in var]),
            probe_specs=json.dumps([[v[0], v[1], list(v[2]), list(v[3]) if v[3] else None, v[4],
                                     bool(v[5] is not None), bool(v[6] is not None)] for v in var]),
            mask_slot=ms, mask_room=mr, n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), cls=cls, P=P,
            through=th.astype(np.float32), n_room_patches=int(ctx.L.NRECT), n_slots1=int(ctx.n_slots1()),
            cfg=json.dumps(cfg), view=view, spp=spp, seed_cam=seed_of('cam', f'{wl}|{view}', k), seed_probe=seed_of('probe', f'{wl}|{view}', k),
            mom_vf=mom['vf'] if mom else np.zeros(0), mom_full=mom['full'] if mom else np.zeros(0, bool),
            s_mask=tm, s_camera=t1 - t0 - tm, s_probe=t2 - t1, s=time.perf_counter() - t0)


def job_nonneg(root, wl):
    import tracerC123a as T
    fn = root / 'C' / f'nn_{wl}.npz'; fj = root / 'C' / f'nn_{wl}.json'
    if fn.exists() and fj.exists():
        return
    t0 = time.perf_counter()
    cfg = J.wl_cfg(root, wl)
    ctx = T.Ctx(cfg, J.view_cam(cfg, 'V0'), RES, root=J.lens_dir(root))
    assert ctx.obj_diel
    mom = ctx.ensure_moments()
    sf = ctx.slot_field(N_NN, seed_of('nonneg', wl))
    rf = ctx.rect_field(N_NN, seed_of('nonneg', wl) + 1)
    summ = T.nonneg_summary(sf, rf, mom)
    summ['s'] = time.perf_counter() - t0; summ['seed'] = seed_of('nonneg', wl)
    J.savez(fn, mom_vf=mom['vf'], mom_mu=mom['mu'], mom_sig=mom['sig'], summary=json.dumps(summ))
    tmp = fj.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(summ, indent=1), newline='\n'); os.replace(tmp, fj)


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    (root / 'C').mkdir(parents=True, exist_ok=True)
    if job == 'probe':
        job_probe(root, a[0], a[1], int(a[2]), int(a[3]))
    elif job == 'nonneg':
        job_nonneg(root, a[0])
    else:
        raise SystemExit(f'unknown job {job}')
    print('done', job, *a, flush=True)
