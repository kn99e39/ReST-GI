"""WL130B historical-side estimators (R0 exact reference, R1 historical native scalar output chain, R2 historical uniform fine oracle)
on the unchanged WL119A / WL119B / WL123 / WL123A tracer stack (tracerB123a.Ctx and its bases are imported unchanged).

Estimand instrumentation (the only addition): a path-family filter applied to the contribution callback of the three probe walks
(tracer_b.Ctx._walk_probe, tracer_d01.Ctx._walk_from, tracer123b.Ctx._walk_sb). The walks, their random streams and the historical
event counting (R1: consecutive delta interactions on the dielectric merge into one event; st['ev1'] counts the probe's events, the
class-1 probe starting at 1 on the read's room point) are unchanged; a filtered variant only masks contributions:
  FAMILY None      historical estimand: class-c HIGH (every contribution with ev1 >= 2; the historical callback rule)
  FAMILY 'B1'      class-2 HIGH restricted to ev1 == 2 at the contribution: light -> one room vertex y (NEE or MIS emitter hit, the
                   dielectric occluding) -> the object's delta chain -> the read. This is the WL130 BOUNCE family (emitter -> one room
                   Lambert event -> domain -> receiver) read at the camera's event-2 vertex on the object.
  FAMILY 'NB1'     complement of B1 within the class-2 HIGH (ev1 >= 3: two or more room vertices before the object).
  FAMILY 'FIXO'    class-1 HIGH restricted to emitter hits at ev1 == 2 directly after an object delta interaction (prev_obj_delta):
                   light -> the object's delta chain -> the read's room point. This is the WL130 FIX family (emitter -> domain ->
                   receiver) read at the camera's event-2 vertex on a room surface.
  FAMILY 'NFIXO'   complement of FIXO within the class-1 HIGH.
Variants (name, cls, read, snd, osel, rsel, family) as tracerB123a.probe_reads_sel plus the family; common random numbers across
variants (identical candidate / walk / re-draw streams), so a variant and its complement add up to the unfiltered variant exactly.

  python probe130b.py probe WL K      camera pass (record c12, two launches of 32 spp) + every variant -> OUT/probe/pr_<WL>_s<K>.npz
  python probe130b.py qref WL         Mitsuba path reference of the full image (context only) -> OUT/probe/q_<WL>.npz
"""
import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in ('ecro_oi123a', 'ecro_si123', 'ecro_d01b', 'ecro_d01'):
    sys.path.insert(0, str(HERE.parent / p))
sys.path.insert(0, str(HERE))
import common130b as CM  # noqa: E402
import jobs123 as J  # noqa: E402
import jobsB123a as JB  # noqa: E402
import tracerB123a as T  # noqa: E402
import tracer_b as TB  # noqa: E402

dr, B_ = T.dr, T.B_
ECRO = JB.ECRO
FINE = JB.FINE
R_FINE = JB.R_FINE


class Ctx(T.Ctx):
    FAMILY = None

    def _fam(self, st, emitter_hit):
        f = self.FAMILY
        if f in ('B1', 'NB1'):
            m = dr.eq(st['ev1'], 2)
        elif f in ('FIXO', 'NFIXO'):
            m = dr.eq(st['ev1'], 2) & st['prev_obj_delta'] & B_(bool(emitter_hit))
        else:
            raise KeyError(f)
        return m if f in ('B1', 'FIXO') else ~m

    def _wrap(self, cb):
        if self.FAMILY is None:
            return cb

        def w(val, fam_un, st_, mask, emitter_hit, *a, **k):
            return cb(val, fam_un, st_, mask & self._fam(st_, emitter_hit), emitter_hit, *a, **k)
        return w

    def _walk_probe(self, sampler, ray, st, on_contrib, active=None):
        return super()._walk_probe(sampler, ray, st, self._wrap(on_contrib), active=active)

    def _walk_from(self, sampler, ray, thr, st, on_contrib, active=None):
        return super()._walk_from(sampler, ray, thr, st, self._wrap(on_contrib), active=active)

    def _walk_sb(self, sampler, ray, thr, st, on_contrib, on_exit, G, out, rs, active=None, set_lobe=False, stats=None):
        return super()._walk_sb(sampler, ray, thr, st, self._wrap(on_contrib), on_exit, G, out, rs, active=active, set_lobe=set_lobe,
                                stats=stats)

    def probe_family(self, reads, variants, seed, K):
        out = {}
        for name, cls, read, snd, osel, rsel, fam in variants:
            self.FAMILY = fam
            try:
                out.update(self.probe_reads_sel(reads, [(name, cls, read, snd, osel, rsel)], seed, K=K))
            finally:
                self.FAMILY = None
        return out


def variants(wl):
    """Historical arms (unfiltered; jobsB123a definitions: ref exact, base = ECRO (SA1m1 / R1), uni = the WL123A uniform fine tiers)
    and the matched-family arms of the scene's loss ROI class."""
    fam = wl[0]
    F_ = FINE[fam]
    P1, S1 = ('pt1', 1, 1), ('S1', 1, 1)
    v = [('c2_ref', 2, ('pt', 1, 1), None, None, None, None), ('c2_base', 2, ECRO, None, None, None, None),
         ('c2_uni', 2, F_, None, None, None, None),
         ('c1_ref', 1, P1, None, None, None, None), ('c1_base', 1, S1, ECRO, None, None, None),
         ('c1_uni', 1, ('S1', R_FINE, 1), F_, None, None, None)]
    if fam == 'S':
        v += [('c2m_ref', 2, ('pt', 1, 1), None, None, None, 'B1'), ('c2m_base', 2, ECRO, None, None, None, 'B1'),
              ('c2m_uni', 2, F_, None, None, None, 'B1'), ('c2x_ref', 2, ('pt', 1, 1), None, None, None, 'NB1')]
    else:
        v += [('c1m_ref', 1, P1, None, None, None, 'FIXO'), ('c1m_base', 1, S1, ECRO, None, None, 'FIXO'),
              ('c1m_uni', 1, ('S1', R_FINE, 1), F_, None, None, 'FIXO'), ('c1x_ref', 1, P1, None, None, None, 'NFIXO')]
    return v


def cfg_cam(wl):
    cfg = J.wl_cfg(CM.ROOT, wl)
    return cfg, J.view_cam(cfg, CM.workloads()[wl])


def job_probe(wl, k):
    fn = CM.OUT / 'probe' / f'pr_{wl}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg, cam = cfg_cam(wl)
    ctx = Ctx(cfg, cam, CM.RES, root=J.lens_dir(CM.ROOT))
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]
    o = ctx.camera_b(CM.SPP_CAM, CM.seed_of('cam', wl, k), record='c12', launch_blocks=bk)
    rd = o['reads']
    t1 = time.perf_counter()
    var = variants(wl)
    pr = {}; tv = {}
    for v in var:
        ts = time.perf_counter()
        pr.update(ctx.probe_family(rd, [v], CM.seed_of('probe', wl, k), CM.K_PROBE))
        T.dr.sync_thread(); tv[v[0]] = time.perf_counter() - ts
    t2 = time.perf_counter()
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((CM.RES, CM.RES, 3), np.nan, np.float32)
    CM.savez(fn, dec=o['dec'][..., bk, :].astype(np.float32), dec_keep=np.array(bk), launch_blk=o['launch_blk'].astype(np.float32),
             launch_blk_buckets=np.array(bk), probe_img=np.stack([pr[v[0]]['img'] for v in var]).astype(np.float32),
             probe_blk=np.stack([pr[v[0]]['blk'] for v in var]).astype(np.float32), probe_names=np.array([v[0] for v in var]),
             probe_exhausted=np.array([pr[v[0]]['exhausted'] for v in var]),
             probe_entries=np.array([pr[v[0]]['entries'] for v in var]),
             probe_entry_exhausted=np.array([pr[v[0]]['entry_exhausted'] for v in var]),
             probe_s=np.array([tv[v[0]] for v in var]),
             probe_specs=json.dumps([[v[0], v[1], list(v[2]), list(v[3]) if v[3] else None, v[6]] for v in var]),
             n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), cls=cls, P=P, through=th.astype(np.float32),
             cfg=json.dumps(cfg), cam=json.dumps(cam), view=CM.workloads()[wl], spp=CM.SPP_CAM, seed_cam=CM.seed_of('cam', wl, k),
             seed_probe=CM.seed_of('probe', wl, k), s_camera=t1 - t0, s_probe=t2 - t1, s=time.perf_counter() - t0)


def job_qref(wl, spp=1024):
    fn = CM.OUT / 'probe' / f'q_{wl}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg, cam = cfg_cam(wl)
    Q = TB.reference(cfg, cam, CM.RES, spp, CM.seed_of('qref', wl), 'path', chunk=256, root=J.lens_dir(CM.ROOT))
    CM.savez(fn, Q=Q.astype(np.float32), spp=spp, cfg=json.dumps(cfg), cam=json.dumps(cam), s=time.perf_counter() - t0)


if __name__ == '__main__':
    what = sys.argv[1]
    CM.prepare_root()
    if what == 'probe':
        job_probe(sys.argv[2], int(sys.argv[3]))
    elif what == 'qref':
        job_qref(sys.argv[2])
    else:
        raise SystemExit(__doc__)
    print('done', *sys.argv[1:], flush=True)
