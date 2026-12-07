"""WL123 Stage A jobs (one job per call; atomic outputs; existing outputs skipped). ROOT/wl119a holds the WL119A C2 configurations.

  python jobs123.py ROOT gtab WL REP NDIR            incident tables of workload WL, replica REP (tracer123.Ctx.incident_tables)  A/gtab_<WL>_r<REP>.npz
  python jobs123.py ROOT probe WL VIEW K SPP         camera pass (seed index K, R1 class-1 / class-2 reads recorded) + the factorial
                                                     probes (output x input; incident-table replica K)                          A/pr_<WL>_<VIEW>_s<K>.npz

Workloads WL: 'S<li>' (WL119A C2 smooth-glass sphere configuration of light li), 'O<li>' (the opaque sphere of the same C2 light),
'L<li>' (the WL119B biconvex lens of fixture LZ with the same C2 light li; the WL121 held-out lens workloads), 'LZ' (the lens fixture with
its fixture light; development-exposed, descriptive). Views: 'V0', 'ZC' (the light's caustic zoom, stageD_b.view_cam; sphere only),
'VTL' (WL119B through-lens camera), 'VTLL' (the through-lens camera placed relative to the light: eval121.read_camera, = VTL for the
fixture light).

Seeds (seed_of): 1230000000 + base(kind) * 1e6 + (crc32(key) % 997) * 1000 + replica / camera seed index; kinds gtab 51, cam 52,
probe 53; keys: the workload name (gtab), '<WL>|<VIEW>' (cam, probe); development passes prefix the key with $SI123_DEV."""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import common_b as CB  # noqa: E402

RES = 256
K_PROBE = 4                      # probe samples per read (WL119B Stage D)
INPUTS = (None, 'c1', 's1', 'c16', 's16')


def iname(inp):
    return 'X' if inp is None else inp


def variants(wl):
    """Factorial probe variants (name, level, m, mode, cls, inp): class 2 (object outer surface; not for the opaque object) and class 1
    (stationary rectangles), output exact (pt / pt1) or the ECRO output cell (SA level 1 m 1 / S1 25 cm), input exact (X) or an
    incident-table encoding. Names '<class>_<out>_<inp>' with class c2 / c1, out pt / ec."""
    v = []
    if not wl.startswith('O'):
        for inp in INPUTS:
            v.append((f'c2_pt_{iname(inp)}', 1, 1, 'pt', 2, inp))
            v.append((f'c2_ec_{iname(inp)}', 1, 1, 'SA', 2, inp))
    for inp in INPUTS:
        v.append((f'c1_pt_{iname(inp)}', 1, 1, 'pt1', 1, inp))
        v.append((f'c1_ec_{iname(inp)}', 1, 1, 'S1', 1, inp))
    return v


def seed_of(kind, key, b=0):
    base = {'gtab': 51, 'cam': 52, 'probe': 53}[kind]
    key = os.environ.get('SI123_DEV', '') + key           # development passes only (non-primary seeds); empty for evidence
    return 1230000000 + base * 1000000 + (zlib.crc32(key.encode()) % 997) * 1000 + int(b)


def wl_cfg(root, wl):
    if wl == 'LZ':
        return json.loads(json.dumps(CB.FIX['LZ']))
    kind, li = wl[0], int(wl[1:])
    src = 'S' if kind == 'L' else kind
    g = json.loads((Path(root) / 'wl119a' / f'cfg_C2_{src}.json').read_text())
    lt = g[li // 8]['lights'][li % 8]
    assert np.allclose(lt['pos'], C.c2_lights()[li]['pos']) and np.allclose(lt['L'], C.c2_lights()[li]['L'])
    if kind == 'L':
        return {'object': json.loads(json.dumps(CB.FIX['LZ']['object'])), 'lights': [lt]}
    return {'object': g[li // 8]['object'], 'lights': [lt]}


def view_cam(cfg, view):
    if view in ('V0', 'VTL', 'VCL'):
        return view
    if view == 'VTLL':
        lp = np.asarray(cfg['lights'][0]['pos'], float); c = np.asarray(cfg['object']['c'], float)
        k = c + (c - lp) * (c[1] / -(c - lp)[1])           # eval121.read_camera / roi_centres (WL121), restated
        return {'o': [float(lp[0] + 0.035), float(lp[1] - 0.30), float(lp[2] + 0.035)], 't': [float(k[0]), 0.0, float(k[2])], 'fov': 40.0}
    cam, _ = CB.zoom_camera(cfg['object']['c'], cfg['lights'][0]['pos'], C.R_SPH)
    return cam


def lens_dir(root):
    return str(Path(root) / 'lens_cache')


def savez(fn, **kw):
    tmp = fn.with_name(fn.stem + '.tmp.npz')
    np.savez(tmp, **kw)
    os.replace(tmp, fn)


def job_gtab(root, wl, rep, ndir):
    import tracer123 as T
    fn = root / 'A' / f'gtab_{wl}_r{rep}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    ctx = T.Ctx(wl_cfg(root, wl), None, 32, root=lens_dir(root))
    G = ctx.incident_tables(ndir, seed_of('gtab', wl, rep))
    T.dr.sync_thread()
    kw = {f'{e}_{k}': v[k] for e, v in G.items() for k in ('R', 'S', 'W', 'n')}
    kw.update({f'{e}_lm': np.array([v['level'], v['m']]) for e, v in G.items()})
    savez(fn, **kw, ndir=ndir, cfg=json.dumps(wl_cfg(root, wl)), s=time.perf_counter() - t0)


def load_gtab(fn):
    z = np.load(fn)
    encs = sorted({k.rsplit('_', 1)[0] for k in z.files if k.endswith('_lm')})
    return {e: {'R': z[f'{e}_R'], 'S': z[f'{e}_S'], 'W': z[f'{e}_W'], 'n': z[f'{e}_n'], 'level': int(z[f'{e}_lm'][0]),
                'm': int(z[f'{e}_lm'][1])} for e in encs}


def job_probe(root, wl, view, k, spp):
    import tracer123 as T
    import tracer_b as TB
    fn = root / 'A' / f'pr_{wl}_{view}_s{k}.npz'
    if fn.exists():
        return
    t0 = time.perf_counter()
    cfg = wl_cfg(root, wl)
    ctx = T.Ctx(cfg, view_cam(cfg, view), RES, root=lens_dir(root))
    G = T.gtab_to_dr(load_gtab(root / 'A' / f'gtab_{wl}_r{k}.npz'))
    bk = [TB.B_TOTAL, TB.B_ADDR + 3 + 0, TB.B_ADDR + 3 + 1, TB.B_ADDR + 3 + 2]          # total, R1 HIGH by address class 1 / 2 / 3
    o = ctx.camera_b(spp, seed_of('cam', f'{wl}|{view}', k), record='c12', launch_blocks=bk)
    rd = o['reads']
    t1 = time.perf_counter()
    var = variants(wl)
    pr = ctx.probe_reads_in(rd, var, seed_of('probe', f'{wl}|{view}', k), G, K=K_PROBE)
    t2 = time.perf_counter()
    cls, P = ctx.masks()
    th = ctx.through_floor() if cfg['object']['shape'] == 'lens' else np.full((RES, RES, 3), np.nan, np.float32)
    savez(fn, dec=o['dec'][..., bk, :].astype(np.float32), dec_keep=np.array(bk), launch_blk=o['launch_blk'].astype(np.float32),
          launch_blk_buckets=np.array(bk), probe_img=np.stack([pr[v[0]]['img'] for v in var]).astype(np.float32),
          probe_blk=np.stack([pr[v[0]]['blk'] for v in var]).astype(np.float32), probe_names=np.array([v[0] for v in var]),
          probe_exhausted=np.array([pr[v[0]]['exhausted'] for v in var]),
          n_reads=np.array([int((rd['cls'] == c).sum()) for c in (1, 2)]), cls=cls, P=P, through=th.astype(np.float32),
          cfg=json.dumps(cfg), view=view, spp=spp, seed_cam=seed_of('cam', f'{wl}|{view}', k), seed_probe=seed_of('probe', f'{wl}|{view}', k),
          s_camera=t1 - t0, s_probe=t2 - t1, s=time.perf_counter() - t0)


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; a = sys.argv[3:]
    (root / 'A').mkdir(parents=True, exist_ok=True)
    if job == 'gtab':
        job_gtab(root, a[0], int(a[1]), int(a[2]))
    elif job == 'probe':
        job_probe(root, a[0], a[1], int(a[2]), int(a[3]))
    else:
        raise SystemExit(f'unknown job {job}')
    print('done', job, *a, flush=True)
