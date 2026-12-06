"""WL120 (OCQ v1) cost measurements (stage E: the chain runs it alone; the GPU's other compute processes are recorded before and after
and 'gpu_exclusive' says whether the GPU was exclusive).  Timings are WALL times of the timed call with Dr.Jit evaluation and a device
sync inside the timed region, after warm-up, median of repetitions: they include host-side tracing / kernel-launch overhead (not
isolated kernel time).  Per read class-2 operation at a recorded event-2 vertex (deployment form: the vertex's surface interaction
exists):
  G_<layout>   WL119B table lookup (tracer_b.Ctx._lookup, layout-aware) + a gather from a table of that layout (random values)
  OCQ_x        exact enumeration (corr120.enumerate_branches; its re-intersection is timed separately as 'surface_hit' and subtracted
               in 'OCQ_x_net') + one sampled branch + its external ray + a room-table lookup and gather (ECRO room layout, level l)
  OCQ_x_all    as OCQ_x with every branch of tau > 1e-4 cast (deterministic sum)
  OCQ_m1_<lay> the first-order map query + the exact external reflection + one sampled branch + external ray + room lookup
Rays per read: OCQ_x = 1 (re-intersection) + internal hits + 1 (external); map = 1 (re-intersection, external reflection) + 1 (external).
Reported per bench view (the three gated sphere views and LZ_VCL): ms per 2^20 reads, rays cast per read, bytes of tables / maps, the
camera estimator's own rays per pixel-sample (camera_b ray counters, R1) and class-2 reads per camera sample.  Construction (labelled
estimates from rates measured at production width after a warm-up): the oracle glass table (build_glass_table, 4,096 samples per slot on
the coarse layout = 2 chunks of 2^22 lanes, extrapolated to WL119B's 16,384 per slot), the refined external room field (the Lambert point
estimator at uniform cell points, extrapolated to WL119B's room-table budget of 65,536 samples per cell x 576 l^2 cells); measured
alone: map builds (sphere coarse_m4 / spr_m4, lens L72_m4 / L72x4_m4) and the E1 push per light (NPUSH_D and NPUSH pairs)."""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01b')); sys.path.insert(2, str(HERE.parent / 'ecro_d01'))
import tracer120 as T  # noqa: E402
import corr120 as CR  # noqa: E402
import tracer_b as TB  # noqa: E402
import common_b as CB  # noqa: E402
import common_d01 as C  # noqa: E402
import lens_b as LB  # noqa: E402

mi, dr = TB.mi, TB.dr
F, U, I32, B_ = TB.F, TB.U, TB.I32, TB.B_
NLANE = 1 << 20
REPS = 7
BENCH_VIEWS = ('S_V0', 'S_VCS', 'S_VCC', 'LZ_VCL')
ROOM_TABLE_SAMPLES = 65536        # WL119B plan_b 'tab_room' (per room cell)
GLASS_TABLE_SAMPLES = 16384       # WL119B plan_b 'tab_glass' (per glass slot)


def _smi(args):
    """nvidia-smi stdout, or None when the call fails (exception, timeout or non-zero exit)."""
    try:
        r = subprocess.run(['nvidia-smi'] + args, capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_state():
    """Compute apps on the GPU ({'pid', 'mib' (None if not numeric)}); 'ok' False when the query returned nothing usable (then the
    exclusivity is unknown)."""
    q = _smi(['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'])
    util = (_smi(['--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits']) or '').strip()
    apps, unparsed = [], []
    for line in (q or '').splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(',')]
        try:
            pid = int(parts[0])
        except (ValueError, IndexError):
            unparsed.append(line); continue
        try:
            mib = float(parts[1])
        except (ValueError, IndexError):
            mib = None
        apps.append({'pid': pid, 'mib': mib})
    return {'ok': q is not None and not unparsed, 'apps': apps, 'others': [a for a in apps if a['pid'] != os.getpid()], 'util_mem': util,
            'unparsed': unparsed}


def gpu_mem_mib():
    for a in gpu_state()['apps']:
        if a['pid'] == os.getpid() and a['mib'] is not None:
            return a['mib']
    return float('nan')


def timed(fn, reps=REPS):
    for _ in range(2):
        fn()
    ts = []
    for _ in range(reps):
        dr.sync_thread(); t0 = time.perf_counter(); fn(); dr.sync_thread(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1e3), float(np.min(ts) * 1e3)


def room_field_rate(ctx, seed):
    """Seconds per sample of the Lambert point estimator (NEE + R1 gather) at uniform points of room cells, at 2^22 lanes after a
    warm-up (the per-sample cost of building an external room field)."""
    n = 1 << 22
    def one(sd):
        rng = TB.Rng(sd, n)
        pid = U(np.random.default_rng(sd).integers(0, ctx.L.NRECT, n).astype(np.uint32))
        q, nq = ctx._probe_start_rect(mi.Point3f(0.0), I32(pid), 1, 'S1', [rng.next_1d(), rng.next_1d()])
        alb = ctx._albedo_of_patch(pid)
        out = ctx._point_eval(q, nq, alb, sd + 1, n, rng.next_2d(), B_(True))
        dr.eval(*out); dr.sync_thread()
    one(seed + 1)
    t0 = time.perf_counter(); one(seed + 2); dt = time.perf_counter() - t0
    return dt / n


def cpush_cost(root, seed):
    """Wall seconds of the E1 light-side push for one held-out light (sphere fixture, light-free scene), NPUSH_D and NPUSH pairs, after
    a warm-up."""
    import torch
    import e1_120 as E1
    import jobs120 as J
    cfg = J.cfg_of('S'); cfg['lights'] = []
    ctx = T.Ctx120(cfg, 'V0', 32, root=J.lens_dir(root))
    l = E1.lights('sph')[E1.HO[0]]
    Lc = E1.tt(np.array([l['pos']])); Lr = E1.tt(np.array([float(np.mean(l['L']))]))
    nrect = ctx.L.NRECT
    E1.push(ctx, Lc, Lr, nrect, seed, E1.E1Acc(1, nrect), 1 << 16)          # warm-up
    out = {}
    for nm, npu in (('NPUSH_D', E1.NPUSH_D), ('NPUSH', E1.NPUSH)):
        out[nm] = {'pairs': npu, 's_per_light': E1.push(ctx, Lc, Lr, nrect, seed + 1, E1.E1Acc(1, nrect), npu)}
    del ctx; torch.cuda.empty_cache()
    return out


def job_bench(root, seed):
    import jobs120 as J
    out = Path(root) / 'E' / 'bench.json'
    if out.exists():
        return
    g0 = gpu_state()
    R = {'device': (_smi(['--query-gpu=name,driver_version', '--format=csv,noheader']) or '').strip(), 'nlane': NLANE, 'reps': REPS,
         'timing_kind': 'wall time incl. host-side tracing and sync, after warm-up (not isolated kernel time)', 'views': {},
         'gpu_before': g0, 'map_build_s': {}, 'map_bytes': {}}
    for view in BENCH_VIEWS:
        fix, cam = J.VIEWS[view][0], J.VIEWS[view][1]
        cfg = J.cfg_of(fix)
        ctx = T.Ctx120(cfg, J.cam_of(cam, cfg), 256, root=J.lens_dir(root))
        o = ctx.camera_b(64, seed, record='c2')
        rd = o['reads']; sel = np.nonzero(rd['cls'] == 2)[0]
        rep = np.resize(sel, NLANE)
        P = mi.Point3f(*[F(rd['p'][rep, k]) for k in range(3)]); W = mi.Vector3f(*[F(rd['w'][rep, k]) for k in range(3)])
        surf = U(rd['surf'][rep].astype(np.uint32))
        si, ok = CR.surface_hit(ctx.scene, ctx.obj, P, W)
        dr.eval(si, ok)
        V = {'class2_reads_per_camera_sample': float(len(sel) / (64 * 256 * 256)),
             'camera_rays_per_pixel_sample_R1': {'segments': float(o['rc'][..., 1].mean()), 'shadow': float(o['rc'][..., TB.NRULE + 1].mean())}}
        V['surface_hit_ms'] = timed(lambda: dr.eval(CR.surface_hit(ctx.scene, ctx.obj, P, W)[1]))[0]
        # G lookups
        lays = J.SPH_LAYS if ctx.obj_sphere else J.LENS_LAYS
        for lay, (lev, m) in lays.items():
            ncell = (C.SPH_NPHI * C.SPH_NZ * lev * lev) if ctx.obj_sphere else LB.n_patches(lev)
            nslot = (ctx.L.NRECT + ncell) * C.NB * m
            tab = F(np.random.default_rng(1).random(nslot * 3).astype(np.float32))
            spec = {'sub': 1, 'level': lev, 'm': m}

            def g_read():
                cell, pid = ctx._lookup(si, W, spec)
                v = dr.gather(F, tab, cell * 3, ok & (pid >= 0)) + dr.gather(F, tab, cell * 3 + 1, ok) + dr.gather(F, tab, cell * 3 + 2, ok)
                dr.eval(v)
            V[f'G_{lay}_ms'] = timed(g_read)[0]
            V[f'G_{lay}_table_bytes'] = int(ncell * C.NB * m * 3 * 4)
        # room table for the OCQ reads (ECRO room layout, sub-cells l)
        rng = np.random.default_rng(2)
        u = F(rng.random(NLANE).astype(np.float32))
        for l in (1, 4):
            rt = F(rng.random(ctx.L.NRECT * l * l * C.NB * 3).astype(np.float32))
            rspec = {'sub': l, 'level': 1, 'm': 1, 'room_only': True}

            def room_read(o_, d_, act):
                s2 = ctx.scene.ray_intersect(mi.Ray3f(o_, d_), act)
                cell, pid = ctx._lookup(s2, -d_, rspec)
                okr = act & s2.is_valid() & (pid >= 0)
                return dr.gather(F, rt, cell * 3, okr) + dr.gather(F, rt, cell * 3 + 1, okr) + dr.gather(F, rt, cell * 3 + 2, okr)

            def ocq_x():
                b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W)
                idx, tot = CR.choose_branch(b['tau'], u)
                o_ = CR.select_by_index(b['org'], idx, mi.Point3f); d_ = CR.select_by_index(b['dir'], idx, mi.Vector3f)
                dr.eval(tot * room_read(o_, d_, b['ok']))

            def ocq_all():
                b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W)
                acc = F(0.0)
                for j in range(len(b['tau'])):
                    tj = b['tau'][j]
                    if not dr.any(tj > 1e-4):
                        continue
                    acc = acc + tj * room_read(b['org'][j], b['dir'][j], b['ok'] & (tj > 1e-4))
                dr.eval(acc)
            V[f'OCQ_x_room{l}_ms'] = timed(ocq_x)[0]
            V[f'OCQ_x_all_room{l}_ms'] = timed(ocq_all, reps=3)[0]
        V['OCQ_x_net_room1_ms'] = V['OCQ_x_room1_ms'] - V['surface_hit_ms']
        b = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W)
        nint = np.asarray(b['nint'], np.float64); taus = np.stack([np.asarray(t, np.float64) for t in b['tau']], 1)
        V['internal_hits_per_read_mean'] = float(nint.mean()); V['branches_tau_gt_1e-4_mean'] = float((taus > 1e-4).sum(1).mean())
        V['rays_per_read_OCQ_x'] = float(1 + nint.mean() + 1)
        V['rays_per_read_OCQ_map'] = 2.0
        V['rays_per_read_OCQ_x_all'] = float(1 + nint.mean() + (taus > 1e-4).sum(1).mean())
        # first-order maps (built here alone, at the canonical pose of this fixture: the bench views are canonical)
        if view in ('S_V0', 'LZ_VCL'):
            for lay in (('coarse_m4', 'spr_m4') if ctx.obj_sphere else ('L72_m4', 'L72x4_m4')):
                lev, m = lays[lay]
                cm = CR.CorrMap(ctx, ctx.ior, lev, m, order=1)
                R['map_build_s'][f'm1_{lay}'] = cm.build_s; R['map_bytes'][f'm1_{lay}'] = cm.nbytes
                rt1 = F(rng.random(ctx.L.NRECT * C.NB * 3).astype(np.float32))

                def ocq_m():
                    orgs, dirs, taus_ = cm.query(P, W, surf)
                    b0 = CR.enumerate_branches(ctx.scene, ctx.obj, ctx.ior, P, W, kmax=0)
                    ta = [b0['tau'][0]] + taus_; oa = [b0['org'][0]] + orgs; da = [b0['dir'][0]] + dirs
                    idx, tot = CR.choose_branch(ta, u)
                    o_ = CR.select_by_index(oa, idx, mi.Point3f); d_ = dr.normalize(CR.select_by_index(da, idx, mi.Vector3f))
                    s2 = ctx.scene.ray_intersect(mi.Ray3f(o_, d_), b0['ok'])
                    cell, pid = ctx._lookup(s2, -d_, {'sub': 1, 'level': 1, 'm': 1, 'room_only': True})
                    dr.eval(tot * dr.gather(F, rt1, cell * 3, s2.is_valid() & (pid >= 0)))
                V[f'OCQ_m1_{lay}_ms'] = timed(ocq_m)[0]
                del cm
        V['gpu_mem_mib_after'] = gpu_mem_mib()
        R['views'][view] = V
        print('bench', view, json.dumps({k: v for k, v in V.items() if not isinstance(v, dict)}), flush=True)
        # construction rates (once per object, on its first bench view)
        if view == 'S_V0':
            g = ctx.build_glass_table(1, 1, 4096, seed + 6)                       # warm-up with the timed arguments (same kernels)
            t0 = time.perf_counter(); g = ctx.build_glass_table(1, 1, 4096, seed + 7); dt = time.perf_counter() - t0
            nsl = g['T'].shape[0] * g['T'].shape[1]
            rate = dt / (nsl * 4096)
            R['glass_table_build_s_per_slot_sample'] = rate
            R['glass_table_build_estimate_s_at_16384'] = {
                lay: rate * GLASS_TABLE_SAMPLES * C.SPH_NPHI * C.SPH_NZ * lv * lv * C.NB * mm for lay, (lv, mm) in J.SPH_LAYS.items()}
            rr = room_field_rate(ctx, seed + 9)
            R['room_field_s_per_sample'] = rr
            R['room_field_build_estimate_s'] = {f'level{l}': {'all_cells': rr * ROOM_TABLE_SAMPLES * ctx.L.NRECT * l * l,
                                                              'extra_cells': rr * ROOM_TABLE_SAMPLES * ctx.L.NRECT * (l * l - 1)}
                                                for l in J.LEVELS}
            R['estimates_note'] = ('analytic estimates: a rate measured at production width after warm-up x the WL119B per-slot / '
                                   'per-cell sample budgets')
        del ctx, P, W, si, b
    R['cpush_s_per_light'] = cpush_cost(root, seed + 21)
    g1 = gpu_state()
    R['gpu_after'] = g1
    R['gpu_exclusive'] = (not g0['others'] and not g1['others']) if (g0['ok'] and g1['ok']) else None
    J.jdump(R, out)
