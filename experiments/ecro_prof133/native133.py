"""WL133 native workload: Living Room 3, WL114C VDEN F_10202 (the qualified native ECRO checkpoint), WL117 runtime (rt117_lr3, B3 and
B1) and the WL118A XRI reconstruction pipeline, profiled without changing any statement (protocol prof133.json, W_N / W_R).

New stack: C:/Users/dna10/rest_rt117_venv (Mitsuba 3.9.1 / Dr.Jit 1.5.0 via external/mi39_dyn101, torch 2.8). The primary steady-state
timings and the generator substage attribution come from WL117's own unchanged tools (bench117_lr3.py, prof117_lr3.py, run_b117.py),
invoked by the WL133 chain with WL133 output paths. This module adds:

  python native133.py xri    OUT_JSON   camera-only movement (predeclared yaw poses, cached table), XRI RAW / U / G / T reconstruction
                                         cost (first use: checkpoint load + graph capture; steady state; guide-cache hits), update('source'),
                                         update('full') through the XRI adapter, per-mode resident memory, release
  python native133.py memory OUT_JSON   LR3 B3 lifecycle memory: torch allocated / reserved after each lifecycle stage, persistent inventory
  python native133.py nsys   OUT_JSON   short NVTX-annotated B3 lifecycle loop (run under Nsight Systems)
  python native133.py cold   OUT_JSON   cold process: import -> init -> first static frame (one-shot)
"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
T_START = float(os.environ.get('PROF133_T_START', '0'))
import common133 as C  # noqa: E402

XRI = C.EXP / 'ecro_recon_xri'
RT = C.EXP / 'ecro_rt117'
sys.path.insert(0, str(RT))
CKPT = C.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'


def lr3_cam(lr, mi):
    sens0 = lr.scene.sensors()[0]
    p = mi.traverse(sens0)
    M = np.array(p['to_world'].matrix, dtype=np.float64).reshape(4, 4)
    o = M[:3, 3]
    return {'origin': [float(x) for x in o], 'target': [float(x) for x in o + M[:3, 2]], 'up': [float(x) for x in M[:3, 1]],
            'fov_deg': float(np.asarray(p['x_fov']).ravel()[0])}


def yaw(cam, deg):
    """Rotate the view direction about the camera up axis by deg (origin, up, fov unchanged)."""
    o, t, u = (np.asarray(cam[k], np.float64) for k in ('origin', 'target', 'up'))
    d = t - o
    u = u / np.linalg.norm(u)
    a = math.radians(deg)
    d2 = d * math.cos(a) + np.cross(u, d) * math.sin(a) + u * np.dot(u, d) * (1 - math.cos(a))
    return dict(cam, target=[float(x) for x in o + d2])


def mode_xri(a, out):
    import torch
    sys.path.insert(0, str(XRI))
    os.environ.setdefault('RESTGI_RECON_STORE', r'C:\Projects\restgi_artifacts\ecro_recon_xri\store')
    import recon_xri as XR
    P = C.protocol()
    pw = P['workloads']['W_R']
    n = P['measurement']['reps_quick'] if a.quick else P['measurement']['reps']
    rt = XR.open_renderer('lr3', res=(640, 360))
    Lm = sys.modules['rtlr3_r117']
    E = sys.modules['env117']
    sync = lambda: (E.sync(), torch.cuda.synchronize())
    res = {'init_ms': dict(rt.T), 'gate_before': C.gate()}
    cam0 = lr3_cam(rt.lr, Lm.mi)
    poses = {f'yaw{d:+d}': yaw(cam0, d) for d in pw['camera_yaw_deg']}
    pl = XR.ReconPipeline(rt)
    sd = iter(range(1, 100000))
    # camera-only: RAW frames at each pose (cached table), 1 and 4 spp
    cam_res = {}
    for spp in (1, 4):
        for name, cam in poses.items():
            cam_res[f'{name}_{spp}spp'], _, first = C.time_block(lambda: pl.render(cam, spp, XR.main_launch_state(next(sd))), sync, 3, n)
            cam_res[f'{name}_{spp}spp']['first_ms'] = first
    # alternating poses (every frame a new camera)
    names = list(poses)
    it = iter(range(10 ** 6))
    cam_res['alternating_4spp'], _, _ = C.time_block(lambda: pl.render(poses[names[next(it) % len(names)]], 4, XR.main_launch_state(next(sd))), sync, 3, n)
    res['camera_only_raw'] = cam_res
    res['sensor_recordings'] = {str(k): getattr(f, 'n_recordings', None) for k, f in rt._frames.items()}
    # reconstruction modes
    rec = {}
    cam = poses['yaw+0']
    for mode in pw['recon_modes']:
        torch.cuda.reset_peak_memory_stats()
        m0 = C.mem()
        sync(); t = time.perf_counter()
        pl.set_mode(mode, 0)
        out1 = pl.render(cam, 4, XR.main_launch_state(next(sd)))
        sync(); first = 1e3 * (time.perf_counter() - t)
        st, _, _ = C.time_block(lambda: pl.render(cam, 4, XR.main_launch_state(next(sd))), sync, 3, n)
        st1, _, _ = C.time_block(lambda: pl.render(cam, 1, XR.main_launch_state(next(sd))), sync, 3, n)
        # camera change every frame (guide-cache miss)
        it2 = iter(range(10 ** 6))
        stm, _, _ = C.time_block(lambda: pl.render(poses[names[next(it2) % len(names)]], 4, XR.main_launch_state(next(sd))), sync, 2, max(6, n // 2))
        rec[mode] = {'first_frame_ms_incl_load_and_capture': first, 'steady_4spp_ms': st, 'steady_1spp_ms': st1,
                     'new_camera_each_frame_4spp_ms': stm, 'mem_before': m0, 'mem_after': C.mem(),
                     'pipeline_stats': dict(getattr(pl, 'stats', {})), 'resident': pl.resident() if hasattr(pl, 'resident') else None,
                     'net_parameters': {k: int(sum(p.numel() for p in v.parameters())) if hasattr(v, 'parameters') else None
                                        for k, v in pl.nets.items()}}
        if mode != 'RAW':
            rec[mode]['torch_profiler_4spp'] = C.torch_prof(lambda: pl.render(cam, 4, XR.main_launch_state(next(sd))), sync)
        print(mode, round(first, 1), round(st['median'], 3), flush=True)
    pl.set_mode('RAW')
    pl.release()
    sync()
    res['after_release_mem'] = C.mem()
    res['recon'] = rec
    # transport updates through the adapter (illumination edit = 'source'; same-geometry relation + generator = 'full')
    upd = {}
    for kind in ('source', 'full'):
        rows = []
        for i in range(n // 2 + 2):
            sync(); t = time.perf_counter()
            Tm = rt.update(kind)
            sync()
            Tm = dict(Tm or {}); Tm['wall_ms'] = 1e3 * (time.perf_counter() - t)
            rows.append(Tm)
        upd[kind] = {k: C.stats([r[k] for r in rows[2:]]) for k in rows[0] if isinstance(rows[0][k], (int, float))}
    res['updates'] = upd
    # first reconstructed frame after an update (transport revision changes; guide caches keyed by revision)
    for mode in [m for m in pw['recon_modes'] if m != 'RAW']:
        pl.set_mode(mode, 0)
        pl.render(cam, 4, XR.main_launch_state(next(sd)))
        rt.update('source')
        sync(); t = time.perf_counter(); pl.render(cam, 4, XR.main_launch_state(next(sd))); sync()
        res.setdefault('first_frame_after_source_update_ms', {})[mode] = 1e3 * (time.perf_counter() - t)
        sync(); t = time.perf_counter(); pl.render(cam, 4, XR.main_launch_state(next(sd))); sync()
        res.setdefault('second_frame_after_source_update_ms', {})[mode] = 1e3 * (time.perf_counter() - t)
        pl.set_mode('RAW'); pl.release()
    res['gate_after'] = C.gate(timeout_s=1)
    res['env'] = C.env_record({'ckpt_sha256': C.sha_file(CKPT)})
    C.jdump(res, out)


def _lr3(mode='B3'):
    import torch
    import rt117_lr3 as R
    E = R.E
    T = {}
    rt = R.LR3(str(CKPT), mode, graph=(mode == 'B3'), gen_opts={'compile': mode == 'B3'}, timings=T)
    return R, E, rt, T


def mode_memory(a, out):
    import torch
    torch.cuda.reset_peak_memory_stats()
    R, E, rt, T = _lr3('B3')
    rows = {'after_init': C.mem()}
    E.sync()
    rt.init_state(use_npz_relation=True); E.sync(); rows['after_init_state'] = C.mem()
    rt.op_static(1, 9400); E.sync(); rows['after_first_static'] = C.mem()
    torch.cuda.reset_peak_memory_stats()
    rt.op_source_update(1, 9401); E.sync(); rows['source_update'] = C.mem()
    torch.cuda.reset_peak_memory_stats()
    rt.op_full_recompute(1, 9402); E.sync(); rows['full_recompute'] = C.mem()
    torch.cuda.reset_peak_memory_stats()
    rt.op_static(4, 9403); E.sync(); rows['static_4spp'] = C.mem()
    inv = {'model_params': sum(p.numel() * p.element_size() for p in rt.model.parameters()),
           'model_buffers': sum(b.numel() * b.element_size() for b in rt.model.buffers()),
           'relation_hit_dbin': C.nbytes(rt.gs.hit) + C.nbytes(rt.gs.dbin), 'table_B': C.nbytes(rt.B), 'source_s': C.nbytes(rt.s),
           'geostate': {k: C.nbytes(getattr(rt.gs, k)) for k in ('cen', 'nrm', 'tan', 'area', 'mat') if hasattr(rt.gs, k)}}
    if getattr(rt, 'f', None) is not None:
        inv['factors'] = {k: C.nbytes(v) for k, v in rt.f.items()}
    if rt.gen is not None and getattr(rt.gen, 'cache', None) is not None:
        inv['gen_cache'] = {k: C.nbytes(v) for k, v in rt.gen.cache.items()}
    dr = R.dr
    widths = {}
    for k in R.TABLE_KEYS:
        v = getattr(rt.ctx, k, None)
        try:
            if isinstance(v, (list, tuple)):
                widths[k] = int(sum(dr.width(x) * 4 for x in v))
            elif v is not None:
                widths[k] = int(dr.width(v) * (8 if k == 'TKEY' else 4))
        except Exception:  # noqa: BLE001
            pass
    inv['drjit_tables'] = widths
    try:
        inv['drjit_malloc'] = {'note': 'Dr.Jit allocations are outside the torch allocator; total device use from nvidia-smi',
                               'nvidia_smi_used_mib': C.BN.nvsmi()[1]}
    except Exception:  # noqa: BLE001
        pass
    res = {'lifecycle_memory': rows, 'persistent_inventory_bytes': inv, 'init_ms': T, 'N': int(rt.N),
           'env': C.env_record({'ckpt_sha256': C.sha_file(CKPT)})}
    C.jdump(res, out)


def mode_nsys(a, out):
    import torch
    # create the torch CUDA context before the WL117 runtime / Dr.Jit initialise CUDA: without it Nsight Systems
    # collected no CUDA events for this process at dev (2026-12-15); a one-element allocation, no runtime change
    torch.ones(1, device='cuda'); torch.cuda.synchronize()
    R, E, rt, T = _lr3(a.rt_mode)
    rt.init_state(use_npz_relation=True)
    for i in range(3):
        rt.op_static(1, 9300 + i); rt.op_source_update(1, 9310 + i); rt.op_full_recompute(1, 9320 + i)
    E.sync()
    for it in range(5):
        with C.nvtx(f'iter{it}/static_1spp'):
            rt.op_static(1, 9400 + it); E.sync()
        with C.nvtx(f'iter{it}/static_4spp'):
            rt.op_static(4, 9450 + it); E.sync()
        with C.nvtx(f'iter{it}/source_update_1spp'):
            rt.op_source_update(1, 9500 + it); E.sync()
        with C.nvtx(f'iter{it}/full_recompute_1spp'):
            rt.op_full_recompute(1, 9600 + it); E.sync()
    C.jdump({'done': True, 'env': C.env_record()}, out)


def mode_cold(a, out):
    import torch
    t0 = time.perf_counter()
    res = {'process_start_to_main_s': (time.time() - T_START) if T_START else None}
    R, E, rt, T = _lr3('B3')
    E.sync(); res['construct_s'] = time.perf_counter() - t0
    t = time.perf_counter(); rt.init_state(use_npz_relation=True); E.sync(); res['init_state_s'] = time.perf_counter() - t
    for k in ('first', 'second', 'third'):
        t = time.perf_counter(); rt.op_static(1, 9000); E.sync(); res[f'{k}_static_1spp_ms'] = 1e3 * (time.perf_counter() - t)
    for k in ('first', 'second'):
        t = time.perf_counter(); rt.op_source_update(1, 9001); E.sync(); res[f'{k}_source_update_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); rt.op_full_recompute(1, 9002); E.sync(); res[f'{k}_full_recompute_ms'] = 1e3 * (time.perf_counter() - t)
    res['init_ms'] = T
    res['total_s'] = time.perf_counter() - t0
    res['peak_memory'] = C.mem()
    res['env'] = C.env_record({'ckpt_sha256': C.sha_file(CKPT)})
    C.jdump(res, out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--rt-mode', default='B3', help='nsys mode only: B3 (current) or B1 (eager reference)')
    a = ap.parse_args()
    {'xri': mode_xri, 'memory': mode_memory, 'nsys': mode_nsys, 'cold': mode_cold}[a.mode](a, Path(a.out))
    print('DONE', a.mode, a.out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    C.flush_profiler()      # os._exit skips the CUPTI buffer flush at exit (Nsight Systems would lose the last kernels)
    os._exit(0)
