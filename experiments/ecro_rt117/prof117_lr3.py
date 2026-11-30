"""WL117 Stage C cost attribution on LR3 (instrumented runs; never used as primary timing).

  python prof117_lr3.py OUT_JSON [--ckpt PATH] [--reps 20]
Records:
  * generator substages (CUDA events between substages, median over reps) for the original model86 code path (B1 / B2 generator)
    and gen117 (B3, non-graph), plus each path's peak memory;
  * torch.profiler summary of one generator + apply call per path: CUDA kernel count, total CUDA time, CPU time, top kernels;
  * Dr.Jit programs (relation rays, source, frame 1 / 4 spp): kernel count and GPU ms from kernel_history, eager vs frozen;
  * relation graph structure: rays, valid rays, distinct (i, j) nonzeros of Ft, row nonzero distribution, density, dense bytes.
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402
import env117 as E  # noqa: E402
import gen117 as G  # noqa: E402
import bench117 as BN  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

dr, mi = E.dr, E.mi


def event_profile(run, reps):
    """run(ev) records named events; returns {substage: median ms} (consecutive event differences)."""
    per = {}
    for i in range(reps + 2):
        evs = []

        def ev(name):
            e = torch.cuda.Event(enable_timing=True); e.record(); evs.append((name, e))
        run(ev)
        torch.cuda.synchronize()
        if i < 2:
            continue
        for (n0, e0), (n1, e1) in zip(evs[:-1], evs[1:]):
            per.setdefault(n1, []).append(e0.elapsed_time(e1))
        per.setdefault('_total', []).append(evs[0][1].elapsed_time(evs[-1][1]))
    return {k: statistics.median(v) for k, v in per.items()}


def torch_prof(fn):
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    ev = p.key_averages()
    cuda_t = lambda e: getattr(e, 'device_time_total', getattr(e, 'cuda_time_total', 0.0))
    kern = [e for e in ev if cuda_t(e) > 0 and e.device_type is not None and 'DeviceType.CUDA' in str(e.device_type)]
    total_kernels = sum(e.count for e in kern)
    top = sorted(kern, key=cuda_t, reverse=True)[:15]
    return {'cuda_kernel_launches': int(total_kernels), 'cuda_time_ms': sum(cuda_t(e) for e in kern) / 1e3,
            'cpu_time_ms': sum(e.self_cpu_time_total for e in ev) / 1e3,
            'top_kernels': [{'name': e.key[:90], 'count': e.count, 'cuda_ms': cuda_t(e) / 1e3} for e in top]}


def drjit_hist(fn):
    """(kernel count, summed GPU ms) of the Dr.Jit kernels launched by fn (kernel_history)."""
    E.sync()
    dr.set_flag(dr.JitFlag.KernelHistory, True)
    dr.kernel_history()                                        # flush
    fn(); E.sync()
    h = dr.kernel_history()
    dr.set_flag(dr.JitFlag.KernelHistory, False)
    ks = [k for k in h if str(k.get('type', '')).endswith('JIT') or 'execution_time' in k]
    return {'kernels': len(ks), 'gpu_ms': float(sum(k.get('execution_time', 0.0) for k in ks)),
            'codegen_ms': float(sum(k.get('codegen_time', 0.0) for k in ks)), 'backend_ms': float(sum(k.get('backend_time', 0.0) for k in ks))}


def relation_structure(hit, N, K):
    ok = hit >= 0
    rows = torch.arange(N, device=hit.device).view(N, 1).expand(N, K)[ok]
    cols = hit[ok]
    key = torch.unique(rows * N + cols)
    rnz = torch.bincount(key // N, minlength=N).double()
    return {'N': N, 'rays': N * K, 'valid_rays': int(ok.sum()), 'nonzeros_Ft': int(key.numel()),
            'density': float(key.numel() / (N * N)), 'row_nnz_median': float(rnz.median()), 'row_nnz_p95': float(rnz.quantile(0.95)),
            'row_nnz_max': float(rnz.max()), 'dense_Ft_bytes': N * N * 4,
            'csr_bytes_est': int(key.numel() * (4 + 8) + (N + 1) * 8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--ckpt', default=os.environ.get('WL117_LR3_CKPT', str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt')))
    ap.add_argument('--reps', type=int, default=20)
    a = ap.parse_args()
    res = {'versions': E.versions(), 'ckpt': a.ckpt, 'note': 'instrumented profile (CUDA events / profilers); not primary timing'}
    rt = R.LR3(a.ckpt, 'B2')
    rt.init_state(use_npz_relation=True)
    gs, s, model = rt.gs, rt.s, rt.model
    res['relation_structure'] = relation_structure(gs.hit, rt.N, R.K)
    # ---- generator substages
    torch.cuda.reset_peak_memory_stats()
    res['generator_substages_original'] = event_profile(lambda ev: G.reference_profile(model, gs, s, ev, 'coarse'), a.reps)
    res['generator_peak_mib_original'] = torch.cuda.max_memory_allocated() / 2 ** 20
    for name, opts in (('gen117', {}), ('gen117_sparse', {'sparse': True}), ('gen117_nosplit', {'split': False}), ('gen117_chunk', {'chunk_rows': 1 << 17})):
        gen = G.Gen117(model, 'coarse', **opts)
        torch.cuda.reset_peak_memory_stats()
        res[f'generator_substages_{name}'] = event_profile(lambda ev: gen.profile(gs, s, ev), a.reps)
        res[f'generator_peak_mib_{name}'] = torch.cuda.max_memory_allocated() / 2 ** 20
        del gen
    # ---- torch profiler (kernel counts / launch overhead)
    gen = G.Gen117(model, 'coarse')

    def orig():
        with torch.no_grad():
            model.apply(model.factors(gs), gs, s)

    def opt():
        gen.apply(gen.factors(gs), gs, s)
    res['torch_profile_original'] = torch_prof(orig)
    res['torch_profile_gen117'] = torch_prof(opt)
    prog = None
    try:
        rtg = R.LR3(a.ckpt, 'B3', graph=True)
        rtg.init_state(use_npz_relation=True)
        h, d = rtg.gs.hit, rtg.gs.dbin
        times = []
        for i in range(a.reps + 2):
            E.sync(); t = time.perf_counter(); rtg.generate_apply_graph(h, d, rtg.s); torch.cuda.synchronize()
            if i >= 2:
                times.append(1e3 * (time.perf_counter() - t))
        res['graph_full_wall_ms_median'] = statistics.median(times)
        times = []
        for i in range(a.reps + 2):
            E.sync(); t = time.perf_counter(); rtg.apply_graph(rtg.s); torch.cuda.synchronize()
            if i >= 2:
                times.append(1e3 * (time.perf_counter() - t))
        res['graph_apply_wall_ms_median'] = statistics.median(times)
        res['graph_peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
        del rtg
    except Exception as e:                                       # noqa: BLE001
        res['graph_error'] = repr(e)
    # ---- Dr.Jit programs: eager (pt114a methods) vs frozen (runtime programs)
    dj = {}
    try:
        dj['relation_frozen'] = drjit_hist(lambda: rt.relation_full())
        dj['source_frozen'] = drjit_hist(lambda: rt.source())
        for spp in (1, 4):
            dj[f'frame_{spp}spp_frozen'] = drjit_hist(lambda: rt.frame(rt.Bd, spp, 9300))
        dj['relation_eager'] = drjit_hist(lambda: rt.ctx.state_rays())
        dj['source_eager'] = drjit_hist(lambda: rt.ctx.source(rt.L))
        Bf = R.P.fl(rt.B.detach().cpu().numpy())
        for spp in (1, 4):
            dj[f'frame_{spp}spp_eager'] = drjit_hist(lambda: rt.ctx.render(rt.L, spp, 9300, 'ecro', B=Bf, b=spp))
    except Exception as e:                                       # noqa: BLE001
        dj['error'] = repr(e)
    res['drjit_programs'] = dj
    BN.jdump(res, a.out)
    print(json.dumps({k: v for k, v in res.items() if k != 'versions'}, indent=1)[:6000])


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
