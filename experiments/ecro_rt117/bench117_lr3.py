"""WL117 F2 Living Room 3 primary timing (minimally instrumented; protocol wl117.json).

  python bench117_lr3.py MODE OUT_JSON [--ckpt PATH] [--quick]
MODE  B1 | B2 | B3 | B3_nocompile | B3_nograph | B3_nosplit | B3_sparse | B3_chunk   (B3 = graph + split + compiled heads)   (RT117_FREEZE=0 in the environment gives the eager variant)
Per mode: cold initialisation components, then for spp in (1, 4): static frame, source update, full recompute (same-geometry cost
diagnostic). Contention is checked before and after; memory per operation class; persistent memory inventory.
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402
import env117 as E  # noqa: E402
import bench117 as BN  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

PROT = json.loads((HERE / 'protocol' / 'wl117.json').read_text())


def reps_for(mode, quick):
    if quick:
        return {'static': 5, 'source': 3, 'full': 2}
    if mode == 'B1':
        return {'static': 50, 'source': 20, 'full': 10}
    return {'static': 200, 'source': 100, 'full': 50}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('out')
    ap.add_argument('--ckpt', default=os.environ.get('WL117_LR3_CKPT', str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt')))
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--no-contention-check', action='store_true')
    a = ap.parse_args()
    mode = a.mode
    base = 'B1' if mode == 'B1' else ('B2' if mode == 'B2' else 'B3')
    gen_opts = {'compile': base == 'B3' and mode not in ('B3_nocompile', 'B3_nosplit')}
    graph = mode in ('B3', 'B3_nocompile')
    if mode == 'B3_nosplit':
        gen_opts['split'] = False
    if mode == 'B3_sparse':
        gen_opts['sparse'] = True
    if mode == 'B3_chunk':
        gen_opts['chunk_rows'] = 1 << 17
    res = {'mode': mode, 'base': base, 'graph': graph, 'gen_opts': gen_opts, 'versions': E.versions(), 'ckpt': a.ckpt,
           'ckpt_sha256': __import__('hashlib').sha256(Path(a.ckpt).read_bytes()).hexdigest(), 'quick': a.quick}
    res['contention_before'] = None if a.no_contention_check else BN.contention()
    T = {}
    t0 = time.perf_counter()
    rt = R.LR3(a.ckpt, base, graph=graph, gen_opts=gen_opts, timings=T)
    rt.init_state(use_npz_relation=True)
    E.sync(); t = time.perf_counter()
    rt.op_static(1, 9400)
    E.sync(); T['init_first_frame_ms'] = 1e3 * (time.perf_counter() - t)
    T['init_total_ms'] = 1e3 * (time.perf_counter() - t0)
    res['init'] = T
    res['geometry_identity'] = rt.geo_identity
    R_ = reps_for(base if mode != 'B1' else 'B1', a.quick)
    ops = {}
    for spp in (1, 4):
        seed = [9500]

        def nxt():
            seed[0] += 1
            return seed[0]
        for name, fn, n in (('static', lambda: rt.op_static(spp, nxt()), R_['static']),
                            ('source_update', lambda: rt.op_source_update(spp, nxt()), R_['source']),
                            ('full_recompute', lambda: rt.op_full_recompute(spp, nxt()), R_['full'])):
            BN.torch_mem(reset=True)
            u0 = BN.nvsmi()[1]
            s0 = rt.syncs
            cold, ms = BN.time_op(fn, E.sync, n)
            ops[f'{name}_{spp}spp'] = {'cold_ms': cold, **BN.stats(ms), 'samples_ms': ms, 'mem': BN.torch_mem(),
                                       'nvsmi_used_mib_before': u0, 'nvsmi_used_mib_after': BN.nvsmi()[1],
                                       'syncs_per_op': (rt.syncs - s0) / (n + 6)}
            print(mode, name, spp, json.dumps({k: v for k, v in ops[f'{name}_{spp}spp'].items() if k not in ('samples_ms', 'mem')}), flush=True)
    res['ops'] = ops
    # persistent inventory (bytes)
    inv = {'model_params': sum(p.numel() * p.element_size() for p in rt.model.parameters()),
           'model_buffers': sum(b.numel() * b.element_size() for b in rt.model.buffers()),
           'relation_hit_dbin': rt.gs.hit.numel() * rt.gs.hit.element_size() + rt.gs.dbin.numel() * rt.gs.dbin.element_size(),
           'table_B': rt.B.numel() * 4, 'source_s': rt.s.numel() * 4}
    if rt.f is not None:
        inv['factors'] = sum(v.numel() * v.element_size() for v in rt.f.values())
    if rt.gen is not None and rt.gen.cache is not None:
        inv['gen_cache'] = sum((v.numel() * v.element_size()) if not v.is_sparse_csr else (v.values().numel() * 4 + v.col_indices().numel() * 8 + v.crow_indices().numel() * 8)
                               for v in rt.gen.cache.values())
    w4 = [R.dr.width(getattr(rt.ctx, k)) * 4 for k in ('PTB', 'TV0', 'TE1', 'TE2', 'TCDF', 'TOFF', 'TCNT', 'FOFF', 'FCLS', 'KEYS', 'KFRONT', 'KBACK')]
    inv['drjit_tables'] = int(sum(w4) + R.dr.width(rt.ctx.TKEY) * 8 + sum(R.dr.width(x) * 4 for x in list(rt.ctx.US) + list(rt.ctx.UP)))
    res['persistent_bytes'] = inv
    res['final_mem'] = BN.torch_mem()
    res['contention_after'] = None if a.no_contention_check else BN.contention()
    res['uncontended'] = None if res['contention_before'] is None else bool(res['contention_before']['ok'] and res['contention_after']['ok'])
    BN.jdump(res, a.out)
    print('DONE', mode, a.out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
