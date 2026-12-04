"""WL117 round 2 (dev): compiled head evaluation vs gen117 round 1 on LR3 - factor / table equivalence (frozen tolerances), substage
time of the directional heads, CUDA-graph capture of the compiled program.  python test117_compile.py OUT_JSON"""
import json, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402
import env117 as E  # noqa: E402
import gen117 as G  # noqa: E402
import bench117 as BN  # noqa: E402
import torch  # noqa: E402

TOL = json.loads((HERE / 'protocol' / 'wl117.json').read_text())['correctness']['tolerances']


def rl1(a, b):
    return float((a.double() - b.double()).abs().sum() / b.double().abs().sum())


def mrel(a, b):
    fl = 1e-6 * float(b.abs().max())
    return float(((a.double() - b.double()).abs() / b.double().abs().clamp(min=fl)).max())


def main():
    out = {'versions': E.versions()}
    rt = R.LR3(str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'), 'B2')
    rt.init_state(use_npz_relation=True)
    gs, s, m = rt.gs, rt.s, rt.model
    g1 = G.Gen117(m, 'coarse')
    g2 = G.Gen117(m, 'coarse', compile=True)
    t = time.perf_counter(); f2 = g2.factors(gs); E.sync(); out['compile_first_call_s'] = time.perf_counter() - t
    f1 = g1.factors(gs)
    out['factors_compile_vs_round1'] = {k: {'rel_l1': rl1(f2[k], f1[k]), 'max_rel': mrel(f2[k], f1[k])} for k in ('c', 'a', 'Q', 'P')}
    fo = rt.f                                                        # original model86 factors (B2)
    out['factors_compile_vs_model86'] = {k: {'rel_l1': rl1(f2[k], fo[k]), 'max_rel': mrel(f2[k], fo[k])} for k in ('c', 'a', 'Q', 'P')}
    B2c = g2.apply(f2, gs, s)[0]
    out['table_compile_vs_model86'] = {'rel_l1': rl1(B2c, rt.B), 'max_rel': mrel(B2c, rt.B)}
    out['pass'] = (all(v['rel_l1'] <= TOL['factor_rel_l1'] for v in out['factors_compile_vs_model86'].values())
                   and out['table_compile_vs_model86']['rel_l1'] <= TOL['table_rel_l1'] and out['table_compile_vs_model86']['max_rel'] <= TOL['table_max_rel'])
    for name, gen in (('round1', g1), ('compile', g2)):
        ts = []
        t_ = gen.tokens(gs, gen.prepare(gs))
        for i in range(12):
            E.sync(); a = time.perf_counter(); gen.heads_ca(t_); E.sync()
            if i >= 2:
                ts.append(1e3 * (time.perf_counter() - a))
        out[f'heads_ca_ms_{name}'] = statistics.median(ts)
        ts = []
        for i in range(12):
            E.sync(); a = time.perf_counter(); gen.apply(gen.factors(gs), gs, s); E.sync()
            if i >= 2:
                ts.append(1e3 * (time.perf_counter() - a))
        out[f'generator_apply_ms_{name}'] = statistics.median(ts)
    try:
        def full(hit, dbin, s):
            g_ = M_GS(gs, hit, dbin)
            c = g2.prepare(g_); f = g2.factors(g_, c)
            return (g2.apply(f, g_, s, c)[0].contiguous(),)
        prog = G.GraphProgram(full, {'hit': gs.hit, 'dbin': gs.dbin, 's': s})
        Bg = prog(hit=gs.hit, dbin=gs.dbin, s=s)[0].clone()
        out['graph_compile_vs_model86'] = {'rel_l1': rl1(Bg, rt.B), 'max_rel': mrel(Bg, rt.B)}
        ts = []
        for i in range(12):
            E.sync(); a = time.perf_counter(); prog(hit=gs.hit, dbin=gs.dbin, s=s); E.sync()
            if i >= 2:
                ts.append(1e3 * (time.perf_counter() - a))
        out['graph_compile_full_ms'] = statistics.median(ts)
    except Exception as e:                                             # noqa: BLE001
        out['graph_compile_error'] = repr(e)
    out['note'] = 'dev measurement on a possibly shared GPU; not primary timing'
    BN.jdump(out, sys.argv[1])
    print(json.dumps({k: v for k, v in out.items() if k != 'versions'}, indent=1))


def M_GS(gs, hit, dbin):
    g = R.M.GeoState.__new__(R.M.GeoState)
    g.N, g.cen, g.nrm, g.tan, g.area, g.mat, g.hit, g.dbin = gs.N, gs.cen, gs.nrm, gs.tan, gs.area, gs.mat, hit, dbin
    return g


if __name__ == '__main__':
    main()
    sys.stdout.flush(); os._exit(0)
