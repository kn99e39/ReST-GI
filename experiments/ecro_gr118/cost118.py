"""WL118 Stage A cost attribution on the WL117 optimised generator (compiled head rows; instrumented CUDA events; uncontended GPU).

  python cost118.py lr3 OUT_JSON [--ckpt PATH]            LR3 (WL114C VDEN F_10202, N = 8,051; same geometry: no LR3 edit exists)
  python cost118.py s86 OUT_JSON [--scale=s] [--case=sss]  scene86 (WL100 checkpoint), scale 1 / 1.5 / 2 / 3

Records
  * substage medians of gen117.profile with compile=True (the WL117 primary configuration of the head rows), reps 20;
  * row-subset cost of the dominant per-patch heads: c / a (compiled row function) and Q / P evaluated on n of N patch rows, including the
    row gather of the token part and the scatter of the results into the full factor buffers (what a selective head evaluation must pay),
    n / N in ROWS; one compiled shape per n (static shapes, as for a CUDA graph);
  * the same for the token pass (prepare + 3 rounds) for reference.
These are attribution numbers for the Stage B / C economics, not end-to-end edit latencies (those come from the Stage D runs).
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / 'ecro_rt117')); sys.path.insert(0, str(EXP / 'ecro_dyn101'))
ap = argparse.ArgumentParser()
ap.add_argument('what'); ap.add_argument('out'); ap.add_argument('--ckpt', default=None); ap.add_argument('--scale', type=float, default=1.0)
ap.add_argument('--case', default='sss'); ap.add_argument('--reps', type=int, default=20)
A = ap.parse_args()
if A.what == 'sss':
    import rt117_rep as RP  # noqa: E402
    import stageA118 as SA  # noqa: E402  (arm loader)
    torch = RP.torch
elif A.what == 's86':
    os.environ['FREEZE'] = '1'
    import seq101 as Q  # noqa: E402
    import rt117_sss as RS  # noqa: E402
    R = RS.R
    torch = R.torch
else:
    import rt117_lr3 as RL  # noqa: E402
    import env117 as E  # noqa: E402
    import torch  # noqa: E402
import gen117 as G  # noqa: E402
import bench117 as BN  # noqa: E402

ROWS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def ev_profile(run, reps):
    per = {}
    for i in range(reps + 3):
        evs = []

        def ev(name):
            e = torch.cuda.Event(enable_timing=True); e.record(); evs.append((name, e))
        run(ev); torch.cuda.synchronize()
        if i < 3:
            continue
        for (n0, e0), (n1, e1) in zip(evs[:-1], evs[1:]):
            per.setdefault(n1, []).append(e0.elapsed_time(e1))
        per.setdefault('_total', []).append(evs[0][1].elapsed_time(evs[-1][1]))
    return {k: statistics.median(v) for k, v in per.items()}


def timed(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ms.append(a.elapsed_time(b))
    return {'median_ms': statistics.median(ms), 'p90_ms': sorted(ms)[int(0.9 * (len(ms) - 1))], 'n': len(ms)}


@torch.no_grad()
def row_costs(gen, gs, reps):
    m, N, NB, d = gen.m, gs.N, gen.NB, gen.d
    t = gen.tokens(gs, gen.prepare(gs))
    tok_full = t @ gen.W_tok_ca.t()
    c_out = torch.empty(N, NB, 3 * m.R, device=t.device); a_out = torch.empty_like(c_out)
    Q_out = torch.empty(N, 3, m.RHO, m.R, device=t.device); P_out = torch.empty(N, 3, m.R, m.RHO, device=t.device)
    g = torch.Generator(device='cpu').manual_seed(11800)
    res = {}
    for fr in ROWS:
        n = max(1, int(round(fr * N)))
        idx = torch.randperm(N, generator=g)[:n].sort().values.to(t.device)

        def run():
            tok = t.index_select(0, idx) @ gen.W_tok_ca.t()
            cc, aa = gen._ca_fn(tok, gen.bin_ca)
            c_out.index_copy_(0, idx, cc); a_out.index_copy_(0, idx, aa)
            q, p = gen.heads_QP(t.index_select(0, idx))
            Q_out.index_copy_(0, idx, q); P_out.index_copy_(0, idx, p)
        res[f'{fr:g}'] = {'rows': n, **timed(run, reps)}
    res['full_heads_ca_QP'] = timed(lambda: (gen.heads_ca(t), gen.heads_QP(t)), reps)
    res['tokens_prepare_and_3_rounds'] = timed(lambda: gen.tokens(gs, gen.prepare(gs)), reps)
    return res


def main():
    G.assert_fp32_matmul()
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64          # one compiled shape per row count (static shapes)
    out = {'what': A.what, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__, 'contention_before': BN.contention()}
    if A.what == 'sss':                                         # refined path: SSS fixture state (development SEQ_A_lift state 0), per arm
        out['arms'] = {}
        seq = RP.C.sequences()['SEQ_A_lift']
        for arm in ('OB1', 'B1', 'CAR1'):
            model, kind = SA.load_arm(arm)
            Tp = {}
            rep = RP.Rep(seq['states'][0], model, kind, RP.PT.Lights(seq['light']), Tp)
            Tp2 = {}
            RP.Rep(seq['states'][0], model, kind, RP.PT.Lights(seq['light']), Tp2)     # warm prepare (second build)
            gs = rep.gs; gs.hit = gs.hit.long(); gs.dbin = gs.dbin.long()
            gen = G.Gen117(model, kind, compile=True)
            torch.cuda.reset_peak_memory_stats()
            out['arms'][arm] = {'kind': kind, 'prepare_eager_ms_cold': Tp, 'prepare_eager_ms_warm': Tp2,
                                'substages_compiled': ev_profile(lambda ev: gen.profile(gs, rep.src, ev), A.reps),
                                'peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20}
            print(arm, json.dumps({k: round(v, 3) for k, v in out['arms'][arm]['substages_compiled'].items()}), flush=True)
            del rep, gen
        out['contention_after'] = BN.contention()
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(A.out, 'w'), indent=1)
        print('DONE sss', flush=True)
        return
    if A.what == 'lr3':
        ck = A.ckpt or os.environ.get('WL117_LR3_CKPT', str(RL.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'))
        rt = RL.LR3(ck, 'B3', graph=False, gen_opts={'compile': True})
        rt.init_state(use_npz_relation=True)
        gs, s, gen = rt.gs, rt.s, rt.gen
        out.update({'ckpt': ck, 'N': int(rt.N), 'versions': E.versions()})
    else:
        Q.refine(R.S, A.scale)
        case, start, ev = Q.workload('V_SSS_TOUR' if A.case == 'sss' else 'V_NEAR_TOUR')
        model = R.load_model(case)
        rt = RS.RT117(start[0], case, model, start[1], graph=False, gen_opts={'compile': True})
        rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
        gs, s, gen = rt.gs, rt.source(), rt._gen
        out.update({'case': case, 'scale': A.scale, 'N': int(rt.N)})
    torch.cuda.reset_peak_memory_stats()
    out['substages_compiled'] = ev_profile(lambda ev: gen.profile(gs, s, ev), A.reps)
    out['peak_mib_profile'] = torch.cuda.max_memory_allocated() / 2 ** 20
    out['row_costs'] = row_costs(gen, gs, A.reps)
    out['contention_after'] = BN.contention()
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(A.out, 'w'), indent=1)
    print('DONE', A.what, A.scale, json.dumps({k: round(v, 3) for k, v in out['substages_compiled'].items()}), flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
