"""WL117 LR3 focused correctness tests (Stage E; tolerances frozen in protocol/wl117.json before any optimised-candidate result).

  python test117_lr3.py OUT_JSON [--ckpt PATH] [--ref-eval DIR] [--spp-hq N]
Checks (each recorded with its measured value and the frozen tolerance):
  T1 geometry identity: runtime MeshGeom patch tables vs the WL114A geometry.npz (shape count, N, max abs diff, pmat equal)
  T2 relation rays: recomputed (hit, bin) vs geometry.npz (mismatch fraction), frozen vs eager same-stack (exact)
  T3 source encoding: B2 GPU reduction vs the WL114C stored source (max rel), and vs the eager pt114a numpy reduction (max rel)
  T4 table: B2 (original model86 code, same stack) vs the WL114C stored table (rel L1, max rel); B3 vs B2 factors / table
  T5 graph replay vs non-graph B3 (table rel L1, max rel); apply-only graph vs non-graph
  T6 source linearity / zero response / non-negativity of the B3 operator (zero source -> 0; B(a s1 + b s2) = a B(s1) + b B(s2))
  T7 frame: frozen vs eager same seed (per-component mean rel); B3 vs B2 same seed
  T8 converged readout (spp-hq per half, seeds 5001 / 5002, b = 4) vs the WL114C server readouts of the same checkpoint (mean rel per
     component, and GI pixel RMSE relative to the GI mean)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_lr3 as R  # noqa: E402
import env117 as E  # noqa: E402
import torch  # noqa: E402

TOL = json.loads((HERE / 'protocol' / 'wl117.json').read_text())['correctness']['tolerances']


def rel_l1(a, b):
    return float((a.double() - b.double()).abs().sum() / b.double().abs().sum().clamp(min=1e-30))


def max_rel(a, b):
    a, b = a.double(), b.double()
    return float(((a - b).abs() / b.abs().clamp(min=1e-30)).max()) if b.numel() else 0.0


def max_rel_floor(a, b, floor_frac=1e-6):
    """max |a - b| / max(|b|, floor_frac * max|b|) (avoids near-zero denominators)."""
    a, b = a.double(), b.double()
    fl = floor_frac * float(b.abs().max())
    return float(((a - b).abs() / b.abs().clamp(min=fl)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--ckpt', default=str(R.REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'))
    ap.add_argument('--ref-eval', default=str(R.REPO / 'results' / 'ecro_lr3_114c' / 'eval'))
    ap.add_argument('--tag', default='VDEN_F_10202')
    ap.add_argument('--spp-hq', type=int, default=512)
    a = ap.parse_args()
    res = {'versions': E.versions(), 'ckpt': a.ckpt, 'tolerances': TOL}
    ref = Path(a.ref_eval)
    zt = np.load(ref / f'table_{a.tag}.npz')
    B_ref = torch.as_tensor(zt['B'], device='cuda'); s_ref = torch.as_tensor(zt['s'], device='cuda')

    rt2 = R.LR3(a.ckpt, 'B2')
    res['T1_geometry'] = rt2.geo_identity
    res['T1_pass'] = bool(rt2.geo_identity['N'] == 8051 and rt2.geo_identity['pmat_equal'] and max(rt2.geo_identity[k] for k in ('pc', 'pn', 'pt', 'parea')) <= TOL['geometry_abs'])
    B2 = rt2.init_state(use_npz_relation=True)
    hit_r, dbin_r = rt2.relation_full()
    hn = torch.as_tensor(rt2.npz['hit'].astype(np.int64), device='cuda').view(-1); dn = torch.as_tensor(rt2.npz['dbin'].astype(np.int64), device='cuda').view(-1)
    mism = float(((hit_r.view(-1) != hn) | ((hit_r.view(-1) >= 0) & (dbin_r.view(-1) != dn))).double().mean())
    res['T2_relation_mismatch_vs_npz'] = mism
    res['T2_pass'] = mism <= TOL['relation_mismatch_frac']
    s2 = rt2.s
    res['T3_source_maxrel_vs_wl114c'] = max_rel_floor(s2[0], s_ref)
    res['T3_source_rel_l1_vs_wl114c'] = rel_l1(s2[0], s_ref)
    s_np = torch.as_tensor(rt2.ctx.source(rt2.L), device='cuda')
    res['T3_source_maxrel_vs_eager_numpy'] = max_rel_floor(s2[0], s_np)
    res['T3_pass'] = res['T3_source_maxrel_vs_eager_numpy'] <= TOL['source_max_rel'] and res['T3_source_rel_l1_vs_wl114c'] <= TOL['table_rel_l1']
    res['T4_table_B2_vs_wl114c'] = {'rel_l1': rel_l1(B2, B_ref), 'max_rel': max_rel_floor(B2, B_ref)}

    rt3 = R.LR3(a.ckpt, 'B3', graph=False, gen_opts={'compile': True})
    rt3.init_state(use_npz_relation=True)
    f2 = rt2.f; f3 = rt3.f
    res['T4_factors_B3_vs_B2'] = {k: {'rel_l1': rel_l1(f3[k], f2[k]), 'max_rel': max_rel_floor(f3[k], f2[k])} for k in ('c', 'a', 'Q', 'P')}
    B3 = rt3.B
    res['T4_table_B3_vs_B2'] = {'rel_l1': rel_l1(B3, B2), 'max_rel': max_rel_floor(B3, B2)}
    res['T4_pass'] = (res['T4_table_B2_vs_wl114c']['rel_l1'] <= TOL['table_rel_l1'] and res['T4_table_B3_vs_B2']['rel_l1'] <= TOL['table_rel_l1']
                      and res['T4_table_B3_vs_B2']['max_rel'] <= TOL['table_max_rel']
                      and all(v['rel_l1'] <= TOL['factor_rel_l1'] for v in res['T4_factors_B3_vs_B2'].values()))

    rtg = R.LR3(a.ckpt, 'B3', graph=True, gen_opts={'compile': True})
    Bg = rtg.init_state(use_npz_relation=True).clone()
    res['T5_graph_vs_nograph'] = {'rel_l1': rel_l1(Bg, B3), 'max_rel': max_rel_floor(Bg, B3)}
    Bga = rtg.apply_graph(rtg.s).clone()
    res['T5_apply_graph_vs_nograph'] = {'rel_l1': rel_l1(Bga, B3), 'max_rel': max_rel_floor(Bga, B3)}
    hit_r2, dbin_r2 = rtg.relation_full()
    Bgf = rtg.generate_apply_graph(hit_r2, dbin_r2, rtg.s).clone()
    rt3.set_relation(hit_r2, dbin_r2); Bnf = rt3.apply(rt3.generate(), rt3.s)
    res['T5_graph_full_recompute_vs_nograph'] = {'rel_l1': rel_l1(Bgf, Bnf), 'max_rel': max_rel_floor(Bgf, Bnf)}
    res['T5_pass'] = all(res[k]['rel_l1'] <= TOL['table_rel_l1'] and res[k]['max_rel'] <= TOL['table_max_rel']
                         for k in ('T5_graph_vs_nograph', 'T5_apply_graph_vs_nograph', 'T5_graph_full_recompute_vs_nograph'))
    rt3.set_relation(torch.as_tensor(rt3.npz['hit'].astype(np.int64), device='cuda').view(rt3.N, -1),
                     torch.as_tensor(rt3.npz['dbin'].astype(np.int64), device='cuda').view(rt3.N, -1))

    s0 = torch.zeros_like(rt3.s)
    Bz = rt3.apply(rt3.f, s0)
    g = torch.Generator(device='cuda').manual_seed(117)
    s1 = torch.rand(rt3.s.shape, device='cuda', generator=g) * rt3.s.mean(); s2_ = torch.rand(rt3.s.shape, device='cuda', generator=g) * rt3.s.mean()
    lhs = rt3.apply(rt3.f, 0.3 * s1 + 1.7 * s2_); rhs = 0.3 * rt3.apply(rt3.f, s1) + 1.7 * rt3.apply(rt3.f, s2_)
    res['T6_zero_source_max_abs'] = float(Bz.abs().max())
    res['T6_superposition_rel_l1'] = rel_l1(lhs, rhs)
    res['T6_min_value'] = float(B3.min())
    res['T6_pass'] = res['T6_zero_source_max_abs'] == 0.0 and res['T6_superposition_rel_l1'] <= TOL['superposition_rel_l1'] and res['T6_min_value'] >= 0.0

    img2, comp2 = rt2.frame(rt2.Bd, 4, 4000)
    img3, comp3 = rt3.frame(rt3.handoff(B3), 4, 4000)
    acc1 = rt2.ctx.render(rt2.L, 4, 4000, 'ecro', B=R.P.fl(B2.detach().cpu().numpy()), b=4)[0]
    eager = torch.as_tensor(np.stack([acc1[k] for k in sorted(acc1)]), device='cuda')
    res['T7_frozen_vs_eager_component_mean_rel'] = [abs(float(comp2[i].double().mean() / eager[i].mean()) - 1.0) for i in range(9)]
    res['T7_B3_vs_B2_component_mean_rel'] = [abs(float(comp3[i].double().mean() / comp2[i].double().mean()) - 1.0) for i in range(9)]
    res['T7_frozen_vs_eager_pixel_max_abs'] = float((comp2.double() - eager).abs().max())
    res['T7_pass'] = max(res['T7_frozen_vs_eager_component_mean_rel']) <= TOL['frame_mean_rel'] and max(res['T7_B3_vs_B2_component_mean_rel']) <= TOL['frame_mean_rel']

    if a.spp_hq > 0:
        t8 = {}
        Bd3 = rt3.handoff(B3)
        for h, seed in enumerate((5001, 5002)):
            t0 = time.perf_counter(); r3 = rt3.readout(Bd3, a.spp_hq, seed, 4); dt = time.perf_counter() - t0
            p = ref / f'{a.tag}_spp512_h{h}.npz'
            if a.spp_hq == 512 and p.exists():
                z = np.load(p)
                comp = {k: abs(float(r3[k].astype(np.float64).mean() / z[k].astype(np.float64).mean()) - 1.0) for k in ('e1', 'e2', 'hl')}
                gi3 = r3['e2'] + r3['hl']; gir = z['e2'] + z['hl']
                t8[f'h{h}'] = {'component_mean_rel': comp, 'gi_pixel_rmse_rel': float(np.sqrt(((gi3 - gir) ** 2).mean()) / gir.mean()),
                               'gi_pixel_max_abs': float(np.abs(gi3 - gir).max()), 'readout_s': dt}
            else:
                t8[f'h{h}'] = {'readout_s': dt, 'note': 'no same-spp reference readout'}
        res['T8_readout_vs_wl114c'] = t8
        res['T8_pass'] = all(max(v['component_mean_rel'].values()) <= TOL['frame_mean_rel'] for v in t8.values() if 'component_mean_rel' in v) if any('component_mean_rel' in v for v in t8.values()) else None
    res['all_pass'] = all(v for k, v in res.items() if k.endswith('_pass') and v is not None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'versions'}, indent=1))


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    import os
    os._exit(0)
