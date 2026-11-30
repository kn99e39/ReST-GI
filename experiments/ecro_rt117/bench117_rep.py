"""WL117 F3 representation workloads (fixture F0, camera V0, 512^2; the cost115 edit) for OB1 / B1 (dense 4 x 4) / CAR1 (CAR-16).

  RT117_REP_STACK=new|orig python bench117_rep.py OUT_JSON [--arms OB1,B1,CAR1] [--quick]
new  : B1 (original model code, host 'pc' assembly, eager readout_multi) AND B3 (gen117, GPU assembly, frozen frame) on the WL117 stack,
       with equivalence checks (tables, frames) and generator substage profiles (instrumented, separate).
orig : B1 only on the original Mitsuba 3.5.1 / Dr.Jit 0.4.6 stack (renderer-stack control for cost115's numbers).
Timing: bench117.time_op (sync before / after), repetitions protocol wl117.json (generator 50, frame 50, edit 20; --quick: 3 / 3 / 2).
"""
import argparse, json, os, sys, statistics, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rt117_rep as RP  # noqa: E402
import bench117 as BN  # noqa: E402
import gen117 as G  # noqa: E402
torch, np, dr = RP.torch, RP.np, RP.dr


def rel_l1(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float((a - b).abs().sum() / b.abs().sum().clamp(min=1e-30))


def evprof(run, reps=10):
    per = {}
    for k in range(reps + 2):
        evs = []

        def ev(name):
            e = torch.cuda.Event(enable_timing=True); e.record(); evs.append((name, e))
        run(ev); torch.cuda.synchronize()
        if k < 2:
            continue
        for (n0, e0), (n1, e1) in zip(evs[:-1], evs[1:]):
            per.setdefault(n1, []).append(e0.elapsed_time(e1))
        per.setdefault('_total', []).append(evs[0][1].elapsed_time(evs[-1][1]))
    return {kk: statistics.median(v) for kk, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--arms', default='OB1,B1,CAR1'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--no-contention-check', action='store_true')
    a = ap.parse_args()
    stack = RP.STACK
    n_gen, n_frame, n_edit = (3, 3, 2) if a.quick else (50, 50, 20)
    res = {'stack': stack, 'mitsuba': RP.mi.__version__, 'drjit': dr.__version__, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
           'quick': a.quick, 'arms': {}}
    res['contention_before'] = None if a.no_contention_check else BN.contention()
    geom, lc = RP.C.fixture('F0'); light = RP.PT.Lights(lc)
    geom2 = RP.C.with_sphere(geom, 0.9, 0.4, 0.01)
    cam = dict(RP.C.C113.V0_CAM, res=RP.C.RES)
    sync = RP.sync
    for arm in a.arms.split(','):
        model, kind = RP.load_model(arm)
        row = {'kind': kind, 'params': int(sum(x.numel() for x in model.parameters()))}
        Tp = {}
        rep = RP.Rep(geom, model, kind, light, Tp)
        row['prepare_components_cold_ms'] = Tp
        # ---- B1 (original code path)
        BN.torch_mem(reset=True)
        cold, ms = BN.time_op(rep.generate_b1, sync, n_gen)
        row['B1_generator'] = {'cold_ms': cold, **BN.stats(ms), 'peak_mib': BN.torch_mem()['max_allocated_mib']}
        outs1 = rep.generate_b1()
        cold, ms = BN.time_op(lambda: rep.table_b1(outs1), sync, max(3, n_gen // 5))
        row['B1_table_assembly'] = {'cold_ms': cold, **BN.stats(ms)}
        t1 = rep.table_b1(outs1)
        cold, ms = BN.time_op(lambda: rep.frame_b1(t1, cam, RP.C.RES, 1, 11570001), sync, n_frame)
        row['B1_frame_512_1spp'] = {'cold_ms': cold, **BN.stats(ms)}

        def edit_b1():
            r2 = RP.Rep(geom2, model, kind, light, {})
            o = r2.generate_b1(); r2.table_b1(o)
        cold, ms = BN.time_op(edit_b1, sync, n_edit, warm=1)
        row['B1_edit_to_table'] = {'cold_ms': cold, **BN.stats(ms)}
        if stack == 'new':
            gen = G.Gen117(model, kind)
            BN.torch_mem(reset=True)
            cold, ms = BN.time_op(lambda: rep.generate_b3(gen), sync, n_gen)
            row['B3_generator'] = {'cold_ms': cold, **BN.stats(ms), 'peak_mib': BN.torch_mem()['max_allocated_mib']}
            gen_c = G.Gen117(model, kind, chunk_rows=1 << 17)
            BN.torch_mem(reset=True)
            cold, ms = BN.time_op(lambda: rep.generate_b3(gen_c), sync, max(3, n_gen // 5))
            row['B4_generator_chunked'] = {'cold_ms': cold, **BN.stats(ms), 'peak_mib': BN.torch_mem()['max_allocated_mib']}
            outs3 = rep.generate_b3(gen)
            # equivalence: factors / outputs
            chk = {}
            for i_, nm in enumerate(('B', 'B_sub', 'B_child')):
                if outs1[i_] is not None:
                    chk[f'{nm}_rel_l1'] = rel_l1(outs3[i_], outs1[i_])
                    fl = 1e-6 * float(outs1[i_].abs().max())
                    chk[f'{nm}_max_rel'] = float(((outs3[i_].double() - outs1[i_].double()).abs() / outs1[i_].double().abs().clamp(min=fl)).max())
            meta = rep.table_meta_b3()
            cold, ms = BN.time_op(lambda: rep.table_b3(outs3, meta), sync, n_gen)
            row['B3_table_assembly'] = {'cold_ms': cold, **BN.stats(ms)}
            flat3 = rep.table_b3(outs3, meta)
            flat1_from_b1 = torch.as_tensor(np.asarray(t1['T']), device=RP.DEV)
            flat3_from_b1 = rep.table_b3(outs1, meta)
            chk['assembly_same_inputs_max_abs'] = float((flat3_from_b1 - flat1_from_b1).abs().max())
            chk['table_rel_l1_B3_vs_B1'] = rel_l1(flat3, flat1_from_b1)
            Td = RP.R101.t2d(flat3)
            cold, ms = BN.time_op(lambda: rep.frame_b3(Td, cam, RP.C.RES, 1, 11570001), sync, n_frame)
            row['B3_frame_512_1spp'] = {'cold_ms': cold, **BN.stats(ms)}
            cold, ms = BN.time_op(lambda: rep.frame_b3(Td, cam, RP.C.RES, 4, 11570002), sync, max(5, n_frame // 2))
            row['B3_frame_512_4spp'] = {'cold_ms': cold, **BN.stats(ms)}
            # frame equivalence: frozen B3 frame on the B1 table vs eager readout_multi (same seed, spp 1)
            fz = rep.frame_b3(RP.R101.t2d(flat1_from_b1), cam, RP.C.RES, 1, 11570009)
            eg = rep.frame_b1(t1, cam, RP.C.RES, 1, 11570009)
            keys = sorted(['e10', 'e11', 'e12', 'e20', 'e21', 'e22', 'x|0', 'x|1', 'x|2'])
            fzd = {k: np.asarray(v, np.float64) for k, v in zip(keys, fz)}
            egd = {'e10': eg['e1'][..., 0], 'e11': eg['e1'][..., 1], 'e12': eg['e1'][..., 2], 'e20': eg['e2'][..., 0], 'e21': eg['e2'][..., 1],
                   'e22': eg['e2'][..., 2], 'x|0': eg['x'][..., 0], 'x|1': eg['x'][..., 1], 'x|2': eg['x'][..., 2]}
            chk['frame_frozen_vs_eager_mean_rel'] = {k: abs(float(fzd[k].mean() / egd[k].astype(np.float64).ravel().mean()) - 1.0) for k in keys}

            def edit_b3():
                r2 = RP.Rep(geom2, model, kind, light, {})
                o = r2.generate_b3(gen); r2.table_b3(o, r2.table_meta_b3())
            cold, ms = BN.time_op(edit_b3, sync, n_edit, warm=1)
            row['B3_edit_to_table'] = {'cold_ms': cold, **BN.stats(ms)}
            Te = {}
            RP.Rep(geom2, model, kind, light, Te)
            row['edit_components_ms_single'] = Te
            row['checks'] = chk
            row['profile_original'] = evprof(lambda ev: G.reference_profile(model, rep.gs, rep.src, ev, kind))
            row['profile_gen117'] = evprof(lambda ev: gen.profile(rep.gs, rep.src, ev))
            row['table_mib'] = {'coarse_B': outs3[0].numel() * 4 / 2 ** 20, 'B_sub': (outs3[1].numel() * 4 / 2 ** 20) if outs3[1] is not None else 0,
                                'B_child': (outs3[2].numel() * 4 / 2 ** 20) if outs3[2] is not None else 0, 'readout_pc': flat3.numel() * 4 / 2 ** 20}
            if kind == 'car':
                row['active_cells'] = int(len(rep.extra['ap'])); row['support_patches'] = int(len(rep.extra['pids']))
            del gen, gen_c
        res['arms'][arm] = row
        print('ARM', arm, json.dumps({k: (v.get('median_ms') if isinstance(v, dict) and 'median_ms' in v else None) for k, v in row.items()}), flush=True)
        del model, rep
        torch.cuda.empty_cache()
    res['contention_after'] = None if a.no_contention_check else BN.contention()
    res['uncontended'] = None if res['contention_before'] is None else bool(res['contention_before']['ok'] and res['contention_after']['ok'])
    BN.jdump(res, a.out)
    print('DONE', a.out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
