"""WL116 Stage H cost accounting (protocol stage_H; local RTX 5080, Mitsuba 3.5.1 / Dr.Jit 0.4.6 unoptimised experiment-local runtime,
measured with the GPU otherwise idle; same harness as WL115 cost115 for OB1 / B1 / CAR1, plus CAM1 and the hypothetical explicit joint
(Ka = 8) physical form).
  python cost116.py ROOT -> ROOT/analysis/cost.json
"""
import json, os, statistics, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_fd114', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro86', HERE.parent / 'ecro_material100'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402


def med(fn, n=10, warm=2):
    import torch
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return {'median_ms': 1e3 * statistics.median(ts), 'p90_ms': 1e3 * sorted(ts)[int(0.9 * (len(ts) - 1))]}


def main(root):
    root = Path(root)
    import torch
    import tracer116 as T6
    import candidate115 as CA
    import geomdesc115 as GD
    import model86 as M
    import model113 as M3
    import model115 as MC
    import model116 as MM
    import stageC116 as SC
    T, PT, dr = T6.T, T6.PT, T6.dr
    rung = SC.selection(); J = T6.nbasis(rung)
    out = {'runtime_note': 'Dr.Jit 0.4.6 re-traces every launch; latencies include Python tracing (experiment-local runtime, not an optimised renderer)',
           'rung': rung, 'J': J}
    geom, lc = C.C115.fixture('F0'); light = PT.Lights(lc)
    geom2 = C.C115.with_sphere(geom, 0.9, 0.4, 0.01)
    cam = dict(C.C113.V0_CAM, res=C.RES)
    arms = {'OB1': (C.WL114_ROOT / 'stageC' / 'OB1' / 'model.pt', 'coarse'), 'B1': (C.WL114_ROOT / 'stageC' / 'B1' / 'model.pt', 'dense'),
            'CAR1': (C.WL115_ROOT / 'stageC' / 'CAR1' / 'model.pt', 'car'), 'CAM1': (root / 'stageD' / 'CAM1' / 'model.pt', 'carm')}
    out['arms'] = {}
    for name, (path, kind) in arms.items():
        model = {'coarse': M.ECRO, 'dense': M3.ECROL4, 'car': MC.ECROCAR, 'carm': lambda: MM.ECROCARM(rung)}[kind]().cuda()
        model.mat_states = torch.as_tensor(T.C100.materials('sss'), device='cuda')
        model.load_state_dict(torch.load(path, map_location='cuda')); model.eval()
        row = {'params': int(sum(x.numel() for x in model.parameters()))}

        def prepare(g):
            ctx = T6.Ctx116(g, 'C')
            hit, bn, _ = ctx.state_rays(); gs = M.GeoState(ctx.G, hit, bn, torch.device('cuda'))
            src = torch.as_tensor(ctx.source(light), device='cuda').unsqueeze(0)
            extra = {}
            if kind != 'coarse':
                gs.sup = torch.arange(1270, device='cuda'); gs.desc = torch.as_tensor(ctx.vhs(), device='cuda')
            if kind in ('car', 'carm'):
                w, pids, m = CA.support(ctx)
                cd = np.concatenate([GD.vhs_k(ctx, 16, pids), GD.prox_other(ctx, 16, pids=pids, ells=(CA.ELL,))], -1)
                loc = -np.ones(1270, np.int64); loc[pids] = np.arange(len(pids)); ap, asub = np.nonzero(w > 0)
                gs.act_pid = torch.as_tensor(ap, device='cuda'); gs.act_sub = torch.as_tensor(asub, device='cuda')
                gs.cdesc = torch.as_tensor(cd[loc[ap][:, None], CA.child_index_maps()[asub]], device='cuda')
                extra = {'w': w, 'pids': pids, 'ap': ap, 'asub': asub, 'loc': loc}
            dr.sync_thread()
            return ctx, gs, src, extra
        ctx, gs, src, extra = prepare(geom)
        torch.cuda.reset_peak_memory_stats()

        def gen():
            with torch.no_grad():
                f = model.factors(gs)
                if kind == 'coarse':
                    return model.apply(f, gs, src), None, None, None
                if kind == 'dense':
                    B, Bs = model.outputs(f, gs, src); return B, Bs, None, None
                B, Bs, Bc = model.outputs_car(f, gs, src)
                return B, Bs, Bc, f.get('g_ch')
        B, Bs, Bc, G = gen()
        row['table_floats'] = int(B.numel() + (Bs.numel() if Bs is not None else 0) + (Bc.numel() if Bc is not None else 0) + (G.numel() if G is not None else 0))
        row['table_mib'] = row['table_floats'] * 4 / 2 ** 20
        if kind in ('car', 'carm'):
            row['active_cells'] = int(len(extra['ap'])); row['support_patches'] = int(len(extra['pids']))
            row['child_table_mib'] = Bc.numel() * 4 / 2 ** 20
            row['modulation_coefficients_mib'] = (G.numel() * 4 / 2 ** 20) if G is not None else 0.
            row['metadata_mib'] = (extra['w'].nbytes + extra['pids'].nbytes + gs.cdesc.numel() * 4) / 2 ** 20
            # hypothetical explicit joint (Ka = 8) output on the same active children: 64 sub-bin values per (child, bin, colour)
            row['explicit_joint_ka8_child_floats'] = int(Bc.numel() // Bc.shape[0] * 64) if Bc is not None else None
            row['explicit_joint_ka8_mib'] = row['explicit_joint_ka8_child_floats'] * 4 / 2 ** 20
            row['angular_coefficients_vs_explicit_ka8'] = (G.numel() / (Bc[0].numel() * 64)) if G is not None else 0.
        row['generator'] = med(gen); row['generator_peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
        if kind in ('car', 'carm'):
            row['support_compute'] = med(lambda: CA.support(ctx), n=5, warm=1)
            row['child_descriptor_compute'] = med(lambda: (GD.vhs_k(ctx, 16, extra['pids']), GD.prox_other(ctx, 16, pids=extra['pids'], ells=(CA.ELL,))), n=5, warm=1)
        row['dense_descriptor_compute'] = med(lambda: ctx.vhs(), n=5, warm=1) if kind != 'coarse' else None
        if kind == 'coarse':
            rep = T.pc_uniform(np.repeat(B[0].float().cpu().numpy()[:, None], 16, 1), 4)
        elif kind == 'dense':
            rep = T.pc_uniform(Bs[0].float().cpu().numpy(), 4)
        else:
            T4 = Bs[0].float().cpu().numpy(); T16 = T.upsample(T4[extra['pids']], 4, 16).copy(); bc = Bc[0].float().cpu().numpy()
            Gf = None
            if kind == 'carm':
                A_, _, _ = T6.subbin_design(rung, 8); ident = np.linalg.lstsq(A_, np.ones(A_.shape[0]), rcond=None)[0].astype(np.float32)
                Gf = np.broadcast_to(ident, (len(extra['pids']), 256, T6.NB, 3, J)).copy(); gch = G.float().cpu().numpy()
            for a_, (p, s) in enumerate(zip(extra['ap'], extra['asub'])):
                T16[extra['loc'][p], CA.child_index_maps()[s]] = bc[a_]
                if Gf is not None:
                    Gf[extra['loc'][p], CA.child_index_maps()[s]] = gch[a_]
            rep = CA.rep(T4, T16, extra['w'], extra['pids']) if kind == 'car' else T6.mod_rep(T4, T16, extra['w'][extra['pids']], extra['pids'], Gf, rung)
        for spp in (1, 16):
            row[f'frame_512_{spp}spp'] = med(lambda: ctx.readout_multi(light, cam, C.RES, spp, 11670001, {'x': rep}, b=min(spp, 16)), n=6)
        torch.cuda.synchronize()

        def update():
            c2, g2, s2, ex2 = prepare(geom2)
            with torch.no_grad():
                f = model.factors(g2)
                o = model.apply(f, g2, s2) if kind == 'coarse' else (model.outputs(f, g2, s2) if kind == 'dense' else model.outputs_car(f, g2, s2))
            dr.sync_thread(); return o
        row['edit_to_table'] = med(lambda: update(), n=5, warm=1)
        tj = {'OB1': C.WL114_ROOT, 'B1': C.WL114_ROOT, 'CAR1': C.WL115_ROOT}.get(name)
        tj = (tj / 'stageC' / name / 'training.json') if tj else (root / 'stageD' / name / 'training.json')
        t = json.loads(tj.read_text()); row['training_s'] = t['train_s']; row['training_peak_mib'] = t['peak_mib']
        out['arms'][name] = row
        print('COST', name, json.dumps(row), flush=True)
        del model, ctx, gs, rep
        import gc; gc.collect(); torch.cuda.empty_cache()
    a, c = out['arms']['CAM1'], out['arms']['CAR1']
    E = {'E1_angular_coeffs_le_25pct_explicit': a['angular_coefficients_vs_explicit_ka8'] <= 0.25,
         'E2_generator_le_1.25x_CAR': a['generator']['median_ms'] <= 1.25 * c['generator']['median_ms'],
         'E3_frame_1spp_le_1.10x_CAR': a['frame_512_1spp']['median_ms'] <= 1.10 * c['frame_512_1spp']['median_ms'],
         'E4_edit_le_1.25x_CAR': a['edit_to_table']['median_ms'] <= 1.25 * c['edit_to_table']['median_ms']}
    out['acceptance'] = {k: bool(v) for k, v in E.items()}; out['RUNTIME_PRACTICAL_RELATIVE'] = bool(all(E.values()))
    d116 = root / 'stageD' / 'd116'
    out['dataset_bytes_D116'] = int(sum(p.stat().st_size for p in d116.rglob('g*.npz'))) if d116.exists() else None
    C.jd(out, root / 'analysis' / 'cost.json')
    print(json.dumps(out['acceptance']), out['RUNTIME_PRACTICAL_RELATIVE'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    sys.stdout.flush(); os._exit(0)
