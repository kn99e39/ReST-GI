"""WL117 F1 / G scene86 timing (WL101 workloads and scaling) for B3 arms, with untimed equivalence checks against the original model86
generator on the same resident state, and an optional instrumented generator-substage profile.

  python run_b117.py <workload> <B3_full|B3_sel|B3_full_nograph|B3_full_nocompile> <out_stem> [--scale=s] [--profile=1]
  (B3 = CUDA graph + gen117 split heads + compiled head rows; nocompile = round 1)
Timing structure, parts, seeds, warm-up and static-frame loop are those of run_b101.py (WL101), so B3 is directly comparable with
the WL101 B_sel / B_full records produced by run_b101.py on the same machine.
"""
import hashlib, json, os, statistics, sys, time
import numpy as np

arm = sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'ecro_dyn101'))
os.environ['FREEZE'] = '1'
import seq101 as Q  # noqa: E402

wl, stem = sys.argv[1], sys.argv[3]
opt = {a.split('=')[0]: a.split('=')[1] for a in sys.argv[4:] if '=' in a}
scale = float(opt.get('--scale', 1.0))
import rt117_sss as RS  # noqa: E402
R = RS.R
import gen117 as G  # noqa: E402
Q.refine(R.S, scale)
torch, mi, dr = R.torch, R.mi, R.dr
G.assert_fp32_matmul()
snap0 = Q.gpu_snapshot()
case, start, ev = Q.workload(wl)
F = [(f['res'], f['spp']) for f in [Q.P['frame']['primary']] + Q.P['frame']['secondary']]
if scale != 1.0:
    F = F[:1]
full = arm.startswith('B3_full')
graph = not arm.endswith('nograph')
gen_opts = {'compile': not arm.endswith('nocompile')}
free0 = torch.cuda.mem_get_info()[0]
model = R.load_model(case)
cams = {r: dict(R.C100.P['datasets'][case]['camera'], res=r) for r in {r for r, _ in F}}
t_init = time.perf_counter()
rt = RS.RT117(start[0], case, model, start[1], graph=graph, gen_opts=gen_opts)
R.sync(); t_init = (time.perf_counter() - t_init) * 1e3
dr.set_flag(dr.JitFlag.KernelHistory, True)
rec = {'workload': wl, 'arm': arm, 'case': case, 'scale': scale, 'N': int(rt.N), 'state_rays': int(rt.N * R.K), 'freeze': R.FREEZE, 'graph': graph, 'gen_opts': gen_opts,
       'checkpoint_sha256': hashlib.sha256(open(R.ROOT100 / case / 'model.pt', 'rb').read()).hexdigest(),
       'versions': {'mitsuba': mi.__version__, 'drjit': dr.__version__, 'torch': torch.__version__}, 'gpu_name': torch.cuda.get_device_name(),
       'init_ms': t_init, 'snapshot_before': snap0, 'events': []}


class T:
    def __init__(self):
        self.t = {}; self.g = {}; self.cu = {}

    def __call__(self, name, fn):
        R.sync(); dr.kernel_history()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); a.record()
        r = fn()
        b.record(); R.sync()
        self.t[name] = (time.perf_counter() - t0) * 1e3
        self.g[name] = sum(float(h.get('execution_time', 0.0)) for h in dr.kernel_history())
        self.cu[name] = a.elapsed_time(b)
        return r


digests = {}
Bd = None
for i, (g, L, sid) in enumerate(ev):
    warm = i < Q.WARM
    tm = T()
    R.sync(); t0 = time.perf_counter()
    moved, g_old = tm('geometry_update', lambda: rt.set_geom(g))
    nd = tm('relation_update', lambda: rt.rebuild_state()) if full else tm('relation_update', lambda: rt.update_state(g_old, moved))
    tm('lights', lambda: rt.set_light(L))
    s = tm('source', lambda: rt.source())
    B, _ = tm('generator_apply', lambda: rt.respond(s))
    Bd = tm('table_handoff', lambda: R.t2d(B.view(-1)))
    res, spp = F[0]
    tm('frame', lambda: rt.frame(Bd, cams[res], res, spp, 9000 + i))
    R.sync(); total = (time.perf_counter() - t0) * 1e3
    e = {'i': i, 'state': sid, 'warm': warm, 'total_ms': total, 'parts_ms': dict(tm.t), 'drjit_gpu_ms': dict(tm.g), 'cuda_event_ms': dict(tm.cu),
         'dirty_rays': int(nd), 'moved': moved, 'secondary_frame_ms': {}}
    for (r2, s2) in F[1:]:
        t2 = T()
        t2('frame', lambda: rt.frame(Bd, cams[r2], r2, s2, 9100 + i))
        e['secondary_frame_ms'][f'{r2}x{s2}'] = t2.t['frame']
    # ---- untimed checks
    hb = rt.hit.cpu().numpy().astype(np.int16); db = rt.dbin.cpu().numpy().astype(np.uint8)
    dg = hashlib.sha256(hb.tobytes() + db.tobytes()).hexdigest()[:16]
    e['state_digest'] = dg
    e['revisit_digest_equal'] = (digests[sid] == dg) if sid in digests else None
    digests.setdefault(sid, dg)
    Bt = B.detach().clone()
    Bref = rt.respond_reference(s)
    e['table_rel_l1_vs_model86'] = float((Bt.double() - Bref.double()).abs().sum() / Bref.double().abs().sum())
    fl = 1e-6 * float(Bref.abs().max())
    e['table_max_rel_vs_model86'] = float(((Bt.double() - Bref.double()).abs() / Bref.double().abs().clamp(min=fl)).max())
    e['table_min'] = float(Bt.min())
    if not warm and i % 8 == 0 and scale == 1.0:
        f1 = rt.frame(R.t2d(Bt.view(-1)), cams[512], 512, 1, 7000 + i); f1 = [np.asarray(x, np.float64) for x in f1]
        f0 = rt.frame(R.t2d(Bref.view(-1)), cams[512], 512, 1, 7000 + i); f0 = [np.asarray(x, np.float64) for x in f0]
        e['frame_mean_rel_vs_model86'] = [abs(a.mean() / b.mean() - 1.0) if b.mean() != 0 else float(a.mean() != 0) for a, b in zip(f1, f0)]
    rec['events'].append(e)
    if i % 8 == 0 or i == len(ev) - 1:
        print(wl, arm, i, sid, round(total, 2), {k: round(v, 2) for k, v in tm.t.items()}, nd, round(e['table_rel_l1_vs_model86'], 9), flush=True)
rec['static_frame_ms'] = {}
for (r2, s2) in F:
    ts = []
    for j in range(Q.WARM + 24):
        t2 = T()
        t2('frame', lambda: rt.frame(Bd, cams[r2], r2, s2, 9500 + j))
        if j >= Q.WARM:
            ts.append(t2.t['frame'])
    rec['static_frame_ms'][f'{r2}x{s2}'] = Q.stats(ts)
rec['memory'] = {'torch_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'device_used_delta_mib': (free0 - torch.cuda.mem_get_info()[0]) / 2 ** 20,
                 'state_bytes_resident': int(rt.hit.numel() * 4 + rt.dbin.numel() * 4 + rt.seg.numel() * 4)}
rec['snapshot_after'] = Q.gpu_snapshot()
tim = [e for e in rec['events'] if not e['warm']]
rec['summary'] = {'total_ms': Q.stats([e['total_ms'] for e in tim]),
                  'parts_ms': {k: Q.stats([e['parts_ms'][k] for e in tim]) for k in tim[0]['parts_ms']},
                  'drjit_gpu_ms': {k: Q.stats([e['drjit_gpu_ms'][k] for e in tim]) for k in tim[0]['drjit_gpu_ms']},
                  'cuda_event_ms': {k: Q.stats([e['cuda_event_ms'][k] for e in tim]) for k in tim[0]['cuda_event_ms']},
                  'dirty_rays': Q.stats([e['dirty_rays'] for e in tim]),
                  'table_rel_l1_vs_model86_max': max(e['table_rel_l1_vs_model86'] for e in rec['events']),
                  'table_max_rel_vs_model86_max': max(e['table_max_rel_vs_model86'] for e in rec['events']),
                  'dynamic_frame_ms': {f'{r}x{s}': Q.stats([sum(v for k, v in e['parts_ms'].items() if k != 'frame') +
                                                            (e['parts_ms']['frame'] if (r, s) == F[0] else e['secondary_frame_ms'][f'{r}x{s}'])
                                                            for e in tim]) for (r, s) in F}}
if opt.get('--profile') == '1':                                    # instrumented, after the timed sequence
    def evprof(run, reps=10):
        per = {}
        for k in range(reps + 2):
            evs = []

            def evf(name):
                ee = torch.cuda.Event(enable_timing=True); ee.record(); evs.append((name, ee))
            run(evf); torch.cuda.synchronize()
            if k < 2:
                continue
            for (n0, e0), (n1, e1) in zip(evs[:-1], evs[1:]):
                per.setdefault(n1, []).append(e0.elapsed_time(e1))
            per.setdefault('_total', []).append(evs[0][1].elapsed_time(evs[-1][1]))
        return {kk: statistics.median(v) for kk, v in per.items()}
    rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
    s = rt.source()
    torch.cuda.reset_peak_memory_stats()
    rec['profile_original'] = evprof(lambda ev_: G.reference_profile(model, rt.gs, s, ev_, 'coarse'))
    rec['profile_original_peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    gen = G.Gen117(model, 'coarse', **gen_opts)
    torch.cuda.reset_peak_memory_stats()
    rec['profile_gen117'] = evprof(lambda ev_: gen.profile(rt.gs, s, ev_))
    rec['profile_gen117_peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    hit = rt.gs.hit; ok = hit >= 0
    key = torch.unique(torch.arange(rt.N, device=hit.device).view(rt.N, 1).expand_as(hit)[ok] * rt.N + hit[ok])
    rec['relation_structure'] = {'N': rt.N, 'rays': int(hit.numel()), 'valid_rays': int(ok.sum()), 'nonzeros_Ft': int(key.numel()),
                                 'density': float(key.numel() / rt.N ** 2)}
os.makedirs(os.path.dirname(stem) or '.', exist_ok=True)
json.dump(rec, open(stem + '.json', 'w'), indent=1)
print('DONE', wl, arm, json.dumps({k: round(v['median'], 2) for k, v in rec['summary']['dynamic_frame_ms'].items()}), flush=True)
os._exit(0)
