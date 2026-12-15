"""WL133 functional (H2) workload: the WL126D Stage D E2 cohort chain on the frozen C1 checkpoints, profiled without changing any
statement of the chain (protocol prof133.json, workload W_F).

Legacy stack: external/8dna26/.venv-cu128 (Mitsuba 3.5.1, torch 2.8). Imports experiments/ecro_dft126d/render126d.py unchanged and
calls its own constructors / methods; the only new code is timing, memory and counting around those calls, plus an exact
re-statement of Sender.forward (kernels() then the two einsums) whose output is checked bitwise against Sender.forward.

  python h2_133.py MODE OUT_JSON [--quick]
  MODE  base     uninstrumented synchronised stage and end-to-end timing (primary timing)
        detail   CUDA-event substages, torch.profiler summaries, memory per stage, generated / consumed accounting, parity
        dynamic  light change (C0 LIGHT 119), geometry edit (E2_T1 EditCohort), camera re-evaluation with cached tables
        cold     cold process: import -> build -> first chain -> first readout launch (one-shot wall times)
        nsys     short NVTX-annotated steady-state loop for Nsight Systems (run under nsys)

Scope (reported, not changed): the learned chain exists only for the E2P cohort (its sender patches and 16 Lambert receivers); the
rest of the E2 frame is the native ECRO (REST + TAIL) of the WL125B glossy checkpoint. The Cohort constructor also builds the physical
half-B reference banks and the C1 sender-query geometry, which are reference / training structures, not part of a deployed chain.
"""
import gc, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common133 as C  # noqa: E402

DFT = C.EXP / 'ecro_dft126d'
sys.path.insert(0, str(DFT))
os.chdir(C.REPO)                                   # render126d / workload126d resolve results/... relative paths from the repo root
import torch  # noqa: E402
import render126d as RD  # noqa: E402
import learn126d as L  # noqa: E402
import workload126d as W  # noqa: E402
from ports126 import configure  # noqa: E402
import pt86  # noqa: E402

dr, mi = RD.dr, RD.mi
NB, KA = RD.NB, RD.KA
ARMS = ['D1_SS', 'D3_FF', 'D4_FF_native', 'D4_SS_native', 'D2_FF_r16', 'D2_FF_r256']
SEED = 1268101


def sync():
    dr.sync_thread()
    torch.cuda.synchronize()


def setup():
    configure()
    full = json.loads((DFT / 'protocol126D.json').read_text())
    proto = full['stageD']
    c0p = dict(full['stageC0'], dev_banks=0)
    c0_root = Path(full['stageC1']['c0_root'])
    specs = {s['view']: s for s in proto['views']}
    # WL126D's per-launch Throttle must be inactive (module default: no control file, duty 1,
    # no torch memory fraction); its begin / end synchronisations stay as historical behaviour.
    assert RD.TH.path is None and RD.TH.duty == 1.0 and RD.TH.fraction is None, 'WL126D throttle active'
    return full, proto, c0p, c0_root, specs


def build_timed(c0p, c0_root, rec, mt=None, geometry='E2_T0', base=None):
    """render126d.build() for E2P, statement by statement, each part timed (one-shot) and memory-tracked."""
    run = (lambda n, f: mt.run(n, f)) if mt is not None else (lambda n, f: f())

    def tm(name, f):
        sync(); t = time.perf_counter()
        out = run(name, f)
        sync(); rec[name] = 1e3 * (time.perf_counter() - t)
        return out
    fam = RD.FAMILY_OF['E2P']
    if geometry == 'E2_T0':
        co = tm('cohort_total_ms', lambda: W.Cohort(RD.FAMILIES[fam]['tag'], 'stress', c0p, False))
        g = tm('group_c0_ms', lambda: L.Group(co, [fam], c0_root, c0p['seed_base']))
    else:
        co0, g = base['co'], base['g']
        co = tm('edit_cohort_total_ms', lambda: RD.EditCohort('E2_T1', 'E2_T0', co0.patches, co0.recv, c0p))
    lut = {int(q): i for i, q in enumerate(co.patches)}
    cd = tm('dense_coupling_build_ms', lambda: RD.Coupling(co, co.halves[0]['banks'], 128, lut))
    nb = tm('native_relation_bank_ms', lambda: RD.native_banks(co.ctx, co.recv, co.patches))
    cn = tm('native_coupling_build_ms', lambda: RD.Coupling(co, [nb], KA, lut))
    ch = tm('chain_checkpoint_load_ms', lambda: RD.Chain(g, co, 'E2P', RD.C1_ROOT, {'dense': cd, 'native': cn}))
    return dict(co=co, g=g, ch=ch, cd=cd, cn=cn, nb=nb, lut=lut)


def bank_geometry_halfA(co, c0p, rec):
    """The dense coupling's geometry input alone: the m half-A banks of W.Cohort (same seeds), timed (one-shot)."""
    m = c0p['banks_per_half']['er']
    base = c0p['seed_base'] + W.PRIMARY.index(co.tag) * 1207723
    sync(); t = time.perf_counter()
    banks = [W.bank_geometry(co.ctx, co.recv, co.patches, base + k * 172279) for k in range(m)]
    sync(); rec['dense_bank_geometry_halfA_ms'] = 1e3 * (time.perf_counter() - t)
    rec['dense_banks_per_half'] = m
    same = all(np.array_equal(a['q'], b['q']) and np.array_equal(a['hit'], b['hit']) for a, b in zip(banks, co.halves[0]['banks']))
    del banks
    return same


def arm_parts(E, name):
    arm, coupling = RD.D_ARMS[name]
    fin, fout, _ = L.ARMS[arm]
    return E['ch'].snd[(arm, SEED)], E['ch'].cpl[coupling], E['ch'].rcv[fout], fin, fout


def sender_split(snd, xin):
    """Exact re-statement of learn126d.Sender.forward: kernels() (input independent) then the two contractions."""
    S, A = snd.kernels()
    Y = torch.einsum('oir,bijc->borjc', S, xin)
    return torch.einsum('borjc,jkrc->bokc', Y, A), S, A, Y


def chain_once(E, name, x):
    snd, cp, rcv, fin, fout = arm_parts(E, name)
    b = snd(x[fin])
    y = cp.couple(b, fout)
    e = cp.project(y, fout)
    return rcv(e, E['co'].albedo)


# ------------------------------------------------------------------------------------------------ readout
def native_and_reps(E, cfg, T_by_arm):
    nat = RD.NativeE2(E['co'].ctx, 1, cfg, E['co'].patches, E['co'].recv)
    reps, N = RD.native_reps(nat, 'er', E['co'].recv)
    for k, T in T_by_arm.items():
        p_, _ = RD.rows_from_T(T[0])
        reps[f'{k}|patch'] = RD.pc_rep(N, E['co'].recv, RD.expand_rows(p_))
    return nat, reps, N


def readout(E, cfg, cam, spec, reps_sub, spp, seed):
    return RD.er_render(E['co'].ctx, pt86.Lights(cfg), cam, spec['res'], spp, seed, reps=reps_sub, b=spec['b'])


# ------------------------------------------------------------------------------------------------ modes
def common_state(quick):
    full, proto, c0p, c0_root, specs = setup()
    spec = specs['E2_T0_fix']
    rec = {}
    E = build_timed(c0p, c0_root, rec)
    cfg = RD.view_light(spec, E['g'], None)
    cam = dict(pt86.S.FX['camera'], res=spec['res'])
    x, atoms = E['ch'].inputs('light', {'lights': cfg})
    return dict(full=full, proto=proto, c0p=c0p, c0_root=c0_root, specs=specs, spec=spec, E=E, cfg=cfg, cam=cam, x=x,
                atoms=atoms, build=rec)


def mode_base(a, out):
    P = C.protocol()['measurement']
    n = P['reps_quick'] if a.quick else P['reps']
    w = P['warmup']
    st = common_state(a.quick)
    E, x, cfg, cam, spec = st['E'], st['x'], st['cfg'], st['cam'], st['spec']
    res = {'build_one_shot_ms': st['build'], 'arms': {}, 'n': n, 'warmup': w}
    gate = C.gate()
    res['gate_before'] = gate
    kind_cfg = {'lights': cfg}
    s_enc, _, f_enc = C.time_block(lambda: E['ch'].inputs('light', kind_cfg), sync, w, n)
    res['encode_ms'] = s_enc
    with torch.no_grad():
        for name in ARMS:
            snd, cp, rcv, fin, fout = arm_parts(E, name)
            xin = x[fin]
            b = snd(xin); y = cp.couple(b, fout); e = cp.project(y, fout)
            r = {}
            r['sender_ms'], _, _ = C.time_block(lambda: snd(xin), sync, w, n)
            r['sender_kernels_only_ms'], _, _ = C.time_block(lambda: snd.kernels(), sync, w, n)
            S, A = snd.kernels()
            r['sender_contraction_only_ms'], _, _ = C.time_block(
                lambda: torch.einsum('borjc,jkrc->bokc', torch.einsum('oir,bijc->borjc', S, xin), A), sync, w, n)
            r['couple_ms'], _, _ = C.time_block(lambda: cp.couple(b, fout), sync, w, n)
            r['project_ms'], _, _ = C.time_block(lambda: cp.project(y, fout), sync, w, n)
            r['receiver_ms'], _, _ = C.time_block(lambda: rcv(e, E['co'].albedo), sync, w, n)
            r['receiver_weights_only_ms'], _, _ = C.time_block(lambda: rcv.weights(), sync, w, n)
            r['chain_end_to_end_ms'], _, _ = C.time_block(lambda: chain_once(E, name, x), sync, w, n)
            r['encode_plus_chain_ms'], _, _ = C.time_block(lambda: chain_once(E, name, E['ch'].inputs('light', kind_cfg)[0]), sync, w, n)
            res['arms'][name] = r
            C.jdump(res, out)
            print(name, json.dumps({k: round(v['median'], 4) for k, v in r.items()}), flush=True)
        # native E2 table (whole scene, WL125B glossy checkpoint via gen117 coarse) and camera readout
        T_by = {nm: chain_once(E, nm, x) for nm in ('D3_FF', 'D1_SS')}
        nat, reps, N = native_and_reps(E, cfg, T_by)
        res['native_table_ms'], _, _ = C.time_block(nat.frame, sync, w, n)
        res['native_N'] = int(N)
    nl = P['readout_launches_quick'] if a.quick else P['readout_launches']
    sets = {'low_only': [], 'native3': ['REST', 'TAIL', 'NC_patch'],
            'native3_plus_1_learned': ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch'],
            'native3_plus_2_learned': ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch', 'D1_SS|patch']}
    res['readout'] = {'launch_spp': spec['b'], 'res': spec['res']}
    for nm, keys in sets.items():
        sub = {k: reps[k] for k in keys}
        seeds = iter(range(7000, 7000 + 10 * (nl + w)))
        res['readout'][nm], _, _ = C.time_block(lambda: readout(E, cfg, cam, spec, sub, spec['b'], next(seeds)), sync, w, nl)
        print('readout', nm, round(res['readout'][nm]['median'], 2), flush=True)
    res['gate_after'] = C.gate(timeout_s=1)
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_detail(a, out):
    st = common_state(a.quick)
    E, x, cfg, cam, spec = st['E'], st['x'], st['cfg'], st['cam'], st['spec']
    P = C.protocol()['measurement']
    reps = P['event_reps']
    res = {'build_one_shot_ms': st['build']}
    res['bank_geometry_halfA_equals_cohort'] = bank_geometry_halfA(E['co'], st['c0p'], res['build_one_shot_ms'])
    # ---------------- workload sizes
    co, cd, cn = E['co'], E['cd'], E['cn']
    sz = {'cohort_sender_patches': int(len(co.patches)), 'cohort_receivers': int(len(co.recv)), 'source_patches': int(len(co.source_patches)),
          'light_atoms': int(len(st['atoms'][0])), 'bins': NB, 'local441_per_bin': 441,
          'x_functional_shape': list(x[True].shape), 'x_scalar_shape': list(x[False].shape),
          'dense_hits': int(len(cd.h_src)), 'native_hits': int(len(cn.h_src)),
          'dense_Qh_nnz': int(cd.Qh.values().numel()), 'native_Qh_nnz': int(cn.Qh.values().numel()),
          'dense_Pm_nnz': int(cd.Pm.values().numel()), 'dense_P1_nnz': int(cd.P1.values().numel()),
          'native_Pm_nnz': int(cn.Pm.values().numel()), 'native_P1_nnz': int(cn.P1.values().numel())}
    res['sizes'] = sz
    res['coupling_bytes'] = {'dense': cd.nbytes(), 'native': cn.nbytes()}
    # ---------------- generated vs consumed (per coupling)
    Pn = len(co.patches)
    util = {}
    for cname, cp in (('dense', cd), ('native', cn)):
        cols = cp.Qh.col_indices()
        ucols = torch.unique(cols)
        pair = cp.h_src * NB + cp.h_sb
        upair = torch.unique(pair)
        util[cname] = {'functional_coefficients_generated': int(Pn * NB * 441), 'functional_coefficients_read': int(ucols.numel()),
                       'functional_read_fraction': float(ucols.numel() / (Pn * NB * 441)),
                       'functional_reads_total': int(cols.numel()), 'functional_reads_per_unique': float(cols.numel() / max(1, ucols.numel())),
                       'scalar_bins_generated': int(Pn * NB), 'scalar_bins_read': int(upair.numel()),
                       'scalar_read_fraction': float(upair.numel() / (Pn * NB)),
                       'endpoint_evaluations': int(len(cp.h_src)), 'endpoints_per_unique_patch_bin': float(len(cp.h_src) / max(1, upair.numel())),
                       'receiver_nodes_seen_fraction': float(cp.seen.float().mean())}
    res['utilisation'] = util
    # ---------------- parameters / buffers / intermediate states per arm, events, memory, torch profiler
    arms = {}
    with torch.no_grad():
        for name in ARMS:
            snd, cp, rcv, fin, fout = arm_parts(E, name)
            xin = x[fin]
            mt = C.MemTrack(sync)
            b = mt.run('sender', lambda: snd(xin))
            b2, S, A, Y = sender_split(snd, xin)
            parity_split = float((b2 - b).abs().max())
            y = mt.run('couple', lambda: cp.couple(b, fout))
            e = mt.run('project', lambda: cp.project(y, fout))
            T = mt.run('receiver', lambda: rcv(e, co.albedo))
            r = {'sender_parameters': int(sum(p.numel() for p in snd.parameters())),
                 'sender_buffer_bytes': {k: C.nbytes(v) for k, v in snd.named_buffers()},
                 'receiver_parameters': int(sum(p.numel() for p in rcv.parameters())),
                 'receiver_buffer_bytes': {k: C.nbytes(v) for k, v in rcv.named_buffers()},
                 'state_bytes': {'x_in': C.nbytes(xin), 'sender_S_kernel': C.nbytes(S), 'sender_A_kernel': C.nbytes(A),
                                 'sender_Y_intermediate': C.nbytes(Y), 'b_outgoing': C.nbytes(b), 'y_delivered': C.nbytes(y),
                                 'e_incident': C.nbytes(e), 'T_out': C.nbytes(T)},
                 'shapes': {'x_in': list(xin.shape), 'S': list(S.shape), 'A': list(A.shape), 'Y': list(Y.shape), 'b': list(b.shape),
                            'y': list(y.shape), 'e': list(e.shape), 'T': list(T.shape)},
                 'memory_per_stage': mt.rows, 'sender_split_parity_maxabs': parity_split}
            # analytic multiply-add counts of the contractions
            o, i_, R_ = S.shape; Bb, _, ia, cc = xin.shape; _, oa, _, _ = A.shape
            r['macs'] = {'contraction_1': int(Bb * o * i_ * R_ * ia * cc), 'contraction_2': int(Bb * o * R_ * ia * oa * cc)}
            r['mlp_rows'] = {'S_pairs': int(o * i_), 'A_pairs': int(ia * oa) if snd.ang == 'full' else int(ia + oa)}

            def ev_run(ev):
                ev.mark('start')
                S_, A_ = snd.kernels(); ev.mark('sender_kernels')
                Y_ = torch.einsum('oir,bijc->borjc', S_, xin); ev.mark('sender_contraction_1')
                b_ = torch.einsum('borjc,jkrc->bokc', Y_, A_); ev.mark('sender_contraction_2')
                y_ = cp.couple(b_, fout); ev.mark('couple')
                e_ = cp.project(y_, fout); ev.mark('project')
                w_ = rcv.weights(); ev.mark('receiver_weights')
                T_ = torch.einsum('nj,brnc->brjc', w_, e_) * co.albedo[None, :, None, :]; ev.mark('receiver_contraction')
            r['events_ms'] = C.event_profile(ev_run, reps)
            r['torch_profiler'] = C.torch_prof(lambda: chain_once(E, name, x), sync)
            # parity: instrumented (events) vs plain chain
            T_plain = chain_once(E, name, x)
            ev = C.Events(); ev.mark('a'); T_ev = chain_once(E, name, x); ev.mark('b'); ev.durations()
            r['parity_instrumented_vs_plain_maxabs'] = float((T_ev - T_plain).abs().max())
            # run-to-run floor of the plain chain itself (sparse-CSR / float-atomic reductions are not bitwise deterministic)
            r['plain_run_to_run_maxabs'] = max(float((chain_once(E, name, x) - T_plain).abs().max()) for _ in range(5))
            r['T_maxabs'] = float(T_plain.abs().max())
            r['parity_ok'] = r['parity_instrumented_vs_plain_maxabs'] <= max(r['plain_run_to_run_maxabs'], 1e-6 * r['T_maxabs'])
            arms[name] = r
            del b, b2, S, A, Y, y, e, T
            torch.cuda.empty_cache()
            print(name, 'detail done', flush=True)
    res['arms'] = arms
    # native table
    T_by = {nm: chain_once(E, nm, x) for nm in ('D3_FF', 'D1_SS')}
    mt = C.MemTrack(sync)
    nat, reps_, N = mt.run('native_e2_setup', lambda: native_and_reps(E, cfg, T_by))
    res['native'] = {'N': int(N), 'memory': mt.rows,
                     'f_bytes': {k: C.nbytes(v) for k, v in nat.f.items()}, 'gen_cache_bytes': C.nbytes(nat.cache),
                     'table_bytes': C.nbytes(nat.table_all), 'check': nat.check,
                     'torch_profiler_frame': C.torch_prof(nat.frame, sync)}
    res['readout_rep_bytes'] = {k: C.nbytes(v) for k, v in reps_.items()}
    # readout launch: Dr.Jit kernel history of one launch per table set
    hist = {}
    for nm, keys in {'low_only': [], 'native3': ['REST', 'TAIL', 'NC_patch'], 'native3_plus_1_learned': ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}.items():
        sub = {k: reps_[k] for k in keys}
        readout(E, cfg, cam, st['spec'], sub, st['spec']['b'], 11)
        sync()
        dr.kernel_history_clear() if hasattr(dr, 'kernel_history_clear') else dr.kernel_history()
        dr.set_flag(dr.JitFlag.KernelHistory, True)
        t = time.perf_counter(); readout(E, cfg, cam, st['spec'], sub, st['spec']['b'], 12); sync(); wall = 1e3 * (time.perf_counter() - t)
        kh = dr.kernel_history()
        dr.set_flag(dr.JitFlag.KernelHistory, False)
        ks = [k for k in kh if k.get('type') == dr.KernelType.JIT] if kh and isinstance(kh[0], dict) else kh
        gpu = sum(float(k.get('execution_time', 0.0)) for k in kh) if kh and isinstance(kh[0], dict) else None
        hist[nm] = {'wall_ms': wall, 'drjit_kernels': len(ks), 'drjit_kernel_ms_sum': gpu,
                    'codegen_ms_sum': sum(float(k.get('codegen_time', 0.0)) for k in kh) if kh and isinstance(kh[0], dict) else None,
                    'backend_ms_sum': sum(float(k.get('backend_time', 0.0)) for k in kh) if kh and isinstance(kh[0], dict) else None}
    res['readout_kernel_history'] = hist
    res['torch_profiler_readout_native3_plus_1'] = C.torch_prof(
        lambda: readout(E, cfg, cam, st['spec'], {k: reps_[k] for k in ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}, st['spec']['b'], 13), sync)
    res['peak_memory'] = C.mem()
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_dynamic(a, out):
    P = C.protocol()['measurement']
    n = P['dynamic_reps_quick'] if a.quick else P['dynamic_reps']
    st = common_state(a.quick)
    E, x, cfg, cam, spec = st['E'], st['x'], st['cfg'], st['cam'], st['spec']
    res = {'build_E2_T0_one_shot_ms': st['build']}
    # C: illumination change (C0 LIGHT configuration 119, the Stage D E2_T0_L119 view): encode + chain + native table + readout
    cfg119 = RD.view_light(st['specs']['E2_T0_L119'], E['g'], None)
    rows = []
    with torch.no_grad():
        for i in range(n):
            c_ = cfg119 if i % 2 == 0 else cfg
            r = {}
            sync(); t0 = time.perf_counter()
            xi, _ = E['ch'].inputs('light', {'lights': c_}); sync(); r['encode_ms'] = 1e3 * (time.perf_counter() - t0)
            t = time.perf_counter(); T = chain_once(E, 'D3_FF', xi); sync(); r['chain_D3_FF_ms'] = 1e3 * (time.perf_counter() - t)
            t = time.perf_counter(); nat, reps_, N = native_and_reps(E, c_, {'D3_FF': T}); sync()
            r['native_setup_and_table_ms'] = 1e3 * (time.perf_counter() - t)
            t = time.perf_counter(); s_ = RD.native_scalar(RD.acquire(E['co'].ctx, c_), nat.gs.N); sync(); r['native_source_acquire_ms'] = 1e3 * (time.perf_counter() - t)
            t = time.perf_counter(); nat.frame(); sync(); r['native_table_eval_ms'] = 1e3 * (time.perf_counter() - t)
            sub = {k: reps_[k] for k in ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}
            t = time.perf_counter(); readout(E, c_, cam, spec, sub, spec['b'], 300 + i); sync(); r['readout_one_launch_ms'] = 1e3 * (time.perf_counter() - t)
            r['total_ms'] = 1e3 * (time.perf_counter() - t0)
            rows.append(r)
            del nat, reps_
            gc.collect(); torch.cuda.empty_cache()
    res['illumination_change'] = {k: C.stats([r[k] for r in rows[1:]]) for k in rows[0]}
    res['illumination_change_note'] = ('alternating fixture / C0 LIGHT 119; native setup re-runs NativeE2 (checkpoint load + anchors + gen117 prepare '
                                       '+ table) because the historical class has no source-only update; native_source_acquire + native_table_eval '
                                       'are its source-dependent parts, timed separately')
    # E: camera re-evaluation with cached tables (same camera: the historical workload has one validated camera per geometry)
    T_by = {'D3_FF': chain_once(E, 'D3_FF', x)}
    nat, reps_, N = native_and_reps(E, cfg, T_by)
    sub = {k: reps_[k] for k in ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}
    seeds = iter(range(500, 600))
    res['camera_reevaluation_one_launch_ms'], _, _ = C.time_block(lambda: readout(E, cfg, cam, spec, sub, spec['b'], next(seeds)), sync, 2, n)
    res['camera_reevaluation_full_spp_ms'], _, _ = C.time_block(lambda: readout(E, cfg, cam, spec, sub, spec['spp'], next(seeds)), sync, 1, 3)
    res['camera_full_spp'] = spec['spp']
    del nat, reps_
    # D: geometry edit E2_T1 (frozen weights, rebuilt geometry-dependent state)
    edits = []
    for i in range(max(2, n // 4)):
        rec = {}
        sync(); t0 = time.perf_counter()
        E1 = build_timed(st['c0p'], st['c0_root'], rec, geometry='E2_T1', base=E)
        t = time.perf_counter()
        x1, _ = E1['ch'].inputs('light', {'lights': cfg})
        T1 = chain_once(E1, 'D3_FF', x1); sync(); rec['encode_chain_D3_FF_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); nat1, reps1, N1 = native_and_reps(E1, cfg, {'D3_FF': T1}); sync()
        rec['native_setup_and_table_ms'] = 1e3 * (time.perf_counter() - t)
        sub1 = {k: reps1[k] for k in ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}
        t = time.perf_counter(); readout(E1, cfg, cam, spec, sub1, spec['b'], 900 + i); sync(); rec['readout_one_launch_ms'] = 1e3 * (time.perf_counter() - t)
        rec['total_ms'] = 1e3 * (time.perf_counter() - t0)
        edits.append(rec)
        del E1, nat1, reps1
        gc.collect(); torch.cuda.empty_cache()
    res['geometry_edit_E2_T1'] = {k: C.stats([r[k] for r in edits]) for k in edits[0]}
    res['geometry_edit_rows'] = edits
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_cold(a, out):
    t_import = float(os.environ.get('PROF133_T_START', '0'))
    t0 = time.perf_counter()
    res = {'process_start_to_main_s': (time.time() - t_import) if t_import else None}
    st = common_state(True)
    sync(); res['setup_build_s'] = time.perf_counter() - t0
    with torch.no_grad():
        t = time.perf_counter(); T = chain_once(st['E'], 'D3_FF', st['x']); sync(); res['first_chain_D3_FF_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); T = chain_once(st['E'], 'D3_FF', st['x']); sync(); res['second_chain_D3_FF_ms'] = 1e3 * (time.perf_counter() - t)
        t = time.perf_counter(); nat, reps_, N = native_and_reps(st['E'], st['cfg'], {'D3_FF': T}); sync(); res['native_setup_s'] = time.perf_counter() - t
    sub = {k: reps_[k] for k in ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}
    t = time.perf_counter(); readout(st['E'], st['cfg'], st['cam'], st['spec'], sub, st['spec']['b'], 1); sync(); res['first_readout_launch_ms'] = 1e3 * (time.perf_counter() - t)
    t = time.perf_counter(); readout(st['E'], st['cfg'], st['cam'], st['spec'], sub, st['spec']['b'], 2); sync(); res['second_readout_launch_ms'] = 1e3 * (time.perf_counter() - t)
    res['build_one_shot_ms'] = st['build']
    res['total_to_first_frame_s'] = time.perf_counter() - t0
    res['peak_memory'] = C.mem()
    res['env'] = C.env_record()
    C.jdump(res, out)


def mode_nsys(a, out):
    st = common_state(True)
    E, x, cfg, cam, spec = st['E'], st['x'], st['cfg'], st['cam'], st['spec']
    with torch.no_grad():
        T_by = {'D3_FF': chain_once(E, 'D3_FF', x)}
        nat, reps_, N = native_and_reps(E, cfg, T_by)
        sub = {k: reps_[k] for k in ['REST', 'TAIL', 'NC_patch', 'D3_FF|patch']}
        for it in range(6):
            sync()
            torch.cuda.nvtx.range_push(f'iter{it}')
            for name in ('D1_SS', 'D3_FF', 'D4_FF_native'):
                snd, cp, rcv, fin, fout = arm_parts(E, name)
                with C.nvtx(f'{name}/encode'):
                    xi, _ = E['ch'].inputs('light', {'lights': cfg})
                with C.nvtx(f'{name}/sender'):
                    b = snd(xi[fin])
                with C.nvtx(f'{name}/couple'):
                    y = cp.couple(b, fout)
                with C.nvtx(f'{name}/project'):
                    e = cp.project(y, fout)
                with C.nvtx(f'{name}/receiver'):
                    T = rcv(e, E['co'].albedo)
                sync()
            with C.nvtx('native_table'):
                nat.frame(); sync()
            with C.nvtx('readout_launch'):
                readout(E, cfg, cam, spec, sub, spec['b'], 40 + it); sync()
            torch.cuda.nvtx.range_pop()
    C.jdump({'done': True, 'env': C.env_record()}, out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    # TF32 and every other numerical setting stay at the historical defaults (recorded by env_record)
    {'base': mode_base, 'detail': mode_detail, 'dynamic': mode_dynamic, 'cold': mode_cold, 'nsys': mode_nsys}[a.mode](a, Path(a.out))
    print('DONE', a.mode, a.out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    C.flush_profiler()      # os._exit skips the CUPTI buffer flush at exit (Nsight Systems would lose the last kernels)
    os._exit(0)
