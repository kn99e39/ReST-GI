"""WL133 analysis + reviewer package (CPU only; run after the primary chain).

Reads results/prof133/<phase>/ and writes
  <run>/analysis/analysis133.json  (every derived number with its source key and label MEASURED / ESTIMATED / UNRESOLVED)
  evaluation/133/                  (figures, index.html, index.pdf, manifest.json; dev runs go to evaluation/133/dev and are marked)
No gate reads this output. Attribution classes A-G and S_max = 1 / (1 - f) follow protocol/prof133.json; the class assigned to an
item is an interpretation of the measured implementation fact recorded next to it.
Usage: python ana133.py [prim|dev]
"""
import csv, hashlib, html, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EDGE = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
CLS = {'A': 'physically required transport work', 'B': 'representation-dependent work', 'C': 'geometry-dependent work',
       'D': 'avoidable duplicate computation', 'E': 'state materialisation and memory traffic',
       'F': 'runtime and orchestration overhead', 'G': 'unattributed / insufficiently characterised'}
COL = {'A': '#257de0', 'B': '#f47230', 'C': '#00b894', 'D': '#f2a600', 'E': '#ee7fac', 'F': '#6a4ce2', 'G': '#9c9c9c'}
TXT, TXT2 = '#191919', '#666666'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.8, 'axes.axisbelow': True, 'legend.frameon': False})


def jl(p):
    p = Path(p)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def med(s):
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    return s.get('median', s.get('median_ms'))


def spread(s):
    if not isinstance(s, dict):
        return None
    return [s.get('p05'), s.get('p95')] if 'p05' in s else [s.get('min_ms', s.get('min')), s.get('p95_ms', s.get('max'))]


def smax(f):
    return None if f is None or f >= 1 else 1.0 / (1.0 - f)


# ------------------------------------------------------------------------------------------------ load
def load(run):
    R = {}
    for sub in ('native', 'h2', 'opt'):
        for p in sorted((run / sub).glob('*.json')):
            R[f'{sub}/{p.stem}'] = jl(p)
    for p in sorted((run / 'native').glob('scene86_*.json')):
        R[f'native/{p.stem}'] = jl(p)
    R['nsys'] = {}
    for p in sorted((run / 'nsys').glob('*_nvtx_sum.csv')) + sorted((run / 'nsys').glob('*_cuda_gpu_kern_sum.csv')) + \
            sorted((run / 'nsys').glob('*_cuda_api_sum.csv')) + sorted((run / 'nsys').glob('*_cuda_gpu_mem_time_sum.csv')):
        with open(p, newline='', encoding='utf-8') as f:
            R['nsys'][p.stem] = list(csv.DictReader(f))
    R['nsys_ranges'] = {p.stem: nsys_ranges(p) for p in sorted((run / 'nsys').glob('*.sqlite'))}
    R['ncu_status'] = (run / 'ncu' / 'status.txt').read_text(encoding='utf-8').strip() if (run / 'ncu' / 'status.txt').exists() else None
    R['chain_log'] = (run / 'chain.log').read_text(encoding='utf-8') if (run / 'chain.log').exists() else ''
    return R


def nsys_ranges(db):
    """Per NVTX range text (user ranges only): wall, GPU busy time (union of kernel + memcpy + memset intervals clipped to the
    range), kernel count and mean kernel duration; median over instances after the first (the first is a warm-up)."""
    import sqlite3
    c = sqlite3.connect(str(db))
    tabs = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    if 'CUPTI_ACTIVITY_KIND_KERNEL' not in tabs:
        return None
    iv = [(s, e, 'k') for s, e in c.execute('select start, end from CUPTI_ACTIVITY_KIND_KERNEL')]
    for t, tag in (('CUPTI_ACTIVITY_KIND_MEMCPY', 'm'), ('CUPTI_ACTIVITY_KIND_MEMSET', 'm')):
        if t in tabs:
            iv += [(s, e, tag) for s, e in c.execute(f'select start, end from {t}')]
    iv.sort()
    st = np.array([a for a, _, _ in iv], np.int64)
    rng = [(t, s, e) for t, s, e in c.execute("select text, start, end from NVTX_EVENTS where text is not null and end is not null")
           if not t.startswith(('OptiX', 'Dr.Jit'))]
    out = {}
    for t, s, e in rng:
        i0 = int(np.searchsorted(st, s - 10 ** 9))      # kernels can start before the range only if queued earlier; 1 s margin
        busy, cur_s, cur_e, nk, kd, mm = 0, None, None, 0, 0, 0
        for a, b, tag in iv[i0:]:
            if a > e:
                break
            a2, b2 = max(a, s), min(b, e)
            if b2 <= a2:
                continue
            if tag == 'k':
                nk += 1; kd += b - a
            else:
                mm += b2 - a2
            if cur_e is None or a2 > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_s
                cur_s, cur_e = a2, b2
            else:
                cur_e = max(cur_e, b2)
        if cur_e is not None:
            busy += cur_e - cur_s
        out.setdefault(re.sub(r'^iter\d+/', '', t), []).append(dict(wall_ms=(e - s) / 1e6, gpu_busy_ms=busy / 1e6, kernels=nk,
                                          mean_kernel_us=(kd / nk / 1e3) if nk else None, memcpy_ms=mm / 1e6))
    res = {}
    for t, L in out.items():
        L2 = L[1:] if len(L) > 1 else L
        res[t] = {k: (float(np.median([x[k] for x in L2 if x[k] is not None])) if any(x[k] is not None for x in L2) else None)
                  for k in L2[0]}
        res[t]['instances_used'] = len(L2)
        res[t]['gpu_idle_fraction'] = 1 - res[t]['gpu_busy_ms'] / res[t]['wall_ms'] if res[t]['wall_ms'] else None
    return res


# ------------------------------------------------------------------------------------------------ attribution
class Items:
    """Ranked attribution rows: (workload, path, item, ms, path_ms, class, label, fact)."""

    def __init__(self):
        self.rows = []

    def add(self, wl, path, item, ms, path_ms, cls, label, fact, source):
        if ms is None or path_ms in (None, 0):
            return
        f = ms / path_ms
        self.rows.append(dict(workload=wl, critical_path=path, item=item, ms=ms, path_ms=path_ms, fraction=f,
                              S_max=smax(min(f, 0.999)), cls=cls, class_name=CLS[cls], label=label, fact=fact, source=source))


def analyse(R):
    A = {'labels_rule': 'MEASURED = synchronised wall-clock / counted / allocator values from this run; ESTIMATED = derived with an '
                        'assumption (stated); UNRESOLVED = not measurable with the available instrumentation'}
    it = Items()
    # ---------------- W_N native LR3
    b3, b1 = R.get('native/bench_B3'), R.get('native/bench_B1')
    N = {}
    if b3 and b1:
        N['ops_ms'] = {k: {'B3': med(b3['ops'][k]), 'B3_p05_p95': spread(b3['ops'][k]), 'B1': med(b1['ops'].get(k)),
                           'B1_over_B3': (med(b1['ops'].get(k)) or 0) / med(b3['ops'][k])} for k in b3['ops']}
        N['init_ms_B3'] = b3.get('init'); N['persistent_bytes_B3'] = b3.get('persistent_bytes'); N['final_mem_B3'] = b3.get('final_mem')
    x = R.get('native/xri')
    if x:
        up = x['updates']
        N['full_update_stages_ms'] = {k: med(v) for k, v in up['full'].items()}
        N['source_update_stages_ms'] = {k: med(v) for k, v in up['source'].items()}
        fw = med(up['full']['wall_ms'])
        for k, cls, fact in (('generator_table_ms', 'B', 'generator (graph replay): directional c/a heads, global heads, message passing, table apply'),
                             ('source_ms', 'A', 'emitter source acquisition (Dr.Jit) for the current lights'),
                             ('relation_ms', 'C', 'geometry relation (Dr.Jit ray casts against the static LR3 geometry)')):
            it.add('W_N LR3', 'full recompute 1 spp (xri adapter)', k.replace('_ms', ''), med(up['full'][k]), fw, cls, 'MEASURED', fact,
                   'native/xri updates.full')
        sw = med(up['source']['wall_ms'])
        it.add('W_N LR3', 'source update 1 spp (xri adapter)', 'apply_table', med(up['source']['apply_table_ms']), sw, 'E', 'MEASURED',
               'table re-application after a source change', 'native/xri updates.source')
        it.add('W_N LR3', 'source update 1 spp (xri adapter)', 'source', med(up['source']['source_ms']), sw, 'A', 'MEASURED',
               'emitter source acquisition', 'native/xri updates.source')
    p = R.get('native/prof117_lr3')
    if p:
        g = p['generator_substages_gen117']
        tot = g['_total']
        N['generator_substages_gen117_ms'] = g
        N['generator_heads_share'] = g['directional_heads_c_a'] / tot
        N['relation_structure'] = p['relation_structure']
        N['drjit_programs'] = p['drjit_programs']
        it.add('W_N LR3', 'generator (CUDA events, instrumented)', 'directional heads c/a', g['directional_heads_c_a'], tot, 'B', 'MEASURED',
               'per-sender directional head MLPs over all LR3 patches (rows = senders x bins)', 'native/prof117_lr3 generator_substages_gen117')
        mp = sum(v for k, v in g.items() if k.startswith(('message_passing', 'global_aggregation', 'token_update')))
        it.add('W_N LR3', 'generator (CUDA events, instrumented)', 'message passing (3 rounds)', mp, tot, 'B', 'MEASURED',
               'token message passing / aggregation / update', 'native/prof117_lr3')
        it.add('W_N LR3', 'generator (CUDA events, instrumented)', 'form factors + gather cache', g['form_factors_and_gather_cache'], tot, 'C',
               'MEASURED', 'relation-dependent form factors and gather cache', 'native/prof117_lr3')
        dj = p['drjit_programs']
        if b3:
            st = med(b3['ops']['static_1spp'])
            fr = dj['frame_1spp_frozen']['gpu_ms']
            N['static_1spp_gpu_vs_wall'] = {'drjit_gpu_ms': fr, 'wall_ms': st, 'non_kernel_ms': st - fr}
            it.add('W_N LR3', 'static frame 1 spp (B3 bench)', 'camera frame kernels (Dr.Jit)', fr, st, 'A', 'MEASURED',
                   'frozen Dr.Jit frame program: 3 kernels', 'native/prof117_lr3 drjit_programs.frame_1spp_frozen + bench_B3')
            it.add('W_N LR3', 'static frame 1 spp (B3 bench)', 'non-kernel time (launch, sync, host)', st - fr, st, 'F', 'ESTIMATED',
                   'wall minus Dr.Jit kernel time of a separately profiled call', 'bench_B3 - prof117')
    tp = p and p.get('torch_profile_gen117')
    if tp:
        N['generator_torch_profile'] = {k: tp[k] for k in ('cuda_kernel_launches', 'cuda_time_ms', 'cpu_time_ms')}
    cold = [R.get(f'native/cold_{k}') for k in (1, 2, 3)]
    cold = [c for c in cold if c]
    if cold:
        N['cold'] = {k: float(np.median([c[k] for c in cold])) for k in cold[0] if isinstance(cold[0][k], (int, float))}
        N['cold_init_ms'] = {k: float(np.median([c['init_ms'][k] for c in cold])) for k in cold[0]['init_ms']}
        N['cold_n'] = len(cold)
    m = R.get('native/memory')
    if m:
        N['memory'] = {'lifecycle': m['lifecycle_memory'], 'inventory': m['persistent_inventory_bytes']}
    for w in ('V_SSS_TOUR', 'SEL'):
        s = R.get(f'native/scene86_{w}_B3_full')
        if s:
            sm = s['summary']
            N[f'scene86_{w}'] = {'total_ms': med(sm['total_ms']), 'parts_ms': {k: med(v) for k, v in sm['parts_ms'].items()},
                                 'drjit_gpu_ms': {k: med(v) for k, v in sm['drjit_gpu_ms'].items()},
                                 'dynamic_frame_ms': {k: med(v) for k, v in sm['dynamic_frame_ms'].items()},
                                 'dirty_rays_median': med(sm['dirty_rays']), 'events': len(s['events']),
                                 'memory': s.get('memory')}
            tot = med(sm['total_ms'])
            for k, v in sm['parts_ms'].items():
                cls = {'relation': 'C', 'geometry': 'C', 'source': 'A', 'lights': 'A', 'generator': 'B', 'table': 'E', 'frame': 'A'}.get(
                    next((c for c in ('relation', 'geometry', 'source', 'lights', 'generator', 'table', 'frame') if c in k), ''), 'G')
                it.add(f'W_N scene86 {w}', 'geometry edit event (B3_full)', k, med(v), tot, cls, 'MEASURED', 'WL117 run_b117 part', f'scene86_{w} summary.parts_ms')
    A['W_N'] = N
    # ---------------- W_R reconstruction
    Rr = {}
    if x:
        raw4 = med(x['recon']['RAW']['steady_4spp_ms'])
        for mode, v in x['recon'].items():
            Rr[mode] = {'steady_4spp_ms': med(v['steady_4spp_ms']), 'steady_1spp_ms': med(v['steady_1spp_ms']),
                        'new_camera_each_frame_4spp_ms': med(v['new_camera_each_frame_4spp_ms']),
                        'first_frame_incl_load_capture_ms': v['first_frame_ms_incl_load_and_capture'],
                        'increment_over_RAW_4spp_ms': med(v['steady_4spp_ms']) - raw4, 'net_parameters': v['net_parameters'],
                        'pipeline_stats': v['pipeline_stats'], 'peak_reserved_after': v['mem_after'].get('peak_reserved'),
                        'torch_profiler_4spp': {k: v['torch_profiler_4spp'][k] for k in ('kernel_launches', 'kernel_time_ms', 'cpu_self_time_ms')}
                        if 'torch_profiler_4spp' in v else None}
            if mode != 'RAW':
                st = med(v['steady_4spp_ms'])
                it.add('W_R XRI', f'reconstructed frame 4 spp ({mode})', 'reconstruction network + guides', st - raw4, st, 'B', 'MEASURED',
                       'steady frame minus RAW frame of the same camera', 'native/xri recon')
                nc = med(v['new_camera_each_frame_4spp_ms'])
                it.add('W_R XRI', f'new camera every frame 4 spp ({mode})', 'guide-cache miss over steady', nc - st, nc, 'C', 'MEASURED',
                       'camera change invalidates the cached guides', 'native/xri recon')
        Rr['camera_only_raw_ms'] = {k: med(v) for k, v in x['camera_only_raw'].items()}
        Rr['first_frame_after_source_update_ms'] = x.get('first_frame_after_source_update_ms')
    A['W_R'] = Rr
    # ---------------- W_F functional E2
    F = {}
    fb, fd, fy = R.get('h2/base'), R.get('h2/detail'), R.get('h2/dynamic')
    if fb:
        F['build_one_shot_ms'] = fb['build_one_shot_ms']
        F['arms_ms'] = {a: {k: med(v) for k, v in r.items()} for a, r in fb['arms'].items()}
        F['encode_ms'] = med(fb['encode_ms']); F['native_table_ms'] = med(fb['native_table_ms'])
        F['readout_ms'] = {k: med(v) for k, v in fb['readout'].items() if isinstance(v, dict)}
        for a, r in fb['arms'].items():
            ch = med(r['chain_end_to_end_ms'])
            it.add('W_F E2 cohort', f'{a} chain (sender-couple-project-receiver)', 'sender kernels() (input independent)',
                   med(r['sender_kernels_only_ms']), ch, 'D', 'MEASURED',
                   'Sender.forward re-evaluates the S / A MLPs over all (output, source) and (angle, angle) pairs every call; '
                   'they do not depend on the light input', 'h2/base arms')
            it.add('W_F E2 cohort', f'{a} chain (sender-couple-project-receiver)', 'receiver weights() (input independent)',
                   med(r['receiver_weights_only_ms']), ch, 'D', 'MEASURED', 'Receiver.weights re-evaluated every call', 'h2/base arms')
            it.add('W_F E2 cohort', f'{a} chain (sender-couple-project-receiver)', 'sender contractions', med(r['sender_contraction_only_ms']),
                   ch, 'B', 'MEASURED', 'the two einsums of Sender.forward', 'h2/base arms')
            it.add('W_F E2 cohort', f'{a} chain (sender-couple-project-receiver)', 'couple (coupling application)', med(r['couple_ms']), ch,
                   'C', 'MEASURED', 'dense sparse-CSR or native-bank coupling', 'h2/base arms')
            it.add('W_F E2 cohort', f'{a} chain (sender-couple-project-receiver)', 'project', med(r['project_ms']), ch, 'E', 'MEASURED',
                   'projection of delivered values to receiver nodes', 'h2/base arms')
        ro = F['readout_ms']
        if 'low_only' in ro:
            for k in ('native3', 'native3_plus_1_learned', 'native3_plus_2_learned'):
                F.setdefault('readout_increment_over_low_ms', {})[k] = ro[k] - ro['low_only']
            full = ro['native3_plus_2_learned']
            it.add('W_F E2 cohort', 'camera readout launch (16 spp, 256^2, 3 native + 2 learned reps)', 'learned rep reads (2)',
                   ro['native3_plus_2_learned'] - ro['native3'], full, 'B', 'MEASURED', 'per-launch reads of the learned patch reps', 'h2/base readout')
    if fd:
        F['utilisation'] = fd['utilisation']; F['coupling_bytes'] = fd['coupling_bytes']; F['sizes'] = fd['sizes']
        F['state_bytes'] = {a: r['state_bytes'] for a, r in fd['arms'].items()}
        F['macs'] = {a: r['macs'] for a, r in fd['arms'].items()}
        F['mlp_rows'] = {a: r['mlp_rows'] for a, r in fd['arms'].items()}
        F['parameters'] = {a: {'sender': r['sender_parameters'], 'receiver': r['receiver_parameters']} for a, r in fd['arms'].items()}
        F['parity'] = {a: {k: r.get(k) for k in ('sender_split_parity_maxabs', 'parity_instrumented_vs_plain_maxabs', 'plain_run_to_run_maxabs',
                                                 'parity_ok')} for a, r in fd['arms'].items()}
        F['events_ms'] = {a: {k: med(v) for k, v in r['events_ms'].items()} for a, r in fd['arms'].items()}
        F['torch_profiler'] = {a: {k: r['torch_profiler'][k] for k in ('kernel_launches', 'kernel_time_ms', 'cpu_self_time_ms')}
                               for a, r in fd['arms'].items()}
        F['readout_kernel_history'] = fd['readout_kernel_history']
        F['native'] = {k: fd['native'][k] for k in ('N', 'f_bytes', 'gen_cache_bytes', 'table_bytes', 'check') if k in fd['native']}
        F['build_detail_ms'] = fd['build_one_shot_ms']; F['peak_memory'] = fd['peak_memory']
    if fy:
        F['dynamic'] = {k: ({kk: med(vv) for kk, vv in v.items()} if isinstance(v, dict) and all(isinstance(vv, dict) for vv in v.values())
                            else med(v) if isinstance(v, dict) else v) for k, v in fy.items() if k not in ('env', 'geometry_edit_rows')}
        ge = fy.get('geometry_edit_E2_T1')
        if ge:
            tot = med(ge['total_ms'])
            for k, v in ge.items():
                if k == 'total_ms':
                    continue
                cls = {'edit_cohort_total_ms': 'C', 'dense_coupling_build_ms': 'C', 'native_relation_bank_ms': 'C', 'native_coupling_build_ms': 'C',
                       'chain_checkpoint_load_ms': 'D', 'encode_chain_D3_FF_ms': 'B', 'native_setup_and_table_ms': 'B', 'readout_one_launch_ms': 'A'}.get(k, 'G')
                fact = {'chain_checkpoint_load_ms': 'the historical build() reloads the frozen C1 checkpoints at every geometry change although '
                                                    'the learned parameters are reused unchanged'}.get(k, 'render126d build / chain step for E2_T1')
                it.add('W_F E2 cohort', 'geometry edit E2_T0 -> E2_T1 (rebuild + first readout launch)', k.replace('_ms', ''), med(v), tot, cls,
                       'MEASURED', fact, 'h2/dynamic geometry_edit_E2_T1')
    cold = [R.get(f'h2/cold_{k}') for k in (1, 2, 3)]
    cold = [c for c in cold if c]
    if cold:
        F['cold'] = {k: float(np.median([c[k] for c in cold])) for k in cold[0] if isinstance(cold[0][k], (int, float))}
        F['cold_n'] = len(cold)
    A['W_F'] = F
    # ---------------- W_O optical
    O = {}
    ob, od, oy = R.get('opt/base'), R.get('opt/detail'), R.get('opt/dynamic')
    if ob:
        O['base_ms'] = {k: (med(v) if isinstance(v, dict) and 'median' in v else
                            {kk: med(vv) for kk, vv in v.items()} if isinstance(v, dict) and k.startswith('maps') else None)
                        for k, v in ob.items() if k not in ('env', 'checkpoints', 'config', 'gate_before', 'gate_after', 'n')}
        O['config'] = ob['config']; O['checkpoints'] = ob['checkpoints']
    if od:
        O['maps_parity_vs_WL130A'] = od.get('maps_parity_vs_WL130A')
        O['maps_counted_parity_vs_plain'] = od.get('maps_counted_parity_vs_plain')
        O['maps_counts'] = od['maps_counts']; O['maps_memory'] = od['maps_memory']; O['maps_plain_one_shot_ms'] = od['maps_plain_one_shot_ms']
        O['camera_timers_ms'] = od['camera_timers_ms']; O['camera_counts'] = od['camera_counts']; O['camera_diag'] = od['camera_diag']
        O['camera_parity'] = {k: od.get(k) for k in ('camera_parity_instrumented_vs_plain_maxabs', 'camera_plain_run_to_run_maxabs', 'camera_parity_ok')}
        O['response_eval_ms'] = {k: {kk: med(vv) for kk, vv in v.items()} for k, v in od.items() if k.startswith('response_eval_rows')}
        O['response_net'] = od['response_net']; O['camera_samples'] = od['camera_samples']; O['peak_memory'] = od['peak_memory']
        O['torch_profiler_camera_side'] = {k: od['torch_profiler_camera_side'][k] for k in ('kernel_launches', 'kernel_time_ms', 'cpu_self_time_ms')}
        O['ledger'] = od.get('maps_ledger')
        T = od['camera_timers_ms']
        tot = T['camera_half_total']
        cc = od['camera_counts'].get('interact:learned_camera', {})
        if cc.get('rows'):
            O['repeat_row_fraction'] = cc['repeat_rows'] / cc['rows']
        for k, cls, fact in (('smooth_chain', 'B', 'interface-response excursion inside the domain (learned response, compacted rows)'),
                             ('first_hit_ml', 'C', 'camera first hits (Mitsuba ray casts)'),
                             ('continuation/native_walk_pt86', 'A', 'room continuation path tracing after domain exit (native walk)'),
                             ('continuation/room_opt', 'A', 'room-first optical receiver lookups')):
            if k in T:
                it.add('W_O B_SPH', 'camera side (learned arm, instrumented)', k, T[k], tot, cls, 'MEASURED', fact, 'opt/detail camera_timers_ms')
        if 'continuation' in T:
            rest = T['continuation'] - T.get('continuation/native_walk_pt86', 0) - T.get('continuation/room_opt', 0)
            it.add('W_O B_SPH', 'camera side (learned arm, instrumented)', 'continuation transfers (torch <-> numpy <-> Dr.Jit)', rest, tot, 'F',
                   'MEASURED', 'continuation minus its timed native walk and room lookup: per exit batch a device -> host -> Dr.Jit round trip',
                   'opt/detail camera_timers_ms')
        if 'smooth_chain' in T and cc.get('rows'):
            it.add('W_O B_SPH', 'camera side (learned arm, instrumented)', 'repeated identical response evaluations (estimated share of smooth_chain)',
                   T['smooth_chain'] * O['repeat_row_fraction'], tot, 'D', 'ESTIMATED',
                   'single-arm smooth_chain evaluates k0 and the arm on identical inputs; time assumed proportional to evaluated rows',
                   'opt/detail camera_counts + camera_timers_ms')
        fl = next(iter((od.get('maps_ledger') or {}).values()), {}).get('ledger', {})
        ex = np.asarray(fl.get('exit_by_order') or [], float)
        if ex.size:
            tot_e = ex.sum()
            rem = np.array([ex[k + 1:].sum() / tot_e for k in range(ex.size)])      # exit energy after order k (k = 0: reflection)
            mc = od['maps_counts']['compose_atoms']
            n_ord = len([k for k in mc if k.startswith('order')])
            tail = {}
            for thr in (1e-2, 1e-3, 1e-4):
                k = int(np.argmax(rem < thr))
                tail[f'{thr:g}'] = {'order_k': k, 'orders_after_k': n_ord - k, 'row_fraction_after_k': (n_ord - k) / n_ord}
            O['composition_order_tail'] = {'remaining_exit_fraction_after_order': rem.tolist(), 'n_interior_orders': n_ord,
                                           'rows_per_order_constant': len({mc[k]['rows_processed'] for k in mc if k.startswith('order')}) == 1,
                                           'thresholds': tail}
            mp = O['maps_plain_one_shot_ms']
            mt = mp['maps_FIX_L0_ms'] + mp['maps_BOUNCE_L0_ms']
            fr = tail['0.001']['row_fraction_after_k']
            it.add('W_O B_SPH', 'receiver maps FIX + BOUNCE (one-shot, learned arm)',
                   f'composition at orders after {tail["0.001"]["order_k"]} (remaining exit energy < 1e-3)', fr * mt, mt, 'B', 'ESTIMATED',
                   f'compose_atoms processes all {mc["order1"]["rows_processed"]} rows at each of {n_ord} interior orders (no row is ever inactive '
                   f'inside the dielectric sphere); time assumed proportional to processed rows; the fixed order limit is a WL130 contract',
                   'opt/detail maps_counts + maps_ledger + maps_plain_one_shot_ms')
        tpc = O['torch_profiler_camera_side']
        O['camera_side_kernel_vs_cpu'] = {'kernel_ms': tpc['kernel_time_ms'], 'cpu_self_ms': tpc['cpu_self_time_ms'], 'wall_ms': tot,
                                          'launches': tpc['kernel_launches'], 'mean_kernel_us': 1e3 * tpc['kernel_time_ms'] / max(1, tpc['kernel_launches'])}
    if oy:
        O['dynamic_ms'] = {k: {kk: med(vv) for kk, vv in v.items()} for k, v in oy.items() if isinstance(v, dict) and k in ('camera_only', 'E1_COL', 'E2_MOV')}
        O['dynamic_note'] = oy.get('note')
        for k in ('E1_COL', 'E2_MOV'):
            v = oy.get(k)
            if v:
                tot = med(v['total_ms'])
                for kk, cls, fact in (('maps_total_ms', 'D' if k == 'E1_COL' else 'C',
                                       'every receiver map recomputed; for a colour-only change the maps are a linear function of the light colour'
                                       if k == 'E1_COL' else 'maps recomputed after the rigid move'),
                                      ('camera_side_ms', 'B', 'learned camera side re-run'), ('native_split_ms', 'A', 'native camera split'),
                                      ('opt_room_first_ms', 'A', 'room-first optical frame')):
                    if kk in v:
                        it.add('W_O B_SPH', f'{k} edit (recompute everything dependent)', kk.replace('_ms', ''), med(v[kk]), tot, cls,
                               'ESTIMATED' if (k == 'E1_COL' and kk == 'maps_total_ms') else 'MEASURED', fact, f'opt/dynamic {k}')
    cold = [R.get(f'opt/cold_{k}') for k in (1, 2, 3)]
    cold = [c for c in cold if c]
    if cold:
        O['cold'] = {k: float(np.median([c[k] for c in cold])) for k in cold[0] if isinstance(cold[0][k], (int, float))}
        O['cold_n'] = len(cold)
    A['W_O'] = O
    # ---------------- nsys
    ns = {}
    for k, rows in R['nsys'].items():
        if k.endswith('_cuda_gpu_kern_sum') and rows:
            tot = sum(float(r['Total Time (ns)']) for r in rows)
            inst = sum(int(r['Instances']) for r in rows)
            small = sum(int(r['Instances']) for r in rows if float(r['Avg (ns)']) < 1e4)
            ns[k] = {'kernels': len(rows), 'instances': inst, 'total_ms': tot / 1e6, 'instances_avg_below_10us': small,
                     'top': [{'name': r['Name'][:90], 'share': float(r['Time (%)']), 'instances': int(r['Instances']), 'avg_us': float(r['Avg (ns)']) / 1e3}
                             for r in rows[:8]]}
        elif k.endswith('_cuda_gpu_kern_sum'):
            ns[k] = {'kernels': 0, 'note': 'no CUDA kernel activity collected (see protocol profilers.nsight_systems_native_limit)'}
        if k.endswith('_nvtx_sum'):
            ns[k] = [{'range': r['Range'], 'instances': int(r['Instances']), 'med_ms': float(r['Med (ns)']) / 1e6} for r in rows
                     if not r['Range'].startswith(('OptiX', 'Dr.Jit'))][:40]
    A['nsys'] = ns
    A['nsys_ranges'] = R['nsys_ranges']
    hr = (R['nsys_ranges'] or {}).get('h2_e2') or {}
    if 'readout_launch' in hr:
        r = hr['readout_launch']
        it.add('W_F E2 cohort', 'readout launch (nsys loop: 3 native + 1 learned reps)', 'GPU idle inside the launch (host work, sync)',
               r['wall_ms'] - r['gpu_busy_ms'], r['wall_ms'], 'F', 'MEASURED',
               f'er_render per-launch: {r["kernels"]:.0f} kernels incl. OptiX, mean {r["mean_kernel_us"]:.1f} us; GPU busy {r["gpu_busy_ms"]:.2f} ms '
               f'of {r["wall_ms"]:.2f} ms (union of kernel / memcpy intervals)', 'nsys h2_e2.sqlite NVTX readout_launch')
    orr = (R['nsys_ranges'] or {}).get('opt_sph') or {}
    for k, r in orr.items():
        if k in ('camera_side_8spp', 'native_split_8spp', 'maps_FIX_small'):
            it.add('W_O B_SPH', f'{k.split("/")[-1]} (nsys loop)', 'GPU idle inside the range (host work, transfers, sync)',
                   r['wall_ms'] - r['gpu_busy_ms'], r['wall_ms'], 'F', 'MEASURED',
                   f'{r["kernels"]:.0f} kernels, mean {r["mean_kernel_us"]:.1f} us; GPU busy {r["gpu_busy_ms"]:.1f} ms of {r["wall_ms"]:.1f} ms',
                   f'nsys opt_sph.sqlite NVTX {k}')
    if 'native_table' in hr:
        r = hr['native_table']
        it.add('W_F E2 cohort', 'native E2 table frame (nsys loop)', 'GPU idle inside the range', r['wall_ms'] - r['gpu_busy_ms'], r['wall_ms'], 'F',
               'MEASURED', f'{r["kernels"]:.0f} kernels, mean {r["mean_kernel_us"] or 0:.1f} us', 'nsys h2_e2.sqlite NVTX native_table')
    A['nsys_ranges_note'] = ('W_F per-stage NVTX ranges (encode / sender / couple / project / receiver) synchronise only after the whole arm, so '
                             'they hold CPU submission time, not execution; they are not used for attribution. readout_launch, native_table '
                             'and every W_O range synchronise inside the range and are valid.')
    A['ncu_status'] = R['ncu_status']
    rows = sorted(it.rows, key=lambda r: -r['fraction'])
    A['attribution'] = rows
    return A


# ------------------------------------------------------------------------------------------------ figures
FIGS = []


def save(fig, E, name, title, caption):
    p = E / f'{name}.png'
    fig.savefig(p, dpi=130, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    FIGS.append({'file': p.name, 'title': title, 'caption': caption})


def legend_classes(ax, used):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL[c], label=f'{c}: {CLS[c]}') for c in 'ABCDEFG' if c in used], loc='lower right', fontsize=8)


def fig_native(A, E):
    N = A['W_N']
    if 'ops_ms' not in N:
        return
    ops = ['static_1spp', 'static_4spp', 'source_update_1spp', 'source_update_4spp', 'full_recompute_1spp', 'full_recompute_4spp']
    ops = [o for o in ops if o in N['ops_ms']]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    y = np.arange(len(ops))
    b3 = [N['ops_ms'][o]['B3'] for o in ops]; b1 = [N['ops_ms'][o]['B1'] for o in ops]
    ax.barh(y + 0.2, b1, 0.38, color='#9c9c9c', label='B1 eager reference execution')
    ax.barh(y - 0.2, b3, 0.38, color=COL['A'], label='B3 current runtime (freeze + gen117 + CUDA graph + compile)')
    for yy, v in zip(y - 0.2, b3):
        ax.text(v, yy, f' {v:.2f}', va='center', fontsize=8, color=TXT)
    for yy, v in zip(y + 0.2, b1):
        ax.text(v, yy, f' {v:.1f}', va='center', fontsize=8, color=TXT2)
    ax.set_yticks(y, [o.replace('_', ' ') for o in ops]); ax.set_xscale('log'); ax.set_xlabel('median wall time per operation (ms, log)')
    ax.invert_yaxis(); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_title('Living Room 3 native ECRO: lifecycle operation time, B3 vs B1 (640 x 360, RTX 5080)')
    save(fig, E, 'native_lr3_lifecycle_operation_time_b3_vs_b1', 'Native LR3: lifecycle operation time (B3 current vs B1 eager)',
         'WL117 bench117_lr3 unchanged, uncontended, synchronised per operation; bars are medians over the protocol repetitions.')
    # full recompute + generator substages
    if 'full_update_stages_ms' in N and 'generator_substages_gen117_ms' in N:
        fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.55})
        fu = N['full_update_stages_ms']
        parts = [('relation_ms', 'C'), ('source_ms', 'A'), ('generator_table_ms', 'B'), ('handoff_ms', 'F')]
        left = 0
        for k, c in parts:
            v = fu.get(k) or 0
            ax[0].barh(0, v, left=left, color=COL[c], edgecolor='white', linewidth=2)
            if v > 2.0:
                ax[0].text(left + v / 2, 0, f'{k.replace("_ms", "")}\n{v:.2f} ms', ha='center', va='center', fontsize=8, color='white')
            left += v
        su = N['source_update_stages_ms']; left = 0
        for k, c in (('source_ms', 'A'), ('apply_table_ms', 'E'), ('handoff_ms', 'F')):
            v = su.get(k) or 0
            ax[0].barh(1, v, left=left, color=COL[c], edgecolor='white', linewidth=2)
            if v > 2.5:
                ax[0].text(left + v / 2, 1, f'{k.replace("_ms", "")}\n{v:.2f} ms', ha='center', va='center', fontsize=8, color='white')
            left += v
        ax[0].set_yticks([0, 1], [f'full recompute\nwall {fu["wall_ms"]:.2f} ms\nrelation {fu.get("relation_ms", 0):.2f}', f'source update\nwall {su["wall_ms"]:.2f} ms\napply_table {su.get("apply_table_ms", 0):.2f}'])
        ax[0].set_xlabel('ms (synchronised stages, XRI adapter)'); ax[0].invert_yaxis(); ax[0].set_title('LR3 update stages (1 spp)')
        g = {k: v for k, v in N['generator_substages_gen117_ms'].items() if k != '_total'}
        grp = {}
        for k, v in g.items():
            kk = 'message passing (3 rounds)' if k.startswith(('message_passing', 'global_aggregation', 'token_update')) else k.replace('_', ' ')
            grp[kk] = grp.get(kk, 0) + v
        ks = sorted(grp, key=lambda k: -grp[k])
        cmap = {'directional heads c a': 'B', 'message passing (3 rounds)': 'B', 'global heads Q P': 'B', 'form factors and gather cache': 'C',
                'token construction': 'B', 'apply sender activations': 'E', 'apply single flight gather': 'E', 'apply global response': 'E',
                'high table coarse': 'E'}
        ax[1].barh(range(len(ks)), [grp[k] for k in ks], color=[COL[cmap.get(k, 'G')] for k in ks])
        for i, k in enumerate(ks):
            ax[1].text(grp[k], i, f' {grp[k]:.2f}', va='center', fontsize=8)
        ax[1].set_yticks(range(len(ks)), ks); ax[1].invert_yaxis(); ax[1].set_xlabel('ms (CUDA events, instrumented)')
        ax[1].set_title(f'generator substages (gen117), total {N["generator_substages_gen117_ms"]["_total"]:.2f} ms')
        legend_classes(ax[1], set(cmap.values()) | {'A', 'C', 'F'})
        save(fig, E, 'native_lr3_update_stages_and_generator_substages', 'Native LR3: update stages and generator substages',
             'Left: synchronised stage times of rt.update("full") / ("source") through the XRI adapter (same runtime). Right: WL117 prof117_lr3 '
             'CUDA-event substages of the generator (instrumented, separate process). Colours = attribution class (interpretation).')


def fig_recon(A, E):
    Rr = A['W_R']
    modes = [m for m in ('RAW', 'U', 'G', 'T') if m in Rr]
    if not modes:
        return
    fig, ax = plt.subplots(figsize=(11, 4))
    y = np.arange(len(modes))
    for j, (k, lab, c) in enumerate((('steady_1spp_ms', 'steady 1 spp', '#84b9f3'), ('steady_4spp_ms', 'steady 4 spp', COL['A']),
                                     ('new_camera_each_frame_4spp_ms', 'new camera every frame, 4 spp', COL['B']))):
        v = [Rr[m][k] for m in modes]
        ax.barh(y + (j - 1) * 0.27, v, 0.25, color=c, label=lab)
        for yy, vv in zip(y + (j - 1) * 0.27, v):
            ax.text(vv, yy, f' {vv:.2f}', va='center', fontsize=8)
    ax.set_yticks(y, [{'RAW': 'RAW (no reconstruction)', 'U': 'U network', 'G': 'G network', 'T': 'T network'}[m] for m in modes])
    ax.invert_yaxis(); ax.set_xlabel('median frame time (ms)'); ax.set_xlim(right=max(Rr[m]['new_camera_each_frame_4spp_ms'] for m in modes) * 1.12)
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    ax.set_title('Living Room 3: XRI reconstruction frame time by mode (640 x 360)')
    save(fig, E, 'reconstruction_lr3_frame_time_by_mode', 'Reconstruction (XRI) on LR3: frame time by mode',
         'recon_xri.ReconPipeline on the W_N runtime; "new camera every frame" alternates five yaw poses so the guide cache misses.')


def fig_h2(A, E):
    F = A['W_F']
    if 'arms_ms' not in F:
        return
    arms = list(F['arms_ms'])
    fig, ax = plt.subplots(figsize=(12, 4.8))
    st = [('sender_kernels_only_ms', 'D', 'sender kernels() (input independent)'), ('sender_contraction_only_ms', 'B', 'sender contractions'),
          ('couple_ms', 'C', 'couple'), ('project_ms', 'E', 'project'), ('receiver_weights_only_ms', 'D', None),
          ('receiver_ms', 'B2', 'receiver (incl. weights)')]
    for i, a in enumerate(arms):
        left = 0
        r = F['arms_ms'][a]
        for k, c, lab in st:
            if k == 'receiver_weights_only_ms':
                continue
            v = r[k]
            ax.barh(i, v, left=left, color=COL.get(c, '#f9b48f'), edgecolor='white', linewidth=1.5, label=lab if i == 0 else None)
            left += v
        ax.plot([r['chain_end_to_end_ms']] * 2, [i - 0.4, i + 0.4], color=TXT, lw=2)
        ax.text(max(left, r['chain_end_to_end_ms']), i, f'  chain {r["chain_end_to_end_ms"]:.2f} ms', va='center', fontsize=8)
    ax.set_yticks(range(len(arms)), arms); ax.invert_yaxis()
    ax.set_xlabel('median ms; segments = separately timed stages, black tick = end-to-end chain')
    ax.legend(fontsize=8, loc='lower right'); ax.set_title('WL126D E2 cohort functional chain: stage time per arm')
    save(fig, E, 'functional_e2_chain_stage_time_per_arm', 'Functional (WL126D E2): chain stage time per arm',
         'Stages timed separately (synchronised); their sum can exceed the end-to-end chain because each separate call pays its own launch '
         'latency. D1 / D4_SS = scalar arms; D3_FF / D4_FF_native = functional sender with dense / native coupling; D2_FF_r16 / r256 = '
         'low-rank angular kernel variants.')
    if 'utilisation' in F:
        u = F['utilisation']
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        labs = ['dense coupling', 'native bank coupling']
        for j, (key, t) in enumerate((('functional', 'functional coefficients (sender output)'), ('scalar', 'scalar bins'))):
            gen = [u[c][f'{key}_coefficients_generated' if key == 'functional' else 'scalar_bins_generated'] for c in ('dense', 'native')]
            rd = [u[c][f'{key}_coefficients_read' if key == 'functional' else 'scalar_bins_read'] for c in ('dense', 'native')]
            x = np.arange(2)
            ax[j].bar(x - 0.2, gen, 0.38, color='#9c9c9c', label='generated per call')
            ax[j].bar(x + 0.2, rd, 0.38, color=COL['B'], label='distinct values read')
            for xx, g, r in zip(x, gen, rd):
                ax[j].text(xx + 0.2, r, f'{100 * r / g:.1f} %', ha='center', va='bottom', fontsize=8)
            ax[j].set_xticks(x, labs); ax[j].set_yscale('log'); ax[j].set_title(t, fontsize=10)
        ax[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(1.1, -0.1), ncol=2)
        fig.suptitle('Functional E2 cohort: generated vs consumed coefficients (one light evaluation)', y=1.03)
        save(fig, E, 'functional_e2_generated_vs_consumed_coefficients', 'Functional: generated vs consumed coefficients',
             'Generated = sender output entries (patch x bin x 441 local coefficients, and scalar bins); read = distinct entries that the coupling '
             'actually indexes (unique Qh columns). Percent = read / generated.')
    if 'readout_ms' in F:
        ro = F['readout_ms']
        ks = [k for k in ('low_only', 'native3', 'native3_plus_1_learned', 'native3_plus_2_learned') if k in ro]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        ax.barh(range(len(ks)), [ro[k] for k in ks], color=[COL['A'], COL['A'], COL['B'], COL['B']][:len(ks)])
        for i, k in enumerate(ks):
            ax.text(ro[k], i, f' {ro[k]:.2f} ms', va='center', fontsize=8)
        kh = F.get('readout_kernel_history', {})
        nr = ((A.get('nsys_ranges') or {}).get('h2_e2') or {}).get('readout_launch')
        ax.set_yticks(range(len(ks)), ['low-order only', '+ 3 native reps', '+ 1 learned rep', '+ 2 learned reps'][:len(ks)])
        ax.invert_yaxis(); ax.set_xlabel('median ms per readout launch (16 spp, 256 x 256)')
        if kh:
            ax.set_title('E2 camera readout launch; Dr.Jit kernel time per launch: ' +
                         ', '.join(f'{v["drjit_kernel_ms_sum"]:.2f}' for v in kh.values()) + ' ms')
        save(fig, E, 'functional_e2_camera_readout_launch_time', 'Functional: camera readout launch time by representation set',
             'er_render with increasing sets of table representations; the title lists the summed Dr.Jit kernel_history time of one instrumented '
             'launch per set.' + (f' Under Nsight Systems (set: 3 native reps + D3_FF patch) the synchronised readout range holds '
             f'{nr["gpu_busy_ms"]:.2f} ms of GPU busy time (kernels incl. OptiX, copies) in {nr["wall_ms"]:.2f} ms wall; the rest is not GPU work '
             '(figure: GPU busy vs wall time).' if nr else ''))
    if 'dynamic' in F:
        d = F['dynamic']
        ge = d.get('geometry_edit_E2_T1') or {}
        il = d.get('illumination_change') or {}
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={'wspace': 0.75})
        for j, (dd, t) in enumerate(((il, 'illumination change (fixture <-> light 119)'), (ge, 'geometry edit E2_T0 -> E2_T1'))):
            ks = [k for k in dd if k != 'total_ms' and dd[k] is not None]
            ax[j].barh(range(len(ks)), [dd[k] for k in ks], color=COL['C'] if j else COL['A'])
            for i, k in enumerate(ks):
                ax[j].text(dd[k], i, f' {dd[k]:.1f}', va='center', fontsize=8)
            ax[j].set_yticks(range(len(ks)), [k.replace('_ms', '').replace('_', ' ') for k in ks]); ax[j].invert_yaxis()
            ax[j].set_xscale('log'); ax[j].set_xlim(right=max(dd[k] for k in ks) * 4); ax[j].set_xlabel('median ms (log)'); ax[j].set_title(f'{t}; total {dd.get("total_ms", 0):.1f} ms', fontsize=10)
        save(fig, E, 'functional_e2_dynamic_update_cost', 'Functional: dynamic update cost (illumination change, geometry edit)',
             'Every dependent part re-executed as the historical implementation does; parameters are reused unchanged in both cases.')


def fig_opt(A, E):
    O = A['W_O']
    if 'camera_timers_ms' not in O:
        return
    T = O['camera_timers_ms']
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={'width_ratios': [1.3, 1]})
    parts = [('first_hit_ml', 'C', 'camera first hits'), ('smooth_chain', 'B', 'interface-response excursion'),
             ('continuation/room_opt', 'A2', 'room-first receiver lookup'), ('continuation/native_walk_pt86', 'A', 'native room walk')]
    left = 0
    for k, c, lab in parts:
        v = T.get(k, 0)
        ax[0].barh(0, v, left=left, color=COL.get(c, '#84b9f3'), edgecolor='white', linewidth=2, label=lab)
        left += v
    rest = T.get('continuation', 0) - T.get('continuation/native_walk_pt86', 0) - T.get('continuation/room_opt', 0)
    ax[0].barh(0, rest, left=left, color=COL['F'], edgecolor='white', linewidth=2, label='continuation transfers (device <-> host <-> Dr.Jit)')
    left += rest
    other = T['camera_half_total'] - left
    ax[0].barh(0, max(0, other), left=left, color=COL['G'], edgecolor='white', linewidth=2, label='other (untimed)')
    ax[0].set_yticks([0], [f'camera side, learned arm\n{T["camera_half_total"]:.0f} ms'])
    ax[0].set_xlabel('ms (timers on module attributes, instrumented)'); ax[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2)
    k = O.get('camera_side_kernel_vs_cpu')
    if k:
        ax[1].bar([0, 1, 2], [k['wall_ms'], k['cpu_self_ms'], k['kernel_ms']], color=['#9c9c9c', COL['F'], COL['A']])
        for xx, v in zip([0, 1, 2], [k['wall_ms'], k['cpu_self_ms'], k['kernel_ms']]):
            ax[1].text(xx, v, f'{v:.0f} ms', ha='center', va='bottom', fontsize=8)
        ax[1].set_xticks([0, 1, 2], ['wall', 'torch CPU\nself time', 'summed GPU\nkernel time (torch)'])
        ax[1].set_title(f'torch.profiler: {k["launches"]} kernel launches, mean {k["mean_kernel_us"]:.1f} us', fontsize=10)
    fig.suptitle('B_SPH optical camera side (smooth glass sphere, 512 x 512, 32 spp, view V0)', y=1.03)
    save(fig, E, 'optical_b_sph_camera_side_time_breakdown', 'Optical (WL130A B_SPH): camera-side time breakdown',
         'Left: timers installed on camopt130a attributes (detail mode; parity vs the plain run within the run-to-run floor). Right: the same '
         'camera side under torch.profiler: summed kernel time vs CPU time. Dr.Jit / Mitsuba kernels are not in the torch numbers.')
    mc = O.get('maps_counts', {}).get('compose_atoms')
    led = (O.get('ledger') or {})
    if mc:
        orders = sorted([k for k in mc if k.startswith('order')], key=lambda s: int(s[5:]))
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={'wspace': 0.3})
        ot = O.get('composition_order_tail')
        if ot:
            rem = np.asarray(ot['remaining_exit_fraction_after_order'])
            ax[0].semilogy(np.arange(rem.size), np.maximum(rem, 1e-12), color=COL['A'], marker='o', ms=3)
            for (thr, c), yy in zip((('0.001', COL['D']), ('0.0001', COL['F'])), (1e-9, 1e-11)):
                k = ot['thresholds'][thr]['order_k']
                ax[0].axvline(k, color=c, lw=1, ls='--')
                ax[0].text(k + 1, yy, f'< {thr} remains after order {k}', color=c, fontsize=8, va='center')
            ax[0].set_xlabel('order k'); ax[0].set_ylabel('exit energy after order k / total exit energy')
            ax[0].set_title(f'remaining exit energy after order k\n(every order processes {mc[orders[0]]["rows_processed"]:,} rows)', fontsize=10)
        fx = next(iter(led.values()), {}).get('ledger', {}) if led else {}
        ex = fx.get('exit_by_order')
        if ex:
            ex = np.asarray(ex, float)
            ax[1].semilogy(np.arange(len(ex)), np.maximum(ex, 1e-12), color=COL['B'], marker='o', ms=3)
            ax[1].set_xlabel('order'); ax[1].set_ylabel('exit energy (ledger units, log)')
            ax[1].set_title('exit energy per order, summed over RGB\n(FIX maps, learned arm)', fontsize=10)
        save(fig, E, 'optical_b_sph_atoms_and_exit_energy_by_order', 'Optical: composition rows and exit energy by order',
             'compose_atoms counted copy (parity vs plain exact). Inside a dielectric sphere every interior event produces both an exit and a '
             'continuation, so all rows stay active at every order up to the fixed WL130 limit; the exit energy per order falls by orders of '
             'magnitude while the processed rows stay constant. Order 0 = direct reflection.')
    if 'dynamic_ms' in O:
        d = O['dynamic_ms']
        fig, ax = plt.subplots(figsize=(12, 4))
        ks = ['maps_total_ms', 'camera_side_ms', 'native_split_ms', 'opt_room_first_ms']
        names = ['receiver maps', 'learned camera side', 'native camera split', 'room-first optical frame']
        cases = [c for c in ('camera_only', 'E1_COL', 'E2_MOV') if c in d]
        for i, c in enumerate(cases):
            left = 0
            for k, nm, col in zip(ks, names, [COL['C'], COL['B'], COL['A'], '#84b9f3']):
                v = d[c].get(k) or 0
                ax.barh(i, v, left=left, color=col, edgecolor='white', linewidth=2, label=nm if i == 0 else None)
                left += v
            ax.text(left, i, f'  {d[c].get("total_ms", left):.0f} ms', va='center', fontsize=8)
        ax.set_yticks(range(len(cases)), ['camera move only (maps cached)', 'E1 light colour change', 'E2 sphere moved'][:len(cases)])
        ax.invert_yaxis(); ax.set_xlabel('median ms'); ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=4)
        ax.set_title('B_SPH dynamic updates: what is recomputed and its cost')
        save(fig, E, 'optical_b_sph_dynamic_update_cost', 'Optical: dynamic update cost',
             'Historical implementation: a colour-only change and a rigid move both recompute every receiver map; a camera move reuses them.')


def fig_memory(A, E):
    inv = A['W_N'].get('memory', {}).get('inventory')
    F = A['W_F']
    if not inv:
        return
    flat = {}
    for k, v in inv.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (int, float)) and kk != 'nvidia_smi_used_mib':
                    flat[f'{k}.{kk}'] = vv
        elif isinstance(v, (int, float)):
            flat[k] = v
    ks = sorted(flat, key=lambda k: -flat[k])[:16]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'wspace': 0.7})
    ax[0].barh(range(len(ks)), [flat[k] / 2 ** 20 for k in ks], color=COL['E'])
    ax[0].set_yticks(range(len(ks)), ks); ax[0].invert_yaxis(); ax[0].set_xlabel('MiB (logical bytes)')
    ax[0].set_title('LR3 native: largest persistent buffers')
    if 'coupling_bytes' in F:
        cb = F['coupling_bytes']
        items = [('dense Qh', cb['dense']['Qh']), ('dense Pm', cb['dense']['Pm']), ('dense P1', cb['dense']['P1']),
                 ('native Qh', cb['native']['Qh']), ('native Pm', cb['native']['Pm']), ('native P1', cb['native']['P1'])]
        sb = F['state_bytes'].get('D3_FF', {})
        items += [(f'D3_FF {k}', v) for k, v in sb.items()]
        items = sorted(items, key=lambda t: -t[1])
        ax[1].barh(range(len(items)), [v / 2 ** 20 for _, v in items], color=COL['C'])
        ax[1].set_yticks(range(len(items)), [k for k, _ in items]); ax[1].invert_yaxis(); ax[1].set_xscale('log')
        ax[1].set_xlabel('MiB (log)'); ax[1].set_title('E2 functional: coupling operators and per-call state', fontsize=10)
    save(fig, E, 'memory_persistent_state_native_and_functional', 'Memory: persistent state (native LR3) and functional coupling / state',
         'Logical bytes from tensor shapes (torch allocator values and nvidia-smi totals are in analysis133.json; Dr.Jit allocations lie '
         'outside the torch allocator).')


def fig_rank(A, E):
    rows = A['attribution'][:24]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(14, 0.52 * len(rows) + 1.6))
    y = np.arange(len(rows))
    ax.barh(y, [100 * r['fraction'] for r in rows], color=[COL[r['cls']] for r in rows],
            hatch=None, edgecolor=['#000000' if r['label'] == 'ESTIMATED' else 'white' for r in rows], linewidth=1)
    for yy, r in zip(y, rows):
        s = r['S_max']
        ax.text(100 * r['fraction'], yy, f'  {r["ms"]:.2f} / {r["path_ms"]:.1f} ms   S_max {s:.2f}x' + ('  (ESTIMATED)' if r['label'] == 'ESTIMATED' else ''),
                va='center', fontsize=7.5)
    ax.set_yticks(y, [f'{r["item"]}\n{r["workload"]}, path: {r["critical_path"]}' for r in rows], fontsize=7.2); ax.invert_yaxis()
    ax.set_xlabel('share of its own measured critical path (%)'); ax.set_xlim(0, 125)
    legend_classes(ax, {r['cls'] for r in rows})
    ax.set_title('Ranked cost items: share of the critical path they sit on, and theoretical headroom S_max = 1 / (1 - f)')
    save(fig, E, 'ranked_cost_items_and_theoretical_headroom', 'Ranked cost items and theoretical headroom',
         'Each item is a fraction f of the critical path named in the table (different paths are not additive). S_max = 1 / (1 - f) is the '
         'upper bound if that item alone vanished; it is theoretical, not a demonstrated speedup. Outlined bars are ESTIMATED.')


def fig_nsys(A, E):
    ns = A['nsys']
    ks = [k for k in ns if k.endswith('_cuda_gpu_kern_sum') and ns[k].get('kernels')]
    if not ks:
        return
    fig, axs = plt.subplots(1, len(ks), figsize=(7.5 * len(ks), 4.6), gridspec_kw={'wspace': 1.0})
    axs = np.atleast_1d(axs)
    for ax, k in zip(axs, ks):
        top = ns[k]['top'][:8]
        ax.barh(range(len(top)), [t['share'] for t in top], color=COL['A'])
        ax.set_yticks(range(len(top)), [t['name'][:40] for t in top], fontsize=7); ax.invert_yaxis(); ax.set_xlim(right=max(t['share'] for t in top) * 1.45)
        for i, t in enumerate(top):
            ax.text(t['share'], i, f' {t["instances"]}x, {t["avg_us"]:.0f} us', va='center', fontsize=7)
        ax.set_xlabel('% of summed GPU kernel time')
        ax.set_title(f'{k.replace("_cuda_gpu_kern_sum", "")}: {ns[k]["instances"]} launches, '
                     f'{100 * ns[k]["instances_avg_below_10us"] / max(1, ns[k]["instances"]):.0f} % < 10 us', fontsize=9)
    fig.suptitle('Nsight Systems: top kernels by summed GPU time (aggregate work, not elapsed time)')
    save(fig, E, 'nsight_systems_top_kernels_per_workload', 'Nsight Systems: top kernels per workload',
         'Summed kernel time over the whole profiled loop; "< 10 us" = share of launches whose average duration is below 10 us. The native LR3 '
         'process yielded no CUDA kernel trace (see the protocol); its kernels are in the torch.profiler / Dr.Jit numbers instead.')


def fig_gpu_idle(A, E):
    nr = A.get('nsys_ranges') or {}
    rows = []
    for db, keys in (('h2_e2', ('readout_launch', 'native_table')), ('opt_sph', ('camera_side_8spp', 'native_split_8spp', 'maps_FIX_small'))):
        for k in keys:
            r = (nr.get(db) or {}).get(k)
            if r:
                rows.append((f'{"functional E2" if db == "h2_e2" else "optical B_SPH"}: {k.replace("_", " ")}', r))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(12, 0.7 * len(rows) + 1.6))
    y = np.arange(len(rows))
    wall = [r['wall_ms'] for _, r in rows]; busy = [r['gpu_busy_ms'] for _, r in rows]
    ax.barh(y, wall, color='#d9d9d9', label='wall time of the synchronised range')
    ax.barh(y, busy, 0.5, color=COL['A'], label='GPU busy (union of kernel / copy intervals)')
    for yy, (_, r) in zip(y, rows):
        ax.text(r['wall_ms'], yy, f'  busy {100 * r["gpu_busy_ms"] / r["wall_ms"]:.0f} %, {r["kernels"]:.0f} kernels, mean {r["mean_kernel_us"]:.1f} us',
                va='center', fontsize=8)
    ax.set_yticks(y, [n for n, _ in rows]); ax.invert_yaxis(); ax.set_xscale('log'); ax.set_xlabel('ms (log), median over loop iterations after the first')
    ax.legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2); ax.set_xlim(right=max(wall) * 30)
    ax.set_title('Nsight Systems: GPU busy time inside synchronised NVTX ranges')
    save(fig, E, 'nsight_systems_gpu_busy_vs_wall_time_per_range', 'Nsight Systems: GPU busy vs wall time per synchronised range',
         'Each range ends with a synchronisation, so wall time is elapsed time; GPU busy is the union of kernel, memcpy and memset intervals '
         'inside it. The functional per-stage ranges are excluded (they hold submission time only). The native LR3 process has no kernel trace.')


# ------------------------------------------------------------------------------------------------ package
def table(rows, head):
    h = '<tr>' + ''.join(f'<th>{html.escape(str(c))}</th>' for c in head) + '</tr>'
    return '<table>' + h + ''.join('<tr>' + ''.join(f'<td>{html.escape(str(c))}</td>' for c in r) + '</tr>' for r in rows) + '</table>'


def fmt(v, n=3):
    return '-' if v is None else (f'{v:.{n}g}' if isinstance(v, float) else str(v))


def package(A, run, E, dev):
    E.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    FIGS.clear()
    for f in (fig_rank, fig_native, fig_recon, fig_h2, fig_opt, fig_memory, fig_gpu_idle, fig_nsys):
        try:
            f(A, E)
        except Exception as e:  # noqa: BLE001  (presentation only; record and continue)
            FIGS.append({'kind': 'note', 'file': None, 'title': f'figure {f.__name__} not drawn', 'caption': repr(e)})
    att = table([[r['workload'], r['critical_path'], r['item'], fmt(r['ms']), fmt(r['path_ms']), f'{100 * r["fraction"]:.1f} %',
                  f'{r["S_max"]:.2f}x', r['cls'], r['label'], r['fact']] for r in A['attribution']],
                ['workload', 'critical path', 'item', 'ms', 'path ms', 'f', 'S_max', 'class', 'label', 'implementation fact'])
    N = A['W_N']
    ops = table([[k, fmt(v['B3']), fmt(v['B1']), fmt(v['B1_over_B3'])] for k, v in N.get('ops_ms', {}).items()],
                ['operation', 'B3 ms', 'B1 ms', 'B1 / B3'])
    parts = []
    for f in FIGS:
        if f.get('kind') == 'note':
            parts.append(f'<section class="note"><h3>{html.escape(f["title"])}</h3><p>{html.escape(f["caption"])}</p></section>')
        else:
            parts.append(f'<figure><img src="{html.escape(f["file"])}" alt="{html.escape(f["title"])}">'
                         f'<figcaption><b>{html.escape(f["title"])}</b><br>{html.escape(f["caption"])}</figcaption></figure>')
    title = ('DEVELOPMENT RUN (non-evidence) - ' if dev else '') + 'WL133 reviewer package: H2 transport economics baseline profiling'
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:16px auto;max-width:1400px;padding:0 16px;color:#191919;line-height:1.45}}
h1{{font-size:21px}} h2{{font-size:16px;margin-top:24px;border-bottom:1px solid #ddd;padding-bottom:4px}} h3{{font-size:14px}}
table{{border-collapse:collapse;font-size:10px;margin:8px 0 14px}} td,th{{border:1px solid #ccc;padding:2px 5px;text-align:left;vertical-align:top}}
th{{background:#f3f3f3}} .box{{background:#f6f6f6;border-left:4px solid {'#e0457b' if dev else '#257de0'};padding:8px 12px;margin:10px 0}}
figure{{margin:0 0 28px;break-inside:avoid;page-break-inside:avoid}} img{{max-width:100%;height:auto;border:1px solid #ddd}} figcaption{{font-size:12.5px;margin-top:6px}}
section.note{{border:1px dashed #b00040;padding:10px 14px;margin:0 0 20px}} .defs{{font-size:12.5px;background:#f6f6f6;padding:8px 12px 8px 28px}}
@page{{size:A4 landscape;margin:10mm}}
@media print{{body{{max-width:none;margin:0}} h2{{break-after:avoid}} tr{{break-inside:avoid}}
figure,section.note{{break-before:page;break-inside:avoid;page-break-inside:avoid;margin:0}}
img{{display:block;max-width:100%;max-height:150mm;width:auto;height:auto;object-fit:contain}}
figcaption{{break-inside:avoid;page-break-inside:avoid}} h2.newpage{{break-before:page}} h2.figs{{display:none}}}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>Worklog: docs/worklogs/133_WORKLOG_H2_TRANSPORT_ECONOMICS_BASELINE_PROFILING.md. Code: experiments/ecro_prof133 (protocol/prof133.json,
native133.py, h2_133.py, opt133.py, ana133.py). Run root: {html.escape(os.path.relpath(str(run), REPO).replace(os.sep, "/"))}. Measurement only: nothing was optimised, trained or
changed; no figure here is a speedup claim.</p>
<div class="box">Host: local RTX 5080 (960 GB/s), driver 610.88, uncontended per the protocol gate. Nsight Compute: {html.escape(str(A.get('ncu_status')))}.</div>
<h2>How to read the figures</h2><ul class="defs">
<li>Times are synchronised wall-clock medians unless a caption says "summed kernel time" (aggregate GPU work, not elapsed time).</li>
<li>Colours of cost items = attribution class: {html.escape('; '.join(f'{k} {v}' for k, v in CLS.items()))}. The class is an interpretation of the implementation fact listed with each item.</li>
<li>S_max = 1 / (1 - f) for an item that is a fraction f of its own critical path: a theoretical bound, never a demonstrated speedup. Items on different paths are not additive.</li>
<li>Workloads: W_N = Living Room 3 native ECRO (WL117 runtime); W_R = XRI reconstruction on W_N; W_F = WL126D E2 functional cohort (component level); W_O = WL130A B_SPH optical scene with the WL130 C2_SMOOTH response.</li></ul>
<h2>Ranked cost items</h2>{att}
<h2>Native LR3 lifecycle operations (WL117 bench, uncontended)</h2>{ops}
<h2 class="figs">Figures</h2>
{chr(10).join(parts)}
<h2 class="newpage">Files</h2><p>manifest.json lists every file with its sha256; analysis133.json holds every derived number with its source.</p>
</body></html>'''
    (E / 'analysis133.json').write_text(json.dumps(A, indent=1), encoding='utf-8', newline='\n')
    (E / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    pdf = (E / 'index.pdf').resolve()
    pdf.unlink(missing_ok=True)
    prof = tempfile.mkdtemp(prefix='edge133_')
    subprocess.run([str(EDGE), '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--user-data-dir={prof}', f'--print-to-pdf={pdf}',
                    (E / 'index.html').resolve().as_uri()], check=True, timeout=300, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    last = -1
    for _ in range(300):
        time.sleep(1)
        sz = pdf.stat().st_size if pdf.exists() else -1
        if sz > 0 and sz == last:
            break
        last = sz
    shutil.rmtree(prof, ignore_errors=True)
    figs = [f for f in FIGS if f.get('kind') != 'note']
    man = {'batch': 'WL133', 'development_run': dev, 'run_root': os.path.relpath(str(run), REPO).replace(os.sep, '/'), 'protocol': 'experiments/ecro_prof133/protocol/prof133.json',
           'error_map_scale': 'not applicable (no image comparison in this batch)', 'n_figures': len(figs), 'figure_seconds': time.time() - t0,
           'figures': [{'file': f['file'], 'title': f['title'], 'sha256': sha(E / f['file'])} for f in figs],
           'notes': [f for f in FIGS if f.get('kind') == 'note'],
           'analysis133_json_sha256': sha(E / 'analysis133.json'), 'index_html_sha256': sha(E / 'index.html'),
           'index_pdf_sha256': sha(pdf) if pdf.exists() else None,
           'note': 'Presentation only; no gate reads this folder.'}
    (E / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n')
    print(len(figs), 'figures; pdf', pdf.stat().st_size if pdf.exists() else None, flush=True)


def main():
    ph = sys.argv[1] if len(sys.argv) > 1 else 'prim'
    run = REPO / 'results' / 'prof133' / ('primary' if ph == 'prim' else 'dev')
    E = REPO / 'evaluation' / '133' / ('' if ph == 'prim' else 'dev')
    R = load(run)
    A = analyse(R)
    out = run / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'analysis133.json').write_text(json.dumps(A, indent=1), encoding='utf-8', newline='\n')
    package(A, run, E, ph != 'prim')


if __name__ == '__main__':
    main()
