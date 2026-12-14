"""WL132 evaluation module 'xri': Amendment 1 reconstruction evaluation (protocol int132_v1 verdicts V14b, V14c, V14d).

Protocol (experiments/ecro_int132/protocol/protocol132.json, FROZEN at 67bc609e):
  V14b  "C3 frames through XRI with cross_binding: SUPPORTED iff R1' qualifications (i) scalar mode R1' = R1 bitwise and (ii) bin/patch
        mean = H2 table pass and the U / G / T runs execute; NOT_SUPPORTED iff a qualification fails"
  V14c  "D01 bundles through XRI with out-of-scene checkpoints: diagnostic only; at most CONDITIONALLY (executes, labelled); NOT_TESTED if
        not run"
  V14d  "transferability: improvement ratio r = err(mode output vs C0) / err(RAW 4-spp vs C0) for U, G, T on C3 vs on C2 frames (same cam /
        spp / seeds); SUPPORTED iff r_C3 <= 1.10 x r_C2 for U, G and T; CONDITIONALLY iff for at least one mode; NOT_SUPPORTED iff for none"
  (V14a = Stage B group A / B and V14e = lifecycle + RAW overhead are produced elsewhere.)

Arms (protocol stage C): C0 = same-stack 65,536 spp physical reference of lr3_edit132 ref (--c0, npz with full / full_A / full_B ...);
C1 = VDEN_F_10202 (results/ecro_lr3_114c/server/VDEN/F_10202/model.pt); C2 = C1 weights in the integrated native mode
(xri_132.LR3Renderer132.set_scalar_h2_from_checkpoint: core132 ECROH2(SCALAR) path, content-verified native binding); C3 = train132 --arm h2
checkpoints (results/int132/primary/train/lr3_h2_s13201 / s13202 model.pt), functional H2 state (xri_132.LR3Renderer132.set_functional_h2,
cross_binding); C3s = train132 --arm scalar checkpoints (scalar-mode states of the trained framework: qualification (i) only).

Workload of the existing XRI evaluation (WL117 eval_r117 / WL118A v_replay_xri, reviewer replay): 640 x 360, 4 spp, 8 replicates, WL117
'eval' fresh seeds eval_r117.fresh_seed('lr3', index(LG01), 4, rep) with the replay launch rule common_r117.launch_seed_splitmix(seed, 0),
realization 0, TOTAL = LOW + HIGH (+ EMIT, added after reconstruction). Camera: C0 exists only for the LR3 scene sensor (V0), so the
evaluation camera is the scene camera as an XRI camera record (xri_132.scene_camera_record statements = WL118A v_rawqc_xri, the existing
XRI evaluation that uses the scene camera); the seed values are those of the XRI LR3 replay view LG01 (interpretation, recorded).
Error metric (WL117 eval_r117 / metrics_r114.roi_metrics): TOTAL MSE over the 'all' ROI (first-hit valid_frac > 0 of the U guide set),
mean over pixels x RGB, one value per replicate; err = the mean over the 8 replicates; r = err(mode) / err(RAW) of the same arm.
Reported alongside (not used by the rule): full-frame MSE, debiased relative RMSE (C0 half variance), signed luminance bias.

Processes (IFACE132 process discipline): the driver imports numpy only and runs every arm in its own child process:
  lr3 C2 / C3 seeds / C3s seeds   new stack (one LR3Backend each; no historical rtlr3_r117 renderer is ever opened here)
  d01b                            legacy stack: D3 frames (learned H2 D01 checkpoint + frozen LearnK, optical_132 Pipeline) at the Stage D
                                  configurations SPH / RSPH (V0, first light) + first-hit guide lanes (d01_guides132) -> hashed bundles
                                  (xri_132.write_bundle) + a tagged physical reference (d01_132.reference_tagged, two halves)
  d01x                            new stack: the bundles through xri_132.BundleRenderer132 + ReconPipeline132(cross_binding=True), LR3 and
                                  SSS checkpoints (out-of-scene), RAW / U / G (T unsupported: bundles carry no R1' lanes)
The driver aggregates the child records (numpy only) into <out>/xri_result.json.

  python eval132_xri.py --out DIR --c0 C0.npz            (new stack; full protocol workload)
  python eval132_xri.py --out DIR --c0 C0.npz --dev      (reduced: 320 x 180, 2 replicates, D01 64 px / SPH only; random-init stand-ins
                                                          for missing checkpoints, labelled DEV; never evidence)
  python eval132_xri.py --aggregate --out DIR            (re-run the numpy-only aggregation on an existing DIR)
Exit: 0 = ran and every internal check passes; 1 = ran, an internal check failed; 2 = error (a child failed / missing input).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
MODULE = 'xri'
SCHEMA = 'wl132-eval-xri-1'
NEW_PY = Path(r'C:/Users/dna10/rest_rt117_venv/Scripts/python.exe')
LEGACY_PY = REPO / 'external' / '8dna26' / '.venv-cu128' / 'Scripts' / 'python.exe'
PROTOCOL = HERE / 'protocol' / 'protocol132.json'
SOURCES = HERE / 'protocol' / 'sources132.json'
PRIMARY = REPO / 'results' / 'int132' / 'primary'
C1_CKPT = REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'
C1_SHA = '3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4'
RELATION_LR3 = REPO / 'results' / 'int132' / 'relation132_lr3.pt'
C3_DEFAULT = [PRIMARY / 'train' / 'lr3_h2_s13201' / 'model.pt', PRIMARY / 'train' / 'lr3_h2_s13202' / 'model.pt']
C3S_DEFAULT = [PRIMARY / 'train' / 'lr3_scalar_s13201' / 'model.pt', PRIMARY / 'train' / 'lr3_scalar_s13202' / 'model.pt']
D3_DEFAULT = PRIMARY / 'train' / 'd01_h2_s13211' / 'model.pt'          # protocol D: D3 seed 13211 primary

MODES = ('RAW', 'U', 'G', 'T')
V14D_FACTOR = 1.10                         # protocol V14d
FULL = {'res': [640, 360], 'spp': 4, 'reps': 8, 'realizations': [0], 'seed_view': 'LG01', 'seed_family': 'eval',
        'd01_fx': ['SPH', 'RSPH'], 'd01_res': 128, 'd01_spp': 4, 'd01_reps': 8, 'd01_ref_spp_half': 512, 'd01_ref_seeds': [1324101, 1324102],
        'd01_n_atoms': 1 << 20, 'd01_ckpt_scenes': ['lr3', 'sss'], 'mem_gb_lr3': 4.0, 'mem_gb_d01': 4.0, 'boot': 2000, 'boot_seed': 1321401}
DEV = dict(FULL, res=[320, 180], reps=2, d01_fx=['SPH'], d01_res=64, d01_reps=2, d01_ref_spp_half=32, d01_n_atoms=1 << 16, boot=200)
INTERPRETATIONS = [
    "V14d camera: C0 (lr3_edit132 ref) exists only for the LR3 scene sensor V0, so the XRI evaluation camera is V0 as an XRI camera record "
    "(xri_132.scene_camera_record = the WL118A v_rawqc_xri statement); the camera record frame is checked against the scene-sensor frame "
    "(RAW E1 / E2 component means, WL118A frame rule 1e-4).",
    "V14d spp / seeds: the existing XRI LR3 evaluation (WL117 eval_r117 fresh mode / WL118A v_replay_xri replay): 4 spp, replicates 0-7, "
    "seed = eval_r117.fresh_seed('lr3', index(LG01), 4, rep), launch state common_r117.launch_seed_splitmix(seed, 0), realization 0. "
    "The seed VALUES are those of the XRI replay view LG01 (the only XRI LR3 replay view); they are applied at the V0 camera.",
    "V14d error metric: WL117 eval_r117 primary metric = TOTAL MSE (metrics_r114.roi_metrics 'mse', mean over pixels x RGB) on the 'all' "
    "ROI (valid_frac > 0 of the first-hit U guides); TOTAL = LOW + HIGH + EMIT (render132; EMIT is identical in every mode and 0 at V0) vs "
    "C0 FULL (FULL = DI + GI; XRI reconstructs E1 + E2 + HIGH). err = mean over the replicates of the per-replicate MSE; r = err(mode) / "
    "err(RAW) within one arm (same frames).",
    "V14d two C3 seeds: the comparison r_C3 <= 1.10 r_C2 is evaluated per C3 seed; the primary per-mode flag holds iff it holds for EVERY C3 "
    "seed evaluated (the protocol names C3 = seeds 13201 and 13202); per-seed and any-seed flags are reported too.",
    "V14b qualification (i) 'scalar mode R1' = R1 bitwise': evaluated on every scalar-mode state of this evaluation: C2 (C1 weights through "
    "ECROH2(SCALAR), required) and the trained C3s scalar controls (when their checkpoints exist); T-guide R1' (functional) vs R1 (native "
    "lane on the same scalar table) all non-key fields bitwise, R1D' vs R1D, and lane level (rw / r bitwise) at the evaluation camera "
    "(the xri_132 selftest Q1 statements). A C3 (S = A = 3) state has no scalar mode; (i) qualifies the R1' evaluation path itself.",
    "V14b qualification (ii) 'bin/patch mean = H2 table': on each C3 seed's functional state, the xri_132 selftest Q2 (ii) statements "
    "(exact fan quadrature, Dunavant degree 5, 2 midpoint subdivisions on mixed cells, exact within-bin angular quadrature, production "
    "eval_functional; patches: rng 1320902, 40 random + 8 mixed-cell + 4 inactive-node patches) with its criterion max_rel_floor <= 1e-5, "
    "uv round trip <= 1e-9, mixed-cell level difference <= 1e-8. Its negative controls and the real-lane check are internal checks.",
    "V14b 'the U / G / T runs execute': every C3 U / G / T render of the V14d workload returns finite LOW / HIGH / TOTAL with binding status "
    "'cross_binding' (label 'checkpoint transferability (new domain)'); the pipeline without the flag must refuse (internal check).",
    "V14c: D01 bundles = D3 integrated frames (learned H2 D01 checkpoint seed 13211 + frozen LearnK; optical_132 ARMS['D3'], default "
    "optics) at the Stage D configurations SPH and RSPH (fixture_config default placement, first light only, camera V0, res 128), 4 spp, "
    "8 replicates with the V14d seed values used as D01 render seeds (D01 launch rule seed * 1000003), first-hit guide lanes of "
    "d01_guides132 (no R1' lanes: T unsupported, refusal recorded). The integrated frame is stored aggregated by XRI slot (EMIT / E1 / E2 / "
    "HIGH sums, per-tag means in the bundle meta). Out-of-scene checkpoints: LR3 and SSS U / G realization 0. Diagnostic error: TOTAL MSE "
    "vs d01_132.reference_tagged TOTAL (2 x 512 spp, seeds 1324101 / 1324102; full reference, D3 declared omissions included), labelled.",
    "Verdict labels in this file are the literal rule applied to the measured flags (suggested); the verdict script decides.",
]


# ====================================================================================================================== helpers
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def lf_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def array_sha256(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype.str).encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                                    # noqa: BLE001
        return f'unavailable: {e!r}'


def git_dirty(paths):
    try:
        r = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--'] + [str(p) for p in paths], capture_output=True, text=True,
                           timeout=30)
        return r.stdout.strip().splitlines()
    except Exception as e:                                    # noqa: BLE001
        return [f'unavailable: {e!r}']


def jd(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, tuple)):
        return list(x)
    if isinstance(x, Path):
        return str(x)
    return str(x)


def jdump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=jd), encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def code_sha():
    files = {'eval132_xri': HERE / 'eval132_xri.py', 'xri_132': HERE / 'xri_132.py', 'lr3_132': HERE / 'lr3_132.py',
             'core132': HERE / 'core132.py', 'train132': HERE / 'train132.py', 'd01_132': HERE / 'd01_132.py',
             'd01_guides132': HERE / 'd01_guides132.py', 'optical_132': HERE / 'optical_132.py',
             'recon_xri': EXP / 'ecro_recon_xri' / 'recon_xri.py', 'pipe_r117': EXP / 'ecro_rep117' / 'pipe_r117.py',
             'rtlr3_r117': EXP / 'ecro_rep117' / 'rtlr3_r117.py', 'eval_r117': EXP / 'ecro_rep117' / 'eval_r117.py',
             'metrics_r114': EXP / 'ecro_rep114' / 'metrics_r114.py'}
    return {k: {'sha256': file_sha256(p), 'lf_sha256': lf_sha256(p)} for k, p in files.items() if p.exists()}


def frozen_sources_check():
    """LF sha256 of every frozen file listed in sources132.json vs the file now (the evaluation must run on the frozen framework)."""
    src = json.loads(SOURCES.read_text(encoding='utf-8'))
    rows = {k: {'expected': v, 'now': lf_sha256(REPO / k) if (REPO / k).exists() else None} for k, v in src['files'].items()}
    for v in rows.values():
        v['equal'] = v['expected'] == v['now']
    rel = src.get('relation_lr3', {})
    return {'files': rows, 'all_equal': all(v['equal'] for v in rows.values()), 'relation_lr3_expected': rel}


# ====================================================================================================================== child: LR3 arm
def _gpu_cap(torch, mem_gb):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1.0, mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))


def _devmem(torch):
    f, t = torch.cuda.mem_get_info()
    return {'device_used_all_processes_mib': (t - f) / 2 ** 20, 'torch_alloc_mib': torch.cuda.memory_allocated() / 2 ** 20,
            'torch_max_alloc_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'torch_max_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20}


def child_lr3(spec):
    """One LR3 arm in this process alone. spec: arm ('C2' | 'C3' | 'C3s'), ckpt (path or 'random:<seed>' in dev), res, spp, items
    (seed, sd), realizations, c0 (path; None skips the error metrics), render (bool), out_json, out_npz, mem_gb, dev."""
    t_all = time.perf_counter()
    rec = {'schema': SCHEMA + '-child-lr3', 'arm': spec['arm'], 'ckpt': spec['ckpt'], 'pid': os.getpid(), 'dev': spec['dev'],
           'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'checks': {}, 'timing': {}, 'ok': False}
    CK, T = rec['checks'], rec['timing']
    sys.path.insert(0, str(HERE))
    import xri_132 as X
    H = X._init_heavy()
    M = H['_mods']
    L132, XR, PP, RT, C17, torch, C, P, mi, dr = (M[k] for k in ('L132', 'XR', 'PP', 'RT', 'C17', 'torch', 'C', 'P', 'mi', 'dr'))
    for d_ in (EXP / 'ecro_recon_xri' / 'validation',):
        if str(d_) not in sys.path:
            sys.path.insert(0, str(d_))
    import common_xri as CX
    import train132 as TR
    _gpu_cap(torch, spec['mem_gb'])
    torch.cuda.reset_peak_memory_stats()
    DEV = L132.DEV
    rec['versions'] = L132.E.versions()
    rec['torch_flags'] = {'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                          'memory_cap_gib': spec['mem_gb']}
    res = tuple(spec['res'])
    arm = spec['arm']
    t = time.perf_counter()
    be = L132.LR3Backend({'res': res})
    r = H['LR3Renderer132'](be, res)
    T['backend_s'] = time.perf_counter() - t
    import types
    _, cam = H['scene_camera_record'](types.SimpleNamespace(lr=types.SimpleNamespace(scene=be.scene)))
    rec['camera'] = cam
    rec['camera_rule'] = 'LR3 scene sensor (V0) as an XRI camera record: xri_132.scene_camera_record (WL118A v_rawqc_xri statements)'
    rec['res'] = list(res)
    rec['items'] = spec['items']

    def gcmp(gA, gB):                                         # xri_132 selftest gcmp statements
        a, b = CX.gflat(gA), CX.gflat(gB)
        out = {'names_equal': sorted(a) == sorted(b)}
        for k in sorted(set(a) & set(b)):
            if k == 'keys':
                out['keys_bitwise'] = bool(np.array_equal(a[k], b[k]))
            else:
                out[k] = bool(np.array_equal(a[k], b[k]))
        out['all_non_key_bitwise'] = all(v for k, v in out.items() if k not in ('keys_bitwise', 'names_equal')) and out['names_equal']
        return out

    # ------------------------------------------------------------------------------------------------ transport state
    t = time.perf_counter()
    ck = spec['ckpt']
    is_random = str(ck).startswith('random:')
    rec['checkpoint'] = {'path': ck, 'random_init_dev_stand_in': is_random}
    if not is_random:
        rec['checkpoint']['file_sha256'] = file_sha256(ck)
    rows_be = torch.as_tensor(be.npz['rows'])
    lights = P.SceneLights(64)
    extra = {}
    if arm == 'C2':
        Bs, Bt, vrec = r.set_scalar_h2_from_checkpoint(ck)
        rec['transport'] = r.transport_binding()
        rec['verified_producer'] = vrec
        CK['C2_checkpoint_is_C1'] = bool(rec['checkpoint']['file_sha256'] == C1_SHA == L132.CKPT_SHA)
        CK['C2_binding_native_verified'] = rec['transport']['kind'] == 'native'
        del Bs, Bt
    else:
        if is_random:
            seed = int(str(ck).split(':')[1])
            torch.manual_seed(seed)
            model = TR.build_model('h2' if arm == 'C3' else 'scalar')
            if arm == 'C3':
                with torch.no_grad():                         # xri_132 selftest phase C random init (non-uniform phi)
                    model.head_phi[-1].weight.mul_(10.0)
                    model.head_phi[-1].bias.normal_(0.0, 0.5)
            TR.set_rows(model, rows_be.float())
            flags = {'random_init_dev_stand_in': seed}
        else:
            state = torch.load(ck, map_location='cpu', weights_only=True)
            model, flags = TR.load_model_for_eval(state, 'h2' if arm == 'C3' else 'scalar')
        model = model.to(DEV).eval()
        rows_m = TR.native_of(model).mat_states.detach().cpu()
        rec['model'] = {'load_flags': flags, 'param_sha256': C.sha256_state_dict(model.state_dict()),
                        'rows_equal_backend_rows': bool(torch.equal(rows_m.float(), rows_be.float()))}
        CK[f'{arm}_model_rows_equal_backend_rows'] = rec['model']['rows_equal_backend_rows']
        CK[f'{arm}_model_loaded_without_flags'] = (not flags) or is_random
        gs = be.geostate(DEV)
        if arm == 'C3':
            basis = L132.H2_BASIS
            ch = be.chart(basis)
            # relation: the frozen training relation file (digest-verified by train132.load_relation; digest / file sha vs sources132)
            src = json.loads(SOURCES.read_text(encoding='utf-8'))['relation_lr3']
            rel_path = Path(spec.get('relation') or RELATION_LR3)
            Bn = TR.load_relation(rel_path, dev=DEV)
            rel = Bn.rel
            relrec = {'path': str(rel_path), 'file_sha256': file_sha256(rel_path), 'digest': Bn.digest,
                      'expected_file_sha256': src['file_sha256'], 'expected_digest': src['digest'],
                      'basis': list(Bn.basis), 'mass_equal_chart_float32': bool(torch.equal(Bn.mass.float().cpu(),
                                                                                             torch.as_tensor(ch.mass).float())),
                      'active_equal_chart': bool(Bn.active is not None and torch.equal(Bn.active.cpu(), torch.as_tensor(ch.active))),
                      'hit_equal_geostate': bool(torch.equal(rel.hit.long(), gs.hit.reshape(-1).long().to(rel.hit.device))),
                      'dbin_equal_geostate': bool(torch.equal(rel.dbin.long(), gs.dbin.reshape(-1).long().to(rel.dbin.device)))}
            # content digest is the identity (lr3_132 --selftest rewrites the file with the same content); file sha reported only
            relrec['file_sha_equal_sources132'] = relrec['file_sha256'] == relrec['expected_file_sha256']
            relrec['ok'] = bool(relrec['digest'] == relrec['expected_digest']
                                and tuple(relrec['basis']) == (basis.su, basis.sv, basis.az, basis.ap) and relrec['mass_equal_chart_float32']
                                and relrec['active_equal_chart'] and relrec['hit_equal_geostate'] and relrec['dbin_equal_geostate'])
            rec['relation'] = relrec
            CK['C3_relation_is_frozen_training_relation'] = relrec['ok']
            mass = torch.as_tensor(ch.mass, device=DEV, dtype=torch.float32)
            t1 = time.perf_counter()
            s, sg = be.source(lights, basis)
            T['source_s'] = time.perf_counter() - t1
            with torch.no_grad():
                f = model.factors(gs)
                out = C.apply_h2(f, gs, rel, torch.as_tensor(sg, device=DEV)[None], mass, basis)
                bf = L132.outgoing_coeffs_blocked(f, out['y_single'])[0].contiguous()
                Bs_f, Bt_f = C.bin_mean_tables(f, out['y_single'], out['y_tail'], mass)
                Bs_raw, _ = C.bin_mean_tables(f, out['y_single'], out['y_tail'], torch.as_tensor(ch.raw_mass, device=DEV, dtype=torch.float32))
            Bs_f, Bt_f, Bs_raw = Bs_f[0].contiguous(), Bt_f[0].contiguous(), Bs_raw[0].contiguous()
            phi = f['phi']
            rec['phi_stats'] = {'min': float(phi.min()), 'max': float(phi.max()),
                                'mass_norm_err': float(((phi * model.mu).sum(-1) - 1).abs().max())}
            rec['state_stats'] = {'b_single_mean': float(bf.double().mean()), 'Bs_mean': float(Bs_f.double().mean()),
                                  'Bt_mean': float(Bt_f.double().mean()), 'finite': bool(torch.isfinite(bf).all() and torch.isfinite(Bt_f).all())}
            CK['C3_state_finite'] = rec['state_stats']['finite']
            del out, f, rel, Bn
            import gc
            gc.collect(); torch.cuda.empty_cache()
            p_ = C.Prov('core132.apply_h2', 'functional', checkpoint=rec['model']['param_sha256'], revisions=be.revision(),
                        note=f"eval132_xri C3 {ck}")
            r.set_functional_h2(bf, Bt_f, ch, Bs_f, Bt_f, rec['model']['param_sha256'], producer=f'train132 h2 checkpoint {ck}', prov=[p_])
            extra.update(basis=basis, ch=ch, bf=bf, Bs=Bs_f, Bt=Bt_f, Bs_raw=Bs_raw)
        else:                                                   # C3s: ECROH2(SCALAR) trained control (lr3_132.integrated_scalar_tables statements)
            relS = be.relation(C.SCALAR, dev=DEV)
            st = torch.as_tensor(be.source(lights, C.SCALAR)[0], device=DEV).float()
            one = torch.ones(be.N, 1, device=DEV)
            with torch.no_grad():
                f = model.factors(gs)
                out = C.apply_h2(f, gs, relS, st[None, :, None], one, C.SCALAR)
                Bs, Bt = C.bin_mean_tables(f, out['y_single'], out['y_tail'], one)
            kind = r.set_scalar_h2(Bs[0], Bt[0], producer=f'train132 scalar checkpoint {ck}')
            rec['scalar_install_kind'] = kind
            del out, f, relS, Bs, Bt
        rec['transport'] = r.transport_binding()
    T['state_s'] = time.perf_counter() - t
    rec['mem_after_state'] = _devmem(torch)

    # ------------------------------------------------------------------------------------------------ qualification (i): scalar mode
    if arm in ('C2', 'C3s'):
        t = time.perf_counter()
        q1 = {}
        g_nat = r.guides(cam, ('edir', 'R1'), r1='native_table')
        g_fun = r.guides(cam, ('edir', 'R1'), r1='functional')
        q1['T_guides_R1prime_vs_R1'] = gcmp(g_nat, g_fun)
        q1['T_guides_R1Dprime_vs_R1D'] = gcmp(r.guides(cam, ('edir', 'R1'), corrupt=True, r1='native_table'),
                                              r.guides(cam, ('edir', 'R1'), corrupt=True, r1='functional'))
        sens = r._sensor(cam)
        lanes, _ = RT.guide_lanes(be.ctx, be.ctx.scene, sens, r.res, 4, ('R1',), r._tr['B_scalar_d'])
        dr.eval(lanes); dr.sync_thread()
        rl = r._r1_lanes(sens)
        val = r.eval_functional(rl['pid'], rl['bn'], rl['wl'], rl['x1'])
        nat = torch.stack([lanes[f'r{c}'].torch() for c in range(3)], 1)
        mine = torch.where(rl['fr'][:, None], val, torch.zeros_like(val))
        q1['lane_level'] = {'rw_bitwise': bool(torch.equal(lanes['rw'].torch(), rl['fr'].float())), 'r_bitwise': bool(torch.equal(nat, mine)),
                            'lanes': int(nat.shape[0]), 'front_lanes': int(rl['fr'].sum())}
        q1['pass'] = bool(q1['T_guides_R1prime_vs_R1']['all_non_key_bitwise'] and q1['T_guides_R1Dprime_vs_R1D']['all_non_key_bitwise']
                          and q1['lane_level']['rw_bitwise'] and q1['lane_level']['r_bitwise'] and q1['lane_level']['front_lanes'] > 0)
        q1['statement'] = ("xri_132 selftest Q1 statements on this arm's scalar-mode state at the evaluation camera: T guides with "
                           "r1='native_table' (native lane on the scalar table) vs r1='functional' (R1'), the same for D (R1D vs R1D'), "
                           "lane level rw / r bitwise")
        rec['qualification_i'] = q1
        T['qualification_i_s'] = time.perf_counter() - t
        del rl, val, nat, mine, lanes

    # ------------------------------------------------------------------------------------------------ qualification (ii): bin / patch mean
    if arm == 'C3':
        t = time.perf_counter()
        rec['qualification_ii'], rec['real_lanes'] = q2_and_real_lanes(r, be, cam, extra, L132, C, torch, DEV)
        CK['C3_q2_negative_controls_fail'] = rec['qualification_ii']['negative_controls_fail']
        CK['C3_R1prime_real_lanes_vs_independent_core132'] = rec['real_lanes']['pass']
        T['qualification_ii_s'] = time.perf_counter() - t

    # ------------------------------------------------------------------------------------------------ renders (V14b runs / V14d metrics)
    if spec['render']:
        t = time.perf_counter()
        rec.update(render_lr3(spec, r, be, cam, H, M, CX, CK))
        T['render_s'] = time.perf_counter() - t
    rec['mem_end'] = _devmem(torch)
    T['total_s'] = time.perf_counter() - t_all
    rec['ok'] = all(bool(v) for v in CK.values())
    jdump(spec['out_json'], rec)
    return rec


def q2_and_real_lanes(rC, be, camA, ex, L132, C, torch, DEV):
    """xri_132 selftest phase C, (ii) bin / patch mean of R1' vs the H2 scalar table Bs + Bt and the real-lane check, on the trained
    functional state (statements copied; selftest patches rule rng 1320902, q2_level 2, tolerance 1e-5)."""
    basis, ch, bf, Bs_f, Bt_f, Bs_raw = ex['basis'], ex['ch'], ex['bf'], ex['Bs'], ex['Bt'], ex['Bs_raw']
    q2 = {}
    rng = np.random.default_rng(1320902)
    act = ch.active
    fan = be.fan(basis)
    mixm = C.mixed_cell_mask(fan, act, basis)
    n_tri = np.bincount(fan.pid.cpu().numpy(), minlength=be.N)
    n_mix = np.bincount(fan.pid.cpu().numpy(), weights=mixm.cpu().numpy().astype(np.float64), minlength=be.N)
    mixed_p = np.flatnonzero(n_mix > 0)
    inact_nomix = np.flatnonzero((~act.all(1)) & (n_mix == 0))
    pats = np.unique(np.concatenate([rng.choice(be.N, 40, replace=False), rng.choice(mixed_p, min(8, mixed_p.size), replace=False),
                                     inact_nomix[:4]]))
    q2_level = 2
    lam5 = torch.as_tensor(C.TRI_RULE5_PTS, device=fan.uv.device)
    qw5 = torch.as_tensor(C.TRI_RULE5_W, device=fan.uv.device)
    cen_t, t_t, b_t, lo_t, hi_t = (torch.as_tensor(np.asarray(x_, np.float64), device=DEV) for x_ in (ch.cen, ch.t, ch.b, ch.lo, ch.hi))

    def spatial_rule(p_, level_mixed):
        selp = fan.pid == int(p_)
        A_p = fan.w[selp].sum()
        uvs, ws = [], []
        for msk, lev in ((selp & ~mixm, 0), (selp & mixm, level_mixed)):
            if not bool(msk.any()):
                continue
            u3, w3 = C._subdivide(fan.uv[msk], fan.w[msk], lev)
            qq = torch.einsum('pj,qjc->qpc', lam5, u3)
            uvs.append(qq.reshape(-1, 2)); ws.append((qw5.view(1, 7) * w3.view(-1, 1)).reshape(-1))
        uv_ = torch.cat(uvs).to(DEV); w_ = (torch.cat(ws) / A_p).to(DEV)
        tt_, bb_ = t_t[int(p_)], b_t[int(p_)]
        ext_ = hi_t[int(p_)] - lo_t[int(p_)]
        ct_ = lo_t[int(p_), 0] + uv_[:, 0] * torch.clamp(ext_[0], min=1e-12)
        cb_ = lo_t[int(p_), 1] + uv_[:, 1] * torch.clamp(ext_[1], min=1e-12)
        g11, g12, g22 = (tt_ * tt_).sum(), (tt_ * bb_).sum(), (bb_ * bb_).sum()
        det = g11 * g22 - g12 * g12
        al = (g22 * ct_ - g12 * cb_) / det; be_ = (g11 * cb_ - g12 * ct_) / det
        X_ = cen_t[int(p_)] + al[:, None] * tt_ + be_[:, None] * bb_
        u2, v2 = ch.uv(torch.full((X_.shape[0],), int(p_), device=DEV, dtype=torch.long), X_)
        rt_ = float(torch.maximum((u2 - uv_[:, 0]).abs(), (v2 - uv_[:, 1]).abs()).max())
        return X_, w_, rt_, float(A_p)
    qz = (np.arange(basis.az - 1) + 0.5) / (basis.az - 1) if basis.az > 1 else np.array([0.5])
    qp = (np.arange(basis.ap - 1) + 0.5) / (basis.ap - 1) if basis.ap > 1 else np.array([0.5])
    TZ, TP = np.meshgrid(qz, qp, indexing='ij'); TZ, TP = TZ.ravel(), TP.ravel()
    nq = TZ.size
    NBn = 64
    bins = np.arange(NBn)
    iz, ip = bins // 16, bins % 16
    zz = (iz[:, None] + TZ[None]) / 4.0
    ph = (ip[:, None] + TP[None]) * (2 * np.pi / 16) - np.pi
    rr = np.sqrt(np.maximum(1 - zz * zz, 0))
    wl_b = np.stack([rr * np.cos(ph), rr * np.sin(ph), zz], -1).reshape(-1, 3)
    bn_b = np.repeat(bins, nq)
    Mq = wl_b.shape[0]
    wl_t = torch.as_tensor(wl_b, device=DEV, dtype=torch.float32)
    bn_t = torch.as_tensor(bn_b, device=DEV, dtype=torch.long)
    b2, _, _ = C.bin_local(wl_t[:, 0], wl_t[:, 1], wl_t[:, 2])
    bin_ok = bool(torch.equal(b2, bn_t))

    def patch_mean(p_, X_, w_):
        acc = torch.zeros(NBn, 3, device=DEV, dtype=torch.float64)
        blk = max(1, (1 << 20) // Mq)
        for a_ in range(0, X_.shape[0], blk):
            Xb, wb = X_[a_:a_ + blk], w_[a_:a_ + blk]
            n_ = Xb.shape[0]
            v_ = rC.eval_functional(torch.full((n_ * Mq,), int(p_), device=DEV, dtype=torch.long), bn_t.repeat(n_), wl_t.repeat(n_, 1),
                                    Xb.repeat_interleave(Mq, 0)).double().view(n_, NBn, nq, 3)
            acc += torch.einsum('n,nbqc->bc', wb, v_) / nq
        return acc.cpu().numpy()

    def q2_ok(rec_, tab_):
        return bool(bin_ok and L132.max_rel_floor(rec_, tab_) <= 1e-5)
    rec_mean = np.zeros((len(pats), NBn, 3), np.float64)
    rule_pts, rt_err = [], 0.0
    hfn = lambda p_, u_, v_: ch.hats(p_, u_, v_)  # noqa: E731
    rules = {}
    for j, p_ in enumerate(pats):
        X_, w_, rte, A_p = spatial_rule(p_, q2_level)
        rules[int(p_)] = (X_, w_)
        rule_pts.append(int(X_.shape[0])); rt_err = max(rt_err, rte)
        rec_mean[j] = patch_mean(p_, X_, w_)
    pats_t = torch.as_tensor(pats, device=fan.pid.device)
    selm = mixm & torch.isin(fan.pid, pats_t)
    A_all = torch.zeros(be.N, dtype=torch.float64, device=fan.w.device).index_add_(0, fan.pid, fan.w)
    selp_all = torch.isin(fan.pid, pats_t)
    base_ = C.fan_integrate(fan, hfn, be.N, sel=selp_all & ~mixm)
    mL = C.fan_integrate(fan, hfn, be.N, level=q2_level, sel=selm)
    mL1 = C.fan_integrate(fan, hfn, be.N, level=q2_level + 1, sel=selm)
    Ainv = 1.0 / A_all.clamp(min=1e-300).view(-1, 1)
    lvl_diff = float(((mL1 - mL) * Ainv)[pats_t].abs().max())
    m_q2 = ((base_ + mL) * Ainv)[pats_t].cpu().numpy()
    mass_vs_chart = float(np.abs(m_q2 - np.asarray(ch.mass, np.float64)[pats]).max())
    tab = (Bs_f + Bt_f)[torch.as_tensor(pats, device=DEV)].double().cpu().numpy()
    d = np.abs(rec_mean - tab)
    q2['patches'] = int(len(pats))
    q2['patches_with_inactive_nodes'] = int((~act[pats].all(1)).sum())
    q2['patches_with_mixed_cells'] = int((n_mix[pats] > 0).sum())
    q2['fan_triangles'] = int(n_tri[pats].sum())
    q2['spatial_points'] = int(sum(rule_pts))
    q2['angular_points_per_bin'] = int(nq)
    q2['directions_in_their_bin'] = bin_ok
    q2['uv_lift_roundtrip_max_abs'] = rt_err
    q2['mixed_cell_level_diff_max_abs'] = lvl_diff
    q2['h_tilde_patch_mean_vs_chart_mass_max_abs'] = mass_vs_chart
    q2['rel_l1'] = float(d.sum() / max(np.abs(tab).sum(), 1e-300))
    q2['max_rel_floor'] = L132.max_rel_floor(rec_mean, tab)
    q2['max_abs'] = float(d.max())
    q2['tolerance_max_rel'] = 1e-5
    q2['pass'] = bool(q2_ok(rec_mean, tab) and rt_err <= 1e-9 and lvl_diff <= 1e-8)
    q2['criterion'] = 'xri_132 selftest CK Q2_R1prime_bin_patch_mean_eq_H2_table: max_rel_floor <= 1e-5 and uv round trip <= 1e-9 and level diff <= 1e-8'
    vv_rel = []
    nc = {}
    tab_raw = (Bs_raw + Bt_f)[torch.as_tensor(pats, device=DEV)].double().cpu().numpy()
    nc['raw_mass_table'] = {'max_rel_floor': L132.max_rel_floor(rec_mean, tab_raw), 'check_returns': q2_ok(rec_mean, tab_raw),
                            'patches_with_inactive_nodes': q2['patches_with_inactive_nodes']}
    cpats = [int(p_) for p_ in pats if n_mix[p_] == 0 and act[p_].all()][:6]
    sc_, ac_ = basis.S // 2, basis.A // 2
    jj = [int(np.flatnonzero(pats == p_)[0]) for p_ in cpats]
    bsg = rC._tr['b_single']
    idx_t = torch.as_tensor(cpats, device=DEV)
    keep = bsg[idx_t, sc_, :, ac_].clone()
    bsg[idx_t, sc_, :, ac_] = keep * 1.01
    try:
        rec_p = np.stack([patch_mean(p_, *rules[p_]) for p_ in cpats])
    finally:
        bsg[idx_t, sc_, :, ac_] = keep
    restored = bool(torch.equal(bsg[idx_t, sc_, :, ac_], keep))
    nc['perturbed_state_1pct'] = {'patches': cpats, 'node': [sc_, ac_], 'max_rel_floor': L132.max_rel_floor(rec_p, tab[jj]),
                                  'check_returns': q2_ok(rec_p, tab[jj]), 'state_restored_bitwise': restored,
                                  'unperturbed_same_patches_check_returns': q2_ok(rec_mean[jj], tab[jj])}
    q2['negative_controls'] = nc
    # the raw-mass control can only fail where a patch has inactive nodes; with none among the selected patches it is not informative
    raw_ok = (not nc['raw_mass_table']['check_returns']) if q2['patches_with_inactive_nodes'] > 0 else True
    q2['negative_controls_fail'] = bool(raw_ok and (not nc['perturbed_state_1pct']['check_returns'])
                                        and nc['perturbed_state_1pct']['state_restored_bitwise']
                                        and (nc['perturbed_state_1pct']['unperturbed_same_patches_check_returns'] == q2['pass']))
    del rules, vv_rel
    # real camera lanes vs an independent per-lane core132 evaluation (selftest C_R1prime_real_lanes_vs_independent_core132)
    sens_ = rC._sensor(camA)
    rl = rC._r1_lanes(sens_)
    idx = rl['fr'].nonzero().squeeze(1)
    pidl, bnl, wll, x1l = rl['pid'][idx], rl['bn'][idx], rl['wl'][idx], rl['x1'][idx]
    val = rC.eval_functional(pidl, bnl, wll, x1l)
    nl = int(idx.numel())
    agree_n = dis_n = 0
    sad = sref = mrel = 0.0
    vmax = float(val.abs().max()) if nl else 0.0
    ck_ = 1 << 17
    for a_ in range(0, nl, ck_):
        sl = slice(a_, min(nl, a_ + ck_))
        w64 = wll[sl].double()
        b2_, tz2, tp2 = C.bin_local(w64[:, 0], w64[:, 1], w64[:, 2])
        u_, v_ = ch.uv(pidl[sl], x1l[sl])
        hh = ch.hats(pidl[sl], u_, v_)
        gg = basis.angular(tz2, tp2)
        ref = torch.einsum('ms,ma,msac->mc', hh, gg, bf[pidl[sl], :, b2_].double()) + Bt_f[pidl[sl], b2_].double()
        got = val[sl].double()
        ag = b2_ == bnl[sl]
        agree_n += int(ag.sum()); dis_n += int((~ag).sum())
        dd = (got - ref).abs()
        sad += float(dd[ag].sum()); sref += float(ref[ag].abs().sum())
        if ag.any():
            mrel = max(mrel, float((dd[ag] / ref[ag].abs().clamp(min=1e-6 * vmax)).max()))
    rlr = {'camera': 'evaluation camera (V0 record)', 'front_lanes': nl, 'bin_agree_lanes': agree_n, 'bin_boundary_disagree_lanes': dis_n,
           'agree_rel_l1': sad / max(sref, 1e-300), 'agree_max_rel_floor': mrel, 'tolerance_max_rel': 1e-5,
           'pass': bool(agree_n > 0 and mrel <= 1e-5)}
    return q2, rlr


def render_lr3(spec, r, be, cam, H, M, CX, CK):
    """V14d workload through ReconPipeline132(cross_binding=True): RAW / U / G / T (realizations), replicates; per-replicate metrics vs C0
    on the 'all' ROI; camera-record vs scene-sensor frame check; refusal without the flag (non-native transports)."""
    torch, C17, XR, PP = M['torch'], M['C17'], M['XR'], M['PP']
    DEV = M['L132'].DEV
    out = {}
    arm = spec['arm']
    W, Hh = r.res
    luma = torch.as_tensor(np.asarray(C17.C6A.LUMA, np.float64), device=DEV)
    # C0 reference (lr3_edit132 ref npz: (H, W, 3) float32; dev: 2 x 2 box-downsampled to the dev resolution)
    c0 = None
    if spec.get('c0'):
        z = np.load(spec['c0'])
        ds = 1

        def prep(a):
            a = np.asarray(a, np.float64)
            if a.shape[0] != Hh:
                f_ = a.shape[0] // Hh
                assert a.shape[0] == f_ * Hh and a.shape[1] == f_ * W, ('C0 resolution', a.shape, (Hh, W))
                a = a.reshape(Hh, f_, W, f_, 3).mean((1, 3))
            return a.transpose(2, 0, 1)
        full = prep(z['full'])
        if z['full'].shape[0] != Hh:
            ds = z['full'].shape[0] // Hh
        varr = (prep(z['full_A']) - prep(z['full_B'])) ** 2 / 4.0
        c0 = {'full': torch.as_tensor(full, device=DEV), 'var': torch.as_tensor(varr, device=DEV)}
        out['c0'] = {'path': spec['c0'], 'file_sha256': file_sha256(spec['c0']), 'downsample': ds, 'quantity': 'full (FULL = DI + GI)',
                     'mean_full': full.reshape(3, -1).mean(1).tolist()}
    # ROI 'all' = first-hit valid_frac > 0 (WL117 eval masks['all']), from the U guide set at this camera
    gU = r.guides(cam, ())
    vf = gU['valid_frac']
    mk = (vf > 0).reshape(Hh, W)
    out['roi_all'] = {'n_px': int(mk.sum()), 'n_total': int(mk.numel()), 'sha256': array_sha256(mk.cpu().numpy())}

    def metrics(tot):
        if c0 is None:
            return None
        d = tot.double() - c0['full']
        d2 = (d * d).sum(0)
        n = int(mk.sum())
        mse_all = float(d2[mk].sum() / (3 * n))
        mse_full = float(d2.mean() / 3)
        ref2 = float((c0['full'] ** 2).sum(0)[mk].sum() / (3 * n))
        vr = float(c0['var'].sum(0)[mk].sum() / (3 * n))
        ly = float(torch.tensordot(luma, tot.double(), 1)[mk].mean())
        lr = float(torch.tensordot(luma, c0['full'], 1)[mk].mean())
        return {'mse_all': mse_all, 'mse_full': mse_full, 'rel_rmse_all_debiased': float(np.sqrt(max(mse_all - vr, 0.0) / ref2)) if ref2 > 0 else None,
                'var_ref_all': vr, 'bias_luma_all': (ly - lr) / lr if lr != 0 else None}
    # camera record vs the scene sensor (C0's sensor): RAW frame of replicate 0, E1 / E2 / HIGH component means (WL118A frame rule 1e-4)
    it0 = spec['items'][0]
    fr_rec = r.frame(cam, spec['spp'], it0['sd']).clone()
    fr_sen = r.frame(None, spec['spp'], it0['sd']).clone()
    st = CX.stat(fr_rec.view(3, 3, Hh, W).sum(1) if False else fr_rec, fr_sen)
    out['camera_record_vs_scene_sensor'] = {**st, 'rule': 'bitwise or per-component (9 channels) mean rel <= 1e-4 (rules_xri.frame_ok)'}
    CK[f'{arm}_camera_record_matches_scene_sensor'] = bool(st['bitwise'] or st.get('component_mean_rel_max', np.inf) <= 1e-4)
    del fr_rec, fr_sen
    # refusal without the flag (non-native transports): the pipeline stays RAW, nothing is loaded
    if r.transport_binding()['kind'] != 'native':
        plN = H['ReconPipeline132'](r)
        try:
            plN.set_mode('U', 0)
            refused = False
        except H['CrossBindingRequired']:
            refused = bool(plN.mode == 'RAW' and plN.resident()['nets'] == [])
        out['refused_without_cross_binding_flag'] = refused
        CK[f'{arm}_refused_without_cross_binding_flag'] = refused
        del plN
    pl = H['ReconPipeline132'](r, cross_binding=True)
    runs = {}
    e12 = []
    npz = {}
    tsum = {}
    for mode in MODES:
        for k in ([0] if mode == 'RAW' else spec['realizations']):
            name = 'RAW' if mode == 'RAW' else f'{mode}{k}'
            pl.set_mode(mode, k)
            reps = []
            acc = None
            times = []
            for i, it in enumerate(spec['items']):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                o = pl.render132(cam, spec['spp'], it['sd'])
                torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
                tot = o['TOTAL'].clone()
                fin = bool(torch.isfinite(o['LOW']).all() and torch.isfinite(o['HIGH']).all() and torch.isfinite(tot).all())
                rr = {'rep': i, 'seed': it['seed'], 'sd': it['sd'], 'finite': fin, 'binding_status': o['binding']['status'],
                      'binding_label': o['binding'].get('label'), 'r1_mode': o['r1_mode'], 'metrics': metrics(tot),
                      'emit_sum': float(o['EMIT'].double().sum()), 'total_mean': float(tot.double().mean())}
                if mode == 'RAW':
                    comps = r.last['components']
                    e12.append({'rep': i, 'E1_sha256': array_sha256(comps['E1']), 'E2_sha256': array_sha256(comps['E2']),
                                'E1E2_mean': [float(comps['E1'].astype(np.float64).mean()), float(comps['E2'].astype(np.float64).mean())],
                                'HIGH_mean': float((comps['HIGH_single'] + comps.get('HIGH_tail', 0)).astype(np.float64).mean())
                                if 'HIGH_single' in comps else None, 'launch_path': r.last['launch_path']})
                    npz.setdefault('E1E2_rep0', None)
                    if i == 0:
                        npz['E1E2_rep0'] = np.stack([comps['E1'], comps['E2']]).astype(np.float32)
                if i == 0:
                    npz[f'{name}_TOTAL_rep0'] = tot.float().cpu().numpy()
                acc = tot.double() if acc is None else acc + tot.double()
                reps.append(rr)
            npz[f'{name}_TOTAL_repmean'] = (acc / len(spec['items'])).float().cpu().numpy()
            runs[name] = {'mode': mode, 'k': k, 'replicates': reps, 'render_s_median': float(np.median(times)), 'render_s_first': times[0]}
            tsum[name] = float(np.sum(times))
            pl.set_mode('RAW')
    out['nets'] = {}
    for nm in sorted(pl.nets):
        p_ = pl.store.path(nm)
        out['nets'][nm] = {'path': str(p_), 'sha256': file_sha256(p_)}
    out['manifest'] = {'path': str(pl.store.manifest_path), 'sha256': file_sha256(pl.store.manifest_path), 'store': str(pl.store.root)}
    if arm == 'C3':                                     # T descriptor field is R1' and differs from the bin-mean table field
        pl.set_mode('T', spec['realizations'][0])
        pl.render132(cam, spec['spp'], spec['items'][0]['sd'])
        g_T = pl.cache[PP.XN['T']][1]
        g_tab = r.guides(cam, ('edir', 'R1'), r1='native_table')
        out['T_R1_field_is_R1prime'] = r.r1_mode() == 'functional'
        out['R1prime_field_differs_from_bin_mean_table_field'] = not CX.g_equal(g_T, g_tab)
        CK['C3_T_uses_R1prime'] = bool(out['T_R1_field_is_R1prime'] and out['R1prime_field_differs_from_bin_mean_table_field'])
        pl.set_mode('RAW')
    pl.release()
    out['runs'] = runs
    out['E1E2'] = e12
    out['render_time_s'] = tsum
    CK[f'{arm}_all_renders_finite'] = all(rr['finite'] for v in runs.values() for rr in v['replicates'])
    want = {'RAW': 'RAW (no checkpoint read)'}
    exp_nonraw = 'same_snapshot' if r.transport_binding()['kind'] == 'native' else 'cross_binding'
    CK[f'{arm}_binding_status_as_expected'] = all(rr['binding_status'] == want.get(v['mode'], exp_nonraw) for v in runs.values()
                                                 for rr in v['replicates'])
    out['binding_expected_non_raw'] = exp_nonraw
    np.savez_compressed(spec['out_npz'], **npz)
    out['npz'] = {'path': spec['out_npz'], 'sha256': file_sha256(spec['out_npz']), 'arrays': sorted(npz)}
    return out


# ====================================================================================================================== child: D01 bundles (legacy)
def child_d01_bundles(spec):
    """Legacy stack: D3 integrated frames + first-hit guides -> bundles; tagged physical reference halves."""
    t_all = time.perf_counter()
    os.environ.setdefault('D01_LOOP_RECORD', '0')
    sys.path.insert(0, str(HERE))
    rec = {'schema': SCHEMA + '-child-d01b', 'pid': os.getpid(), 'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'dev': spec['dev'],
           'checks': {}, 'configs': {}, 'ok': False}
    CK = rec['checks']
    import torch
    import d01_132 as D
    import optical_132 as O
    import d01_guides132 as DG
    import train132 as TR
    import core132 as CORE
    import xri_132 as X
    _gpu_cap(torch, spec['mem_gb'])
    rec['stack'] = D.stack_info()
    basis = TR.ARM_BASIS['h2']
    ck = spec['ckpt']
    is_random = str(ck).startswith('random:')
    rec['checkpoint'] = {'path': ck, 'random_init_dev_stand_in': is_random}
    if not is_random:
        rec['checkpoint']['file_sha256'] = file_sha256(ck)
    root = Path(spec['bundle_dir'])
    root.mkdir(parents=True, exist_ok=True)
    res, spp = int(spec['res']), int(spec['spp'])
    for fx in spec['fx']:
        t = time.perf_counter()
        cr = {'fx': fx}
        be = D.D01Backend(D.fixture_config(fx), cam='V0', res=res)
        if is_random:
            torch.manual_seed(int(str(ck).split(':')[1]))
            model, flags = CORE.ECROH2(basis), {'random_init_dev_stand_in': True}
        else:
            state = torch.load(ck, map_location='cpu', weights_only=True)
            model, flags = TR.load_model_for_eval(state, 'h2')
        hh = O.H2State(be, model, basis)
        pp = O.Pipeline(be, O.ARMS['D3'], h2=hh, n_atoms=int(spec['n_atoms']))
        cr['model'] = {'load_flags': flags, 'param_sha256': hh.ckpt}
        cr['learnk'] = {'kind': 'rough' if be.pl.dom.alpha > 0 else 'smooth',
                        'ckpt': str(O.LEARNK_CK['ROUGH' if be.pl.dom.alpha > 0 else 'SMOOTH']),
                        'sha256': file_sha256(O.LEARNK_CK['ROUGH' if be.pl.dom.alpha > 0 else 'SMOOTH'])}
        cr['light_convention'] = pp.light_convention()
        cr['build_s'] = time.perf_counter() - t
        t = time.perf_counter()
        lanes, keys = DG.guide_lanes_d01(be.ctx, res)
        cr['guides_s'] = time.perf_counter() - t
        bundles = []
        t = time.perf_counter()
        for i, it in enumerate(spec['items']):
            fr = pp.render(spp, int(it['seed']))
            ic_full = X.iface_frame_check(fr)
            mp = X.xri_mapping_from_events(fr['events'], fr['components'])
            agg = {'EMIT': [], 'E1': [], 'E2': [], 'HIGH_int': []}
            for tag, slot in mp.items():
                agg[{None: 'EMIT', 'E1': 'E1', 'E2': 'E2', 'HIGH': 'HIGH_int'}[slot]].append(tag)
            comps = {k: (sum(fr['components'][t_].astype(np.float64) for t_ in v) if v else np.zeros((res, res, 3))).astype(np.float32)
                     for k, v in agg.items()}
            ev = {'EMIT': 0, 'E1': 1, 'E2': 2, 'HIGH_int': '>=3'}
            frame = {'components': comps, 'events': ev, 'frame_xri': fr['frame_xri'], 'provenance': fr['provenance'],
                     'xri_mapping': X.xri_mapping_from_events(ev, comps),
                     'note': ('D3 integrated frame (optical_132 Pipeline ARMS[D3]) aggregated by XRI slot of the producer mapping '
                              '(xri_132.xri_mapping_from_events); frame_xri = the producer\'s own [E1, E2, HIGH]')}
            ic = X.iface_frame_check(frame)
            stem = root / f'd01_{fx}_D3_r{i}'
            pj = DG.write_d01_bundle(stem, be, frame, lanes, keys, spp, int(it['seed']),
                                     label='D01 D3 integrated frame + first-hit guides: OUT-OF-SCENE reconstruction diagnostic (V14c)',
                                     extra={'transport': f'D3 learned H2 ({ck}) + frozen LearnK', 'h2_state': hh.ckpt,
                                            'arm': 'D3', 'aggregated_tags': {k: v for k, v in agg.items()},
                                            'component_means': {k: [float(x) for x in v.astype(np.float64).mean((0, 1))]
                                                                for k, v in fr['components'].items()},
                                            'iface_check_full_record': {k: v for k, v in ic_full.items() if k != 'derived_mapping'}})
            bundles.append({'rep': i, 'seed': int(it['seed']), 'json': str(pj), 'json_sha256': file_sha256(pj),
                            'npz_sha256': file_sha256(Path(pj).with_suffix('.npz')), 'iface_ok_full_record': bool(ic_full['ok']),
                            'iface_ok_aggregated': bool(ic['ok']), 'n_tags': len(fr['components']),
                            'means': {k: float(v.astype(np.float64).mean()) for k, v in comps.items()}})
        cr['render_s'] = time.perf_counter() - t
        cr['bundles'] = bundles
        CK[f'{fx}_bundles_iface_ok'] = all(b['iface_ok_full_record'] and b['iface_ok_aggregated'] for b in bundles)
        CK[f'{fx}_bundles_EMIT_nonzero'] = all(b['means']['EMIT'] > 0 for b in bundles)
        # tagged physical reference: two independent halves (TOTAL tag)
        t = time.perf_counter()
        tots = []
        for sd in spec['ref_seeds']:
            ref, info = be.reference_tagged(int(spec['ref_spp_half']), int(sd))
            tots.append(np.asarray(ref[:, :, D.TAG_NAMES.index('TOTAL')], np.float64))
        cr['reference_s'] = time.perf_counter() - t
        refp = root / f'd01_{fx}_reference.npz'
        np.savez_compressed(refp, total_A=tots[0].astype(np.float32), total_B=tots[1].astype(np.float32),
                            total=(0.5 * (tots[0] + tots[1])).astype(np.float32))
        cr['reference'] = {'npz': str(refp), 'sha256': file_sha256(refp), 'spp_half': int(spec['ref_spp_half']), 'seeds': spec['ref_seeds'],
                           'estimator': 'd01_132.D01Backend.reference_tagged TOTAL (tracer_d01 Q estimator, all families)',
                           'noise_rmse': float(np.sqrt(np.mean((tots[0] - tots[1]) ** 2)) / 2)}
        rec['configs'][fx] = cr
        del pp, hh, be
        torch.cuda.empty_cache()
    rec['torch_max_alloc_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    rec['seconds'] = time.perf_counter() - t_all
    rec['ok'] = all(bool(v) for v in CK.values())
    jdump(spec['out_json'], rec)
    return rec


# ====================================================================================================================== child: D01 bundles through XRI (new)
def child_d01_xri(spec):
    t_all = time.perf_counter()
    rec = {'schema': SCHEMA + '-child-d01x', 'pid': os.getpid(), 'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'dev': spec['dev'],
           'checks': {}, 'configs': {}, 'ok': False,
           'label': 'OUT-OF-SCENE DIAGNOSTIC (V14c): D01 has no scene-bound reconstruction checkpoint; LR3 / SSS checkpoints via cross_binding'}
    CK = rec['checks']
    sys.path.insert(0, str(HERE))
    import xri_132 as X
    H = X._init_heavy()
    M = H['_mods']
    torch, L132 = M['torch'], M['L132']
    _gpu_cap(torch, spec['mem_gb'])
    DEV = L132.DEV
    rec['versions'] = L132.E.versions()
    d01b = json.loads(Path(spec['d01b_json']).read_text(encoding='utf-8'))
    for fx, cr in d01b['configs'].items():
        z = np.load(cr['reference']['npz'])
        ref = torch.as_tensor(np.asarray(z['total'], np.float64).transpose(2, 0, 1), device=DEV)
        var = torch.as_tensor(((np.asarray(z['total_A'], np.float64) - np.asarray(z['total_B'], np.float64)) ** 2 / 4).transpose(2, 0, 1), device=DEV)
        out = {'reference_sha256_ok': file_sha256(cr['reference']['npz']) == cr['reference']['sha256'], 'scenes': {}}
        CK[f'{fx}_reference_sha256_ok'] = out['reference_sha256_ok']
        rds = [H['BundleRenderer132'](b['json'], ckpt_scene='lr3') for b in cr['bundles']]
        b0 = rds[0]
        mk = None
        for cs in spec['ckpt_scenes']:
            sc = {'runs': {}}
            try:
                for rd in rds:
                    rd.ckpt_scene = cs
                plD = H['ReconPipeline132'](rds[0])
                try:
                    plD.set_mode('U', 0)
                    sc['refused_without_flag'] = False
                except H['CrossBindingRequired']:
                    sc['refused_without_flag'] = True
                pl = H['ReconPipeline132'](rds[0], cross_binding=True)
                for mode in ('RAW', 'U', 'G'):
                    pl.set_mode(mode, 0)
                    reps = []
                    for rd, b in zip(rds, cr['bundles']):
                        pl.set_renderer(rd)
                        m = rd.meta
                        o = pl.render132(m['camera'], m['spp'], m['sd'])
                        if mk is None:
                            g = rd.guides(m['camera'], ())
                            mk = (g['valid_frac'] > 0).reshape(ref.shape[1], ref.shape[2])
                        tot = o['TOTAL'].double()
                        d2 = ((tot - ref) ** 2).sum(0)
                        n = int(mk.sum())
                        emit_ref = torch.from_numpy(np.ascontiguousarray(rd.b['frame']['components']['EMIT'].transpose(2, 0, 1))).to(DEV)
                        reps.append({'rep': b['rep'], 'finite': bool(torch.isfinite(tot).all()), 'binding_status': o['binding']['status'],
                                     'binding_label': o['binding'].get('label'), 'mse_all': float(d2[mk].sum() / (3 * n)),
                                     'mse_full': float(d2.mean() / 3), 'EMIT_unreconstructed_bitwise': bool(torch.equal(o['EMIT'], emit_ref)),
                                     'total_mean': float(tot.mean())})
                    sc['runs'][mode] = reps
                    pl.set_mode('RAW')
                try:
                    pl.set_mode('T', 0)
                    pl.render(b0.meta['camera'], b0.meta['spp'], b0.meta['sd'])
                    sc['T_without_R1prime_lanes_refused'] = False
                except ValueError:
                    sc['T_without_R1prime_lanes_refused'] = True
                sc['nets'] = {nm: {'path': str(pl.store.path(nm)), 'sha256': file_sha256(pl.store.path(nm))} for nm in sorted(pl.nets)}
                pl.release()
                emse = {md: float(np.mean([x['mse_all'] for x in v])) for md, v in sc['runs'].items()}
                sc['err_mse_all'] = emse
                sc['r'] = {md: (emse[md] / emse['RAW'] if emse['RAW'] > 0 else None) for md in ('U', 'G')}
                sc['executed'] = bool(sc['refused_without_flag'] and all(x['finite'] and x['binding_status'] == ('RAW (no checkpoint read)' if md == 'RAW'
                                                                                                                else 'cross_binding')
                                                                         for md, v in sc['runs'].items() for x in v))
                sc['EMIT_passthrough'] = all(x['EMIT_unreconstructed_bitwise'] for v in sc['runs'].values() for x in v)
                CK[f'{fx}_{cs}_EMIT_unreconstructed'] = sc['EMIT_passthrough']
                CK[f'{fx}_{cs}_T_refused'] = sc['T_without_R1prime_lanes_refused']
            except Exception as e:                            # noqa: BLE001  (recorded; out-of-scene diagnostic)
                import traceback
                sc['error'] = repr(e)
                sc['traceback'] = traceback.format_exc()
                sc['executed'] = False
            out['scenes'][cs] = sc
        out['roi_all_px'] = int(mk.sum()) if mk is not None else None
        out['var_ref_all'] = float(var.sum(0)[mk].sum() / (3 * int(mk.sum()))) if mk is not None else None
        rec['configs'][fx] = out
    rec['seconds'] = time.perf_counter() - t_all
    rec['torch_max_alloc_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    rec['ok'] = all(bool(v) for v in CK.values())
    jdump(spec['out_json'], rec)
    return rec


# ====================================================================================================================== driver
def xri_items(cfg):
    """WL117 'eval' fresh seeds of the XRI LR3 replay view (eval_r117.fresh_seed, numpy-only modules) + the splitmix launch rule."""
    sys.path.insert(0, str(EXP / 'ecro_rep117'))
    import eval_r117 as EV
    import common_r117 as C17
    V = json.loads((EXP / 'ecro_rep116' / 'views' / 'lr3_116.json').read_text(encoding='utf-8'))['views']
    idx = int(V[cfg['seed_view']]['index'])
    items = []
    for rep in range(int(cfg['reps'])):
        s = int(EV.fresh_seed('lr3', idx, int(cfg['spp']), rep, cfg['seed_family']))
        items.append({'rep': rep, 'seed': s, 'sd': int(C17.launch_seed_splitmix(s, 0))})
    return items, {'view': cfg['seed_view'], 'view_index': idx, 'rule': "eval_r117.fresh_seed('lr3', idx, spp, rep, 'eval'); "
                                                                       'sd = common_r117.launch_seed_splitmix(seed, 0)'}


def run_child(kind, spec_path, py, log_path, timeout):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    if kind == 'd01b':
        env['D01_LOOP_RECORD'] = '0'
    t0 = time.perf_counter()
    with open(log_path, 'w', encoding='utf-8') as lf:
        try:
            r = subprocess.run([str(py), '-B', str(Path(__file__).resolve()), '--child', kind, '--spec', str(spec_path)], env=env,
                               stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = 'timeout'
    return {'returncode': code, 'seconds': time.perf_counter() - t0, 'log': str(log_path), 'python': str(py)}


def boot_ratio(num, den, n, seed):
    """paired bootstrap over replicates of mean(num) / mean(den) (info only)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    g = np.random.default_rng(seed)
    k = len(num)
    idx = g.integers(0, k, size=(n, k))
    rr = num[idx].mean(1) / den[idx].mean(1)
    return {'ci95': [float(np.quantile(rr, 0.025)), float(np.quantile(rr, 0.975))], 'resamples': n, 'seed': seed}


def aggregate(out_dir):
    out_dir = Path(out_dir)
    cfgf = json.loads((out_dir / 'config.json').read_text(encoding='utf-8'))
    cfg, plan = cfgf['cfg'], cfgf['plan']
    res = {'schema': SCHEMA, 'module': MODULE, 'protocol': 'int132_v1', 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
           'dev': cfgf['dev'], 'label': ('DEV RUN (reduced workload, possibly random-init stand-ins): NOT EVIDENCE' if cfgf['dev'] else
                                         'full protocol workload'),
           'config': cfg, 'plan': plan, 'steps': cfgf.get('steps', {}), 'interpretations': INTERPRETATIONS,
           'provenance': cfgf['provenance'], 'internal_checks': {}, 'timings': {}}
    IC = res['internal_checks']
    steps = cfgf.get('steps', {})
    for nm, st in steps.items():
        IC[f'step_{nm}_returncode_0'] = st.get('returncode') == 0
    ch = {}
    for p in plan:
        pj = Path(p['spec']['out_json'])
        ch[p['name']] = json.loads(pj.read_text(encoding='utf-8')) if pj.exists() else None
        if p['name'] in steps:
            IC[f'step_{p["name"]}_record_present'] = ch[p['name']] is not None
    for nm, c in ch.items():
        if c is not None:
            for k, v in c.get('checks', {}).items():
                IC[f'{nm}:{k}'] = bool(v)
            res['timings'][nm] = c.get('timing') or {'seconds': c.get('seconds')}
    res['children'] = {nm: (None if c is None else {k: v for k, v in c.items() if k not in ('runs',)}) for nm, c in ch.items()}
    lr3 = {nm: c for nm, c in ch.items() if c is not None and c.get('schema', '').endswith('child-lr3')}
    # ------------------------------------------------------------------------------------------------ V14b
    v14b = {}
    qi = {nm: c['qualification_i'] for nm, c in lr3.items() if 'qualification_i' in c}
    v14b['qualification_i'] = {nm: {'pass': q['pass'], 'T_guides_all_non_key_bitwise': q['T_guides_R1prime_vs_R1']['all_non_key_bitwise'],
                                    'D_guides_all_non_key_bitwise': q['T_guides_R1Dprime_vs_R1D']['all_non_key_bitwise'],
                                    'lane_level': q['lane_level']} for nm, q in qi.items()}
    c3_names = [nm for nm, c in lr3.items() if c['arm'] == 'C3']
    c2 = lr3.get('C2')
    v14b['qualification_i_required_states'] = ['C2']
    v14b['qualification_i_pass'] = bool('C2' in qi and all(q['pass'] for q in qi.values()))
    v14b['qualification_ii'] = {nm: {k: lr3[nm]['qualification_ii'][k] for k in ('pass', 'max_rel_floor', 'rel_l1', 'max_abs', 'patches',
                                                                                'patches_with_inactive_nodes', 'patches_with_mixed_cells',
                                                                                'uv_lift_roundtrip_max_abs', 'mixed_cell_level_diff_max_abs')}
                                for nm in c3_names if 'qualification_ii' in lr3[nm]}
    v14b['qualification_ii_pass'] = bool(c3_names and all(lr3[nm].get('qualification_ii', {}).get('pass', False) for nm in c3_names))
    ex = {}
    for nm in c3_names:
        runs = lr3[nm].get('runs', {})
        e = {}
        for name, v in runs.items():
            if v['mode'] == 'RAW':
                continue
            e[name] = bool(v['replicates'] and all(rr['finite'] and rr['binding_status'] == 'cross_binding'
                                                   and rr['binding_label'] == 'checkpoint transferability (new domain)' for rr in v['replicates']))
        ex[nm] = {'runs': e, 'all': bool(e) and all(e.values()) and all(any(n_.startswith(m_) for n_ in e) for m_ in 'UGT'),
                  'refused_without_flag': lr3[nm].get('refused_without_cross_binding_flag')}
    v14b['UGT_execute'] = ex
    v14b['UGT_execute_pass'] = bool(c3_names and all(x['all'] for x in ex.values()))
    q_ok = v14b['qualification_i_pass'] and v14b['qualification_ii_pass']
    if q_ok and v14b['UGT_execute_pass']:
        lab = 'SUPPORTED'
    elif not q_ok:
        lab = 'NOT_SUPPORTED'
    else:
        lab = 'NOT_DETERMINED_BY_RULE (qualifications pass, U / G / T runs did not all execute)'
    v14b['label_literal_rule'] = lab
    v14b['c3_seeds_evaluated'] = c3_names
    res['V14b'] = v14b
    # ------------------------------------------------------------------------------------------------ V14d
    v14d = {'factor': V14D_FACTOR, 'metric': 'mean over replicates of TOTAL MSE on ROI all vs C0 FULL', 'arms': {}}
    rs = {}
    for nm, c in lr3.items():
        if 'runs' not in c or c['arm'] not in ('C2', 'C3'):
            continue
        runs = c['runs']
        if runs['RAW']['replicates'][0]['metrics'] is None:
            continue
        raw = [rr['metrics']['mse_all'] for rr in runs['RAW']['replicates']]
        a = {'err_RAW': float(np.mean(raw)), 'err_RAW_full_frame': float(np.mean([rr['metrics']['mse_full'] for rr in runs['RAW']['replicates']])),
             'rel_rmse_RAW': float(np.mean([rr['metrics']['rel_rmse_all_debiased'] for rr in runs['RAW']['replicates']])), 'modes': {}}
        for name, v in runs.items():
            if v['mode'] == 'RAW':
                continue
            mm = [rr['metrics']['mse_all'] for rr in v['replicates']]
            mf = [rr['metrics']['mse_full'] for rr in v['replicates']]
            a['modes'][name] = {'err': float(np.mean(mm)), 'r': float(np.mean(mm) / np.mean(raw)),
                                'r_full_frame': float(np.mean(mf) / a['err_RAW_full_frame']),
                                'per_rep_ratio': [float(x / y) for x, y in zip(mm, raw)],
                                'rel_rmse_all_debiased': float(np.mean([rr['metrics']['rel_rmse_all_debiased'] for rr in v['replicates']])),
                                'bias_luma_all': float(np.mean([rr['metrics']['bias_luma_all'] for rr in v['replicates']])),
                                'bootstrap_r_info': boot_ratio(mm, raw, cfg['boot'], cfg['boot_seed'])}
            rs[(nm, name)] = a['modes'][name]['r']
        v14d['arms'][nm] = a
    modes_k = [f'{m_}{k}' for m_ in ('U', 'G', 'T') for k in cfg['realizations']]
    comp = {}
    if c2 is not None and ('C2', modes_k[0]) in rs:
        for nm in c3_names:
            comp[nm] = {}
            for name in modes_k:
                if (nm, name) in rs:
                    comp[nm][name] = {'r_C3': rs[(nm, name)], 'r_C2': rs[('C2', name)],
                                      'bound': V14D_FACTOR * rs[('C2', name)], 'pass': bool(rs[(nm, name)] <= V14D_FACTOR * rs[('C2', name)])}
    v14d['comparison'] = comp
    per_mode = {}
    for name in modes_k:
        flags = [comp[nm][name]['pass'] for nm in comp if name in comp[nm]]
        per_mode[name] = {'all_seeds': bool(flags) and all(flags) and len(flags) == len(c3_names), 'any_seed': bool(flags) and any(flags),
                          'per_seed': {nm: comp[nm][name]['pass'] for nm in comp if name in comp[nm]}}
    v14d['per_mode'] = per_mode

    def lab14d(key):
        if not per_mode or not all(len(v['per_seed']) for v in per_mode.values()):
            return 'NOT_TESTED'
        n = sum(1 for v in per_mode.values() if v[key])
        return 'SUPPORTED' if n == len(per_mode) else ('CONDITIONALLY_SUPPORTED' if n >= 1 else 'NOT_SUPPORTED')
    v14d['label_literal_rule_all_seeds'] = lab14d('all_seeds')
    v14d['label_per_seed'] = {}
    for nm in c3_names:
        if nm in comp and comp[nm]:
            n = sum(1 for v in comp[nm].values() if v['pass'])
            v14d['label_per_seed'][nm] = 'SUPPORTED' if n == len(comp[nm]) else ('CONDITIONALLY_SUPPORTED' if n >= 1 else 'NOT_SUPPORTED')
    # same cam / spp / seeds across C2 and C3 (V14d precondition): launch states, camera record, ROI, E1 / E2 of the RAW frames
    same = {}
    if c2 is not None and 'runs' in c2:
        for nm in c3_names:
            c3 = lr3[nm]
            if 'runs' not in c3:
                continue
            e2, e3 = c2['E1E2'], c3['E1E2']
            bit = all(a_['E1_sha256'] == b_['E1_sha256'] and a_['E2_sha256'] == b_['E2_sha256'] for a_, b_ in zip(e2, e3))
            mrel = max(max(abs(a_['E1E2_mean'][j] / b_['E1E2_mean'][j] - 1) for j in range(2)) for a_, b_ in zip(e3, e2))
            same[nm] = {'launch_states_equal': [i['sd'] for i in c2['items']] == [i['sd'] for i in c3['items']],
                        'camera_equal': c2['camera'] == c3['camera'], 'spp_equal': True, 'roi_equal': c2['roi_all']['sha256'] == c3['roi_all']['sha256'],
                        'E1E2_bitwise': bool(bit), 'E1E2_mean_rel_max': float(mrel), 'c0_equal': c2.get('c0', {}).get('file_sha256') == c3.get('c0', {}).get('file_sha256')}
            same[nm]['ok'] = bool(same[nm]['launch_states_equal'] and same[nm]['camera_equal'] and same[nm]['roi_equal'] and same[nm]['c0_equal']
                                  and (same[nm]['E1E2_bitwise'] or same[nm]['E1E2_mean_rel_max'] <= 1e-4))
            IC[f'V14d_same_cam_spp_seeds_{nm}'] = same[nm]['ok']
    v14d['same_cam_spp_seeds'] = same
    res['V14d'] = v14d
    # ------------------------------------------------------------------------------------------------ V14c
    v14c = {'label': 'OUT-OF-SCENE DIAGNOSTIC: D01 has no scene-bound XRI checkpoint (plan 8.2); LR3 / SSS checkpoints through cross_binding'}
    dx = ch.get('d01x')
    if dx is None:
        v14c['run'] = False
        v14c['label_literal_rule'] = 'NOT_TESTED'
    else:
        v14c['run'] = True
        cfgs = {}
        for fx, o in dx['configs'].items():
            cfgs[fx] = {cs: {k: sc.get(k) for k in ('executed', 'refused_without_flag', 'err_mse_all', 'r', 'T_without_R1prime_lanes_refused',
                                                    'EMIT_passthrough', 'error')} for cs, sc in o['scenes'].items()}
        v14c['configs'] = cfgs
        lr3_exec = bool(cfgs) and all(v.get('lr3', {}).get('executed') for v in cfgs.values())
        v14c['executed_lr3_checkpoints'] = lr3_exec
        v14c['executed_all_ckpt_scenes'] = bool(cfgs) and all(sc.get('executed') for v in cfgs.values() for sc in v.values())
        v14c['label_literal_rule'] = 'CONDITIONALLY_SUPPORTED' if lr3_exec else 'NOT_DETERMINED_BY_RULE (run, did not execute)'
        v14c['note'] = ('at most CONDITIONALLY by the protocol; the error ratios r = err(U | G) / err(RAW) vs the full tagged reference are '
                        'diagnostic (D3 declared omissions included in the error; T unsupported: no R1\' lanes in D01 bundles)')
    res['V14c'] = v14c
    res['internal_checks_pass'] = bool(IC) and all(IC.values())
    jdump(out_dir / f'{MODULE}_result.json', res)
    return res


def main_driver(a):
    t_all = time.perf_counter()
    out_dir = Path(a.out)
    if (out_dir / 'config.json').exists():
        raise FileExistsError(f'{out_dir} already holds a run (outputs are never overwritten); use --aggregate to re-aggregate')
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEV if a.dev else FULL)
    parts = set(a.parts.split(','))
    if not Path(sys.executable).resolve() == NEW_PY.resolve():
        log('WARNING: driver python is not the new stack interpreter; children use', NEW_PY, 'and', LEGACY_PY)
    items, seed_rule = xri_items(cfg)
    prov = {'git_head': git_head(), 'git_status_module_files': git_dirty([HERE / 'eval132_xri.py']),
            'code': code_sha(), 'frozen_sources': frozen_sources_check(), 'protocol_sha256_lf': lf_sha256(PROTOCOL),
            'seed_rule': seed_rule, 'python_new': str(NEW_PY), 'python_legacy': str(LEGACY_PY), 'argv': sys.argv}

    def resolve(path, seed, what):
        p = Path(path)
        if p.exists():
            return str(p)
        if a.dev:
            log(f'DEV: {what} {p} missing -> random-init stand-in seed {seed}')
            return f'random:{seed}'
        raise FileNotFoundError(f'{what}: {p}')
    plan = []
    if 'v14bd' in parts:
        c0 = a.c0
        if c0 is None or not Path(c0).exists():
            raise FileNotFoundError(f'--c0 {c0}: the C0 reference npz (lr3_edit132 ref, 65,536 spp) is required for V14d')
        base = {'res': cfg['res'], 'spp': cfg['spp'], 'items': items, 'realizations': cfg['realizations'], 'c0': str(c0),
                'mem_gb': cfg['mem_gb_lr3'], 'dev': bool(a.dev), 'relation': str(RELATION_LR3)}
        plan.append({'name': 'C2', 'kind': 'lr3', 'spec': dict(base, arm='C2', ckpt=str(a.c1), render=True)})
        for i, p in enumerate(a.c3):
            nm = f'C3_{Path(p).parent.name}' if Path(p).exists() else f'C3_{i}'
            plan.append({'name': nm, 'kind': 'lr3', 'spec': dict(base, arm='C3', ckpt=resolve(p, 1320901 + i, 'C3 checkpoint'), render=True)})
        for i, p in enumerate(a.c3s):
            if Path(p).exists() or a.dev:
                nm = f'C3s_{Path(p).parent.name}' if Path(p).exists() else f'C3s_{i}'
                plan.append({'name': nm, 'kind': 'lr3', 'spec': dict(base, arm='C3s', ckpt=resolve(p, 1320951 + i, 'C3s checkpoint'),
                                                                     render=False)})
            else:
                prov.setdefault('c3s_missing', []).append(str(p))
    if 'v14c' in parts:
        d01_items = [{'rep': it['rep'], 'seed': it['seed']} for it in items[:cfg['d01_reps']]]
        bdir = out_dir / 'd01_bundles'
        plan.append({'name': 'd01b', 'kind': 'd01b', 'spec': {'fx': cfg['d01_fx'], 'res': cfg['d01_res'], 'spp': cfg['d01_spp'],
                                                              'items': d01_items, 'ref_spp_half': cfg['d01_ref_spp_half'],
                                                              'ref_seeds': cfg['d01_ref_seeds'], 'n_atoms': cfg['d01_n_atoms'],
                                                              'ckpt': resolve(a.d3, 132701, 'D3 checkpoint'), 'bundle_dir': str(bdir),
                                                              'mem_gb': cfg['mem_gb_d01'], 'dev': bool(a.dev)}})
        plan.append({'name': 'd01x', 'kind': 'd01x', 'spec': {'d01b_json': str(out_dir / 'child_d01b.json'), 'ckpt_scenes': cfg['d01_ckpt_scenes'],
                                                              'mem_gb': cfg['mem_gb_lr3'], 'dev': bool(a.dev)}})
    for p in plan:
        p['spec']['out_json'] = str(out_dir / f'child_{p["name"]}.json')
        p['spec']['out_npz'] = str(out_dir / f'child_{p["name"]}.npz')
    for nm, pth in (('c1', a.c1), ('c0', a.c0), ('relation_lr3', RELATION_LR3)):
        if pth is not None and Path(pth).exists():
            prov.setdefault('inputs_sha256', {})[nm] = {'path': str(pth), 'sha256': file_sha256(pth)}
    for p in plan:
        ck = p['spec'].get('ckpt')
        if ck and not str(ck).startswith('random:'):
            prov.setdefault('inputs_sha256', {})[f'ckpt_{p["name"]}'] = {'path': ck, 'sha256': file_sha256(ck)}
    rec = {'cfg': cfg, 'dev': bool(a.dev), 'parts': sorted(parts), 'plan': plan, 'provenance': prov, 'steps': {}}
    jdump(out_dir / 'config.json', rec)
    for p in plan:
        sp = out_dir / f'spec_{p["name"]}.json'
        jdump(sp, p['spec'])
        if p['name'] == 'd01x' and rec['steps'].get('d01b', {}).get('returncode') != 0:
            rec['steps']['d01x'] = {'returncode': 'skipped (d01b failed)'}
            continue
        py = LEGACY_PY if p['kind'] == 'd01b' else NEW_PY
        log('child', p['name'], p['kind'], py)
        rec['steps'][p['name']] = run_child(p['kind'], sp, py, out_dir / f'child_{p["name"]}.log', a.timeout)
        log('  ->', rec['steps'][p['name']])
        jdump(out_dir / 'config.json', rec)
    rec['driver_seconds'] = time.perf_counter() - t_all
    jdump(out_dir / 'config.json', rec)
    r = aggregate(out_dir)
    failed = [nm for nm, st in rec['steps'].items() if st.get('returncode') != 0]
    print(json.dumps({'steps': rec['steps'], 'V14b': r['V14b'].get('label_literal_rule'), 'V14d': r['V14d'].get('label_literal_rule_all_seeds'),
                      'V14c': r['V14c'].get('label_literal_rule'), 'internal_checks_pass': r['internal_checks_pass'],
                      'failed_internal_checks': [k for k, v in r['internal_checks'].items() if not v]}, indent=1, default=jd))
    if failed:
        return 2
    return 0 if r['internal_checks_pass'] else 1


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=None, help='output folder (phase 2: results/int132/primary/eval/xri); required except with --child')
    ap.add_argument('--c0', default=None, help='C0 npz of lr3_edit132 ref (same stack, 65,536 spp, T0, scene light)')
    ap.add_argument('--c1', default=str(C1_CKPT))
    ap.add_argument('--c3', nargs='*', default=[str(p) for p in C3_DEFAULT])
    ap.add_argument('--c3s', nargs='*', default=[str(p) for p in C3S_DEFAULT])
    ap.add_argument('--d3', default=str(D3_DEFAULT))
    ap.add_argument('--parts', default='v14bd,v14c')
    ap.add_argument('--dev', action='store_true', help='reduced workload + random-init stand-ins for missing checkpoints (never evidence)')
    ap.add_argument('--timeout', type=int, default=5400, help='per child process (s)')
    ap.add_argument('--aggregate', action='store_true')
    ap.add_argument('--child', default=None, choices=('lr3', 'd01b', 'd01x'))
    ap.add_argument('--spec', default=None)
    a = ap.parse_args()
    if not a.child and not a.out:
        ap.error('--out is required (except with --child)')
    code = 2
    try:
        if a.child:
            spec = json.loads(Path(a.spec).read_text(encoding='utf-8'))
            fn = {'lr3': child_lr3, 'd01b': child_d01_bundles, 'd01x': child_d01_xri}[a.child]
            r = fn(spec)
            print(json.dumps({'ok': r['ok'], 'checks': r['checks']}, default=jd)[:4000], flush=True)
            code = 0 if r['ok'] else 1
        elif a.aggregate:
            r = aggregate(a.out)
            code = 0 if r['internal_checks_pass'] else 1
        else:
            code = main_driver(a)
    except Exception:                                          # noqa: BLE001
        import traceback
        traceback.print_exc()
        code = 2
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)
