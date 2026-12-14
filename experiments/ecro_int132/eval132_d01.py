"""WL132 evaluation module 'd01': Stage D (D01 mixed scene frames, witnesses A-D, ownership / omission accounting) and Stage E D01
edits (E_D01_geo, E_D01_rgb) of protocol int132_v1 (experiments/ecro_int132/protocol/protocol132.json, FROZEN at 67bc609e).

Stack: legacy (external/8dna26/.venv-cu128: Mitsuba 3.5.1 / Dr.Jit 0.4.6, torch 2.8). D01_LOOP_RECORD=0, PYTHONDONTWRITEBYTECODE=1 are
set before any tracer import (via optical_132 -> d01_132). Frozen framework modules are imported unchanged: optical_132 (arm table
ARMS, Pipeline, reference_fine, reference_views, compare_families, family_totals, source_totals, views_omission_rows, load_d1),
d01_132 (D01Backend, fixture_config, reference_tagged, TAG_NAMES), core132, train132 (load_model_for_eval), xri_132
(iface_frame_check; stdlib + numpy at import).

Protocol rules implemented (literal; ambiguities resolved in INTERPRETATIONS, written into the result JSON):
  Stage D frames  configs SPH and RSPH (fixture_config default placement, its first and only light), camera V0, res 128; integrated
                  10 batches x 32 spp (independent camera / optics / room-query seeds per batch); reference optical_132.reference_fine
                  10 batches x 1,024 spp (independent seeds). Arms D0 (reference), D1 (WL130A historical frame, eval130a loader),
                  D2, D2P, D3 (h2 seed 13211 primary, 13212 replicate; frozen LearnK WL130 C2), D3S (scalar seed 13211), D4Q, D4R
                  (optical_132.ARMS definitions, unchanged).
  Witnesses       resolved iff restricted-reference mean >= 3 SE (10 batches); band [0.75, 1.33] on D3 / restricted reference;
                  consumed from the provenance records of the frame.
  V6, V7, V8, V9, V10 (D01 part), V11 (D01 part): rule inputs under 'rule_inputs' (per configuration and combined).
  Stage E D01     E_D01_geo (SPH moved; relation / source rebuilt; D3 s13211 frozen), E_D01_rgb (light rgb x (1.0, 0.5, 0.25));
                  stale = T0 H2 state (T0 relation / source) in the T1 scene; changed region = |ref_T1 - ref_T0| > 3 x pooled
                  half-difference noise; V13 per-edit inputs + parameter identity; selective update NOT MEASURED.

Stages (resumable; every unit is cached under OUT/units with a settings digest and is recomputed only if its settings differ):
  ref     reference units (SPH: reference_fine + reference_tagged(split) per batch, same seeds; RSPH: reference_fine; SPH_moved /
          SPH_rgb: reference_tagged per batch (per-pixel; the same walk / sampler / seeds as reference_fine, see INTERPRETATIONS))
  frames  integrated Stage D units (config x arm x checkpoint)
  edits   Stage E units (rebuilt / stale frames, relation / source change records, rebuild cost, parameter identity)
  analyze reads every unit -> OUT/d01_result.json
CLI:
  python eval132_d01.py --out DIR [--stage all|ref|frames|edits|analyze] [--dev] [--train-root R] [--ckpt KEY=PATH ...]
  python eval132_d01.py --probe-timing --out DIR         (full-resolution one-batch timing probe; not evidence)
Exit: 0 ran and every internal check passed; 1 ran but an internal check failed; 2 error.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('D01_LOOP_RECORD', '0')

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optical_132 as O132  # noqa: E402  (imports d01_132 -> tracer_d01 with D01_LOOP_RECORD=0)

D, CORE, S8, TR132 = O132.D, O132.CORE, O132.S8, O132.TR132
DEV = O132.DEV
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODULE = 'd01'
PROTOCOL = 'int132_v1'
PROTOCOL_FILE = REPO / 'experiments' / 'ecro_int132' / 'protocol' / 'protocol132.json'
SOURCES_FILE = REPO / 'experiments' / 'ecro_int132' / 'protocol' / 'sources132.json'

# ---------------------------------------------------------------------------------------------------------------- protocol values
FULL = {'res': 128, 'nb': 10, 'spp_i': 32, 'spp_r': 1024, 'n_atoms': 1 << 20, 'chunk': 16}     # stages.D.frames / stages.E.edits
DEVMODE = {'res': 32, 'nb': 3, 'spp_i': 4, 'spp_r': 16, 'n_atoms': 1 << 16, 'chunk': 16}      # development only (not evidence)
CONFIGS_D = ('SPH', 'RSPH')
RGB_SCALE = (1.0, 0.5, 0.25)                                                                   # E_D01_rgb
SEEDS_TRAIN = (13211, 13212)                                                                   # stages.D.training.seeds
# Stage D integrated units: (arm, checkpoint key); D3 13211 primary / 13212 replicate; the other learned arms use the primary seed
UNITS_D = (('D2P', None), ('D2', 'h2_s13211'), ('D3', 'h2_s13211'), ('D3', 'h2_s13212'), ('D3S', 'scalar_s13211'),
           ('D4Q', 'h2_s13211'), ('D4R', 'h2_s13211'))
PRIMARY = 'D3_h2_s13211'
REPLICATE = 'D3_h2_s13212'
BAND = (0.75, 1.33)
RESOLVED_SE = 3.0
GEO_SE = 2.0
RGB_RATIO_MAX = 1.25
CHANGED_NOISE_K = 3.0
XRI_CLOSURE_TOL = 1e-6                                                                          # V11
# Seeds (fixed here, before any evaluation run; the protocol fixes none for Stage D / E D01): per configuration index ci and batch b
CFG_IDX = {'SPH': 0, 'RSPH': 1, 'SPH_moved': 2, 'SPH_rgb': 3}
SEED_BASE = {'camera': 1324100, 'optics': 1324300, 'room_query': 1324500, 'full_order': 1324700, 'reference': 1324900}
DEV_RANDOM_SEED = 1324051                                                                       # dev-only random-init fallback

INTERPRETATIONS = [
    'Seeds: the protocol fixes none for Stage D / E D01. Fixed here (SEED_BASE): camera 1324100 + 1000 ci + b, optics 1324300 + 1000 ci '
    '+ 37 b, physical room query 1324500 + 1000 ci + b (RoomFullOrder 1324700 + 1000 ci + b), reference 1324900 + 1000 ci + b (ci: SPH '
    '0, RSPH 1, SPH_moved 2, SPH_rgb 3; b = batch). Every arm of a configuration uses the same per-batch integrated seeds (common '
    'random numbers across arms; batches independent); integrated and reference seeds differ. Stage E integrated frames use the SPH '
    '(ci 0) integrated seeds so that rebuilt / stale (and T0 / T1 for RGB) frames are paired.',
    'Optics atoms per frame: the protocol fixes no n_atoms for Stage D; the optical_132.Pipeline default (1 << 20) is used. Each batch '
    'rebuilds the optics (and the physical room query of D2P / D4Q) with its own seed, so the batch SE includes the optics MC noise.',
    'Arms are optical_132.ARMS unchanged (rough_cam False). For RSPH the camera-side excursion is deferred (plan 2.4): no CAM_* tags '
    'exist in its frames. This is reported (has_CAM, rough_cam_deferred_CAM_share) and not corrected; it enters the V11 '
    '"complete RAW frames" and D2P-bound clauses literally.',
    'D3S uses the scalar checkpoint seed 13211 only; D2, D4Q, D4R use the h2 seed 13211 checkpoint (the primary). D3 13212 is the '
    'replicate (reported). Checkpoint = <train-root>/d01_<arm>_s<seed>/model.pt (final train132 state, whatever its status; status '
    'from training.json is recorded).',
    'Double-count flag (V6, V10): a compare_families verdict "double_count_suspect" (Welch t, z = 3 tail) in the arm\'s group table '
    'against the reference restricted to its declared support, over ALL groups (EMIT, opq, LS, MID, CAM per event class), on any '
    'Stage D configuration. For the learned arms an over-prediction of an opaque group is flagged the same way; the flag restricted '
    'to the domain groups (LS / MID / CAM) is reported alongside (descriptive).',
    'FIX families (V6): the D2P source rows {class}_LS_V1|FIX (optical_132.source_totals) vs the reference sub-family {class}_LS_V1 '
    '(fine_rows), per class and configuration (the reference does not resolve the optical families R / TT / TRT / TRkT; the event '
    'class does). "Outside the threshold" = verdict omission / double_count_suspect; both_zero rows are not families; an unresolved '
    'row is not outside the threshold but blocks SUPPORTED (no t within the threshold exists). V6 with no double count, execution ok '
    'and >= 2 FIX families outside is not covered by the rule text: labelled INCONCLUSIVE.',
    'Witness families (non-CAM optical tags; the CAM continuation tags belong to the CAM family): A (V7) = every tag of the BOUNCE / '
    'BOUNCEM sources (OPT1L, HIGH_dep, HIGH_dep2 in D3) vs the MID family restricted to the arm support; B (V8) = OPT1L_* + HIGH_dep_* '
    '(the glob HIGH_dep_* does not match HIGH_dep2_*; all sources incl. PASS2) vs LS + MID with camera-side receiving vertex 1 or 2 '
    '(vis 1) plus, with PASS2 support, LS vis 2 / mid1 1 / receiving vertex 1-2; C (V9) = OPT1L / HIGH_dep of BOUNCE / BOUNCEM vs MID '
    'vis 1 receiving vertex 1-2; D = HIGH_dep2_* + PASS2-source tags vs LS vis 2 mid1 1 within the support plus (H2 receiver with '
    'witness D) LS / MID vis 1 receiving vertex 3. Families are channel sums over E1 / E2 / HIGH. Attribution arms: D4Q for A, D4R '
    '(physical bridge receiver: OPT1 / OPT2 readouts, family RX12) for B, both for C.',
    'Consumed (V7): the frame provenance holds an optical_132.H2Query record (functional, checkpoint = the D3 state-dict sha, input = '
    'the core132.apply_h2 state of that checkpoint) and the compose130.compose_atoms records of sources BOUNCE and BOUNCEM list it as '
    'input, in every batch. V8: for every optical source a deposit record and core132.node_activations records (checkpoint = D3, '
    'inputs = deposit + model) consumed by the camera, every batch. V9: V7 and V8 chains for BOUNCE / BOUNCEM and the provenance covers '
    'every ledger row (provenance of every consumed state).',
    'Rule combination over the Stage D frames (SPH, RSPH): a clause holds iff it holds on both configurations. Per-rule precedence of '
    'the derived D01 labels: V7 / V8 / V9 not consumed (any) -> NOT_SUPPORTED, else unresolved (any) -> INCONCLUSIVE, else in band '
    '(all) -> SUPPORTED, else CONDITIONALLY_SUPPORTED. Labels are the D01 part only; the verdict script combines with LR3 parts.',
    'V11 D2P bound: ratio = mean complete-frame image total (channel sum, all components incl. EMIT) / mean reference TOTAL over the '
    '10 batches (independent); SE = ratio SE (compare_families linearisation); declared omission share = sum over the D2P main '
    'declared omissions (DEP_TAIL_PASS2 sub-row excluded) of the reference share of the frame (views_omission_rows ALL|name '
    'of_frame). Bound |1 - ratio| <= share + 3 SE. "Complete RAW frame" = EMIT, E1, E2, a >= 3-event opaque tag, an optical tag '
    '(OPT*/HIGH_dep*) and a CAM_* tag in the record components.',
    'Stage E references: optical_132.reference_fine has no pixel axis but the V13 changed region is a pixel set; SPH_moved / SPH_rgb '
    'references are therefore d01_132.reference_tagged (per-pixel; the same walk_tagged, sampler, lanes and RNG as reference_fine at '
    'the same seed, FINE_DOC) at 10 x 1,024 spp with independent seeds; the T0 per-pixel reference is reference_tagged(split=True) of '
    'the SPH Stage D reference seeds (same paths as its reference_fine batches; the fold is cross-checked). --e-fine adds the '
    'reference_fine walk for the edit configurations (not used by any rule).',
    'Changed region (E_D01_geo): pixel value = channel sum of the reference TOTAL; half-difference noise per pixel and reference = '
    '|mean(batches 0..4) - mean(batches 5..9)| / 2 (SE of the 10-batch mean); pooled = sqrt(mean over pixels of (sigma_T0^2 + '
    'sigma_T1^2)) (one image-wide value); changed = |ref_T1 - ref_T0| > 3 x pooled.',
    'Frame error (V13): relative L1 = sum over region pixels and channels |F - ref| / sum |ref|, F = one integrated batch frame (32 '
    'spp), ref = the 10 x 1,024 spp reference mean; geometry: complete frame (all components incl. EMIT) on the changed region, '
    'per batch; the paired difference d_b = err_stale_b - err_rebuilt_b over the 10 batches (same camera / optics seeds; "paired '
    'halves" read as the paired batches), pass iff mean err_rebuilt < mean err_stale and mean d > 2 SE(d). RGB: GI = components with '
    '>= 2 R0 events (frame_xri E2 + HIGH slots; reference: E2_* + HIGH_* buckets = TOTAL - EMIT - E1_*) on the full frame; ratio = '
    'mean err(T1 rebuilt vs ref_T1) / mean err(T0 vs ref_T0), T0 = the Stage D SPH D3 s13211 frames; pass iff ratio <= 1.25.',
    'Stale state (V13 measures): the T0 H2State (T0 relation, T0 source, factors of the T0 geostate) used by the T1 Pipeline; the '
    'optics (FIX / BOUNCE / BOUNCEM / PASS2 composition) are always built for the current scene (physical geometry and light, frozen '
    'K) and read the given H2 state. D_G (carrier receivers whose geometry changed) is empty by construction for D01 (the moved object '
    'is the optical domain, not a carrier); D_T = receivers with a changed relation record (hit, dbin for a valid T0 hit, domain flag) '
    'or a changed source.',
    'Parameter identity (V13): core132.sha256_state_dict of the H2 model after the T0 H2State construction (backend material rows '
    'set) equal before and after every edit render, plus the LearnK network state-dict sha and the LearnK checkpoint file sha; the '
    'loaded-state sha is also compared with the checkpoint param_sha256.',
    'GPU memory: torch per-process cap --mem-gb (default 4 GB, the optical_132 selftest budget); Dr.Jit is not capped.',
]

# ======================================================================================================================== utilities


def _js(o):
    return O132._js(o)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_js), encoding='utf8', newline='\n')
    os.replace(tmp, path)


def save_npz(path, **arrs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def sha_file_raw(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def git_head():
    try:
        h = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=30).stdout.strip()
        st = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', 'experiments/ecro_int132'], capture_output=True,
                            text=True, timeout=30).stdout
        return {'head': h, 'ecro_int132_dirty_entries': [l for l in st.splitlines() if l.strip()]}
    except Exception as e:  # pragma: no cover
        return {'head': None, 'error': repr(e)}


def code_info():
    me = Path(__file__).resolve()
    out = {'script': str(me.relative_to(REPO)).replace('\\', '/'), 'script_sha256_lf': CORE.sha256_file(me),
           'script_sha256_raw': sha_file_raw(me), 'optical_132_manifest': O132.code_manifest()}
    try:
        src = json.loads(SOURCES_FILE.read_text(encoding='utf8'))['files']
        out['frozen_sources_match'] = {k: (CORE.sha256_file(REPO / k) == v) for k, v in src.items() if (REPO / k).exists()}
        out['frozen_sources_all_match'] = all(out['frozen_sources_match'].values())
    except Exception as e:  # pragma: no cover
        out['frozen_sources_error'] = repr(e)
    out['protocol_sha256_lf'] = CORE.sha256_file(PROTOCOL_FILE) if PROTOCOL_FILE.exists() else None
    return out


def gpu_mem():
    ta = tr = tp = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        ta = torch.cuda.max_memory_allocated() / 2 ** 20; tr = torch.cuda.max_memory_reserved() / 2 ** 20
        tp = torch.cuda.memory_allocated() / 2 ** 20
    du, dp = D.drjit_device_mem()
    return {'torch_peak_allocated_mib': ta, 'torch_peak_reserved_mib': tr, 'torch_allocated_now_mib': tp, 'drjit_used_mib': du,
            'drjit_peak_mib': dp}


def mean_se(x):
    x = np.asarray(x, np.float64)
    n = x.shape[0]
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan'))


def csum(v):
    return float(np.sum(np.asarray(v, np.float64)))


# ======================================================================================================================== settings


class Settings:
    def __init__(self, A):
        self.dev = bool(A.dev)
        base = dict(DEVMODE if self.dev else FULL)
        for k in ('res', 'nb', 'spp_i', 'spp_r', 'n_atoms'):
            v = getattr(A, k, None)
            if v is not None:
                if not self.dev:
                    raise SystemExit(f'--{k} is a development override; full mode uses the protocol value {base[k]}')
                base[k] = int(v)
        self.res, self.nb, self.spp_i, self.spp_r, self.n_atoms, self.chunk = (base[k] for k in ('res', 'nb', 'spp_i', 'spp_r',
                                                                                                 'n_atoms', 'chunk'))
        self.out = Path(A.out)
        self.units = self.out / 'units'
        self.train_root = Path(A.train_root)
        self.ckpt_override = dict(kv.split('=', 1) for kv in (A.ckpt or []))
        self.e_fine = bool(A.e_fine)
        self.allow_random = self.dev
        self.mem_gb = float(A.mem_gb)

    def as_dict(self):
        return {'mode': 'dev' if self.dev else 'full', 'res': self.res, 'batches': self.nb, 'spp_integrated_per_batch': self.spp_i,
                'spp_reference_per_batch': self.spp_r, 'n_atoms': self.n_atoms, 'chunk': self.chunk, 'e_fine': self.e_fine,
                'camera': 'V0', 'seed_base': SEED_BASE, 'cfg_index': CFG_IDX, 'rgb_scale': RGB_SCALE,
                'protocol_values_full': FULL}


def batch_seeds(ci, b):
    return {'camera': SEED_BASE['camera'] + 1000 * ci + b, 'optics': SEED_BASE['optics'] + 1000 * ci + 37 * b,
            'room_query': SEED_BASE['room_query'] + 1000 * ci + b, 'full_order': SEED_BASE['full_order'] + 1000 * ci + b,
            'reference': SEED_BASE['reference'] + 1000 * ci + b}


def config_of(name):
    if name in ('SPH', 'RSPH'):
        c = D.fixture_config(name)
    elif name == 'SPH_moved':
        c = D.fixture_config('SPH', moved=True)
    elif name == 'SPH_rgb':
        L0 = S8.FIX_LIGHT
        c = D.fixture_config('SPH', lights=[S8.light(L0['pos'], [l * s for l, s in zip(L0['L'], RGB_SCALE)])])
        c['name'] = 'SPH_rgb'
    else:
        raise KeyError(name)
    assert len(c['lights']) == 1, 'Stage D / E: one light per frame (the first light of the fixture configuration)'
    return c


class Cache:
    """Backends, models and H2 states shared inside one process."""

    def __init__(self, S):
        self.S = S
        self.be, self.models, self.h2 = {}, {}, {}

    def backend(self, name):
        if name not in self.be:
            t = time.perf_counter()
            self.be[name] = D.D01Backend(config_of(name), res=self.S.res)
            self.be[name]._eval_ctor_s = time.perf_counter() - t
        return self.be[name]

    def ckpt_path(self, key):
        if key in self.S.ckpt_override:
            return Path(self.S.ckpt_override[key])
        arm, s = key.split('_s')
        return self.S.train_root / f'd01_{arm}_s{s}' / 'model.pt'

    def model(self, key):
        if key not in self.models:
            self.models[key] = load_model(self.ckpt_path(key), key.split('_s')[0], self.S.allow_random, key)
        return self.models[key]

    def h2state(self, cfg, key, be=None):
        k = (cfg, key)
        if k not in self.h2:
            model, basis, info = self.model(key)
            b = be or self.backend(cfg)
            t = time.perf_counter()
            h = O132.H2State(b, model, basis)
            h._eval_build_s = time.perf_counter() - t
            h._eval_source_info = dict(getattr(b, 'last_source_info', {}) or {})
            self.h2[k] = h
        return self.h2[k]


def load_model(path, arm, allow_random, key):
    """train132 final model.pt (+ model_meta.json) or a ckpt_*.pt dict; dev-only random-init fallback when the file is missing."""
    path = Path(path)
    info = {'key': key, 'arm': arm, 'path': str(path)}
    if not path.exists():
        if not allow_random:
            raise FileNotFoundError(f'checkpoint {key} not found: {path}')
        torch.manual_seed(DEV_RANDOM_SEED + (0 if arm == 'h2' else 1) + int(key.split('_s')[1]) % 7)
        m = TR132.build_model(arm)
        info.update({'DEV_RANDOM_INIT': True, 'file_sha256': None, 'param_sha256_file_meta': None})
        basis = TR132.ARM_BASIS[arm]
        info['param_sha256_loaded'] = CORE.sha256_state_dict(m.state_dict())
        info['basis'] = [basis.su, basis.sv, basis.az, basis.ap]
        return m, basis, info
    obj = torch.load(path, map_location='cpu', weights_only=False)
    cfg, meta_sha = {}, None
    if isinstance(obj, dict) and 'model' in obj and 'cfg' in obj:
        state, cfg = obj['model'], obj['cfg']; meta_sha = obj.get('param_sha256'); info['format'] = 'train132 ckpt dict'
        info['step'] = obj.get('step')
    else:
        state = obj; info['format'] = 'state_dict + model_meta.json'
        mp = path.with_name('model_meta.json')
        if mp.exists():
            mm = json.loads(mp.read_text(encoding='utf-8')); cfg = mm.get('cfg', {}); meta_sha = mm.get('param_sha256')
            info['model_meta_sha256'] = sha_file_raw(mp)
    tj = path.with_name('training.json')
    if tj.exists():
        try:
            t = json.loads(tj.read_text(encoding='utf-8'))
            info['training'] = {'status': t.get('status'), 'last_step': t.get('last_step'), 'failure': t.get('failure'),
                                'collapsed_wl114c': t.get('collapsed_wl114c'), 'training_json_sha256': sha_file_raw(tj)}
        except Exception as e:  # pragma: no cover
            info['training'] = {'error': repr(e)}
    if cfg.get('arm') is not None and cfg.get('arm') != arm:
        raise ValueError(f'checkpoint {path} arm {cfg.get("arm")} != expected {arm}')
    basis = CORE.Basis(*cfg['basis']) if cfg.get('basis') else TR132.ARM_BASIS[arm]
    model, flags = TR132.load_model_for_eval(state, arm, basis)
    info.update({'file_sha256': sha_file_raw(path), 'param_sha256_file_meta': meta_sha,
                 'param_sha256_loaded': CORE.sha256_state_dict(model.state_dict()), 'load_flags': flags,
                 'cfg': {k: cfg.get(k) for k in ('arm', 'seed', 'steps', 'recipe', 'depth', 'relation', 'data', 'basis')},
                 'basis': [basis.su, basis.sv, basis.az, basis.ap], 'DEV_RANDOM_INIT': False})
    info['param_sha_loaded_eq_meta'] = (meta_sha == info['param_sha256_loaded']) if meta_sha else None
    return model, basis, info


# ======================================================================================================================== unit cache


def unit_paths(S, name):
    return S.units / f'{name}.json', S.units / f'{name}.npz'


def unit_load(S, name, sdig):
    pj, pn = unit_paths(S, name)
    if pj.exists():
        try:
            U = json.loads(pj.read_text(encoding='utf8'))
            if U.get('settings_digest') == sdig and U.get('complete') and (not U.get('has_npz') or pn.exists()):
                return U
        except Exception:
            pass
    return None


def unit_save(S, name, U, arrs=None):
    pj, pn = unit_paths(S, name)
    if arrs is not None:
        save_npz(pn, **arrs)
        U['npz'] = str(pn); U['npz_sha256'] = sha_file_raw(pn); U['has_npz'] = True
    U['complete'] = True
    write_json(pj, U)
    return U


def unit_npz(S, name):
    return np.load(unit_paths(S, name)[1])


# ======================================================================================================================== references


def gi_ref_index():
    return [i for i, n in enumerate(D.TAG_NAMES) if n.split('_')[0] in ('E2', 'HIGH')]


def run_ref_unit(S, C, cfg, fine, pixel, split):
    name = f'ref_{cfg}'
    ci = CFG_IDX[cfg]
    sd = digest({'kind': 'ref', 'cfg': cfg, 'fine': fine, 'pixel': pixel, 'split': split, 'res': S.res, 'nb': S.nb, 'spp': S.spp_r,
                 'chunk': S.chunk, 'seeds': [batch_seeds(ci, b)['reference'] for b in range(S.nb)], 'config': config_of(cfg),
                 'code': O132.code_manifest()})
    U = unit_load(S, name, sd)
    if U is not None:
        print(f'[ref] {name}: cached', flush=True)
        return U
    be = C.backend(cfg)
    t0 = time.perf_counter()
    Fz_all, tot_px, gi_px, xchk, rows, per_s = [], [], [], [], [], []
    ref_mean = None
    gi_idx = gi_ref_index()
    for b in range(S.nb):
        seed = batch_seeds(ci, b)['reference']
        row = {'batch': b, 'seed': seed}
        tb = time.perf_counter()
        if fine:
            Fz, info = O132.reference_fine(be, S.spp_r, seed, res=S.res, chunk=S.chunk)
            Fz_all.append(Fz); row['fine_seconds'] = info['seconds']
            row['fine_total_closure_rel'] = float(np.abs(Fz[0].sum((0, 1, 2, 3)) - Fz[1:26].sum((0, 1, 2, 3, 4))).sum()
                                                  / max(np.abs(Fz[0].sum((0, 1, 2, 3))).sum(), 1e-300))
        if pixel:
            t1 = time.perf_counter()
            out = be.reference_tagged(S.spp_r, seed, res=S.res, chunk=S.chunk, split=split)
            ref = out[0]
            row['pixel_seconds'] = time.perf_counter() - t1
            tot_px.append(ref[:, :, 0].astype(np.float32))
            gi_px.append(ref[:, :, gi_idx].sum(2).astype(np.float32))
            row['pixel_total_closure_rel'] = float(np.abs(ref[:, :, 0] - ref[:, :, 1:26].sum(2)).sum() / max(np.abs(ref[:, :, 0]).sum(), 1e-300))
            row['pixel_TOTAL_mean'] = ref[:, :, 0].mean((0, 1)).tolist()
            ref_mean = ref / S.nb if ref_mean is None else ref_mean + ref / S.nb
            if split and fine:
                x = O132.fine_vs_vsplit(Fz_all[-1], O132.vsplit_totals(out[2]))
                xchk.append(x); row['fine_vs_vsplit_rel_max_vs_total'] = x['rel_max_vs_total']
                tag_vs_fine = float(np.abs(ref.mean((0, 1)) - Fz_all[-1].sum((1, 2, 3, 4))).max()
                                    / max(np.abs(Fz_all[-1][0].sum((0, 1, 2, 3))).sum(), 1e-300))
                row['pixel_tagged_vs_fine_tag_totals_rel_max_vs_total'] = tag_vs_fine
        row['seconds'] = time.perf_counter() - tb
        per_s.append(row['seconds'])
        rows.append(row)
        print(f'[ref] {name} batch {b} {row["seconds"]:.1f} s', flush=True)
    U = {'name': name, 'kind': 'ref', 'cfg': cfg, 'config': config_of(cfg), 'settings_digest': sd, 'fine': fine, 'pixel': pixel,
         'split': split, 'rows': rows, 'seconds': time.perf_counter() - t0, 'gpu': gpu_mem(), 'backend_ctor_s': be._eval_ctor_s,
         'revision': be.revision(), 'fine_doc': O132.FINE_DOC}
    arrs = {}
    if fine:
        arrs['Fz'] = np.stack(Fz_all)
    if pixel:
        arrs['total_px'] = np.stack(tot_px); arrs['gi_px'] = np.stack(gi_px); arrs['ref_mean'] = ref_mean.astype(np.float32)
    if xchk:
        U['fine_vs_vsplit'] = xchk
    return unit_save(S, name, U, arrs)


# ======================================================================================================================== integrated frames


def parse_opt(tag):
    """(kind, source, family) of a non-CAM optical tag, else None."""
    p = tag.split('_')
    if p[0] in ('OPT1', 'OPT2', 'OPTn', 'OPT1L') and len(p) == 3:
        return p[0], p[1], p[2]
    if p[0] == 'HIGH' and len(p) >= 3 and p[1] == 'dep':
        return 'HIGH_dep', p[2], p[3]
    if p[0] == 'HIGH' and len(p) >= 3 and p[1] == 'dep2':
        return 'HIGH_dep2', p[2], None
    return None


BOUNCE_SRC = ('BOUNCE', 'BOUNCEM')
WITNESS_SEL = {
    'A_bounce_all': lambda k, s: s in BOUNCE_SRC,
    'B_learned_receiver_x1x2': lambda k, s: k in ('OPT1L', 'HIGH_dep'),
    'C_bounce_learned_receiver_x1x2': lambda k, s: k in ('OPT1L', 'HIGH_dep') and s in BOUNCE_SRC,
    'D_second_pass': lambda k, s: k == 'HIGH_dep2' or s == 'PASS2',
    'RX12_any_receiver_x1x2': lambda k, s: k in ('OPT1', 'OPT1L', 'OPT2', 'HIGH_dep'),
    'RX12_bounce_any_receiver_x1x2': lambda k, s: k in ('OPT1', 'OPT1L', 'OPT2', 'HIGH_dep') and s in BOUNCE_SRC,
    'FIX_all': lambda k, s: s == 'FIX',
}


def witness_int(rec):
    out = {w: np.zeros(3) for w in WITNESS_SEL}
    tags = {w: [] for w in WITNESS_SEL}
    for tag, img in rec['components'].items():
        p = parse_opt(tag)
        if p is None:
            continue
        v = img.astype(np.float64).mean((0, 1))
        for w, f in WITNESS_SEL.items():
            if f(p[0], p[1]):
                out[w] = out[w] + v; tags[w].append(tag)
    return out, tags


def witness_ref(Fz, arm):
    """Reference witness families of one fine batch for an arm (INTERPRETATIONS: witness families)."""
    sup = O132.arm_support(arm)
    t = sup['tail_from']
    FV, FR, FM, FP = O132.FV, O132.FR, O132.FM, O132.FP
    V = np.arange(FV)[:, None, None, None]; Rm = np.arange(FR)[None, :, None, None]; M = np.arange(FM)[None, None, :, None]
    shp = (FV, FR, FM, FP)
    b = lambda x: np.broadcast_to(x, shp)
    room_ok = ((Rm >= 1) & (Rm < t)) if t else (Rm >= 1)
    r12 = (Rm >= 1) & (Rm <= 2)
    fam = lambda f: sum(O132._fam_tot(Fz, ec, f) for ec in ('E1', 'E2', 'HIGH'))     # [FV, FR, FM, FP, 3]
    LS, MID = fam('LS'), fam('MID')
    tot = lambda A, m: A[b(m)].sum(0)
    p2 = sup['pass2']
    dep2 = bool(arm.witness_d and arm.receiver == 'h2' and arm.opaque == 'h2')
    out = {}
    out['A_bounce_all'] = tot(MID, (V == 1) & room_ok)
    rx = tot(LS, (V == 1) & r12) + tot(MID, (V == 1) & r12)
    if p2:
        rx = rx + tot(LS, (V == 2) & (M == 1) & r12 & room_ok)
    out['B_learned_receiver_x1x2'] = rx
    out['RX12_any_receiver_x1x2'] = rx
    out['C_bounce_learned_receiver_x1x2'] = tot(MID, (V == 1) & r12)
    out['RX12_bounce_any_receiver_x1x2'] = out['C_bounce_learned_receiver_x1x2']
    d = np.zeros(3)
    if p2:
        d = d + tot(LS, (V == 2) & (M == 1) & room_ok)
    if dep2:
        d = d + tot(LS, (V == 1) & (Rm == 3)) + tot(MID, (V == 1) & (Rm == 3))
    out['D_second_pass'] = d
    out['FIX_all'] = tot(LS, (V == 1) & room_ok)
    return out


def prov_checks(rec, pp, h2):
    """Provenance-derived consumption flags of one frame record (INTERPRETATIONS: consumed)."""
    prov = rec['provenance']
    byid = {p['id']: p for p in prov}
    cam = [p for p in prov if p['producer'] == 'optical_132.camera']
    cam_in = set(cam[-1]['inputs']) if cam else set()
    out = {'n_prov': len(prov), 'camera_record_present': bool(cam)}
    led = pp.ledger.rows
    pids = set(byid)
    consumed_ids = {c['id'] for r in led for c in r['consumed']} | {r['produced']['id'] for r in led}
    out['provenance_covers_ledger'] = sorted(consumed_ids - pids) == []
    out['ledger_ids_missing_from_provenance'] = sorted(consumed_ids - pids)
    srcs = {}
    for p in prov:
        if p['producer'] == 'compose130.compose_atoms' and p['note'].startswith('source '):
            srcs[p['note'].split(';')[0].split()[1]] = p
    out['optical_sources'] = sorted(srcs)
    K = [p for p in prov if p['producer'] in ('response130.PhysK', 'response130.LearnK')]
    out['K'] = [{'producer': p['producer'], 'checkpoint': p['checkpoint'], 'note': p['note']} for p in K]
    if h2 is None:
        out.update(h2_query_consumed=False, receiver_consumed=False)
        return out
    ck = h2.ckpt
    model_ids = {p['id'] for p in prov if p['producer'] == 'ECROH2.factors' and p['checkpoint'] == ck}
    state_ids = {p['id'] for p in prov if p['producer'] == 'core132.apply_h2' and p['checkpoint'] == ck
                 and model_ids & set(p['inputs'])}
    q = [p for p in prov if p['producer'] == 'optical_132.H2Query' and p['representation'] == 'functional' and p['checkpoint'] == ck
         and state_ids & set(p['inputs'])]
    qid = {p['id'] for p in q}
    feed = {s: bool(s in srcs and qid & set(srcs[s]['inputs'])) for s in BOUNCE_SRC}
    out['h2_query_records'] = len(q)
    out['h2_query_feeds'] = feed
    out['h2_query_consumed'] = bool(q and all(feed.values()) and all(i in cam_in for i in qid))
    dep = {p['id']: p for p in prov if p['producer'] == 'optical_132.deposit'}
    resp = [p for p in prov if p['producer'] == 'core132.node_activations' and p['checkpoint'] == ck and p['representation'] == 'functional'
            and model_ids & set(p['inputs']) and set(p['inputs']) & set(dep)]
    per_src = {}
    for s, sp in srcs.items():
        dids = {i for i, p in dep.items() if sp['id'] in p['inputs']}
        r = [p for p in resp if dids & set(p['inputs'])]
        per_src[s] = {'deposit_records': len(dids), 'response_records': len(r),
                      'camera_consumes': bool(r) and all(p['id'] in cam_in for p in r) and all(i in cam_in for i in dids)}
    out['receiver_by_source'] = per_src
    out['receiver_consumed'] = bool(per_src) and all(v['response_records'] > 0 and v['camera_consumes'] for v in per_src.values())
    out['receiver_consumed_bounce'] = all(per_src.get(s, {}).get('camera_consumes', False) and per_src[s]['response_records'] > 0
                                          for s in BOUNCE_SRC)
    out['dep2_flight_records'] = sum(1 for p in prov if p['producer'] == 'core132.flight' and p['checkpoint'] == ck)
    return out


def frame_summary(rec, pp, h2, XRI):
    by_b, by_g = O132.family_totals(rec)
    src = O132.source_totals(rec)
    wit, wtags = witness_int(rec)
    comps = rec['components']
    complete = sum(v.astype(np.float64) for v in comps.values())
    gi = sum((v.astype(np.float64) for k, v in comps.items() if rec['xri_mapping'][k] in ('E2', 'HIGH')),
             np.zeros_like(complete))
    ifc = XRI.iface_frame_check(rec, tol=XRI_CLOSURE_TOL)
    ev = rec['events']
    high_opq = [k for k in comps if rec['ref_family'][k][0] == 'HIGH' and rec['ref_family'][k][1] == 'opq']
    opt = [k for k in comps if parse_opt(k) is not None]
    cam = [k for k in comps if k.startswith('CAM_')]
    row = {'groups': {k: np.asarray(v).tolist() for k, v in by_g.items()},
           'buckets': {k: np.asarray(v).tolist() for k, v in by_b.items()},
           'sources': {k: np.asarray(v).tolist() for k, v in src.items()},
           'witness': {k: v.tolist() for k, v in wit.items()},
           'complete_total': complete.mean((0, 1)).tolist(), 'gi_total': gi.mean((0, 1)).tolist(),
           'tag_means': {k: v.astype(np.float64).mean((0, 1)).tolist() for k, v in comps.items()},
           'iface_ok': bool(ifc['ok']), 'iface': {k: v for k, v in ifc.items() if k != 'derived_mapping'},
           'xri_closure_rel_l1': ifc.get('closure_rel_l1_frame_xri_vs_mapped_tags', float('inf')),
           'xri_closure_rel_max_optical': O132._xri_closure(rec),
           'has': {'EMIT': 'EMIT' in comps, 'E1': 'E1' in comps, 'E2': 'E2' in comps, 'HIGH_opq': bool(high_opq),
                   'optical': bool(opt), 'CAM': bool(cam)},
           'n_tags': len(comps), 'undeclared_tags': rec['meta']['undeclared_tags'],
           'light_convention_status': rec['meta']['light_convention']['status'], 'rough_cam': rec['meta']['rough_cam'],
           'diagnostics': rec['diagnostics'], 'provenance_checks': prov_checks(rec, pp, h2)}
    return row, complete.astype(np.float32), gi.astype(np.float32), wtags, ev


def needs_h2(arm):
    return arm.opaque == 'h2' or arm.query in ('h2', 'scalar') or arm.receiver == 'h2'


def render_batches(S, C, cfg, arm, h2, seed_cfg, timer, XRI, label):
    """10 (nb) independent batches of one arm on backend `cfg` with the integrated seeds of configuration index seed_cfg."""
    be = C.backend(cfg)
    rows, comp_imgs, gi_imgs = [], [], []
    wtags = ev0 = rf0 = prov0 = None
    for b in range(S.nb):
        sd = batch_seeds(CFG_IDX[seed_cfg], b)
        tb = time.perf_counter()
        q = None
        if arm.query == 'phys':
            q = O132.PhysQuery(be.pl, be.cfg['lights'], seed=sd['room_query'], parts=arm.parts, be=be, multi_seed=sd['full_order'])
        led = CORE.Ledger()
        pp = O132.Pipeline(be, arm, h2=h2, n_atoms=S.n_atoms, optics_seed=sd['optics'], room_query=q, timer=timer, ledger=led)
        t_c = time.perf_counter()
        rec = pp.render(S.spp_i, sd['camera'], chunk=S.chunk)
        t_r = time.perf_counter() - t_c
        row, ci, gi, wt, ev = frame_summary(rec, pp, h2, XRI)
        row.update({'batch': b, 'seeds': sd, 'seconds_total': time.perf_counter() - tb, 'seconds_render': t_r,
                    'seconds_construct': t_c - tb, 'full_order_stats': rec['meta']['room_query']})
        if b == 0:
            wtags, ev0, rf0 = wt, ev, rec['ref_family']
            prov0 = rec['provenance']
        rows.append(row); comp_imgs.append(ci); gi_imgs.append(gi)
        print(f'[frames] {label} batch {b} {row["seconds_total"]:.1f} s (render {t_r:.1f})', flush=True)
        del rec, pp, q
    return rows, np.stack(comp_imgs), np.stack(gi_imgs), {'witness_tags': wtags, 'events': ev0, 'ref_family': rf0, 'provenance_batch0': prov0}


def k_identity(be, arm):
    """sha of the LearnK checkpoint file and network state dict (frozen check); PhysK has no parameters."""
    if arm.K != 'learn' or be.pl is None:
        return {'K': 'PhysK (no parameters)'}
    K, p = O132.make_K(be.pl, 'learn')
    mat = 'ROUGH' if be.pl.dom.alpha > 0 else 'SMOOTH'
    return {'K': 'LearnK', 'checkpoint': str(O132.LEARNK_CK[mat]), 'file_sha256_raw': CORE.sha256_file(O132.LEARNK_CK[mat], normalise_eol=False),
            'net_state_sha256': CORE.sha256_state_dict(K.net.state_dict()), 'prov_checkpoint': p.checkpoint}


def run_frame_unit(S, C, cfg, arm_name, mkey, XRI):
    arm = O132.ARMS[arm_name]
    name = f'frm_{cfg}_{arm_name}' + (f'_{mkey}' if mkey else '')
    ci = CFG_IDX[cfg]
    minfo = C.model(mkey)[2] if mkey else None
    sd = digest({'kind': 'frames', 'cfg': cfg, 'arm': arm_name, 'arm_def': str(arm), 'model': minfo and minfo.get('param_sha256_loaded'),
                 'res': S.res, 'nb': S.nb, 'spp': S.spp_i, 'n_atoms': S.n_atoms, 'chunk': S.chunk,
                 'seeds': [batch_seeds(ci, b) for b in range(S.nb)], 'config': config_of(cfg), 'code': O132.code_manifest()})
    U = unit_load(S, name, sd)
    if U is not None:
        print(f'[frames] {name}: cached', flush=True)
        return U
    be = C.backend(cfg)
    t0 = time.perf_counter()
    h2 = C.h2state(cfg, mkey) if (mkey and needs_h2(arm)) else None
    if needs_h2(arm) and h2 is None:
        raise ValueError(f'{arm_name} needs an H2 checkpoint')
    sha_before = CORE.sha256_state_dict(h2.model.state_dict()) if h2 is not None else None
    kid_before = k_identity(be, arm)
    tm = O132.Timer()
    rows, comp, gi, extra = render_batches(S, C, cfg, arm, h2, cfg, tm, XRI, name)
    sha_after = CORE.sha256_state_dict(h2.model.state_dict()) if h2 is not None else None
    kid_after = k_identity(be, arm)
    U = {'name': name, 'kind': 'frames', 'cfg': cfg, 'arm': arm_name, 'arm_def': dataclasses.asdict(arm), 'model_key': mkey,
         'model': minfo, 'settings_digest': sd, 'rows': rows, 'seconds': time.perf_counter() - t0, 'timer': tm.rows, 'gpu': gpu_mem(),
         'h2_state': None if h2 is None else {'ckpt_state_sha256': h2.ckpt, 'build_seconds': h2._eval_build_s,
                                               'source_info': h2._eval_source_info, 'relation_stats': getattr(h2.rel, 'stats', None),
                                               'relation_digest': relation_digest(h2.rel), 'revision': be.revision()},
         'param_identity': {'h2_before': sha_before, 'h2_after': sha_after, 'h2_equal': sha_before == sha_after,
                            'K_before': kid_before, 'K_after': kid_after, 'K_equal': kid_before == kid_after},
         'arm_support': O132.arm_support(arm), 'declared_omissions': O132.ARM_DECLARED_OMISSIONS[arm_name], **extra}
    return unit_save(S, name, U, {'complete': comp, 'gi': gi})


def relation_digest(rel):
    h = hashlib.sha256()
    for k in ('hit', 'dbin', 'rw', 'domain', 'hr', 'hs', 'ga'):
        t = getattr(rel, k, None)
        if t is not None:
            h.update(k.encode()); h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ======================================================================================================================== Stage E


def relation_change(rel0, rel1):
    """Changed relation records T0 -> T1 (same carrier draws): hit differs, or dbin differs with a valid T0 hit, or the domain flag
    differs; receivers = ray // K."""
    h0, h1 = rel0.hit.cpu().numpy(), rel1.hit.cpu().numpy()
    b0, b1 = rel0.dbin.cpu().numpy(), rel1.dbin.cpu().numpy()
    d0, d1 = rel0.domain.cpu().numpy().astype(bool), rel1.domain.cpu().numpy().astype(bool)
    ch = (h0 != h1) | ((b0 != b1) & (h0 >= 0)) | (d0 != d1)
    K = rel0.K
    recv = np.arange(h0.size) // K
    rc = np.unique(recv[ch])
    fdiff = {k: int((np.abs(getattr(rel0, k).cpu().numpy() - getattr(rel1, k).cpu().numpy()).reshape(h0.size, -1).max(1) > 0).sum())
             for k in ('hr', 'hs', 'ga') if getattr(rel0, k, None) is not None}
    return {'records': int(h0.size), 'changed_records': int(ch.sum()), 'receivers_with_changed_records': int(rc.size),
            'domain_flag_changed': int((d0 != d1).sum()), 'hit_changed': int((h0 != h1).sum()),
            'functional_rows_changed_bitwise': fdiff, 'D_G_receivers': 0,
            'D_T_receivers_stationary': int(rc.size),
            'rule': 'changed = hit differs or (dbin differs and T0 hit valid) or domain flag differs; D_G = carrier receivers whose '
                    'geometry changed (none: the moved object is the optical domain); D_T = receivers with a changed record'}, rc


def state_change(h0, h1):
    mass = h0.mass.double()
    s0 = torch.einsum('ns,nsbc->nbc', mass, h0.sigma[0].double()); s1 = torch.einsum('ns,nsbc->nbc', mass, h1.sigma[0].double())
    ds = (s1 - s0).abs().amax((1, 2)).cpu().numpy()
    du = (h1.u - h0.u).abs().reshape(h0.u.shape[1], -1).amax(1).cpu().numpy() if h0.u.shape == h1.u.shape else None
    dy = (h1.y_single - h0.y_single).abs().reshape(h0.y_single.shape[1], -1).amax(1).cpu().numpy()
    return {'patches_source_changed': int((ds > 0).sum()), 'patches_u_changed': None if du is None else int((du > 0).sum()),
            'patches_y_single_changed': int((dy > 0).sum()),
            'source_total_T0': s0.sum((0, 1)).tolist(), 'source_total_T1': s1.sum((0, 1)).tolist(),
            'rule': 'native s = sum_s m~_s sigma_s per (patch, bin, channel) (exact by the rescale rule); u / y_single = apply_h2 states'}


def run_edit_units(S, C, XRI):
    """Stage E D01: rebuilt / stale frame units for E_D01_geo and E_D01_rgb, change records and parameter identity."""
    mkey = 'h2_s13211'
    arm = O132.ARMS['D3']
    model, basis, minfo = C.model(mkey)
    be0 = C.backend('SPH')
    h0 = C.h2state('SPH', mkey)                                          # T0 state (backend rows set)
    sha0 = CORE.sha256_state_dict(model.state_dict())
    kid0 = k_identity(be0, arm)
    meta = {'model': minfo, 'T0_state_sha256': sha0, 'K_T0': kid0, 'edits': {}}
    out_units = {}
    for edit, cfg in (('E_D01_geo', 'SPH_moved'), ('E_D01_rgb', 'SPH_rgb')):
        em = {'cfg': cfg, 'config': config_of(cfg)}
        # rebuild cost: backend (scene / geometry), relation, source + state
        tb = time.perf_counter()
        be1 = C.backend(cfg)
        t_be = time.perf_counter() - tb
        t = time.perf_counter(); be1.relation(basis, 'cpu'); be1.relation(CORE.SCALAR, 'cpu'); t_rel = time.perf_counter() - t
        t = time.perf_counter(); h1 = C.h2state(cfg, mkey, be1); t_state = time.perf_counter() - t
        em['rebuild_cost_s'] = {'backend_scene_load': t_be, 'relation_native_and_scalar': t_rel, 'h2state_total': t_state,
                                'of_which_source_native_s': h1._eval_source_info.get('seconds_s'),
                                'of_which_source_sigma': h1._eval_source_info.get('seconds_sigma'),
                                'note': 'h2state_total = geostate (cached relation) + source (native s + sigma quadrature) + factors + '
                                        'apply_h2; selective update: NOT MEASURED (backend has none)'}
        em['selective_update'] = 'NOT MEASURED (backend has none)'
        rc, _ = relation_change(be0.relation(basis, 'cpu'), be1.relation(basis, 'cpu'))
        em['relation_change'] = rc
        em['state_change'] = state_change(h0, h1)
        em['revision_T0'] = be0.revision(); em['revision_T1'] = be1.revision()
        for variant, hh in (('rebuilt', h1), ('stale', h0)):
            name = f'edit_{edit}_{variant}'
            sd = digest({'kind': 'edit', 'edit': edit, 'variant': variant, 'model': minfo.get('param_sha256_loaded'), 'res': S.res,
                         'nb': S.nb, 'spp': S.spp_i, 'n_atoms': S.n_atoms, 'chunk': S.chunk, 'config': config_of(cfg),
                         'seeds': [batch_seeds(0, b) for b in range(S.nb)], 'code': O132.code_manifest()})
            U = unit_load(S, name, sd)
            if U is None:
                t0 = time.perf_counter()
                pre = CORE.sha256_state_dict(model.state_dict())
                tm = O132.Timer()
                rows, comp, gi, extra = render_batches(S, C, cfg, arm, hh, 'SPH', tm, XRI, name)
                post = CORE.sha256_state_dict(model.state_dict())
                U = {'name': name, 'kind': 'edit', 'edit': edit, 'variant': variant, 'cfg': cfg, 'settings_digest': sd, 'rows': rows,
                     'seconds': time.perf_counter() - t0, 'timer': tm.rows, 'gpu': gpu_mem(),
                     'state_revision': hh.be.revision(), 'state_ckpt_sha256': hh.ckpt,
                     'param_identity': {'before': pre, 'after': post, 'equal': pre == post}, **extra}
                U = unit_save(S, name, U, {'complete': comp, 'gi': gi})
            else:
                print(f'[edits] {name}: cached', flush=True)
            out_units[name] = U
        meta['edits'][edit] = em
    sha1 = CORE.sha256_state_dict(model.state_dict())
    kid1 = k_identity(be0, arm)
    meta['param_identity'] = {'h2_state_dict_sha256_T0': sha0, 'h2_state_dict_sha256_after_edits': sha1, 'h2_equal': sha0 == sha1,
                              'K_T0': kid0, 'K_after': kid1, 'K_equal': kid0 == kid1,
                              'loaded_vs_checkpoint_meta': minfo.get('param_sha_loaded_eq_meta'),
                              'loaded_vs_T0_state': minfo.get('param_sha256_loaded') == sha0,
                              'note': 'T0_state sha is after the backend material rows were set (H2State rows="backend"); '
                                      'loaded_vs_T0_state False only means the backend rows differ from the checkpoint rows'}
    write_json(S.units / 'edit_meta.json', meta)
    return meta, out_units


# ======================================================================================================================== analysis


def fam_compare(int_vals, ref_vals, key):
    """compare_families on one family (channel sums), plus resolved / band flags."""
    r = O132.compare_families([{key: v} for v in int_vals], [{key: v} for v in ref_vals])[key]
    rm, rse = mean_se([csum(v) for v in ref_vals])
    r['resolved'] = bool(rm >= RESOLVED_SE * rse) if math.isfinite(rse) else False
    r['resolved_rule'] = f'reference mean {rm:.6g} >= {RESOLVED_SE} x SE {rse:.6g}'
    r['in_band'] = bool('ratio' in r and BAND[0] <= r['ratio'] <= BAND[1])
    r['integrated_rgb'] = np.mean(np.asarray(int_vals, np.float64), 0).tolist()
    r['reference_rgb'] = np.mean(np.asarray(ref_vals, np.float64), 0).tolist()
    return r


def label_witness(consumed, resolved, in_band):
    if not consumed:
        return 'NOT_SUPPORTED'
    if not resolved:
        return 'INCONCLUSIVE'
    return 'SUPPORTED' if in_band else 'CONDITIONALLY_SUPPORTED'


def combine_witness(per_cfg):
    labs = list(per_cfg.values())
    if any(l == 'NOT_SUPPORTED' for l in labs):
        return 'NOT_SUPPORTED'
    if any(l == 'INCONCLUSIVE' for l in labs):
        return 'INCONCLUSIVE'
    return 'SUPPORTED' if all(l == 'SUPPORTED' for l in labs) else 'CONDITIONALLY_SUPPORTED'


def analyze_unit(U, Fz_b, arm_name):
    arm = O132.ARMS[arm_name]
    rows = U['rows']
    views = [O132.reference_views(Fz, arm) for Fz in Fz_b]
    ig = [{k: np.asarray(v) for k, v in r['groups'].items()} for r in rows]
    restr = O132.compare_families(ig, [v['restricted'] for v in views])
    full = O132.compare_families(ig, [v['full'] for v in views])
    for k_, r_ in full.items():
        r_.update(O132._deficit_vs_omission(ig, views, k_))
    dom = lambda k: k.split('_')[-1] in ('LS', 'MID', 'CAM')
    dc = {k: r['verdict'] for k, r in restr.items() if r['verdict'] == 'double_count_suspect'}
    om_rows = O132.views_omission_rows(views)
    out = {'groups_vs_restricted_reference': restr, 'groups_vs_full_reference': full,
           'flags_restricted': O132.flags_of(restr), 'flags_full': O132.flags_of(full),
           'double_count_flag': bool(dc), 'double_count_groups': sorted(dc),
           'double_count_flag_domain_groups_only': bool({k for k in dc if dom(k)}),
           'declared_omissions': om_rows}
    # witness families
    wit = {}
    for w in WITNESS_SEL:
        iv = [np.asarray(r['witness'][w]) for r in rows]
        rv = [witness_ref(Fz, arm)[w] for Fz in Fz_b]
        wit[w] = fam_compare(iv, rv, w)
    out['witness'] = wit
    # FIX source rows vs the reference sub-family (fine_rows)
    keys = [f'{ec}_LS_V1|FIX' for ec in ('E1', 'E2', 'HIGH')]
    fr = [O132.fine_rows(Fz) for Fz in Fz_b]
    isrc = [{k: np.asarray(r['sources'].get(k, np.zeros(3))) for k in keys} for r in rows]
    rsrc = [{k: f[k.split('|')[0]] for k in keys} for f in fr]
    out['fix_sources_vs_reference_subfamily'] = O132.compare_families(isrc, rsrc)
    # complete frame vs full reference TOTAL
    itot = [{'TOTAL': np.asarray(r['complete_total'])} for r in rows]
    rtot = [{'TOTAL': Fz[0].sum((0, 1, 2, 3))} for Fz in Fz_b]
    ct = O132.compare_families(itot, rtot)['TOTAL']
    main = [n for n in om_rows['omissions'] if n.startswith('ALL|') and not n.split('|')[1].startswith('DEP_TAIL_PASS2')]
    share = sum(om_rows['omissions'][n]['of_frame']['mean'] for n in main)
    share_se = math.sqrt(sum(om_rows['omissions'][n]['of_frame']['se'] ** 2 for n in main))
    ct['declared_omission_share_of_frame'] = share
    ct['declared_omission_share_of_frame_se'] = share_se
    ct['declared_omission_names'] = [n.split('|')[1] for n in main]
    if 'ratio' in ct:
        ct['abs_1_minus_ratio'] = abs(1.0 - ct['ratio'])
        ct['bound'] = share + 3.0 * ct['ratio_se']
        ct['bound_holds'] = bool(ct['abs_1_minus_ratio'] <= ct['bound'])
    # CAM family share (rough configurations: camera excursion deferred, no CAM tags)
    cam_share = [csum(sum(O132._fam_tot(Fz, ec, 'CAM').sum((0, 1, 2, 3)) for ec in ('E1', 'E2', 'HIGH'))) / csum(Fz[0].sum((0, 1, 2, 3)))
                 for Fz in Fz_b]
    ct['reference_CAM_family_share_of_frame'] = mean_se(cam_share)
    out['complete_frame_vs_full_reference'] = ct
    # execution / frame checks
    has = {k: all(r['has'][k] for r in rows) for k in rows[0]['has']}
    out['frame_checks'] = {'batches': len(rows), 'has_all_batches': has, 'complete_raw_frame': all(has.values()),
                           'iface_ok_all': all(r['iface_ok'] for r in rows),
                           'xri_closure_rel_l1_max': max(r['xri_closure_rel_l1'] for r in rows),
                           'xri_closure_le_1e-6': max(r['xri_closure_rel_l1'] for r in rows) <= XRI_CLOSURE_TOL,
                           'undeclared_tags_any': sorted({t for r in rows for t in r['undeclared_tags']}),
                           'light_convention_ok_all': all(r['light_convention_status'] == 'ok' for r in rows),
                           'provenance_covers_ledger_all': all(r['provenance_checks']['provenance_covers_ledger'] for r in rows),
                           'h2_query_consumed_all': all(r['provenance_checks'].get('h2_query_consumed', False) for r in rows),
                           'receiver_consumed_all': all(r['provenance_checks'].get('receiver_consumed', False) for r in rows),
                           'receiver_consumed_bounce_all': all(r['provenance_checks'].get('receiver_consumed_bounce', False) for r in rows),
                           'K_records': rows[0]['provenance_checks']['K'], 'rough_cam': rows[0]['rough_cam']}
    out['param_identity'] = U.get('param_identity')
    out['component_means'] = {k: np.mean([r['tag_means'][k] for r in rows], 0).tolist() for k in rows[0]['tag_means']}
    out['complete_total_mean_se'] = mean_se([csum(r['complete_total']) for r in rows])
    out['seconds'] = U['seconds']; out['timer'] = U.get('timer'); out['gpu'] = U.get('gpu')
    return out


def reference_summary(Fz_b, Ufine):
    fr = [O132.fine_rows(Fz) for Fz in Fz_b]
    ms = O132.mean_se(fr)
    views = {an: O132.views_omission_rows([O132.reference_views(Fz, a) for Fz in Fz_b]) for an, a in O132.ARMS.items()}
    part = {an: {'unclassified_over_frame_max': v['unclassified_over_frame_max'], 'closure_rel_max': v['closure_rel_max'],
                 'support_omission_overlap_cells': v['support_omission_overlap_cells'], 'omission_overlap_cells': v['omission_overlap_cells']}
            for an, v in views.items()}
    chk_keys = sorted(k for k in fr[0] if '_chk_' in k or k.endswith('_V0'))
    return {'fine_reference_means': ms, 'views_by_arm': views, 'partition': part,
            'fine_counter_consistency_abs_max': {k: float(max(np.abs(np.asarray(f[k])).sum() for f in fr)) for k in chk_keys},
            'TOTAL_mean_se': ms['TOTAL'], 'HIGH_all_mean_se': ms['HIGH_all'],
            'fine_total_closure_rel_max': max(r.get('fine_total_closure_rel', 0.0) for r in Ufine['rows']),
            'fine_vs_vsplit_rel_max_vs_total_max': (max(x['rel_max_vs_total'] for x in Ufine['fine_vs_vsplit'])
                                                    if Ufine.get('fine_vs_vsplit') else None),
            'pixel_tagged_vs_fine_rel_max_vs_total_max': (max(r['pixel_tagged_vs_fine_tag_totals_rel_max_vs_total'] for r in Ufine['rows'])
                                                          if Ufine['rows'] and 'pixel_tagged_vs_fine_tag_totals_rel_max_vs_total' in Ufine['rows'][0] else None),
            'seconds': Ufine['seconds'], 'per_batch_seconds': [r['seconds'] for r in Ufine['rows']]}


def d1_analysis(cfg, Fz_b):
    """D1 = historical WL130A frame (eval130a.frames on the stored images; produced by the historical code): image-mean totals of each
    WL130A frame arm vs the D0 full reference (known overlaps quantified, not corrected)."""
    scene = {'SPH': 'A_SPH', 'RSPH': 'A_RSPH'}[cfg]
    try:
        Fh, info = O132.load_d1(scene, 'V0')
    except Exception as e:  # pragma: no cover
        return {'error': repr(e)}
    import eval130a as E
    p = Path(info['path'])
    tot_ref = [csum(Fz[0].sum((0, 1, 2, 3))) for Fz in Fz_b]
    opq_ref = [csum(sum(O132._fam_tot(Fz, ec, 'opq').sum((0, 1, 2, 3)) for ec in ('E1', 'E2', 'HIGH'))) for Fz in Fz_b]
    dom_ref = {f: [csum(sum(O132._fam_tot(Fz, ec, f).sum((0, 1, 2, 3)) for ec in ('E1', 'E2', 'HIGH'))) for Fz in Fz_b]
               for f in ('LS', 'MID', 'CAM')}
    emit_ref = [csum(Fz[O132._TI['EMIT']].sum((0, 1, 2, 3))) for Fz in Fz_b]
    rm, rse = mean_se(tot_ref)
    out = {'scene': scene, 'path': str(p), 'file_sha256': sha_file_raw(p), 'resolution': list(np.shape(Fh['B2'][0])[:2]),
           'reference_TOTAL': {'mean': rm, 'se': rse}, 'arms': {}}

    def hstat(xs):
        a = [float(np.sum(x.mean((0, 1)))) for x in xs]
        return float(np.mean(a)), (abs(a[0] - a[1]) / 2.0 if len(a) == 2 else float('nan'))
    for an, hs in Fh.items():
        m, s = hstat(hs)
        out['arms'][an] = {'total_mean': m, 'total_se_halves': s, 'ratio_vs_D0_TOTAL': m / rm, 'excess_vs_D0_TOTAL': m - rm,
                           'excess_z': (m - rm) / math.sqrt(s ** 2 + rse ** 2) if s == s else None}
    del Fh
    z = E.load_view(p)
    # component overlap quantification: native room (Nroom total) vs D0 opaque-only families; optical room parts vs D0 LS + MID;
    # EMIT vs D0 EMIT
    nr = hstat([z[f'Nroom{h}'][..., 3, :] for h in range(2)])
    om, ose = mean_se(opq_ref)
    out['native_room_vs_D0_opaque_only'] = {
        'Nroom_mean': nr[0], 'Nroom_se_halves': nr[1], 'D0_opq_mean': om, 'D0_opq_se': ose, 'excess': nr[0] - om,
        'excess_z': (nr[0] - om) / math.sqrt(nr[1] ** 2 + ose ** 2) if nr[1] == nr[1] else None,
        'note': 'native WL130A room walk includes domain-touching paths (e.g. reflection off the dielectric then NEE): the excess over '
                'the opaque-only reference families is the native room\'s domain-family content, which overlaps the optical BOUNCE R / '
                'rough FIX R families (plan 7.3; quantified, not corrected)'}
    for src in ('B0', 'C2_s13001', 'C2_s13002'):
        o = hstat([(z[f'OPT{h}_{src}_fix'] + z[f'OPT{h}_{src}_bounce']).sum(2) for h in range(2)])
        lm, lse = mean_se([a + b for a, b in zip(dom_ref['LS'], dom_ref['MID'])])
        out[f'OPT_room_{src}_vs_D0_LS_plus_MID'] = {'mean': o[0], 'se_halves': o[1], 'D0_mean': lm, 'D0_se': lse, 'ratio': o[0] / lm if lm else None}
    for arm in ('B2', 'B3_s13001', 'B3_s13002', 'B4'):
        c = hstat([z[f'CAM{h}_{arm}'].sum(2) for h in range(2)])
        cm, cse = mean_se(dom_ref['CAM'])
        out[f'CAM_{arm}_vs_D0_CAM'] = {'mean': c[0], 'se_halves': c[1], 'D0_mean': cm, 'D0_se': cse, 'ratio': c[0] / cm if cm else None}
    e = hstat([z[f'EMIT{h}'] for h in range(2)])
    em, ese = mean_se(emit_ref)
    out['EMIT_vs_D0_EMIT'] = {'mean': e[0], 'se_halves': e[1], 'D0_mean': em, 'D0_se': ese, 'ratio': e[0] / em if em else None}
    out['note'] = ('D1 frames from the stored WL130A images (512 x 512, 2 halves) through eval130a.frames (historical code, unchanged); '
                   'image means compared with the D0 reference_fine totals (res-independent in expectation; same camera V0 and FIX '
                   'light); SE of D1 from its 2 halves (1 dof, crude); descriptive, no verdict uses D1')
    return out


def changed_region(tot0, tot1, k=CHANGED_NOISE_K):
    """tot*: [nb, res, res, 3] per-batch per-pixel reference TOTAL. Returns (mask [res, res], info)."""
    nb = tot0.shape[0]
    h = nb // 2
    c0 = tot0.astype(np.float64).sum(-1); c1 = tot1.astype(np.float64).sum(-1)
    s0 = np.abs(c0[:h].mean(0) - c0[h:].mean(0)) / 2.0; s1 = np.abs(c1[:h].mean(0) - c1[h:].mean(0)) / 2.0
    pooled = float(np.sqrt(np.mean(s0 ** 2 + s1 ** 2)))
    dlt = c1.mean(0) - c0.mean(0)
    m = np.abs(dlt) > k * pooled
    # descriptive alternative: per-pixel 10-batch SE of the difference
    se_pp = np.sqrt(c0.var(0, ddof=1) / nb + c1.var(0, ddof=1) / nb) if nb > 1 else np.zeros_like(dlt)
    alt = np.abs(dlt) > k * se_pp
    return m, {'pooled_half_difference_noise': pooled, 'threshold': k * pooled, 'pixels': int(m.sum()), 'pixel_fraction': float(m.mean()),
               'halves': [list(range(h)), list(range(h, nb))],
               'descriptive_per_pixel_batch_se_mask_pixels': int(alt.sum()), 'mask_overlap_with_per_pixel_variant': int((m & alt).sum())}


def rel_l1(F, R, mask=None):
    F = F.astype(np.float64); R = R.astype(np.float64)
    if mask is not None:
        F = F[mask]; R = R[mask]
    den = np.abs(R).sum()
    return float(np.abs(F - R).sum() / den) if den > 0 else float('nan')


def rmse(F, R, mask=None):
    F = F.astype(np.float64); R = R.astype(np.float64)
    if mask is not None:
        F = F[mask]; R = R[mask]
    return float(np.sqrt(np.mean((F - R) ** 2))) if F.size else float('nan')


def analyze_edits(S, meta, units, ref0, ref_geo, ref_rgb, t0_unit_npz):
    out = {'meta': meta}
    # ---- geometry
    m, ci = changed_region(ref0['total_px'], ref_geo['total_px'])
    R1 = ref_geo['total_px'].astype(np.float64).mean(0)
    Fr = unit_npz(S, 'edit_E_D01_geo_rebuilt')['complete']; Fs = unit_npz(S, 'edit_E_D01_geo_stale')['complete']
    er = [rel_l1(Fr[b], R1, m) for b in range(Fr.shape[0])]; es = [rel_l1(Fs[b], R1, m) for b in range(Fs.shape[0])]
    d = [a - b for a, b in zip(es, er)]
    dm, dse = mean_se(d)
    g = {'changed_region': ci, 'err_rebuilt_per_batch': er, 'err_stale_per_batch': es,
         'err_rebuilt_mean_se': mean_se(er), 'err_stale_mean_se': mean_se(es), 'paired_diff_stale_minus_rebuilt': {'mean': dm, 'se': dse},
         'rebuilt_lt_stale': bool(np.mean(er) < np.mean(es)), 'paired_diff_gt_2se': bool(dm > GEO_SE * dse) if math.isfinite(dse) else False,
         'metric': 'rel L1 of the complete frame on the changed region (per batch vs the reference mean)',
         'descriptive': {'mean_frame_err_rebuilt': rel_l1(Fr.mean(0), R1, m), 'mean_frame_err_stale': rel_l1(Fs.mean(0), R1, m),
                         'rmse_rebuilt_mean': float(np.mean([rmse(Fr[b], R1, m) for b in range(Fr.shape[0])])),
                         'rmse_stale_mean': float(np.mean([rmse(Fs[b], R1, m) for b in range(Fs.shape[0])])),
                         'full_frame_err_rebuilt': mean_se([rel_l1(Fr[b], R1) for b in range(Fr.shape[0])]),
                         'full_frame_err_stale': mean_se([rel_l1(Fs[b], R1) for b in range(Fs.shape[0])])}}
    g['pass'] = bool(ci['pixels'] > 0 and g['rebuilt_lt_stale'] and g['paired_diff_gt_2se'])
    g['parameter_identity'] = bool(meta['param_identity']['h2_equal'] and meta['param_identity']['K_equal']
                                   and all(units[f'edit_E_D01_geo_{v}']['param_identity']['equal'] for v in ('rebuilt', 'stale')))
    g['relation_change'] = meta['edits']['E_D01_geo']['relation_change']
    g['state_change'] = meta['edits']['E_D01_geo']['state_change']
    g['rebuild_cost_s'] = meta['edits']['E_D01_geo']['rebuild_cost_s']
    g['selective_update'] = 'NOT MEASURED (backend has none)'
    out['E_D01_geo'] = g
    # ---- RGB
    G0 = ref0['gi_px'].astype(np.float64).mean(0); G1 = ref_rgb['gi_px'].astype(np.float64).mean(0)
    F0 = t0_unit_npz['gi']
    Fr = unit_npz(S, 'edit_E_D01_rgb_rebuilt')['gi']; Fs = unit_npz(S, 'edit_E_D01_rgb_stale')['gi']
    e0 = [rel_l1(F0[b], G0) for b in range(F0.shape[0])]
    e1 = [rel_l1(Fr[b], G1) for b in range(Fr.shape[0])]
    e1s = [rel_l1(Fs[b], G1) for b in range(Fs.shape[0])]
    ratio = float(np.mean(e1) / np.mean(e0))
    rg = {'gi_err_T0_per_batch': e0, 'gi_err_T1_rebuilt_per_batch': e1, 'gi_err_T1_stale_per_batch': e1s,
          'gi_err_T0_mean_se': mean_se(e0), 'gi_err_T1_rebuilt_mean_se': mean_se(e1), 'gi_err_T1_stale_mean_se': mean_se(e1s),
          'ratio_T1_over_T0_rebuilt': ratio, 'ratio_T1_over_T0_stale': float(np.mean(e1s) / np.mean(e0)),
          'pass': bool(ratio <= RGB_RATIO_MAX), 'rule': f'rebuilt GI error ratio T1 / T0 <= {RGB_RATIO_MAX}',
          'metric': 'rel L1 of the GI image (>= 2 R0 events) on the full frame, per batch vs the reference mean',
          'reference_scale_check_rgb': (G1.sum((0, 1)) / np.maximum(G0.sum((0, 1)), 1e-300)).tolist(),
          'descriptive': {'mean_frame_err_T0': rel_l1(F0.mean(0), G0), 'mean_frame_err_T1_rebuilt': rel_l1(Fr.mean(0), G1),
                          'mean_frame_err_T1_stale': rel_l1(Fs.mean(0), G1)}}
    rg['parameter_identity'] = bool(meta['param_identity']['h2_equal'] and meta['param_identity']['K_equal']
                                    and all(units[f'edit_E_D01_rgb_{v}']['param_identity']['equal'] for v in ('rebuilt', 'stale')))
    rg['relation_change'] = meta['edits']['E_D01_rgb']['relation_change']
    rg['state_change'] = meta['edits']['E_D01_rgb']['state_change']
    rg['rebuild_cost_s'] = meta['edits']['E_D01_rgb']['rebuild_cost_s']
    rg['selective_update'] = 'NOT MEASURED (backend has none)'
    out['E_D01_rgb'] = rg
    out['images'] = {'changed_mask': m}
    return out


def analyze(S, C):
    t0 = time.perf_counter()
    R = {'module': MODULE, 'protocol': PROTOCOL, 'git': git_head(), 'code': code_info(), 'stack': D.stack_info(),
         'settings': S.as_dict(), 'interpretations': INTERPRETATIONS, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
         'arms_note': O132.ARMS_NOTE, 'support_doc': O132.SUPPORT_DOC, 'ref_map': O132.REF_MAP_DOC,
         'rule_2b_input_substitution': O132.RULE_2B_INPUT_SUBSTITUTION}
    prov = {'checkpoints': {}, 'reference_units': {}, 'frame_units': {}, 'learnK': {}}
    stageD = {'configs': {}}
    checks = {}
    for cfg in CONFIGS_D:
        Ur = json.loads(unit_paths(S, f'ref_{cfg}')[0].read_text(encoding='utf8'))
        prov['reference_units'][f'ref_{cfg}'] = {'npz_sha256': Ur['npz_sha256'], 'seeds': [r['seed'] for r in Ur['rows']]}
        Fz_b = list(unit_npz(S, f'ref_{cfg}')['Fz'])
        cR = {'D0_reference': reference_summary(Fz_b, Ur), 'arms': {}}
        for arm_name, mkey in UNITS_D:
            nm = f'{arm_name}' + (f'_{mkey}' if mkey else '')
            Uf = json.loads(unit_paths(S, f'frm_{cfg}_{nm}')[0].read_text(encoding='utf8'))
            prov['frame_units'][f'frm_{cfg}_{nm}'] = {'npz_sha256': Uf['npz_sha256']}
            if Uf.get('model'):
                prov['checkpoints'][mkey] = {k: Uf['model'].get(k) for k in ('path', 'file_sha256', 'param_sha256_file_meta',
                                                                              'param_sha256_loaded', 'param_sha_loaded_eq_meta',
                                                                              'DEV_RANDOM_INIT', 'training', 'cfg')}
            kb = Uf['param_identity']['K_before']
            if kb.get('K') == 'LearnK':
                prov['learnK'][cfg] = kb
            a = analyze_unit(Uf, Fz_b, arm_name)
            a['provenance_batch0'] = Uf.get('provenance_batch0')
            a['witness_tags'] = Uf.get('witness_tags')
            a['events'] = Uf.get('events')
            a['h2_state'] = Uf.get('h2_state')
            cR['arms'][nm] = a
        cR['D1_historical_WL130A'] = d1_analysis(cfg, Fz_b)
        stageD['configs'][cfg] = cR
    R['provenance'] = prov
    R['stageD'] = stageD
    # ---------------------------------------------------------------- rule inputs (D01 parts)
    ri = {}
    A = lambda cfg, nm: stageD['configs'][cfg]['arms'][nm]
    # V6
    v6 = {}
    for cfg in CONFIGS_D:
        d2p = A(cfg, 'D2P')
        fx = d2p['fix_sources_vs_reference_subfamily']
        fams = {k: r['verdict'] for k, r in fx.items() if r['verdict'] != 'both_zero'}
        v6[cfg] = {'D2_executed': A(cfg, 'D2_h2_s13211')['frame_checks']['batches'] == S.nb,
                   'D3_executed': A(cfg, PRIMARY)['frame_checks']['batches'] == S.nb,
                   'D2_K': A(cfg, 'D2_h2_s13211')['frame_checks']['K_records'], 'D3_K': A(cfg, PRIMARY)['frame_checks']['K_records'],
                   'D3_LearnK_frozen': A(cfg, PRIMARY)['param_identity']['K_equal'],
                   'D2_h2_frozen': A(cfg, 'D2_h2_s13211')['param_identity']['h2_equal'],
                   'D3_h2_frozen': A(cfg, PRIMARY)['param_identity']['h2_equal'],
                   'D2P_double_count_flag': d2p['double_count_flag'], 'D2P_double_count_groups': d2p['double_count_groups'],
                   'D2P_FIX_families': fams,
                   'D2P_FIX_outside_threshold': sorted(k for k, v in fams.items() if v in ('omission', 'double_count_suspect')),
                   'D2P_FIX_unresolved': sorted(k for k, v in fams.items() if v == 'unresolved')}
    exec_ok = all(v6[c]['D2_executed'] and v6[c]['D3_executed'] and v6[c]['D3_LearnK_frozen'] and v6[c]['D2_h2_frozen']
                  and v6[c]['D3_h2_frozen'] for c in CONFIGS_D)
    dcf = any(v6[c]['D2P_double_count_flag'] for c in CONFIGS_D)
    n_out = sum(len(v6[c]['D2P_FIX_outside_threshold']) for c in CONFIGS_D)
    n_unr = sum(len(v6[c]['D2P_FIX_unresolved']) for c in CONFIGS_D)
    if not exec_ok or dcf:
        lab6 = 'NOT_SUPPORTED'
    elif n_out == 0 and n_unr == 0:
        lab6 = 'SUPPORTED'
    elif n_out <= 1:
        lab6 = 'CONDITIONALLY_SUPPORTED'
    else:
        lab6 = 'INCONCLUSIVE'
    ri['V6'] = {'per_config': v6, 'executed_frozen_all': exec_ok, 'D2P_double_count_any': dcf, 'FIX_outside_total': n_out,
                'FIX_unresolved_total': n_unr, 'derived_label_D01': lab6}
    # V7 / V8 / V9 (+ witness D)
    wmap = {'V7': ('A_bounce_all', 'h2_query_consumed_all', 'D4Q_h2_s13211', 'A_bounce_all'),
            'V8': ('B_learned_receiver_x1x2', 'receiver_consumed_all', 'D4R_h2_s13211', 'RX12_any_receiver_x1x2'),
            'V9': ('C_bounce_learned_receiver_x1x2', None, None, None)}
    for V, (wf, cons_key, att_arm, att_fam) in wmap.items():
        blk = {}
        for unit_nm in (PRIMARY, REPLICATE):
            per = {}
            for cfg in CONFIGS_D:
                a = A(cfg, unit_nm)
                w = a['witness'][wf]
                if V == 'V9':
                    fc = a['frame_checks']
                    cons = bool(fc['h2_query_consumed_all'] and fc['receiver_consumed_bounce_all'] and fc['provenance_covers_ledger_all'])
                else:
                    cons = bool(a['frame_checks'][cons_key])
                row = {'consumed': cons, 'resolved': w['resolved'], 'ratio': w.get('ratio'), 'ratio_se': w.get('ratio_se'),
                       'in_band': w['in_band'], 'integrated': w['integrated'], 'reference': w['reference'],
                       'reference_se': w['reference_se'], 'welch_t': w.get('t'), 'family': wf,
                       'label': label_witness(cons, w['resolved'], w['in_band'])}
                if V == 'V7':
                    row['attribution_D4Q'] = {k: A(cfg, 'D4Q_h2_s13211')['witness']['A_bounce_all'].get(k) for k in ('ratio', 'ratio_se', 'resolved', 'in_band')}
                    row['control_D3S_scalar_query'] = {k: A(cfg, 'D3S_scalar_s13211')['witness']['A_bounce_all'].get(k) for k in ('ratio', 'ratio_se', 'resolved', 'in_band')}
                if V == 'V8':
                    row['attribution_D4R_bridge_receiver'] = {k: A(cfg, 'D4R_h2_s13211')['witness']['RX12_any_receiver_x1x2'].get(k)
                                                              for k in ('ratio', 'ratio_se', 'resolved', 'in_band')}
                if V == 'V9':
                    row['attribution_D4Q'] = {k: A(cfg, 'D4Q_h2_s13211')['witness']['C_bounce_learned_receiver_x1x2'].get(k) for k in ('ratio', 'ratio_se', 'resolved', 'in_band')}
                    row['attribution_D4R'] = {k: A(cfg, 'D4R_h2_s13211')['witness']['RX12_bounce_any_receiver_x1x2'].get(k) for k in ('ratio', 'ratio_se', 'resolved', 'in_band')}
                    wd = a['witness']['D_second_pass']
                    row['witness_D'] = {k: wd.get(k) for k in ('ratio', 'ratio_se', 'resolved', 'in_band', 'integrated', 'reference', 'reference_se')}
                    row['witness_D']['listed'] = bool(wd['resolved'] and wd['in_band'])
                per[cfg] = row
            blk[unit_nm] = {'per_config': per, 'derived_label_D01': combine_witness({c: per[c]['label'] for c in CONFIGS_D})}
        blk['primary'] = PRIMARY; blk['replicate_reported'] = REPLICATE
        blk['derived_label_D01'] = blk[PRIMARY]['derived_label_D01']
        ri[V] = blk
    # V10 (D01 part)
    v10 = {}
    for cfg in CONFIGS_D:
        v10[cfg] = {'D2P_double_count_flag': A(cfg, 'D2P')['double_count_flag'], 'D3_double_count_flag': A(cfg, PRIMARY)['double_count_flag'],
                    'D3_replicate_double_count_flag': A(cfg, REPLICATE)['double_count_flag'],
                    'D3_double_count_groups': A(cfg, PRIMARY)['double_count_groups'],
                    'D3_double_count_flag_domain_groups_only': A(cfg, PRIMARY)['double_count_flag_domain_groups_only'],
                    'declared_omissions_measured': {nm: bool(A(cfg, nm)['declared_omissions']['omissions']) and all(
                        'of_frame' in r and 'of_HIGH' in r for r in A(cfg, nm)['declared_omissions']['omissions'].values())
                        for nm in ('D2P', PRIMARY)},
                    'declared_omission_shares': {nm: {k: {'of_frame': r['of_frame'], 'of_HIGH': r['of_HIGH']}
                                                      for k, r in A(cfg, nm)['declared_omissions']['omissions'].items() if k.startswith('ALL|')}
                                                 for nm in ('D2P', PRIMARY)}}
    ri['V10_D01'] = {'per_config': v10,
                     'no_double_count_D2P_and_D3': not any(v10[c]['D2P_double_count_flag'] or v10[c]['D3_double_count_flag'] for c in CONFIGS_D),
                     'double_count_in_D2P': any(v10[c]['D2P_double_count_flag'] for c in CONFIGS_D),
                     'omissions_measured': all(all(v10[c]['declared_omissions_measured'].values()) for c in CONFIGS_D),
                     'note': 'D01 part only; the LR3 closure / tail-parity clauses come from the LR3 / Stage B modules'}
    # V11 (D01 part)
    v11 = {}
    for cfg in CONFIGS_D:
        v11[cfg] = {'complete_raw_frames': {nm: A(cfg, nm)['frame_checks']['complete_raw_frame'] for nm in A_names()},
                    'has_by_arm': {nm: A(cfg, nm)['frame_checks']['has_all_batches'] for nm in A_names()},
                    'xri_closure_rel_l1_max': {nm: A(cfg, nm)['frame_checks']['xri_closure_rel_l1_max'] for nm in A_names()},
                    'D2P_complete_vs_full': {k: A(cfg, 'D2P')['complete_frame_vs_full_reference'].get(k) for k in (
                        'ratio', 'ratio_se', 'abs_1_minus_ratio', 'declared_omission_share_of_frame', 'declared_omission_share_of_frame_se',
                        'bound', 'bound_holds', 'declared_omission_names', 'reference_CAM_family_share_of_frame', 'verdict', 't')},
                    'rough_cam': A(cfg, 'D2P')['frame_checks']['rough_cam']}
    ri['V11_D01'] = {'per_config': v11,
                     'complete_raw_frames_all': all(all(v11[c]['complete_raw_frames'].values()) for c in CONFIGS_D),
                     'xri_closure_all_le_1e-6': all(max(v11[c]['xri_closure_rel_l1_max'].values()) <= XRI_CLOSURE_TOL for c in CONFIGS_D),
                     'D2P_bound_all': all(bool(v11[c]['D2P_complete_vs_full']['bound_holds']) for c in CONFIGS_D),
                     'note': 'D01 part; RSPH has no CAM_* tags (rough camera excursion deferred, plan 2.4): its complete_raw_frames and '
                             'D2P bound reflect that (reference_CAM_family_share_of_frame reported)'}
    # ---------------------------------------------------------------- Stage E
    try:
        meta = json.loads((S.units / 'edit_meta.json').read_text(encoding='utf8'))
        eu = {n: json.loads(unit_paths(S, n)[0].read_text(encoding='utf8')) for n in
              ('edit_E_D01_geo_rebuilt', 'edit_E_D01_geo_stale', 'edit_E_D01_rgb_rebuilt', 'edit_E_D01_rgb_stale')}
        ref0 = unit_npz(S, 'ref_SPH'); rg = unit_npz(S, 'ref_SPH_moved'); rr = unit_npz(S, 'ref_SPH_rgb')
        for n in ('ref_SPH_moved', 'ref_SPH_rgb'):
            Ur = json.loads(unit_paths(S, n)[0].read_text(encoding='utf8'))
            prov['reference_units'][n] = {'npz_sha256': Ur['npz_sha256'], 'seeds': [r['seed'] for r in Ur['rows']],
                                          'seconds': Ur['seconds'], 'pixel_total_closure_rel_max': max(r['pixel_total_closure_rel'] for r in Ur['rows'])}
        for n, u in eu.items():
            prov['frame_units'][n] = {'npz_sha256': u['npz_sha256']}
        E = analyze_edits(S, meta, eu, ref0, rg, rr, unit_npz(S, f'frm_SPH_{PRIMARY}'))
        mask = E.pop('images')['changed_mask']
        save_npz(S.out / 'd01_edit_masks.npz', changed_mask_geo=mask)
        E['units'] = {n: {'seconds': u['seconds'], 'param_identity': u['param_identity'], 'state_revision': u['state_revision'],
                          'frame_checks': {'iface_ok_all': all(r['iface_ok'] for r in u['rows']),
                                           'provenance_covers_ledger_all': all(r['provenance_checks']['provenance_covers_ledger'] for r in u['rows'])}}
                      for n, u in eu.items()}
        R['stageE'] = E
        ri['V13_D01'] = {e: {'parameter_identity': E[e]['parameter_identity'], 'pass': E[e]['pass']} for e in ('E_D01_geo', 'E_D01_rgb')}
        ri['V13_D01']['selective_update'] = 'NOT MEASURED (backend has none)'
        ri['V13_D01']['note'] = ('D01 edits only; V13 counts four edits (two LR3 from the LR3 edit module); parameter identity covers '
                                 'the H2 state dict and the frozen LearnK')
        checks['edit_frames_iface_ok'] = all(v['frame_checks']['iface_ok_all'] for v in E['units'].values())
        checks['edit_frames_provenance_covers_ledger'] = all(v['frame_checks']['provenance_covers_ledger_all'] for v in E['units'].values())
        checks['edit_reference_pixel_closure_le_1e-5'] = all(prov['reference_units'][n]['pixel_total_closure_rel_max'] <= 1e-5
                                                             for n in ('ref_SPH_moved', 'ref_SPH_rgb'))
    except FileNotFoundError as e:
        R['stageE'] = {'error': f'missing unit: {e}'}
        ri['V13_D01'] = 'NOT RUN'
        checks['stageE_units_present'] = False
    R['rule_inputs'] = ri
    # ---------------------------------------------------------------- internal checks
    for cfg in CONFIGS_D:
        cR = stageD['configs'][cfg]
        rs = cR['D0_reference']
        checks[f'{cfg}_reference_partition'] = all(v['unclassified_over_frame_max'] <= 1e-12 and v['support_omission_overlap_cells'] == 0
                                                   and v['omission_overlap_cells'] == 0 and v['closure_rel_max'] <= 1e-9
                                                   for v in rs['partition'].values())
        checks[f'{cfg}_fine_counter_consistency_zero'] = max(rs['fine_counter_consistency_abs_max'].values()) == 0.0
        checks[f'{cfg}_fine_total_closure_le_1e-5'] = rs['fine_total_closure_rel_max'] <= 1e-5
        if rs['fine_vs_vsplit_rel_max_vs_total_max'] is not None:
            checks[f'{cfg}_fine_vs_vsplit_le_1e-5'] = rs['fine_vs_vsplit_rel_max_vs_total_max'] <= 1e-5
            checks[f'{cfg}_pixel_tagged_vs_fine_le_1e-5'] = rs['pixel_tagged_vs_fine_rel_max_vs_total_max'] <= 1e-5
        for nm, a in cR['arms'].items():
            fc = a['frame_checks']
            checks[f'{cfg}_{nm}_iface_ok'] = fc['iface_ok_all']
            checks[f'{cfg}_{nm}_no_undeclared_tags'] = not fc['undeclared_tags_any']
            checks[f'{cfg}_{nm}_light_convention_ok'] = fc['light_convention_ok_all']
            checks[f'{cfg}_{nm}_provenance_covers_ledger'] = fc['provenance_covers_ledger_all']
        checks[f'{cfg}_D1_loaded'] = 'error' not in cR['D1_historical_WL130A']
    R['internal_checks'] = checks
    R['all_internal_pass'] = bool(all(checks.values()))
    R['failed_internal_checks'] = sorted(k for k, v in checks.items() if not v)
    R['dev_mode_not_evidence'] = S.dev
    R['analysis_seconds'] = time.perf_counter() - t0
    R['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    # timings / memory over units
    tim = {}
    for p in sorted(S.units.glob('*.json')):
        try:
            u = json.loads(p.read_text(encoding='utf8'))
            if 'seconds' in u:
                tim[p.stem] = {'seconds': u['seconds'], 'gpu': u.get('gpu')}
        except Exception:
            pass
    R['timings_units'] = tim
    R['timings_total_unit_seconds'] = sum(v['seconds'] for v in tim.values())
    return R


def A_names():
    return [a + (f'_{m}' if m else '') for a, m in UNITS_D]


# ======================================================================================================================== probe


def probe_timing(S, C, XRI):
    """Full-resolution one-launch timing probe (not evidence): reference_fine / reference_tagged at 16 spp (one launch), one D3 and one
    D2P frame at the protocol spp and n_atoms, on SPH; extrapolated to the full Stage D / E workload."""
    R = {'settings': S.as_dict(), 'stack': D.stack_info(), 'label': 'timing probe only (not evidence); random-init H2 if no checkpoint'}
    S.allow_random = True
    be = C.backend('SPH')
    t = time.perf_counter(); O132.reference_fine(be, 16, 99001, res=S.res, chunk=16); R['ref_fine_16spp_s'] = time.perf_counter() - t
    t = time.perf_counter(); be.reference_tagged(16, 99002, res=S.res, chunk=16, split=True); R['ref_tagged_split_16spp_s'] = time.perf_counter() - t
    t = time.perf_counter(); be.reference_tagged(16, 99003, res=S.res, chunk=16); R['ref_tagged_16spp_s'] = time.perf_counter() - t
    R['gpu_after_refs'] = gpu_mem()
    for an, mk in (('D3', 'h2_s13211'), ('D2P', None)):
        arm = O132.ARMS[an]
        t = time.perf_counter(); h2 = C.h2state('SPH', mk) if mk else None; tb = time.perf_counter() - t
        sd = batch_seeds(0, 0)
        q = O132.PhysQuery(be.pl, be.cfg['lights'], seed=sd['room_query'], parts=arm.parts, be=be, multi_seed=sd['full_order']) if arm.query == 'phys' else None
        tm = O132.Timer()
        t = time.perf_counter()
        pp = O132.Pipeline(be, arm, h2=h2, n_atoms=S.n_atoms, optics_seed=sd['optics'], room_query=q, timer=tm, ledger=CORE.Ledger())
        tc = time.perf_counter() - t
        t = time.perf_counter(); rec = pp.render(S.spp_i, sd['camera'], chunk=S.chunk); tr = time.perf_counter() - t
        R[f'{an}_h2state_s'] = tb; R[f'{an}_construct_s'] = tc; R[f'{an}_render_s'] = tr; R[f'{an}_timer'] = tm.rows
        R[f'{an}_n_tags'] = len(rec['components'])
        R[f'gpu_after_{an}'] = gpu_mem()
        del rec, pp
    sc = FULL['spp_r'] / 16
    ref_fine = R['ref_fine_16spp_s'] * sc * FULL['nb']
    ref_px = R['ref_tagged_16spp_s'] * sc * FULL['nb']
    ref_px_split = R['ref_tagged_split_16spp_s'] * sc * FULL['nb']
    fr = (R['D3_construct_s'] + R['D3_render_s'])
    R['estimate_full_s'] = {'references': 2 * ref_fine + ref_px_split + 2 * ref_px,
                            'frames_stageD': 2 * FULL['nb'] * (6 * fr + R['D2P_construct_s'] + R['D2P_render_s']),
                            'frames_stageE': 4 * FULL['nb'] * fr,
                            'note': 'refs: SPH fine + tagged(split), RSPH fine, SPH_moved / SPH_rgb tagged; frames: 6 H2 arm units at the '
                                    'D3 cost + D2P per configuration; contended GPU timings (live training) inflate these'}
    R['estimate_full_s']['total'] = sum(v for k, v in R['estimate_full_s'].items() if k != 'note')
    return R


# ======================================================================================================================== main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage', default='all', choices=('all', 'ref', 'frames', 'edits', 'analyze'))
    ap.add_argument('--dev', action='store_true', help='development mode (reduced res / batches / spp / atoms; not evidence)')
    ap.add_argument('--quick', dest='dev', action='store_true', help='alias of --dev')
    ap.add_argument('--train-root', default=str(REPO / 'results' / 'int132' / 'primary' / 'train'))
    ap.add_argument('--ckpt', action='append', help='override a checkpoint: KEY=PATH (keys h2_s13211, h2_s13212, scalar_s13211)')
    ap.add_argument('--e-fine', action='store_true', help='also run reference_fine for the edit configurations (not used by any rule)')
    ap.add_argument('--mem-gb', type=float, default=4.0)
    ap.add_argument('--probe-timing', action='store_true')
    for k in ('res', 'nb', 'spp_i', 'spp_r', 'n_atoms'):
        ap.add_argument('--' + k.replace('_', '-'), dest=k, type=int, default=None, help='dev override')
    A = ap.parse_args(argv)
    S = Settings(A)
    S.out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, S.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    C = Cache(S)
    XRI = O132._XRI()
    log = {'argv': sys.argv, 'settings': S.as_dict(), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    try:
        if A.probe_timing:
            R = probe_timing(S, C, XRI)
            write_json(S.out / 'd01_probe_timing.json', R)
            print(json.dumps(R['estimate_full_s'], indent=1))
            return 0
        st = A.stage
        if st in ('all', 'ref'):
            run_ref_unit(S, C, 'SPH', fine=True, pixel=True, split=True)
            run_ref_unit(S, C, 'RSPH', fine=True, pixel=False, split=False)
            run_ref_unit(S, C, 'SPH_moved', fine=S.e_fine, pixel=True, split=S.e_fine)
            run_ref_unit(S, C, 'SPH_rgb', fine=S.e_fine, pixel=True, split=S.e_fine)
        if st in ('all', 'frames'):
            for cfg in CONFIGS_D:
                for arm_name, mkey in UNITS_D:
                    run_frame_unit(S, C, cfg, arm_name, mkey, XRI)
        if st in ('all', 'edits'):
            run_edit_units(S, C, XRI)
        if st in ('all', 'analyze'):
            R = analyze(S, C)
            R['run'] = log
            R['gpu_process_peak'] = gpu_mem()
            write_json(S.out / 'd01_result.json', R)
            print(json.dumps({'all_internal_pass': R['all_internal_pass'], 'failed_internal_checks': R['failed_internal_checks'],
                              'derived_labels_D01': {k: (v.get('derived_label_D01') if isinstance(v, dict) else v)
                                                     for k, v in R['rule_inputs'].items()}}, indent=1, default=_js))
            return 0 if R['all_internal_pass'] else 1
        return 0
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        write_json(S.out / 'd01_error.json', {'error': tb, **log})
        return 2


if __name__ == '__main__':
    _code = main()
    _code = 0 if _code is None else int(_code)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_code)                 # avoids the Dr.Jit / CUDA teardown at interpreter exit (optical_132 convention)
