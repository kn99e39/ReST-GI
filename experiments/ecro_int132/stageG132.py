"""WL132 Stage G (resources) evaluation: per-component time and memory of the integrated frames, the V17 frame-cost comparison and
the V14e RAW-overhead read-out (protocol int132_v1, experiments/ecro_int132/protocol/protocol132.json: stages.G, verdicts V17, V14e).

Frame types (each measured in its OWN process, in its own stack; never two renderers in one process):
  C1  historical native LR3 frame       new stack   rtlr3_r117.Runtime (rt117_lr3.LR3 B3 + gen117 graphs, VDEN_F_10202, stored
                                                    WL114A relation, SceneLights(64)) opened ALONE (lr3_132 --rt-frames pattern)
  C2  integrated native-mode LR3 frame  new stack   lr3_132.LR3Backend + core132.ECROH2(SCALAR) with the C1 weights, table B = Bs + Bt
  C3  integrated learned H2 LR3 frame   new stack   lr3_132.LR3Backend + ECROH2(3x3x3x3) from the C3 checkpoint (seed 13201 primary)
  D3  integrated D01 frame              legacy      optical_132.Pipeline arm D3 (D01-trained H2, seed 13211 primary, frozen LearnK),
                                                    SPH fixture, first fixture light, V0, res 128, 32-spp batches (Stage D frame unit)
  D3r D01 bundle reconstruction         new stack   xri_132 BundleRenderer132 over a hashed D3 bundle written by the d3 part
                                                    (labelled out-of-scene diagnostic, cross_binding; U / G only: no R1' lanes)
  RAW overhead                          new stack   xri_132 --raw-overhead (WL118A method, 12 + 120 blocks, exclusivity gate): its OWN
                                                    top-level command; this module only reads its JSON (merge)

Components (per frame type; 'not_applicable' only with a structural reason, recorded):
  geometry_prep, relation_build (cold build and warm re-build / update), source, generator, functional_state_storage (bytes + build
  time), flight, optical_composition, camera_readout, tail, denoiser_{guide_acquisition, descriptor, network, complete_frame,
  activation, invalidation}, cpu_gpu_transfers, memory_peak, memory_persistent.

V17 frame-cost measurement (definition fixed here, recorded in the output as 'v17.definition'):
  operation   one static RAW camera frame from the resident, valid transport state (WL117 'static frame (valid cached table)'):
              640 x 360, the LR3 scene sensor (V0), scene emitters SceneLights(64), 1 spp, ONE launch with launch state
              seed * 1000003, frozen Dr.Jit launch program;
              C1 = rt117_lr3.LR3.frame(Bd, 1, seed) of the rtlr3_r117 runtime (WL118A label A0, 'Main's own native frame');
              C2 = lr3_132.LR3Backend.frame(SceneLights(64), {'B': Bs + Bt}, cam=None, spp=1, seed=seed) (the integrated native-mode
              frame record, incl. its host copies / frame_xri), Bs / Bt from ECROH2(SCALAR) with the C1 checkpoint.
  timing      torch.cuda.synchronize() + Dr.Jit sync_thread before and after every call, time.perf_counter; 12 warm-up frames
              (discarded), then 120 measured frames in 5 blocks of 24, seeds SEED_FRAME + i (identical launch states in C1 and C2);
              WL118A exclusivity check (timing_r114.exclusive rule: GPU utilisation median of 5 nvidia-smi samples <= 10 % and no
              other python process; own process ancestry / descendants excluded) before and after every block; statistic =
              median(C2) / median(C1); 95 % CI by independent bootstrap of the two samples (2,000 draws, numpy default_rng(13271)).
  rule        V17 frame clause: ratio <= 1.25 (point estimate); validity = every exclusivity check of both processes ok.

Exit codes (every part and the merge): 0 ran and internal checks pass, 1 ran but an internal check failed, 2 error.

  python stageG132.py --part c1      --out DIR     (new stack)
  python stageG132.py --part c2      --out DIR     (new stack)
  python stageG132.py --part c3      --out DIR     (new stack)
  python stageG132.py --part d3      --out DIR     (legacy stack; writes DIR/parts/d3_bundle/*)
  python stageG132.py --part d3recon --out DIR     (new stack; reads the d3 bundle)
  python stageG132.py --part merge   --out DIR     (any stack: stdlib + numpy) -> DIR/res_result.json
  python stageG132.py --part all     --out DIR     (driver: runs every part in its stack as a subprocess, then merge; development
                                                    convenience - the phase-2 chain runs the parts as separate commands)
  --dev: reduced repeats / atoms / spp for testing (never a decision run; recorded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
PROTOCOL = HERE / 'protocol' / 'protocol132.json'
SOURCES132 = HERE / 'protocol' / 'sources132.json'
NEWPY = Path(r'C:/Users/dna10/rest_rt117_venv/Scripts/python.exe')
LEGPY = REPO / 'external' / '8dna26' / '.venv-cu128' / 'Scripts' / 'python.exe'
STORE_DEFAULT = r'C:\Projects\restgi_artifacts\ecro_recon_xri\store'
MODULE = 'res'
PARTS = ('c1', 'c2', 'c3', 'd3', 'd3recon')
PART_STACK = {'c1': 'new', 'c2': 'new', 'c3': 'new', 'd3': 'legacy', 'd3recon': 'new'}
TRAIN = REPO / 'results' / 'int132' / 'primary' / 'train'
C1_CKPT = REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'
C1_CKPT_SHA = '3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4'
C3_CKPT = TRAIN / 'lr3_h2_s13201' / 'model.pt'                 # protocol C3 seed 13201 (primary, as stage E)
D3_CKPT = TRAIN / 'd01_h2_s13211' / 'model.pt'                 # protocol D3 seed 13211 (primary)
REL_LR3 = REPO / 'results' / 'int132' / 'relation132_lr3.pt'    # frozen relation (sources132.json relation_lr3)
RES_LR3 = (640, 360)
SEED_FRAME = 1327000          # frame seeds SEED_FRAME + i (launch state (SEED_FRAME + i) * 1000003): identical work in C1 / C2 / C3
SEED_DEN = 1327500            # denoiser frame seeds
SEED_D3 = 1327800             # D3 batch seeds
SEED_BOOT = 13271             # V17 bootstrap
TARGETS_MS = (10, 15, 20)     # protocol stages.G targets_not_gates_ms (read from the protocol at merge time; asserted)

FULL = dict(n_warm=12, n_meas=120, block=24, comp_warm=2, comp_rep=10, den_warm=4, den_rep=24, excl_samples=5,
            d3_res=128, d3_spp=32, d3_chunk=16, d3_batches=10, d3_warm=1, d3_atoms=1 << 20, d3_comp_rep=5, mem_gb=None)
DEV_CFG = dict(n_warm=3, n_meas=24, block=12, comp_warm=1, comp_rep=3, den_warm=1, den_rep=4, excl_samples=2,
               d3_res=128, d3_spp=8, d3_chunk=8, d3_batches=2, d3_warm=1, d3_atoms=1 << 16, d3_comp_rep=2, mem_gb=3.0)

INTERPRETATIONS = [
    'V17 frame cost = one static RAW frame from the resident valid transport state (WL117 "static frame"), 640 x 360, scene sensor V0, '
    'SceneLights(64), 1 spp, one launch, frozen launch program; C1 = rt117_lr3.LR3.frame (WL118A label A0, the historical native '
    'frame), C2 = lr3_132.LR3Backend.frame with the integrated native-mode table B = Bs + Bt (full integrated frame record incl. host '
    'copies). The protocol does not fix spp / resolution / camera for Stage G; the real-time RAW frame of the WL117 / WL118A timing '
    'regime is used (V14d RAW 4-spp and Stage C 512-spp frames are not the frame-cost unit). Warm = 12 warm-up frames discarded; '
    'median of 120 measured frames; exclusive GPU by the WL118A rule; CUDA + Dr.Jit sync around every frame.',
    'V17 "costs <= 1.25 x" is decided on the point estimate of median(C2) / median(C1); the bootstrap 95 % CI is reported alongside '
    'and does not change the clause.',
    'V17 "every Stage G component is measured" = every (frame type, component) cell of COMPONENTS for C1, C2, C3 and D3 is either '
    'measured or not applicable for a structural reason stated in the cell (optical composition in LR3: no optical domain; C1 '
    'flight / tail: fused inside the historical gen117 apply graph, measured fused plus an eager model86 split). A cell that could not '
    'be measured (missing checkpoint, error) makes the itemisation incomplete. If the frame cost is measured but the itemisation is '
    'incomplete, the literal V17 labels do not apply; this module reports v17.label_literal = INCONCLUSIVE in that case.',
    'Exclusive GPU: the WL118A rule (timing_r114.exclusive: utilisation median of 5 samples <= 10 % and no other python.exe) is '
    're-implemented with the own process ancestry and descendants excluded (venv python.exe is a launcher with a child interpreter; a '
    'driver process is an ancestor). The check runs before and after every timing block; validity is recorded, never a pass condition '
    'of the internal checks.',
    'RAW overhead (V14e overhead part) is measured by xri_132 --raw-overhead as its own top-level command (its exclusivity check '
    'counts every python process except its own pid / ppid, so it must not run under a python driver); this module reads its JSON '
    '(ratios B/I with block-bootstrap CI, validity) and reports ci_within_0p95_1p05 under the WL118A validity rule.',
    'Denoiser components (LR3 C1 / C2 / C3, modes U, G, T, realization 0): activation = set_mode + first frame (lazy checkpoint load, '
    'graph build, guides); complete frame = render with a guide-cache hit (warm, median); invalidated frame = render after the guide '
    'cache was cleared (every slot recomputed, the cost after a geometry / source / transport revision change); guide acquisition = '
    'renderer guides with no descriptor fields; descriptor = guides with the mode descriptor fields minus guide acquisition (both raw '
    'medians reported); network = the CUDA-graph reconstructor run alone on fixed inputs; invalidation = pipeline release(). C2 uses '
    'the verified native binding (set_scalar_h2_from_checkpoint), C3 cross_binding (checkpoint transferability).',
    'D3 frame = one Stage D batch (32 spp, 128 x 128, V0, SPH fixture default placement, first fixture light) of optical_132.Pipeline '
    'arm D3 with Pipeline defaults (n_atoms 2^20); the complete Stage D frame = 10 such batches (measured as 10 consecutive batches with '
    'independent seeds); the per-configuration state build (K load, witness-A query, optical composition, witness-B / D response) '
    'is itemised separately (optical_132.Timer rows). D01 reconstruction is measured only through a hashed bundle in a new-stack '
    'process (V14c diagnostic regime; U / G only).',
    'C3 / D3 checkpoints: C3 = results/int132/primary/train/lr3_h2_s13201/model.pt, D3 = results/int132/primary/train/d01_h2_s13211/'
    'model.pt (seed-primary runs named by the protocol). Resource figures do not depend on the trained values; a missing checkpoint '
    'is a not-measured cell in a decision run (in --dev a declared substitute is used and labelled).',
    'Training cost per arm is read (read-only) from each run\'s training.json and reported with the protocol note that C3s pays the '
    'zero deviation term; LR3 scalar and D01 runs shared the GPU (chain group), so their per-step times are contended and not '
    'comparable with the h2 runs (labelled).',
]

COMPONENTS = ('geometry_prep', 'relation_build', 'source', 'generator', 'functional_state_storage', 'flight', 'optical_composition',
              'camera_readout', 'tail', 'denoiser_guide_acquisition', 'denoiser_descriptor', 'denoiser_network', 'denoiser_complete_frame',
              'denoiser_activation', 'denoiser_invalidation', 'cpu_gpu_transfers', 'memory_peak', 'memory_persistent')


# ====================================================================================================================== generic helpers
def sha256_file(p, lf=False):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        if lf:
            h.update(f.read().replace(b'\r\n', b'\n'))
        else:
            for blk in iter(lambda: f.read(1 << 24), b''):
                h.update(blk)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(REPO), capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:                                                      # noqa: BLE001
        return None


def code_provenance():
    out = {'stageG132.py': sha256_file(Path(__file__), lf=True)}
    try:
        src = json.loads(SOURCES132.read_text(encoding='utf-8'))
        frozen = {}
        for rel, sha in src['files'].items():
            p = REPO / rel
            now = sha256_file(p, lf=True) if p.exists() else None
            frozen[rel] = {'sha256_lf_now': now, 'frozen': sha, 'equal': now == sha}
        out['frozen_sources'] = frozen
        # gate on the frozen CODE only: docs/ files receive append-only amendment sections after the freeze (reported)
        out['frozen_sources_all_equal'] = all(v['equal'] for r, v in frozen.items() if not r.startswith('docs/'))
        out['frozen_docs_changed'] = sorted(r for r, v in frozen.items() if r.startswith('docs/') and not v['equal'])
    except Exception as e:                                                 # noqa: BLE001
        out['frozen_sources_error'] = repr(e)
    return out


def jd(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (set, tuple)):
        return list(x)
    return str(x)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=jd), encoding='utf-8', newline='\n')
    os.replace(tmp, path)


def summ(v):
    v = np.asarray(v, np.float64)
    if v.size == 0:
        return {'n': 0}
    return {'median': float(np.median(v)), 'mean': float(v.mean()), 'min': float(v.min()), 'p10': float(np.percentile(v, 10)),
            'p90': float(np.percentile(v, 90)), 'max': float(v.max()), 'n': int(v.size)}


def boot_ratio(a, b, seed=SEED_BOOT, n=2000):
    """median(a) / median(b) with the 95 % percentile interval of an independent bootstrap of the two samples."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    r = np.empty(n)
    for i in range(n):
        r[i] = np.median(a[rng.integers(0, a.size, a.size)]) / np.median(b[rng.integers(0, b.size, b.size)])
    return {'ratio': float(np.median(a) / np.median(b)), 'ci95': [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
            'diff_ms': float(np.median(a) - np.median(b)), 'n_num': int(a.size), 'n_den': int(b.size), 'bootstrap': {'draws': n, 'seed': seed}}


# ---------------------------------------------------------------------------------------------------- exclusivity (WL118A rule)
def _proc_table():
    """{pid: (ppid, exe)} via a Win32 toolhelp snapshot (no third-party dependency; both stacks)."""
    import ctypes
    from ctypes import wintypes

    class PE(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', ctypes.c_long), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', ctypes.c_wchar * 260)]
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
    k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.CreateToolhelp32Snapshot(0x2, 0)
    out = {}
    try:
        e = PE()
        e.dwSize = ctypes.sizeof(PE)
        ok = k.Process32FirstW(h, ctypes.byref(e))
        while ok:
            out[int(e.th32ProcessID)] = (int(e.th32ParentProcessID), e.szExeFile)
            ok = k.Process32NextW(h, ctypes.byref(e))
    finally:
        k.CloseHandle(h)
    return out


def _desc_of(tab, root):
    d = {root}
    changed = True
    while changed:
        changed = False
        for pid, (pp, _) in tab.items():
            if pp in d and pid not in d:
                d.add(pid)
                changed = True
    return d


def _own_family(tab):
    """own pid, its ancestors (venv launcher, driver, shell) and its descendants."""
    me = os.getpid()
    fam = {me}
    p = me
    for _ in range(64):
        pp = tab.get(p, (None,))[0]
        if pp is None or pp == 0 or pp in fam:
            break
        fam.add(pp)
        p = pp
    return fam | _desc_of(tab, me)


def _smi(q):
    r = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=60)
    return [x.strip() for x in r.stdout.strip().split(',')]


def smi_used_mib():
    try:
        return float(_smi('memory.used')[0])
    except Exception:                                                      # noqa: BLE001
        return None


def exclusive(samples=5):
    """WL118A exclusivity rule (timing_r114.exclusive): utilisation median of `samples` nvidia-smi samples (0.4 s apart) <= 10 % and
    no other python.exe process. Own ancestry (launcher, driver, shell) and own descendants are excluded."""
    utils = []
    for i in range(samples):
        try:
            utils.append(float(_smi('utilization.gpu')[0]))
        except Exception:                                                  # noqa: BLE001
            utils.append(float('nan'))
        if i + 1 < samples:
            time.sleep(0.4)
    try:
        tab = _proc_table()
        fam = _own_family(tab)
        others = sorted(pid for pid, (pp, exe) in tab.items() if exe.lower() == 'python.exe' and pid not in fam)
        err = None
    except Exception as e:                                                 # noqa: BLE001
        others, err = None, repr(e)
    try:
        g = _smi('utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used')
    except Exception:                                                      # noqa: BLE001
        g = None
    um = float(np.nanmedian(utils)) if utils else float('nan')
    return {'util_samples': utils, 'util_median': um, 'other_python': others, 'gpu': g, 'error': err,
            'ok': bool(um <= 10.0 and others is not None and not others)}


# ====================================================================================================================== part base
class Part:
    """Common machinery of a measurement part (torch + Dr.Jit processes): synced timers, timing blocks with exclusivity checks,
    memory snapshots, result record with validity and internal checks."""

    def __init__(self, name, a, cfg):
        self.name, self.a, self.cfg = name, a, cfg
        self.R = {'part': name, 'module': MODULE, 'stack': PART_STACK.get(name), 'dev': bool(a.dev), 'cfg': cfg, 'pid': os.getpid(),
                  'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'git_head': git_head(), 'code': code_provenance(),
                  'exclusivity_blocks': [], 'checks': {}, 'components': {}, 'provenance_files': {}, 'notes': []}
        self.R['smi_used_mib_at_start'] = smi_used_mib()
        self.torch = None
        self.dr = None
        self._drjit_mem = None

    def bind(self, torch, dr, drjit_mem=None):
        self.torch, self.dr = torch, dr
        self._drjit_mem = drjit_mem
        if self.cfg.get('mem_gb'):
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.cfg['mem_gb'] * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
            self.R['torch_memory_cap_gb'] = self.cfg['mem_gb']

    def sync(self):
        if self.dr is not None:
            self.dr.sync_thread()
        self.torch.cuda.synchronize()

    def t(self, fn):
        """(ms, result) of one synced call."""
        self.sync()
        t0 = time.perf_counter()
        r = fn()
        self.sync()
        return 1e3 * (time.perf_counter() - t0), r

    def rep(self, fn, n_warm, n_rep):
        """ms list of n_rep synced calls after n_warm discarded calls; fn(i) gets the call index (negative in warm-up)."""
        for i in range(n_warm):
            self.t(lambda i=i: fn(-1 - i))
        return [self.t(lambda i=i: fn(i))[0] for i in range(n_rep)]

    def block(self, label, fn, n_warm, n_meas, block=None, samples=None):
        """timing block(s) with the exclusivity check before and after each sub-block; returns the ms list and records validity."""
        samples = samples or self.cfg['excl_samples']
        block = block or n_meas
        for i in range(n_warm):
            self.t(lambda i=i: fn(-1 - i))
        ms = []
        done = 0
        while done < n_meas:
            nb = min(block, n_meas - done)
            self.sync()
            before = exclusive(samples)
            sub = [self.t(lambda i=i: fn(i))[0] for i in range(done, done + nb)]
            self.sync()
            after = exclusive(samples)
            self.R['exclusivity_blocks'].append({'label': label, 'first': done, 'n': nb, 'before': before, 'after': after,
                                                 'clean': before['ok'] and after['ok'], 'median_ms': float(np.median(sub))})
            ms += sub
            done += nb
        return ms

    def mem(self, label=None):
        T = self.torch
        T.cuda.synchronize()
        m = {'torch_allocated_mib': T.cuda.memory_allocated() / 2 ** 20, 'torch_reserved_mib': T.cuda.memory_reserved() / 2 ** 20,
             'torch_max_allocated_mib': T.cuda.max_memory_allocated() / 2 ** 20, 'torch_max_reserved_mib': T.cuda.max_memory_reserved() / 2 ** 20,
             'smi_used_mib': smi_used_mib()}
        if self._drjit_mem is not None:
            try:
                m.update(self._drjit_mem())
            except Exception as e:                                         # noqa: BLE001
                m['drjit_mem_error'] = repr(e)
        if m['smi_used_mib'] is not None and self.R.get('smi_used_mib_at_start') is not None:
            m['smi_used_delta_since_start_mib'] = m['smi_used_mib'] - self.R['smi_used_mib_at_start']
        if label:
            m['at'] = label
        self.R.setdefault('memory_trace', []).append(m)
        return m

    def comp(self, key, **kw):
        c = self.R['components'].setdefault(key, {'status': 'measured'})
        c.update(kw)
        return c

    def na(self, key, reason):
        self.R['components'][key] = {'status': 'not_applicable', 'reason': reason}

    def check(self, name, ok, **info):
        self.R['checks'][name] = {'pass': bool(ok), **info}

    def prov(self, label, path):
        p = Path(path)
        self.R['provenance_files'][label] = {'path': str(p), 'sha256': sha256_file(p) if p.exists() else None,
                                             'bytes': p.stat().st_size if p.exists() else None}

    def finish(self, out_dir):
        self.R['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        self.R['exclusive_all_blocks'] = bool(self.R['exclusivity_blocks']) and all(b['clean'] for b in self.R['exclusivity_blocks'])
        self.R['checks_pass'] = all(c['pass'] for c in self.R['checks'].values())
        self.R['components_status'] = {k: self.R['components'].get(k, {}).get('status', 'missing') for k in COMPONENTS}
        write_json(Path(out_dir) / 'parts' / f'{self.name}.json', self.R)
        return 0 if self.R['checks_pass'] else 1


def nbytes(*ts):
    return int(sum(int(t.numel()) * int(t.element_size()) for t in ts if t is not None))


def mib(b):
    return b / 2 ** 20


# ====================================================================================================================== new-stack helpers
def _new_stack_lr3():
    """lr3_132 first (env117 selects Mitsuba 3.9.1), as the backend module requires."""
    sys.path.insert(0, str(HERE))
    import lr3_132 as L132
    return L132


def _new_drjit_mem(dr):
    def f():
        return {'drjit_watermark_mib': dr.detail.malloc_watermark(dr.JitBackend.CUDA) / 2 ** 20}
    return f


def scene_camera_record(scene, mi):
    """xri_132.scene_camera_record / v_rawqc_xri statements on a scene's own sensor (traverse): the LR3 V0 camera record."""
    sens0 = scene.sensors()[0]
    p = mi.traverse(sens0)
    M = np.array(p['to_world'].matrix, dtype=np.float64).reshape(4, 4)
    o = M[:3, 3]
    return {'origin': [float(x) for x in o], 'target': [float(x) for x in o + M[:3, 2]], 'up': [float(x) for x in M[:3, 1]],
            'fov_deg': float(np.asarray(p['x_fov']).ravel()[0])}


def denoiser_measure(P_, pl, guides_fn, frame_fn, net_inputs_fn, cam, spp, sd_fn, H, W, modes=('U', 'G', 'T'), xn_of=None,
                     n_warm=4, n_rep=24, label='', fixed_sd=False):
    """Denoiser components of one pipeline (see INTERPRETATIONS). guides_fn(cam, xn) -> guides; frame_fn(cam, spp, sd) -> (9, H, W);
    pl: a recon_xri / xri_132 pipeline (render, set_mode, cache, _graph, release)."""
    torch = P_.torch
    out = {'modes': {}}
    sd = (lambda i: sd_fn(0)) if fixed_sd else sd_fn
    g_geo = P_.rep(lambda i: guides_fn(cam, ()), n_warm, n_rep)
    out['guide_acquisition_ms'] = summ(g_geo)
    raw = P_.rep(lambda i: frame_fn(cam, spp, sd(i)), n_warm, n_rep)
    out['raw_frame_ms'] = summ(raw)
    for mode in modes:
        xn = xn_of[mode]
        r = {'descriptor_fields': list(xn)}
        ms_set, _ = P_.t(lambda: pl.set_mode(mode, 0))
        ms_first, _ = P_.t(lambda: pl.render(cam, spp, sd(0)))
        r['activation_ms'] = {'set_mode_ms': ms_set, 'first_frame_ms': ms_first, 'total_ms': ms_set + ms_first,
                              'note': 'set_mode (manifest / store / binding validation) + first frame (lazy checkpoint load, CUDA-graph '
                                      'build, guides, frame, reconstruction)'}
        r['complete_frame_ms'] = summ(P_.rep(lambda i: pl.render(cam, spp, sd(i)), n_warm, n_rep))

        def inval(i):
            pl.cache.clear()
            return pl.render(cam, spp, sd(i))
        r['invalidated_frame_ms'] = summ(P_.rep(inval, n_warm, n_rep))
        if xn:
            gd = P_.rep(lambda i: guides_fn(cam, xn), n_warm, n_rep)
            r['guides_with_descriptor_ms'] = summ(gd)
            r['descriptor_ms_median_difference'] = float(np.median(gd) - np.median(g_geo))
        else:
            r['guides_with_descriptor_ms'] = None
            r['descriptor_ms_median_difference'] = 0.0
            r['descriptor_note'] = 'mode U consumes no descriptor field'
        low, high = net_inputs_fn(cam, spp, sd(0))
        g = pl.guides(cam, mode)
        gr = pl._graph(mode, 0, H, W)
        if mode == 'U':
            net = P_.rep(lambda i: gr.run(low, high, spp, g), n_warm, n_rep)
        else:
            net = P_.rep(lambda i: gr.run(low, high, spp, g, g['x']), n_warm, n_rep)
        r['network_ms'] = summ(net)
        r['stats'] = dict(getattr(pl, 'stats', {}))
        out['modes'][mode] = r
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated() / 2 ** 20
    out['resident_after_modes'] = pl.resident() if hasattr(pl, 'resident') else None
    ms_rel, _ = P_.t(lambda: pl.release())
    m1 = torch.cuda.memory_allocated() / 2 ** 20
    out['release_ms'] = ms_rel
    out['release_torch_allocated_mib_before_after'] = [m0, m1]
    last = modes[-1]
    ms_set, _ = P_.t(lambda: pl.set_mode(last, 0))
    ms_first, _ = P_.t(lambda: pl.render(cam, spp, sd(0)))
    out['reactivation_after_release_ms'] = {'mode': last, 'set_mode_ms': ms_set, 'first_frame_ms': ms_first, 'total_ms': ms_set + ms_first}
    P_.t(lambda: pl.release())
    out['label'] = label
    return out


def denoiser_components(P_, d, prefix_note):
    md = d['modes']
    P_.comp('denoiser_guide_acquisition', ms=d['guide_acquisition_ms'], note='renderer guides without descriptor fields (keys, normal, '
            'depth, valid fraction, SCF-9, albedo); ' + prefix_note)
    P_.comp('denoiser_descriptor', per_mode={m: {'guides_with_descriptor_ms': v['guides_with_descriptor_ms'],
                                                  'descriptor_ms_median_difference': v['descriptor_ms_median_difference'],
                                                  'fields': v['descriptor_fields']} for m, v in md.items()})
    P_.comp('denoiser_network', per_mode={m: v['network_ms'] for m, v in md.items()})
    P_.comp('denoiser_complete_frame', per_mode={m: {'cache_hit_ms': v['complete_frame_ms'], 'cache_invalidated_ms': v['invalidated_frame_ms']}
                                                 for m, v in md.items()}, raw_frame_ms=d['raw_frame_ms'])
    P_.comp('denoiser_activation', per_mode={m: v['activation_ms'] for m, v in md.items()}, reactivation_after_release=d['reactivation_after_release_ms'])
    P_.comp('denoiser_invalidation', release_ms=d['release_ms'], release_torch_allocated_mib_before_after=d['release_torch_allocated_mib_before_after'],
            cache_invalidated_frame_ms={m: v['invalidated_frame_ms'] for m, v in md.items()},
            note='release() drops checkpoints, graphs, guide cache, adapter guide programs; a revision change invalidates the guide '
                 'cache (cost = cache_invalidated_frame - cache_hit frame)')


def _split_low_high(x):
    return x[0:3] + x[3:6], x[6:9]


# ====================================================================================================================== part C1
def part_c1(a, cfg):
    P_ = Part('c1', a, cfg)
    os.environ.setdefault('RESTGI_RECON_STORE', STORE_DEFAULT)
    for d_ in ('ecro_rt117', 'ecro_lr3_114a', 'ecro86', 'ecro_lr3_102', 'ecro_lr3_114c', 'ecro_rep117', 'ecro_recon_xri'):
        sys.path.insert(0, str(EXP / d_))
    os.environ.setdefault('RT117_MI_DIR', str(REPO / 'external' / 'mi39_dyn101'))
    import env117 as E                                         # selects Mitsuba 3.9.1 first (no lr3_132 / LR3Backend in this process)
    mi, dr = E.mi, E.dr
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    P_.bind(torch, dr, _new_drjit_mem(dr))
    import recon_xri as XR
    import pipe_r117 as PP
    P_.R['versions'] = E.versions()
    P_.prov('C1_checkpoint', C1_CKPT)
    P_.check('c1_checkpoint_sha256', P_.R['provenance_files']['C1_checkpoint']['sha256'] == C1_CKPT_SHA)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rt = XR.open_renderer('lr3', res=RES_LR3)
    E.sync()
    init_ms = 1e3 * (time.perf_counter() - t0)
    lr = rt.lr
    T = dict(rt.T)
    P_.R['init_cold_ms'] = {**T, 'open_renderer_total_ms': init_ms,
                            'note': 'cold: includes freeze recordings and CUDA-graph capture (rt117_lr3 init_state, B3 + graph)'}
    P_.mem('after open_renderer')
    B0 = lr.B.detach().clone()
    P_.R['table_sha256'] = hashlib.sha256(B0.float().contiguous().cpu().numpy().tobytes()).hexdigest()
    W, H = RES_LR3
    cam = scene_camera_record(lr.scene, mi)
    P_.R['camera_record'] = cam
    # ---- V17 frame: rt117_lr3.LR3.frame (A0); secondary: the Runtime camera-record frame
    ms = P_.block('C1_frame_A0', lambda i: lr.frame(lr.Bd, 1, SEED_FRAME + i), cfg['n_warm'], cfg['n_meas'], cfg['block'])
    img, comp = lr.frame(lr.Bd, 1, SEED_FRAME)
    P_.R['v17_frame'] = {'ms': ms, 'summary': summ(ms), 'operation': 'rt117_lr3.LR3.frame(Bd, 1, seed) (frozen, scene sensor, one launch)',
                         'seeds': [SEED_FRAME, SEED_FRAME + cfg['n_meas'] - 1]}
    fin = bool(torch.isfinite(comp).all()) and float(comp.abs().sum()) > 0
    P_.check('c1_frame_finite_nonzero', fin, frame_sum=float(comp.double().sum()))
    ms_rt = P_.block('C1_frame_runtime_camrecord', lambda i: rt.frame(cam, 1, (SEED_FRAME + i) * 1000003), cfg['n_warm'],
                     cfg['n_meas'] // 2, cfg['block'])
    P_.R['frame_runtime_camera_record'] = {'summary': summ(ms_rt), 'operation': 'rtlr3_r117.Runtime.frame(cam record, 1, seed * 1000003) '
                                           '(persistent traverse-updated sensor; the XRI group A frame)'}
    P_.mem('after frames')
    # ---- lifecycle components (warm)
    n_w, n_r = cfg['comp_warm'], cfg['comp_rep']
    src = [rt.update('source') for _ in range(n_w + n_r)][n_w:]
    full = [rt.update('full') for _ in range(n_w + n_r)][n_w:]
    B1 = lr.B.detach().clone()
    rl1 = float((B1 - B0).abs().sum() / B0.abs().sum())
    P_.check('c1_update_table_unchanged', rl1 <= 1.3e-7, rel_l1=rl1, bitwise=bool(torch.equal(B0, B1)),
             note='source / full updates recompute the same table; the historical table is not bitwise across rebuilds (float '
                  'accumulation order, ~9e-8 rel L1, cf. protocol pre_freeze_decisions on XRI group A/B); WL117 table tolerance 1.3e-7')
    key = lambda L, k: summ([x[k] for x in L])
    P_.R['lifecycle_warm_ms'] = {'source_update': {k: key(src, k) for k in src[0]}, 'full_recompute': {k: key(full, k) for k in full[0]},
                                 'note': 'rtlr3_r117.Runtime.update (rt117_lr3 op_source_update / op_full_recompute without the frame)'}
    gs, model = lr.gs, lr.model
    s = lr.s
    with torch.no_grad():
        gen_ms = P_.rep(lambda i: lr.gen.factors(gs), n_w, n_r)
        f86 = model.factors(gs)
        gen86 = P_.rep(lambda i: model.factors(gs), n_w, n_r)
        fl86 = P_.rep(lambda i: model.apply(f86, gs, s, use_single=True, use_global=False), n_w, n_r)
        tl86 = P_.rep(lambda i: model.apply(f86, gs, s, use_single=False, use_global=True), n_w, n_r)
        ap86 = P_.rep(lambda i: model.apply(f86, gs, s), n_w, n_r)
    del f86
    hand = P_.rep(lambda i: lr.handoff(lr.B), n_w, n_r)
    tohost = P_.rep(lambda i: lr.B.detach().cpu(), n_w, n_r)
    lsum = P_.R['lifecycle_warm_ms']
    P_.comp('geometry_prep', cold_ms={k: T.get(k) for k in ('init_scene_load_ms', 'init_patch_tables_host_ms', 'init_model_load_ms')},
            note='scene load (25 XML shapes), pt114a patch tables (host), model load; static geometry: no per-frame geometry work')
    P_.comp('relation_build', cold_ms=T.get('init_relation_ms'), warm_full_ms=lsum['full_recompute']['relation_ms'],
            note='cold = stored WL114A relation upload (init_state); warm = relation_full (frozen state-ray program, N x K rays)')
    P_.comp('source', cold_ms=T.get('init_source_ms'), warm_ms=lsum['source_update']['source_ms'], note='frozen source program + GPU reduction')
    P_.comp('generator', fused_generator_plus_apply_graph_ms=lsum['full_recompute']['generator_table_ms'],
            apply_graph_ms=lsum['source_update']['apply_table_ms'], gen117_factors_eager_ms=summ(gen_ms), model86_factors_eager_ms=summ(gen86),
            note='historical B3: factors + apply are one CUDA graph (generator_table_ms); eager gen117 / model86 factors itemised')
    P_.comp('flight', fused='inside the gen117 apply graph (apply_table_ms, includes tail)', model86_eager_single_only_ms=summ(fl86),
            model86_eager_apply_both_ms=summ(ap86))
    P_.comp('tail', fused='inside the gen117 apply graph', model86_eager_global_only_ms=summ(tl86))
    fb = {k: v for k, v in (lr.f or {}).items() if hasattr(v, 'numel')}
    P_.comp('functional_state_storage', table_B_bytes=nbytes(lr.B), factor_bytes={k: nbytes(v) for k, v in fb.items()},
            total_resident_state_mib=mib(nbytes(lr.B, *fb.values())), representation='scalar table B [N, 64, 3] + generator factors (graph outputs)')
    P_.na('optical_composition', 'LR3 has no optical domain (glass removed)')
    P_.comp('camera_readout', frame_ms=P_.R['v17_frame']['summary'],
            note='fused: one frozen Dr.Jit program (camera rays, E1 / E2 NEE, HIGH table gather at x2, per-pixel scatter); image stays on the GPU')
    P_.comp('cpu_gpu_transfers', handoff_table_to_drjit_ms=summ(hand), table_to_host_ms=summ(tohost), frame_to_host='none (frame stays on the GPU)',
            handoff_in_update_ms=lsum['source_update']['handoff_ms'])
    # ---- denoiser (historical pipeline, U / G / T)
    pl = XR.ReconPipeline(rt, store=XR.CheckpointStore())
    d = denoiser_measure(P_, pl, lambda c, xn: rt.guides(c, xn), lambda c, sp, sd: rt.frame(c, sp, sd),
                         lambda c, sp, sd: _split_low_high(rt.frame(c, sp, sd)), cam, 1, lambda i: XR.main_launch_state(SEED_DEN + i), H, W,
                         xn_of=PP.XN, n_warm=cfg['den_warm'], n_rep=cfg['den_rep'],
                         label='C1 historical recon_xri.ReconPipeline on rtlr3_r117.Runtime')
    P_.R['denoiser'] = d
    denoiser_components(P_, d, 'historical rtlr3_r117 frozen guide programs')
    m = P_.mem('end')
    P_.comp('memory_peak', torch_max_allocated_mib=m['torch_max_allocated_mib'], torch_max_reserved_mib=m['torch_max_reserved_mib'],
            drjit_watermark_mib=m.get('drjit_watermark_mib'), smi_used_delta_since_start_mib=m.get('smi_used_delta_since_start_mib'))
    torch.cuda.empty_cache()
    m2 = P_.mem('persistent (after release + empty_cache)')
    P_.comp('memory_persistent', torch_allocated_mib=m2['torch_allocated_mib'], smi_used_delta_since_start_mib=m2.get('smi_used_delta_since_start_mib'),
            resident_state_mib=P_.R['components']['functional_state_storage']['total_resident_state_mib'],
            note='resident runtime: scene, patch tables, relation, factors, table, frozen programs; smi delta valid only on an exclusive GPU')
    return P_


# ====================================================================================================================== parts C2 / C3
def part_lr3_integrated(a, cfg, arm):
    """arm 'c2' (native mode, SCALAR, C1 weights) or 'c3' (H2 3x3x3x3 from the C3 checkpoint)."""
    P_ = Part(arm, a, cfg)
    os.environ.setdefault('RESTGI_RECON_STORE', STORE_DEFAULT)
    L132 = _new_stack_lr3()
    C, P, E, mi, dr = L132.C, L132.P, L132.E, L132.mi, L132.dr
    import torch
    P_.bind(torch, dr, _new_drjit_mem(dr))
    import xri_132 as X
    H = X._init_heavy()
    XR, PP = H['_mods']['XR'], H['_mods']['PP']
    import train132 as TR
    DEV = L132.DEV
    P_.R['versions'] = E.versions()
    n_w, n_r = cfg['comp_warm'], cfg['comp_rep']
    basis = C.SCALAR if arm == 'c2' else L132.H2_BASIS
    P_.R['basis'] = repr(basis)
    torch.cuda.reset_peak_memory_stats()
    L = P.SceneLights(64)
    # ---- model first (a missing checkpoint in a decision run stops before any GPU work)
    if arm == 'c2':
        P_.prov('C1_checkpoint', C1_CKPT)
        P_.check('c2_checkpoint_sha256', P_.R['provenance_files']['C1_checkpoint']['sha256'] == C1_CKPT_SHA)
        state = None
    else:
        ck = Path(a.c3_ckpt) if a.c3_ckpt else C3_CKPT
        if ck.exists():
            P_.prov('C3_checkpoint', ck)
            state = torch.load(ck, map_location='cpu')
            if isinstance(state, dict) and 'model' in state and not any(k.startswith('native.') for k in state):
                state = state['model']                                     # a train132 ckpt_*.pt
            P_.R['model'] = {'source': str(ck), 'substitute': False}
        elif a.dev:
            P_.prov('C1_checkpoint_dev_substitute', C1_CKPT)
            state = torch.load(C1_CKPT, map_location='cpu')
            P_.R['model'] = {'source': f'DEV SUBSTITUTE: {ck} absent; C1 weights in ECROH2(3x3x3x3), head_phi untrained (torch seed 13201)',
                             'substitute': True}
            P_.R['notes'].append('dev substitute model for C3 (timing / memory only)')
        else:
            raise FileNotFoundError(f'C3 checkpoint {ck} absent (decision run): the C3 cells are not measured')
    # ---- geometry prep (cold)
    ms_be, be = P_.t(lambda: L132.LR3Backend({'res': RES_LR3}))
    ms_gs, gs = P_.t(lambda: be.geostate(DEV))
    ms_ch, chart = P_.t(lambda: be.chart(basis))
    P_.comp('geometry_prep', backend_init_cold_ms=ms_be, backend_init_internal=be.T, geostate_cold_ms=ms_gs, chart_cold_ms=ms_ch,
            chart_note='SCALAR chart: trivial (all masses 1)' if arm == 'c2' else 'exact chart masses (core132.fan_cells + exact_chart_masses, '
                                                                                  'active-node rule) incl. piece fans')
    P_.mem('after geometry prep')
    # ---- relation (cold build incl. state rays; warm rebuild: rays cached in the backend, hats recomputed)
    ms_rel, rel = P_.t(lambda: be.relation(basis, dev=DEV))
    rel_stats = dict(rel.stats)
    del rel
    warm_rel = P_.rep(lambda i: be.relation(basis, dev=DEV), 0, max(1, n_r // 2))
    rel = be.relation(basis, dev=DEV)
    P_.comp('relation_build', cold_ms=ms_rel, warm_rebuild_ms=summ(warm_rel), stats={k: rel_stats.get(k) for k in
            ('rays', 'state_rays_s', 'hats_s', 'seconds', 'hit_frac', 'mismatch_count', 'memory')},
            relation_tensor_mib=mib(nbytes(rel.hit, rel.dbin, rel.rw, rel.domain, rel.hr, rel.hs, rel.ga)),
            note='cold = state rays (statements of pt114a.Ctx.state_rays, frozen geometry) + functional records; warm = records only '
                 '(the backend caches the ray records); selective update: NOT MEASURED (backend has none)')
    P_.check(f'{arm}_relation_hit_equals_stored_npz', rel_stats.get('hit_bitwise_equal') is True and rel_stats.get('mismatch_count') == 0)
    if arm == 'c3' and REL_LR3.exists():
        P_.prov('relation132_lr3', REL_LR3)
        try:
            bd = TR.load_relation(REL_LR3, dev='cpu')
            rr = bd.rel
            eq = {}
            for k in ('hit', 'dbin', 'hr', 'hs', 'ga'):
                x, y = getattr(rr, k), getattr(rel, k).cpu()
                eq[k] = bool(torch.equal(x.reshape(-1).to(y.dtype), y.reshape(-1)))
            src = json.loads(SOURCES132.read_text(encoding='utf-8'))['relation_lr3']
            P_.check('c3_relation_equals_frozen_relation132_lr3', all(eq.values()) and bd.digest == src['digest'], per_field=eq,
                     digest=bd.digest, frozen_digest=src['digest'],
                     note='in-process relation build equals the frozen training relation (sources132.json relation_lr3)')
            del bd, rr
        except Exception as e:                                             # noqa: BLE001
            P_.check('c3_relation_equals_frozen_relation132_lr3', False, error=repr(e))
    P_.mem('after relation')
    # ---- source
    ms_src0, (s, sigma) = P_.t(lambda: be.source(L, basis))
    src_ms = P_.rep(lambda i: be.source(L, basis), 0, max(1, n_r // 2))
    ms_up, sig_t = P_.t(lambda: torch.as_tensor(sigma, device=DEV)[None])
    P_.comp('source', cold_ms=ms_src0, warm_ms=summ(src_ms), sigma_bytes=int(sigma.nbytes), s_bytes=int(s.nbytes),
            note='native s (pt114a statements) ' + ('only (S = 1: sigma = s)' if arm == 'c2' else '+ functional sigma (256-point hat-weighted '
                                                                                                    'quadrature, rescaled to s)'))
    # ---- model
    if arm == 'c2':
        native = be.load_native_model(C1_CKPT)
        model = C.ECROH2(C.SCALAR, native=native).to(DEV).eval()
        P_.R['model'] = {'source': 'C1 checkpoint (VDEN_F_10202) in ECROH2(SCALAR)', 'substitute': False}
    else:
        torch.manual_seed(13201)
        model, flags = TR.load_model_for_eval(state, 'h2')
        P_.R['model']['flags'] = flags
        TR.set_rows(model, torch.as_tensor(be.npz['rows']))
        model = model.to(DEV).eval()
        del state
    P_.R['model']['param_sha256'] = C.sha256_state_dict(model.state_dict())
    mass = torch.as_tensor(chart.mass, device=DEV, dtype=torch.float32)
    with torch.no_grad():
        gen_ms = P_.rep(lambda i: model.factors(gs), n_w, n_r)
        f = model.factors(gs)
        resp_ms = P_.rep(lambda i: C.node_activations(f, sig_t), n_w, n_r)
        u = C.node_activations(f, sig_t)
        fl_ms = P_.rep(lambda i: C.flight(f, rel, u, basis), n_w, n_r)
        e = C.flight(f, rel, u, basis)
        y_single = C.node_activations(f, e)
        del e
        um = torch.einsum('ns,lnscr->lncr', mass, u)
        tl_ms = P_.rep(lambda i: C.tail(f, gs, torch.einsum('ns,lnscr->lncr', mass, u)), n_w, n_r)
        y_tail = C.tail(f, gs, um)
        ap_ms = P_.rep(lambda i: C.apply_h2(f, gs, rel, sig_t, mass, basis), n_w, n_r)
        bm_ms = P_.rep(lambda i: C.bin_mean_tables(f, y_single, y_tail, mass), n_w, n_r)
        Bs, Bt = C.bin_mean_tables(f, y_single, y_tail, mass)
        Bs, Bt = Bs[0].contiguous(), Bt[0].contiguous()
        if arm == 'c3':
            bs_ms = P_.rep(lambda i: L132.outgoing_coeffs_blocked(f, y_single), n_w, max(1, n_r // 2))
            b_single = L132.outgoing_coeffs_blocked(f, y_single)[0].contiguous()
    fbytes = {k: nbytes(v) for k, v in f.items()}
    P_.comp('generator', warm_ms=summ(gen_ms), factor_bytes=fbytes, note='ECROH2.factors (model86 trunk' + (' + phi head)' if arm == 'c3' else ')'))
    P_.comp('flight', warm_ms=summ(fl_ms), response_node_activations_ms=summ(resp_ms), apply_h2_total_ms=summ(ap_ms),
            note='core132.flight (one learned flight of the once-scattered sender over the native relation) + receiver response')
    P_.comp('tail', warm_ms=summ(tl_ms), note='core132.tail (native Q/P broadcast)')
    st = {'u': nbytes(u), 'y_single': nbytes(y_single), 'y_tail': nbytes(y_tail), 'Bs': nbytes(Bs), 'Bt': nbytes(Bt)}
    if arm == 'c2':
        B = (Bs + Bt).contiguous()
        st['B_frame_table'] = nbytes(B)
        with torch.no_grad():
            B86 = native.apply(native.factors(gs), gs, torch.as_tensor(s, device=DEV)[None])[0]
        rl = float((B - B86).abs().sum() / B86.abs().sum())
        del B86
        P_.check('c2_table_vs_model86_apply_rel_l1', rl <= 1e-6, rel_l1=rl,
                 note='in-process sanity (same weights, model86 apply vs core132 integrated scalar path); B1 evidence is Stage B')
        P_.comp('functional_state_storage', bytes=st, resident_state_mib=mib(sum(st.values()) + sum(fbytes.values())), bin_mean_tables_ms=summ(bm_ms),
                representation='scalar (S = A = 1): table B [N, 64, 3]')
        tabs = {'B': B}
    else:
        st['b_single'] = nbytes(b_single)
        P_.comp('functional_state_storage', bytes=st, resident_state_mib=mib(sum(st.values()) + sum(fbytes.values())), bin_mean_tables_ms=summ(bm_ms),
                b_single_build_ms=summ(bs_ms), representation=f'functional b_single [N, S, 64, A, 3] {list(b_single.shape)} + broadcast tail [N, 64, 3]')
        P_.check('c3_b_single_finite', bool(torch.isfinite(b_single).all()))
        tabs = {'b_single': b_single, 'tail': Bt, 'chart': chart}
    P_.mem('after state')
    # ---- frame (V17 operation for C2; the same operation for C3)
    ms = P_.block(f'{arm.upper()}_frame', lambda i: be.frame(L, tabs, cam=None, spp=1, seed=SEED_FRAME + i), cfg['n_warm'], cfg['n_meas'],
                  cfg['block'])
    parts = [be.frame(L, tabs, cam=None, spp=1, seed=SEED_FRAME + i)['timing'] for i in range(min(cfg['n_meas'], 24))]
    rec = be.frame(L, tabs, cam=None, spp=1, seed=SEED_FRAME)
    fin = all(np.isfinite(v).all() for v in rec['components'].values()) and float(np.abs(rec['frame_xri']).sum()) > 0
    P_.check(f'{arm}_frame_finite_nonzero', fin, component_sums={k: float(v.sum()) for k, v in rec['components'].items()})
    ifc = X.iface_frame_check(rec)
    P_.check(f'{arm}_iface_frame_check', ifc['ok'], **{k: v for k, v in ifc.items() if k not in ('derived_mapping', 'ok')})
    P_.R['v17_frame' if arm == 'c2' else 'frame'] = {
        'ms': ms, 'summary': summ(ms), 'seeds': [SEED_FRAME, SEED_FRAME + cfg['n_meas'] - 1],
        'operation': f"lr3_132.LR3Backend.frame(SceneLights(64), {sorted(k for k in tabs if k != 'chart')}, cam=None, spp=1, seed) "
                     '(frozen launch program, scene sensor, one launch, IFACE132 record incl. host copies)'}
    drl = [p['drjit_launch_s'] * 1e3 for p in parts]
    rdl = [p['torch_readout_s'] * 1e3 for p in parts]
    wl = [p['wall_s'] * 1e3 for p in parts]
    rest = [w - d_ - r_ for w, d_, r_ in zip(wl, drl, rdl)]
    P_.comp('camera_readout', frame_ms=summ(ms), drjit_launch_ms=summ(drl), torch_highreadout_ms=summ(rdl),
            note='drjit_launch = camera rays + EMIT + E1 / E2 NEE + readout-input recording (+ native HIGH gather for table B); torch '
                 'readout = HIGH_single / HIGH_tail at x2 (functional / split tables); from frame()["timing"] of '
                 f'{len(parts)} extra frames')
    hand = P_.rep(lambda i: E.t2d(Bs.float().contiguous().reshape(-1)), n_w, n_r)
    rel_cpu = rel.to('cpu')
    rel_up = P_.rep(lambda i: rel_cpu.to(DEV), 0, max(1, n_r // 2))
    del rel_cpu
    P_.comp('cpu_gpu_transfers', frame_host_copy_and_record_ms=summ(rest), table_to_drjit_ms=summ(hand), sigma_host_to_device_ms=ms_up,
            relation_host_to_device_ms=summ(rel_up),
            note='frame_host_copy_and_record = frame wall - Dr.Jit launch - torch readout (stack, .cpu().numpy() of every component, '
                 'frame_xri, provenance)')
    P_.na('optical_composition', 'LR3 has no optical domain (glass removed)')
    # ---- denoiser through xri_132
    rB = H['LR3Renderer132'](be, RES_LR3)
    if arm == 'c2':
        rB.set_scalar_h2_from_checkpoint(C1_CKPT)
        pl = H['ReconPipeline132'](rB, store=XR.CheckpointStore())
        lab = 'C2 integrated native mode (verified native binding)'
    else:
        rB.set_functional_h2(b_single, Bt, chart, Bs, Bt, P_.R['model']['param_sha256'], 'stageG132 C3 functional state')
        pl = H['ReconPipeline132'](rB, store=XR.CheckpointStore(), cross_binding=True)
        lab = 'C3 integrated H2 (cross_binding: checkpoint transferability)'
    cam = scene_camera_record(be.scene, mi)
    P_.R['camera_record'] = cam
    W, Hh = RES_LR3
    d = denoiser_measure(P_, pl, lambda c, xn: rB.guides(c, xn), lambda c, sp, sd: rB.frame(c, sp, sd),
                         lambda c, sp, sd: _split_low_high(rB.frame(c, sp, sd)), cam, 1, lambda i: XR.main_launch_state(SEED_DEN + i), Hh, W,
                         xn_of=PP.XN, n_warm=cfg['den_warm'], n_rep=cfg['den_rep'], label=lab)
    P_.R['denoiser'] = d
    P_.R['denoiser_binding'] = rB.transport_binding()
    denoiser_components(P_, d, 'LR3Renderer132 guides (native lane statements, eager)' + ("; R1' functional" if arm == 'c3' else ''))
    m = P_.mem('end')
    P_.comp('memory_peak', torch_max_allocated_mib=m['torch_max_allocated_mib'], torch_max_reserved_mib=m['torch_max_reserved_mib'],
            drjit_watermark_mib=m.get('drjit_watermark_mib'), smi_used_delta_since_start_mib=m.get('smi_used_delta_since_start_mib'))
    torch.cuda.empty_cache()
    m2 = P_.mem('persistent (after release + empty_cache)')
    P_.comp('memory_persistent', torch_allocated_mib=m2['torch_allocated_mib'], smi_used_delta_since_start_mib=m2.get('smi_used_delta_since_start_mib'),
            resident_state_mib=P_.R['components']['functional_state_storage']['resident_state_mib'],
            relation_tensor_mib=P_.R['components']['relation_build']['relation_tensor_mib'],
            note='live tensors after the denoiser release (relation, factors, states, tables, renderer transport); smi delta valid only '
                 'on an exclusive GPU')
    return P_


# ====================================================================================================================== part D3 (legacy)
def part_d3(a, cfg):
    P_ = Part('d3', a, cfg)
    os.environ.setdefault('D01_LOOP_RECORD', '0')
    sys.path.insert(0, str(HERE))
    import optical_132 as O132                       # imports d01_132 (D01_LOOP_RECORD=0, tracer_d01), core132, train132
    D, CORE, TR = O132.D, O132.CORE, O132.TR132
    import d01_guides132 as DG
    import xri_132 as X                              # bundle format / frame check only (stdlib + numpy section)
    import torch
    dr = O132.dr

    def dmem():
        u, p = D.drjit_device_mem()
        return {'drjit_used_mib': u, 'drjit_peak_mib': p}
    P_.bind(torch, dr, dmem)
    DEV = O132.DEV
    P_.R['versions'] = {'stack': D.stack_info(), 'torch': torch.__version__}
    n_r = cfg['d3_comp_rep']
    res, spp, chunk = cfg['d3_res'], cfg['d3_spp'], cfg['d3_chunk']
    basis = TR.ARM_BASIS['h2']
    ck = Path(a.d3_ckpt) if a.d3_ckpt else D3_CKPT
    if ck.exists():
        P_.prov('D3_checkpoint', ck)
        state = torch.load(ck, map_location='cpu')
        if isinstance(state, dict) and 'model' in state and not any(k.startswith('native.') for k in state):
            state = state['model']
        model, flags = TR.load_model_for_eval(state, 'h2')
        P_.R['model'] = {'source': str(ck), 'flags': flags, 'substitute': False}
    elif a.dev:
        torch.manual_seed(13211)
        model = TR.build_model('h2')
        P_.R['model'] = {'source': f'DEV SUBSTITUTE: {ck} absent; random-init ECROH2(3x3x3x3) (torch seed 13211)', 'substitute': True}
        P_.R['notes'].append('dev substitute model for D3 (timing / memory only)')
    else:
        raise FileNotFoundError(f'D3 checkpoint {ck} absent (decision run): the D3 cells are not measured')
    torch.cuda.reset_peak_memory_stats()
    cfg_sph = D.fixture_config('SPH')                    # default placement, the FIX light
    lights = cfg_sph['lights'][:1]                       # the first light of the fixture configuration only (one light per frame)
    cfg_sph = dict(cfg_sph, lights=lights)
    P_.R['configuration'] = {'fixture': 'SPH default placement', 'lights': lights, 'camera': 'V0', 'res': res, 'spp_per_batch': spp,
                             'batches_per_frame': cfg['d3_batches'], 'arm': 'D3', 'n_atoms': cfg['d3_atoms'], 'chunk': chunk}
    ms_be, be = P_.t(lambda: D.D01Backend(cfg_sph, cam='V0', res=res))
    ms_ch, chart = P_.t(lambda: be.chart(basis))
    ms_gs, gs = P_.t(lambda: be.geostate(DEV))
    P_.comp('geometry_prep', backend_init_cold_ms=ms_be, chart_cold_ms=ms_ch, geostate_cold_ms=ms_gs,
            note='D01Backend (Ctx132: scene dict, tracer layout), analytic rectangle chart, geostate (includes the scalar relation build)')
    ms_rel, rel = P_.t(lambda: be.relation(basis, DEV))

    def rebuild(i):
        be._rel_cache.clear()
        return be.relation(basis, DEV)
    reb = P_.rep(rebuild, 0, n_r)
    rel = be.relation(basis, DEV)
    P_.comp('relation_build', cold_ms=ms_rel, rebuild_ms=summ(reb), stats=getattr(rel, 'stats', None),
            relation_tensor_mib=mib(nbytes(rel.hit, rel.dbin, rel.rw, rel.domain, rel.hr, rel.hs, rel.ga)),
            note='trace_relation (Dr.Jit rays, domain-flagged: plan 7.3) + functional records + Relation.to(dev); rebuild = cache dropped, '
                 'rays re-traced (a geometry / domain move rebuilds); selective update: NOT MEASURED')
    ms_s0, (s, sigma) = P_.t(lambda: be.source(lights, basis))
    src = P_.rep(lambda i: be.source(lights, basis), 0, n_r)
    P_.comp('source', cold_ms=ms_s0, warm_ms=summ(src), sigma_bytes=int(np.asarray(sigma).nbytes),
            note='native s (tracer rule) + functional sigma (256-point stratified hat quadrature, rescaled)')
    ms_h2, h2 = P_.t(lambda: O132.H2State(be, model, basis))
    P_.R['model']['param_sha256'] = h2.ckpt
    sig_t = h2.sigma
    with torch.no_grad():
        gen = P_.rep(lambda i: h2.model.factors(h2.gs), 1, n_r)
        resp = P_.rep(lambda i: CORE.node_activations(h2.f, sig_t), 1, n_r)
        fl = P_.rep(lambda i: CORE.flight(h2.f, h2.rel, h2.u, basis), 1, n_r)
        um = torch.einsum('ns,lnscr->lncr', h2.mass, h2.u)
        tl = P_.rep(lambda i: CORE.tail(h2.f, h2.gs, um), 1, n_r)
        ap = P_.rep(lambda i: CORE.apply_h2(h2.f, h2.gs, h2.rel, sig_t, h2.mass, basis), 1, n_r)
    fbytes = {k: nbytes(v) for k, v in h2.f.items()}
    P_.comp('generator', warm_ms=summ(gen), factor_bytes=fbytes, h2_state_construct_ms=ms_h2,
            note='ECROH2.factors (form factors from per-ray weights, trunk, phi); H2State construct = rows + chart / relation (cached) + '
                 'factors + source + apply')
    P_.comp('flight', warm_ms=summ(fl), response_node_activations_ms=summ(resp), apply_h2_total_ms=summ(ap))
    P_.comp('tail', warm_ms=summ(tl))
    P_.mem('after H2 state')
    # ---- optical composition + witness states (one configuration)
    tm = O132.Timer()
    ms_pl, pl = P_.t(lambda: O132.Pipeline(be, O132.ARMS['D3'], h2=h2, n_atoms=cfg['d3_atoms'], timer=tm))
    build_rows = json.loads(json.dumps(tm.rows, default=jd))
    P_.comp('optical_composition', pipeline_build_ms=ms_pl, timer_rows=build_rows,
            note='K_load (frozen LearnK), witnessA_query_build (H2Query), optics_compose (FIX / BOUNCE / BOUNCEM / PASS2 compositions), '
                 'witnessB_response (deposit -> H2 response; witness D flight); optical_132.Timer rows (seconds, torch / Dr.Jit peaks)')
    dep_bytes = {f'{k[0]}:{k[1]}': nbytes(v) for k, v in pl.dep_lat.items()}
    sink_bytes = {k: nbytes(getattr(v.sink, 'maps', None), getattr(v.sink, 'e', None)) for k, v in pl.optics.items()}
    st = {'u': nbytes(h2.u), 'y_single': nbytes(h2.y_single), 'y_tail': nbytes(h2.y_tail), 'deposit_latents': sum(dep_bytes.values()),
          'optical_sinks': sum(sink_bytes.values())}
    P_.comp('functional_state_storage', bytes=st, deposit_latent_bytes=dep_bytes, optical_sink_bytes=sink_bytes,
            resident_state_mib=mib(sum(st.values()) + sum(fbytes.values())),
            representation='latent H2 states (u, y_single, y_tail) + witness-B / D deposit latents + optical family maps / deposits')
    P_.mem('after pipeline build')
    # ---- frames: one Stage D batch = render(spp, seed, chunk); complete frame = d3_batches batches
    tmr = O132.Timer()
    pl.timer = tmr
    for i in range(cfg['d3_warm']):
        P_.t(lambda i=i: pl.render(spp, SEED_D3 + 900 + i, chunk=chunk))
    tmr.rows.clear()
    recs = []

    def batch(i):
        r = pl.render(spp, SEED_D3 + i, chunk=chunk)
        if i == 0:
            recs.append(r)
        return None
    ms = P_.block('D3_batch', batch, 0, cfg['d3_batches'], cfg['d3_batches'])
    rows = json.loads(json.dumps(tmr.rows, default=jd))
    cam_s = sum(rows.get(k, {}).get('seconds', 0.0) for k in ('camera_walk', 'cam_excursion', 'cam_continuation'))
    rec = recs[0]
    fin = all(np.isfinite(v).all() for v in rec['components'].values()) and float(np.abs(rec['frame_xri']).sum()) > 0
    P_.check('d3_frame_finite_nonzero', fin, n_tags=len(rec['components']))
    ifc = X.iface_frame_check(rec)
    P_.check('d3_iface_frame_check', ifc['ok'], **{k: v for k, v in ifc.items() if k not in ('derived_mapping', 'ok')})
    rec_ms = (float(np.sum(ms)) - 1e3 * cam_s) / max(len(ms), 1)
    P_.R['frame'] = {'batch_ms': ms, 'batch_summary': summ(ms), 'complete_frame_ms_sum_of_batches': float(np.sum(ms)),
                     'complete_frame_batches': len(ms), 'timer_rows_over_batches': rows,
                     'operation': f'optical_132.Pipeline(D3).render({spp}, seed, chunk={chunk}) at {res} x {res} (one Stage D batch)'}
    P_.comp('camera_readout', batch_ms=summ(ms), timer_rows=rows, record_and_host_copy_ms_per_batch=rec_ms,
            note='camera_walk (Dr.Jit vertex walk, NEE, HIGH_single / HIGH_tail / OPT1L / HIGH_dep readouts at x1 / x2), cam_excursion '
                 '(smooth chain through the domain), cam_continuation; record = batch wall - timer rows (host copies, frame_xri, provenance)')
    # ---- denoiser hand-off (guides + bundle) for the new-stack d3recon part
    ms_g, (lanes, keys) = P_.t(lambda: DG.guide_lanes_d01(be.ctx, res))
    g_rep = P_.rep(lambda i: DG.guide_lanes_d01(be.ctx, res), 1, n_r)
    bdir = Path(a.out) / 'parts' / 'd3_bundle'
    bdir.mkdir(parents=True, exist_ok=True)
    stem = bdir / f'd3_SPH_V0_{time.strftime("%Y%m%d_%H%M%S")}'
    ms_w, pj = P_.t(lambda: DG.write_d01_bundle(stem, be, rec, lanes, keys, spp, SEED_D3, 'stageG132 D3 integrated frame (resources)',
                                                extra={'transport': f'ECROH2:{h2.ckpt[:16]} + LearnK (frozen)', 'h2_state': f'D3:{h2.ckpt[:16]}'}))
    P_.R['bundle'] = {'json': str(pj), 'write_ms': ms_w, 'guide_lanes_cold_ms': ms_g, 'guide_lanes_warm_ms': summ(g_rep),
                      'npz_bytes': Path(str(pj)).with_suffix('.npz').stat().st_size}
    write_json(Path(a.out) / 'parts' / 'd3_bundle_pointer.json', {'bundle': str(pj), 'spp': spp, 'seed': SEED_D3, 'res': res})
    P_.comp('cpu_gpu_transfers', guide_lanes_to_host='inside guide_lanes_d01 (np.asarray of every lane)', bundle_write_ms=ms_w,
            record_host_copy_ms_per_batch=rec_ms,
            relation_note='D01Backend builds the relation records on the CPU and moves them with Relation.to(dev) (inside relation_build)')
    P_.R['denoiser_legacy_side'] = {'guide_acquisition_ms': summ(g_rep), 'bundle_write_ms': ms_w,
                                    'note': 'legacy-side guide acquisition (4 x 4 lattice lanes incl. edir) and the hashed bundle hand-off; '
                                            'network / complete frame / activation / invalidation in the new-stack d3recon part'}
    m = P_.mem('end')
    P_.comp('memory_peak', torch_max_allocated_mib=m['torch_max_allocated_mib'], torch_max_reserved_mib=m['torch_max_reserved_mib'],
            drjit_peak_mib=m.get('drjit_peak_mib'), smi_used_delta_since_start_mib=m.get('smi_used_delta_since_start_mib'),
            optical_timer_peaks={k: {kk: v.get(kk) for kk in ('torch_peak_mib', 'drjit_peak_mib', 'drjit_peak_scope')} for k, v in build_rows.items()})
    P_.comp('memory_persistent', torch_allocated_mib=m['torch_allocated_mib'], drjit_used_mib=m.get('drjit_used_mib'),
            resident_state_mib=P_.R['components']['functional_state_storage']['resident_state_mib'],
            relation_tensor_mib=P_.R['components']['relation_build']['relation_tensor_mib'],
            smi_used_delta_since_start_mib=m.get('smi_used_delta_since_start_mib'))
    return P_                                       # denoiser cells: filled by the merge from d3recon (cross-process)


# ====================================================================================================================== part D3 recon (new)
def part_d3recon(a, cfg):
    P_ = Part('d3recon', a, cfg)
    os.environ.setdefault('RESTGI_RECON_STORE', STORE_DEFAULT)
    L132 = _new_stack_lr3()
    import torch
    P_.bind(torch, L132.dr, _new_drjit_mem(L132.dr))
    import xri_132 as X
    H = X._init_heavy()
    XR, PP = H['_mods']['XR'], H['_mods']['PP']
    ptr = json.loads((Path(a.out) / 'parts' / 'd3_bundle_pointer.json').read_text(encoding='utf-8'))
    pj = Path(ptr['bundle'])
    P_.prov('d3_bundle_json', pj)
    P_.prov('d3_bundle_npz', pj.with_suffix('.npz'))
    ms_read, b = P_.t(lambda: X.read_bundle(pj))
    rd = P_.rep(lambda i: X.read_bundle(pj), 0, cfg['comp_rep'])
    r = H['BundleRenderer132'](b, ckpt_scene='lr3')
    P_.check('d3recon_bundle_iface_ok', bool(r.iface['ok']))
    pl = H['ReconPipeline132'](r, store=XR.CheckpointStore(), cross_binding=True)
    cam = r.cam
    sd = int(r.meta['sd'])
    spp = int(r.meta['spp'])
    W, Hh = r.res
    d = denoiser_measure(P_, pl, lambda c, xn: r.guides(c, xn), lambda c, sp, s_: r.frame(c, sp, s_),
                         lambda c, sp, s_: _split_low_high(r.frame(c, sp, s_)), cam, spp, lambda i: sd, Hh, W,
                         modes=('U', 'G'), xn_of=PP.XN, n_warm=cfg['den_warm'], n_rep=cfg['den_rep'],
                         label="D3 bundle (out-of-scene diagnostic, cross_binding; T unsupported: no R1' lanes)", fixed_sd=True)
    P_.R['denoiser'] = d
    P_.R['bundle_read_ms'] = {'first_ms': ms_read, 'warm': summ(rd)}
    P_.R['binding'] = r.transport_binding()
    P_.R['memory'] = P_.mem('end')
    return P_


# ====================================================================================================================== merge
def _load_part(out, name):
    p = Path(out) / 'parts' / f'{name}.json'
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def _training_cost():
    out = {}
    if not TRAIN.exists():
        return {'note': f'{TRAIN} absent'}
    for d in sorted(TRAIN.iterdir()):
        tj = d / 'training.json'
        if not tj.is_file():
            continue
        try:
            t = json.loads(tj.read_text(encoding='utf-8'))
            steps = t.get('last_step')
            out[d.name] = {'status': t.get('status'), 'last_step': steps, 'train_s': t.get('train_s'),
                           's_per_step': (t['train_s'] / steps) if t.get('train_s') and steps else None, 'peak_mib': t.get('peak_mib'),
                           'resumed': t.get('resumed'), 'training_json_sha256': sha256_file(tj)}
        except Exception as e:                                             # noqa: BLE001
            out[d.name] = {'error': repr(e)}
    out['note'] = ('read-only from each run\'s training.json (train_s = wall time of the last train() call; resumed runs report what '
                   'train132 recorded). Protocol C3s note: the scalar control (S = A = 1) pays the pointwise deviation term although it '
                   'is identically zero for S = A = 1. LR3 scalar and D01 runs shared the GPU in the chain group (contended); LR3 h2 runs '
                   'ran alone: per-step times across these groups are not comparable.')
    return out


def merge(a):
    out = Path(a.out)
    proto = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    targets = proto['stages']['G']['targets_not_gates_ms']
    R = {'module': MODULE, 'script': 'experiments/ecro_int132/stageG132.py', 'protocol': proto['protocol'], 'protocol_status': proto['status'],
         'protocol_sha256_lf': sha256_file(PROTOCOL, lf=True), 'stage': 'G',
         'rules': {'G': proto['stages']['G'], 'V17': proto['verdicts']['V17'], 'V14e': proto['verdicts']['V14e']},
         'git_head': git_head(), 'code': code_provenance(), 'merged': time.strftime('%Y-%m-%d %H:%M:%S'), 'interpretations': INTERPRETATIONS,
         'components_list': COMPONENTS, 'parts': {}, 'checks': {}}
    R['checks']['targets_from_protocol'] = {'pass': list(targets) == list(TARGETS_MS), 'targets': targets}
    parts = {n: _load_part(out, n) for n in PARTS}
    for n, p in parts.items():
        R['parts'][n] = None if p is None else {k: p.get(k) for k in ('dev', 'started', 'finished', 'seconds', 'checks', 'checks_pass',
                                                                       'exclusive_all_blocks', 'components_status', 'model',
                                                                       'provenance_files', 'git_head', 'notes', 'error', 'versions')}
    R['dev_any_part'] = any(bool(p and p.get('dev')) for p in parts.values())
    # ---- per-frame-type component table
    table = {}
    for ft, pn in (('C1', 'c1'), ('C2', 'c2'), ('C3', 'c3'), ('D3', 'd3')):
        p = parts[pn]
        if p is None or p.get('error'):
            why = f'part {pn} ' + ('absent' if p is None else 'failed: ' + str(p.get('error'))[:300])
            table[ft] = {k: {'status': 'not_measured', 'reason': why} for k in COMPONENTS}
            continue
        table[ft] = {k: p['components'].get(k, {'status': 'missing'}) for k in COMPONENTS}
    pr, pd3 = parts['d3recon'], parts['d3']
    if pd3 is not None and not pd3.get('error'):
        if pr is not None and not pr.get('error'):
            d = pr['denoiser']
            md = d['modes']
            leg = pd3.get('denoiser_legacy_side', {})
            table['D3']['denoiser_guide_acquisition'] = {'status': 'measured', 'legacy_guide_lanes_ms': leg.get('guide_acquisition_ms'),
                                                         'bundle_write_ms': leg.get('bundle_write_ms'), 'bundle_read_ms': pr.get('bundle_read_ms'),
                                                         'xri_guide_post_ms': d['guide_acquisition_ms'],
                                                         'note': 'legacy lattice lanes + hashed bundle hand-off + new-stack guide_post'}
            table['D3']['denoiser_descriptor'] = {'status': 'measured', 'per_mode': {m: {'descriptor_ms_median_difference': v['descriptor_ms_median_difference'],
                                                                                        'fields': v['descriptor_fields']} for m, v in md.items()},
                                                  'note': "edir lanes are computed on the legacy side (inside the guide lanes); T unsupported (no R1' lanes)"}
            table['D3']['denoiser_network'] = {'status': 'measured', 'per_mode': {m: v['network_ms'] for m, v in md.items()}}
            table['D3']['denoiser_complete_frame'] = {'status': 'measured', 'per_mode': {m: {'cache_hit_ms': v['complete_frame_ms'],
                                                                                            'cache_invalidated_ms': v['invalidated_frame_ms']}
                                                                                        for m, v in md.items()},
                                                      'note': 'stored bundle frame + reconstruction; the D3 integrated batch cost is camera_readout'}
            table['D3']['denoiser_activation'] = {'status': 'measured', 'per_mode': {m: v['activation_ms'] for m, v in md.items()},
                                                  'reactivation_after_release': d['reactivation_after_release_ms']}
            table['D3']['denoiser_invalidation'] = {'status': 'measured', 'release_ms': d['release_ms'],
                                                    'cache_invalidated_frame_ms': {m: v['invalidated_frame_ms'] for m, v in md.items()}}
        else:
            for k in COMPONENTS:
                if k.startswith('denoiser_'):
                    table['D3'][k] = {'status': 'not_measured', 'reason': 'part d3recon absent or failed'}
    R['components'] = table
    status = {ft: {k: v.get('status', 'missing') for k, v in comp.items()} for ft, comp in table.items()}
    R['components_status'] = status
    incomplete = sorted(f'{ft}.{k}' for ft, cs in status.items() for k, s in cs.items() if s not in ('measured', 'not_applicable'))
    na = sorted(f'{ft}.{k}: {table[ft][k].get("reason")}' for ft, cs in status.items() for k, s in cs.items() if s == 'not_applicable')
    R['itemisation'] = {'all_components_measured_or_structurally_na': not incomplete, 'incomplete_cells': incomplete, 'not_applicable_cells': na}
    # ---- V17
    v17 = {'definition': INTERPRETATIONS[0], 'threshold': 1.25, 'rule': proto['verdicts']['V17']}
    c1, c2, c3 = parts['c1'], parts['c2'], parts['c3']
    ok_frames = (c1 is not None and not c1.get('error') and 'v17_frame' in c1) and (c2 is not None and not c2.get('error') and 'v17_frame' in c2)
    if ok_frames:
        a1, a2 = c1['v17_frame']['ms'], c2['v17_frame']['ms']
        br = boot_ratio(a2, a1)
        v17.update(C1_frame_ms=summ(a1), C2_frame_ms=summ(a2), ratio_C2_over_C1=br, ratio_le_1p25=bool(br['ratio'] <= 1.25),
                   exclusive_gpu_valid=bool(c1.get('exclusive_all_blocks') and c2.get('exclusive_all_blocks')),
                   same_seeds=c1['v17_frame']['seeds'] == c2['v17_frame']['seeds'], operations={'C1': c1['v17_frame']['operation'],
                                                                                                 'C2': c2['v17_frame']['operation']})
        if c3 is not None and not c3.get('error') and 'frame' in c3:
            v17['C3_frame_ms_reported'] = summ(c3['frame']['ms'])
            v17['ratio_C3_over_C1_reported'] = boot_ratio(c3['frame']['ms'], a1)
        v17['all_components_measured'] = not incomplete
        if not incomplete:
            v17['label_literal'] = 'SUPPORTED' if v17['ratio_le_1p25'] else 'CONDITIONALLY_SUPPORTED'
        else:
            v17['label_literal'] = 'INCONCLUSIVE'
            v17['label_note'] = 'frame cost measured but the itemisation is incomplete: no literal V17 label applies (interpretation 3)'
        if not v17['exclusive_gpu_valid']:
            v17['validity_note'] = 'at least one timing block was not exclusive (WL118A rule): the frame-cost figures are contended'
        if R['dev_any_part']:
            v17['dev_note'] = 'DEV run (reduced repeats): not a decision measurement'
    else:
        v17.update(label_literal='NOT_TESTED', reason='C1 or C2 frame cost not measured', all_components_measured=not incomplete)
    R['v17'] = v17
    # ---- V14e overhead part (xri_132 --raw-overhead JSON)
    rawp = Path(a.raw_json) if a.raw_json else out / 'xri_132_rawqc_lr3.json'
    v14e = {'source': str(rawp), 'rule': proto['verdicts']['V14e'],
            'clause': 'RAW public-pipeline overhead B / I 95 % CI within [0.95, 1.05] under the WL118A validity rule'}
    if rawp.exists():
        rj = json.loads(rawp.read_text(encoding='utf-8'))
        bi = rj['ratios']['B/I']
        v14e.update(measured=True, sha256=sha256_file(rawp), B_over_I=bi, valid=bool(rj.get('valid')), validity=rj.get('validity'),
                    n_warm=rj.get('n_warm'), n_meas=rj.get('n_meas'), median_ms=rj.get('median_ms'),
                    other_ratios={k: v for k, v in rj['ratios'].items() if k != 'B/I'}, decision_B_over_A0_1p05=rj.get('decision_B_over_A0_1p05'),
                    note_in_file=rj.get('note'), full_design=bool(rj.get('n_warm') == 12 and rj.get('n_meas') == 120))
        v14e['ci_within_0p95_1p05'] = bool(bi['ci95'][0] >= 0.95 and bi['ci95'][1] <= 1.05)
        v14e['overhead_measurement_valid'] = bool(v14e['valid'] and v14e['full_design'])
        v14e['overhead_clause_pass'] = bool(v14e['overhead_measurement_valid'] and v14e['ci_within_0p95_1p05'])
        if 'I/A0' in rj['ratios']:
            v14e['same_process_I_over_A0_reported'] = rj['ratios']['I/A0']
    else:
        v14e.update(measured=False, overhead_measurement_valid=False, overhead_clause_pass=False,
                    note='raw-overhead JSON absent: the overhead measurement is not available (V14e: invalid / not measured)')
    R['v14e_overhead'] = v14e
    # ---- targets (reported, not gates)
    tg = {}
    for ft, p, key in (('C1', c1, 'v17_frame'), ('C2', c2, 'v17_frame'), ('C3', c3, 'frame')):
        if p is None or p.get('error') or key not in p:
            continue
        med = float(np.median(p[key]['ms']))
        row = {'RAW_frame_median_ms': med, **{f'RAW_le_{t}ms': med <= t for t in targets}}
        for m, v in p.get('denoiser', {}).get('modes', {}).items():
            dm = v['complete_frame_ms']['median']
            row[f'{m}_complete_frame_median_ms'] = dm
            for t in targets:
                row[f'{m}_le_{t}ms'] = dm <= t
        tg[ft] = row
    if pd3 is not None and not pd3.get('error') and 'frame' in pd3:
        cf = pd3['frame']['complete_frame_ms_sum_of_batches']
        tg['D3'] = {'batch_median_ms': pd3['frame']['batch_summary']['median'], 'complete_frame_ms': cf,
                    **{f'complete_frame_le_{t}ms': cf <= t for t in targets}}
    R['targets_not_gates'] = {'targets_ms': targets, 'per_frame_type': tg, 'note': 'reported, not gates (protocol stages.G)'}
    R['training_cost'] = _training_cost()
    R['lifecycle'] = {'C1_init_cold_ms': (c1 or {}).get('init_cold_ms'), 'C1_warm_ms': (c1 or {}).get('lifecycle_warm_ms')}
    # ---- internal checks
    for n, p in parts.items():
        R['checks'][f'part_{n}_present'] = {'pass': p is not None and not p.get('error'),
                                            'error': None if p is None else p.get('error')}
        if p is not None and not p.get('error'):
            R['checks'][f'part_{n}_checks'] = {'pass': bool(p.get('checks_pass')), 'failed': [k for k, v in p.get('checks', {}).items() if not v['pass']]}
            if p.get('code', {}).get('frozen_sources_all_equal') is False:
                R['checks'][f'part_{n}_frozen_sources_unchanged'] = {'pass': False}
    R['checks']['merge_frozen_sources_unchanged'] = {'pass': R['code'].get('frozen_sources_all_equal') is not False}
    R['checks_pass'] = all(v['pass'] for v in R['checks'].values())
    R['pass'] = R['checks_pass']
    R['exclusive_gpu_all_parts'] = all(bool(p and p.get('exclusive_all_blocks')) for p in parts.values())
    write_json(out / f'{MODULE}_result.json', R)
    missing = [n for n, p in parts.items() if p is None]
    return R, missing


# ====================================================================================================================== driver / CLI
def run_part_subprocess(part, a):
    py = NEWPY if PART_STACK[part] == 'new' else LEGPY
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', D01_LOOP_RECORD='0')
    cmd = [str(py), '-B', str(Path(__file__).resolve()), '--part', part, '--out', str(a.out)]
    if a.dev:
        cmd.append('--dev')
    for k in ('c3_ckpt', 'd3_ckpt', 'mem_gb'):
        v = getattr(a, k)
        if v is not None:
            cmd += [f'--{k.replace("_", "-")}', str(v)]
    log = Path(a.out) / 'logs' / f'{part}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(log, 'w', encoding='utf-8') as fo:
        rc = subprocess.run(cmd, cwd=str(REPO), stdout=fo, stderr=subprocess.STDOUT, env=env).returncode
    return {'part': part, 'rc': rc, 'seconds': time.perf_counter() - t0, 'log': str(log), 'cmd': cmd}


def main(argv=None):
    ap = argparse.ArgumentParser(description='WL132 Stage G resources (stageG132)')
    ap.add_argument('--part', required=True, choices=PARTS + ('merge', 'all'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--dev', action='store_true', help='reduced repeats / atoms / spp (never a decision run)')
    ap.add_argument('--c3-ckpt', default=None)
    ap.add_argument('--d3-ckpt', default=None)
    ap.add_argument('--mem-gb', type=float, default=None, help='torch per-process memory cap (default: none in full mode, 3 GB in --dev)')
    ap.add_argument('--raw-json', default=None, help='xri_132 --raw-overhead output (default OUT/xri_132_rawqc_lr3.json)')
    ap.add_argument('--parts', default=','.join(PARTS), help='--part all: which parts to run')
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    cfg = dict(DEV_CFG if a.dev else FULL)
    if a.mem_gb is not None:
        cfg['mem_gb'] = a.mem_gb
    if a.part == 'all':
        runs = [run_part_subprocess(p, a) for p in a.parts.split(',') if p]
        R, missing = merge(a)
        R['driver_runs'] = runs
        write_json(Path(a.out) / f'{MODULE}_result.json', R)
        print(json.dumps({'runs': [(r['part'], r['rc'], round(r['seconds'])) for r in runs], 'missing': missing, 'pass': R['pass'],
                          'v17': {k: R['v17'].get(k) for k in ('label_literal', 'ratio_C2_over_C1', 'exclusive_gpu_valid')},
                          'incomplete_cells': R['itemisation']['incomplete_cells']}, indent=1, default=jd))
        return 2 if missing else (0 if R['pass'] and all(r['rc'] == 0 for r in runs) else 1)
    if a.part == 'merge':
        R, missing = merge(a)
        print(json.dumps({'missing': missing, 'pass': R['pass'], 'v17': R['v17'].get('label_literal'), 'v17_ratio': R['v17'].get('ratio_C2_over_C1'),
                          'v14e': {k: R['v14e_overhead'].get(k) for k in ('B_over_I', 'valid', 'overhead_clause_pass')},
                          'incomplete_cells': R['itemisation']['incomplete_cells']}, indent=1, default=jd))
        return 2 if missing else (0 if R['pass'] else 1)
    fn = {'c1': lambda: part_c1(a, cfg), 'c2': lambda: part_lr3_integrated(a, cfg, 'c2'), 'c3': lambda: part_lr3_integrated(a, cfg, 'c3'),
          'd3': lambda: part_d3(a, cfg), 'd3recon': lambda: part_d3recon(a, cfg)}[a.part]
    t0 = time.perf_counter()
    try:
        P_ = fn()
        P_.R['seconds'] = time.perf_counter() - t0
        rc = P_.finish(a.out)
        print(json.dumps({'part': a.part, 'checks_pass': P_.R['checks_pass'], 'exclusive_all_blocks': P_.R['exclusive_all_blocks'],
                          'failed_checks': [k for k, v in P_.R['checks'].items() if not v['pass']],
                          'components_status': P_.R['components_status'], 'seconds': round(P_.R['seconds'])}, indent=1, default=jd))
        return rc
    except Exception as e:                                                 # noqa: BLE001
        err = {'part': a.part, 'module': MODULE, 'error': repr(e), 'traceback': traceback.format_exc(), 'dev': bool(a.dev),
               'seconds': time.perf_counter() - t0, 'git_head': git_head(), 'code': code_provenance()}
        write_json(Path(a.out) / 'parts' / f'{a.part}.json', err)
        print(err['traceback'], file=sys.stderr)
        return 2


if __name__ == '__main__':
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
