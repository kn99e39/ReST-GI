"""WL132 package X3: LR3 frozen-weight dynamics backend (Stage E inputs; new stack: rest_rt117_venv + env117 -> Mitsuba 3.9.1).

Two edits on Living Room 3 with the frozen native model (VDEN F_10202, no retraining):
  (i)  geometry: the WL129 'sofa_consecutive' mover Sofa_0001 at the cumulative pose after its first three steps
       (experiments/ecro_apf129/protocol/apf129.json moduleG.edits.lr3[2]: translate (0, 0, 0.05) m, rotate 10 deg about +y,
       translate (0.05, 0, 0)), composed by moduleG129.compose (imported unchanged): world-space steps; a rotation acts about the
       mover's T0 area-weighted triangle centroid carried by the current pose (R' = Rw R, t' = Rw (t - c) + c).
  (ii) illumination: test item g000 light 0 of results/ecro_lr3_114a/primary/data (point light, gen114a intensity) instead of the
       scene's area emitter.

Carrier / lookup: WL129 B1 (carrier129.B1, ctx129.Ctx129 kind 'B1', imported unchanged): the B0 (mesh102) T0 support owned in
object frames; lookup = the B0 key at the hit's object-frame position; patch ids, pieces, frames and areas fixed at T0 and carried by
the pose. Poses are applied to the Mitsuba scene by ctx129.ScenePoser (vertex positions + normals of the mover, scene update).

Rebuild policy (full rebuild at every pose):
  posed geometry   ctx129 world tables (carrier129.transform_tables) -> backend tables self.G (PC / PN / PT / PB / pieces moved)
  chart            T0 chart transported rigidly: cen / t / b := the posed PC / PT / PB rows (identical expression), lo / hi /
                   masses / active set unchanged (rigid invariance; verified by re-integrating the exact masses on the posed pieces)
  relation         pt114a state-ray statements (lr3_132.LR3Backend._state_prog_ext) on the posed scene with the B1 lookup; hit / dbin
                   := the recomputed records (NOT the stored geometry.npz; at T0 they are equal bitwise, checked); functional hr / hs /
                   ga by lr3_132.LR3Backend.relation (unchanged code) on the transported chart
  source           lr3_132.LR3Backend.source (native s + functional sigma) on the posed scene / tables
  frame            lr3_132.LR3Backend.frame on the posed scene, always EAGER (frozen=False): ctx129's pose table RT is read by the
                   lookup outside the frozen-function inputs, so a frozen replay could keep the T0 pose (not tested; avoided)
The stored-relation baseline LR3Backend (lr3_132) is the T0 parity anchor (checked in a SEPARATE process, see the module brief).

Physical reference (`ref` sub-command): the Ref65 estimator (TransGI_Reproduction transgi/reference.py statements, copied): Mitsuba
stock `path`, the scene sensor (independent sampler, box filter), FULL max_depth 65, DI max_depth 2 with the same seeds (common random
numbers), GI = FULL - DI, two half-budget passes (seeds A / B), launch seed seed * 1000003 + k, float64 accumulation. Scene:
scene_transgi.xml (= the Ref65 modified scene, sha 62583fb9..., glass removed) loaded with optimize=False; T1 = the same
ScenePoser pose; point light = the sphere's area emitter removed (sphere kept: black two-sided diffuse, an occluder exactly as in
pt114a point-light transport) plus a Mitsuba 'point' emitter with intensity = the pt114a light rgb (radiant intensity, W / sr).
Launch chunk is configurable (default 128 spp per launch at 640 x 360 instead of Ref65's 1024: GPU memory budget; statistically the
same estimator, different random streams).

GPU memory: torch's allocator is capped at TORCH_CAP_GIB (2.25 GiB) so that torch + Dr.Jit / Mitsuba + the CUDA context stay within the
4 GiB per-process budget; caches are released between phases; every worker records its WHOLE-process peak from the Windows per-process
dedicated GPU memory counter (ProcGpuMem; nvidia-smi gives no per-process memory under WDDM and its total includes other users).

  python lr3_edit132.py --selftest                       -> results/int132/dev/lr3_edit132_selftest.json
  python lr3_edit132.py --recheck                        -> re-evaluates checks / summary on the stored JSON (exit 1 on failures)
  python lr3_edit132.py ref --pose T1 --light scene --spp 65536 --out PATH.npz [--seeds 11 12] [--chunk 128] [--compare-ref65]
                        [--timing-reps N --timing-spp S] [--optimize] [--compare-npz OTHER.npz] [--no-images]
  python lr3_edit132.py t0dump --backend base|edit --out PATH     (selftest worker)
  python lr3_edit132.py dyn --out PATH                            (selftest worker)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
sys.path.insert(0, str(HERE))
import lr3_132 as L  # noqa: E402  (env117 -> Mitsuba 3.9.1 before anything else imports mitsuba)

mi, dr, P, C, E = L.mi, L.dr, L.P, L.C, L.E
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
_p129 = str(EXP / 'ecro_apf129')
if _p129 not in sys.path:
    sys.path.append(_p129)               # appended: the lr3_132 module order stays first
import carrier129 as CA  # noqa: E402
import ctx129 as X  # noqa: E402
import moduleG129 as G  # noqa: E402
import stageA129 as SA  # noqa: E402

assert X.P is P and X.mi is mi, 'ctx129 must use the env117 Mitsuba build and the same pt114a module'

DEV = L.DEV
K, NB = L.K, L.NB
H2_BASIS, SCALAR = L.H2_BASIS, C.SCALAR
OUT = REPO / 'results' / 'int132' / 'dev'
WORK = OUT / 'lr3_edit132'
EDIT_ID, EDIT_STEPS, MOVER = 'sofa_consecutive', 3, 'Sofa_0001'
PROTO129_PATH = EXP / 'ecro_apf129' / 'protocol' / 'apf129.json'
REF_DIR = Path.home() / 'TransGI-Reproduction-data' / 'runs' / 'living_room_3' / 'reference'
REF65_JSON, REF65_NPZ = REF_DIR / 'static_V0.json', REF_DIR / 'static_V0.npz'
REF65_SETTINGS = {'max_depth': 65, 'di_max_depth': 2, 'seeds': (11, 12), 'res': (640, 360), 'spp_total': 65536,
                  'integrator': 'path', 'chunk_ref65': 1024}
TEST_ITEM, TEST_LIGHT = L.DATA / 'test' / 'g000.npz', 0
FRAME_SPP, FRAME_SEED = 4, 4000
TIE_EPS = 1e-4                                       # diagG129 boundary_tie rule (|e0 - e1| < 1e-4 m)
SOURCES = {**L.SOURCES, 'lr3_edit132': HERE / 'lr3_edit132.py', 'carrier129': EXP / 'ecro_apf129' / 'carrier129.py',
           'ctx129': EXP / 'ecro_apf129' / 'ctx129.py', 'moduleG129': EXP / 'ecro_apf129' / 'moduleG129.py',
           'diagG129': EXP / 'ecro_apf129' / 'diagG129.py', 'stageA129': EXP / 'ecro_apf129' / 'stageA129.py',
           'apf129.json': PROTO129_PATH, 'transgi_reference_py': REPO.parent / 'TransGI_Reproduction' / 'transgi' / 'reference.py'}


def code_sha():
    return {k: C.sha256_file(p) for k, p in SOURCES.items() if p.exists()}


now, sync, rel_l1, max_rel_floor, qd = L.now, L.sync, L.rel_l1, L.max_rel_floor, L.qd


def sha(a):
    """Content digest of an array (dtype + shape + bytes)."""
    a = a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def jdump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=L._json_default), encoding='utf8', newline='\n')
    os.replace(tmp, path)


def nvsmi():
    try:
        return subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader'], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception as e:                               # noqa: BLE001
        return repr(e)


GPU_PROCESS_LIMIT_MIB = 4096                          # module brief: GPU <= 4 GB per process (torch + Dr.Jit / Mitsuba + context)
TORCH_CAP_GIB = 2.25                                  # torch allocator cap; Dr.Jit / Mitsuba and the CUDA context come on top of it


def cap_torch_memory(gib=TORCH_CAP_GIB):
    """Caps ONLY torch's caching allocator (set_per_process_memory_fraction). The whole-process figure is measured separately
    (ProcGpuMem: Windows per-process dedicated GPU memory counter), never inferred from torch reserved."""
    torch.cuda.set_per_process_memory_fraction(min(1.0, gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    return gib


def release_gpu(be=None):
    """Return cached device memory between phases: backend caches (lr3_132.release_caches) or gc + torch + Dr.Jit malloc caches."""
    import gc
    if be is not None:
        be.release_caches()
    gc.collect(); torch.cuda.empty_cache(); dr.flush_malloc_cache()


class ProcGpuMem:
    """Whole-process dedicated GPU memory of THIS process (torch + Dr.Jit / Mitsuba + CUDA context) from the Windows performance
    counter '\\GPU Process Memory(pid_<pid>_*)\\Dedicated Usage' (WDDM: nvidia-smi reports no per-process memory), sampled by
    typeperf every 1 s. Sub-second peaks can be missed (stated with the result). Start after the process has a CUDA context (the
    counter instance must exist when typeperf expands the wildcard). mark(name) opens a phase; the per-phase peak is reported."""

    def __init__(self):
        import threading
        self.pid = os.getpid()
        self.samples = []                               # (perf_counter, MiB)
        self.marks = [('start', time.perf_counter())]
        self.error = None
        self._lock = threading.Lock()
        try:
            self.p = subprocess.Popen(['typeperf', f'\\GPU Process Memory(pid_{self.pid}_*)\\Dedicated Usage', '-si', '1'],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='mbcs', errors='replace')
        except Exception as e:                           # noqa: BLE001
            self.p, self.error = None, repr(e)
            return
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        hdr = True
        for line in self.p.stdout:
            f = re.findall(r'"([^"]*)"', line)
            if hdr:
                hdr = False if f and f[0].startswith('(PDH') else hdr
                continue
            vals = []
            for x in f[1:]:
                try:
                    vals.append(float(x))
                except ValueError:
                    pass
            if vals:
                with self._lock:
                    self.samples.append((time.perf_counter(), sum(vals) / 2 ** 20))

    def mark(self, name):
        self.marks.append((name, time.perf_counter()))

    def stop(self):
        time.sleep(1.2)                                  # one more sample of the final state
        if self.p is not None:
            self.p.terminate()
            try:
                self.p.wait(5)
            except Exception:                            # noqa: BLE001
                self.p.kill()
        with self._lock:
            s = list(self.samples)
        out = {'source': 'Windows perf counter GPU Process Memory(pid_*)\\Dedicated Usage via typeperf -si 1 (whole process)',
               'pid': self.pid, 'samples': len(s), 'error': self.error, 'limit_mib': GPU_PROCESS_LIMIT_MIB,
               'peak_mib': max((v for _, v in s), default=None), 'final_mib': s[-1][1] if s else None,
               'note': '1 s sampling: a sub-second allocation peak can be missed'}
        ph = {}
        bounds = self.marks + [('end', float('inf'))]
        for (nm, a), (_, b) in zip(bounds[:-1], bounds[1:]):
            vs = [v for tt, v in s if a <= tt < b]
            ph[nm] = max(vs) if vs else None
        out['peak_mib_by_phase'] = ph
        return out


# ================================================================================================================ edit definition
def edit_poses(objs, edit_id=EDIT_ID, n_steps=EDIT_STEPS):
    """Cumulative poses after the first n_steps of the WL129 edit (moduleG129.resolve_movers / compose, unchanged)."""
    ed = next(e for e in G.PROTO['moduleG']['edits']['lr3'] if e['id'] == edit_id)
    ids = G.resolve_movers(objs, ed['movers'])
    poses = CA.identity_poses(len(objs))
    for st in ed['steps'][:n_steps]:
        poses = G.compose(poses, ids, st, objs)
    return poses, ids, ed['steps'][:n_steps]


def is_identity(poses):
    return all(np.array_equal(R, np.eye(3)) and not np.any(t) for R, t in poses)


def pose_digest(poses):
    return sha(np.concatenate([np.concatenate([R.ravel(), t]) for R, t in poses]))


def test_point_light(item=TEST_ITEM, j=TEST_LIGHT):
    """The gen114a test light: [{'pos', 'rgb': [INTENSITY] * 3}] (pt114a / pt86 point light, radiant intensity rgb W / sr)."""
    z = np.load(item)
    pos = json.loads(str(z['lights']))[j]
    return [{'pos': [float(v) for v in pos], 'rgb': [L.INTENSITY] * 3}], np.asarray(z['s'][j])


def model_table(model, gs, s):
    """Native table B [N, 64, 3] = model86.ECRO.apply(factors(gs), gs, s) (the lr3_132 selftest E / G statement), no grad."""
    with torch.no_grad():
        return model.apply(model.factors(gs), gs, torch.as_tensor(s, device=DEV).float()[None])[0]


# ================================================================================================================ backend
class LR3EditBackend(L.LR3Backend):
    """lr3_132.LR3Backend on the WL129 B1 persistent carrier with rigid object poses (full-rebuild policy, module doc)."""

    def __init__(self, config=None):
        t0 = now()
        super().__init__(config)                         # historical P.Ctx / mesh102 world grid: T0 identity anchor only
        self.T['base_init_s'] = now() - t0
        G0 = self.G
        t1 = now()
        self.objs = CA.objects_from_scene(self.scene, mi)
        self.b1 = CA.B1(self.objs)
        self.T['b1_build_s'] = now() - t1
        keys = ('PC', 'PN', 'PT', 'PB', 'PAREA', 'PMAT', 'POBJ', 'PSIDE', 'PCOS', 'T_V0', 'T_E1', 'T_E2', 'T_CDF', 'P_TOFF', 'P_TCNT',
                'FACE_CLS', 'KEYS', 'KFRONT', 'KBACK', 'CMIN', 'CDIM')
        self.carrier_identity = {k: bool(np.array_equal(np.asarray(getattr(self.b1.tab, k)), np.asarray(getattr(G0, k)), equal_nan=True))
                                 for k in keys}
        self.carrier_identity['N'] = int(self.b1.tab.N) == int(G0.N)
        t2 = now()
        self.ctx = X.Ctx129(self.scene, self.objs, self.b1, 'B1')
        self.T['ctx129_s'] = now() - t2
        self.G = self.b1.tab
        self._ctx_res = {self.res: self.ctx}
        self.poses = CA.identity_poses(len(self.objs))
        self.pose_tag = 'T0'
        self.npz_stored = {'hit': self.npz['hit'].copy(), 'dbin': self.npz['dbin'].copy()}
        self.npz = dict(self.npz)                        # hit / dbin replaced by the records of the current pose (rebuild_records)
        self._chart0 = {}
        for bas in (SCALAR, H2_BASIS):                   # T0 charts (box + exact masses), transported at every other pose
            self._chart0[(bas.su, bas.sv)] = super().chart(bas)
        self.records_T0 = self.rebuild_records()
        self.records_T0['equal_stored_npz'] = {'hit': bool(np.array_equal(self.npz['hit'], self.npz_stored['hit'])),
                                               'dbin': bool(np.array_equal(self.npz['dbin'], self.npz_stored['dbin']))}

    # ------------------------------------------------------------------------------------------------------------ poses
    def set_pose(self, poses, tag):
        """Apply rigid poses (scene vertices + ctx129 world tables + B1 lookup), drop every pose-dependent cache, adopt the
        transported charts, rebuild the relation records (full rebuild). Returns timings."""
        T = {}
        sync(); t = now()
        self.ctx.set_poses(poses)
        sync(); T['scene_and_tables_s'] = now() - t
        t = now()
        self.G = self.b1.tab if is_identity(poses) else CA.transform_tables(self.b1.tab, self.objs, poses)
        T['backend_tables_s'] = now() - t
        self.poses = [(np.array(R), np.array(tt)) for R, tt in poses]
        self.pose_tag = tag
        self._fans.clear(); self._sigma_pts.clear(); self._rel_ext = None; self._rev_static = None; self._launch_fns.clear()
        self._psens = None
        t = now()
        self._charts = {k: self._transport(ch0) for k, ch0 in self._chart0.items()}
        T['chart_transport_s'] = now() - t
        t = now()
        T['records'] = self.rebuild_records()
        T['records_s'] = now() - t
        return T

    def _transport(self, ch0):
        if is_identity(self.poses):
            return ch0
        ch = copy.copy(ch0)
        ch.cen, ch.t, ch.b = self.G.PC, self.G.PT, self.G.PB
        ch.stats = {**getattr(ch0, 'stats', {}), 'transported': {'pose': self.pose_tag, 'rule': 'cen / t / b = posed PC / PT / PB; '
                                                                 'lo / hi / mass / active unchanged (rigid)'}}
        return ch

    def chart(self, basis=H2_BASIS):
        key = (basis.su, basis.sv)
        if key not in self._charts:
            assert is_identity(self.poses), 'charts for a new basis are built at T0 only'
            self._charts[key] = super().chart(basis)
            self._chart0[key] = self._charts[key]
        return self._charts[key]

    def rebuild_records(self):
        """Full rebuild of the native relation records at the current pose: hit / dbin := recomputed state rays (B1 lookup)."""
        ext = self.state_rays_ext()
        self.npz['hit'] = ext['hit'].astype(self.npz_stored['hit'].dtype)
        self.npz['dbin'] = ext['dbin'].astype(self.npz_stored['dbin'].dtype)
        self._rev_static = None
        return {'state_rays_s': ext['seconds'], 'hit_frac': float((ext['hit'] >= 0).mean())}

    def revision(self):
        r = super().revision()
        return {**r, 'pose': pose_digest(self.poses), 'pose_tag': self.pose_tag, 'carrier': 'WL129 B1 (ctx129 / carrier129)',
                'records_policy': 'full rebuild (recomputed state rays at the pose)'}

    def frame(self, *a, frozen=True, **kw):
        return super().frame(*a, frozen=False, **kw)

    def _ctx_for(self, res):
        assert tuple(res) == self.res, 'LR3EditBackend frames use the construction resolution (posed scene)'
        return self.ctx

    # ------------------------------------------------------------------------------------------------------------ checks
    def posed_checks(self, lookup_rays=1 << 18, seed=129020):
        """moduleG129 per-pose checks (unchanged functions): posed plane distance / barycentric excess of the transformed pieces
        against the posed Mitsuba vertices, frame transport, area identity, GPU vs CPU B1 lookup (stageA129.gpu_lookup_check)."""
        t = now()
        tab_w = CA.transform_tables(self.b1.tab, self.objs, self.poses)
        dmax, bmax = G.posed_geometry_check(self.objs, tab_w, self.ctx.poser.params, self.ctx.poser)
        Rm = np.stack([self.poses[k][0] for k in self.b1.tab.POBJ])
        out = {'posed_plane_dist_max_m': dmax, 'posed_bary_excess_max': bmax,
               'frame_transport_err_max': float(np.max(np.abs(np.einsum('nij,nj->ni', Rm, self.b1.tab.PN) - tab_w.PN))),
               'area_identical': bool(np.array_equal(tab_w.PAREA, self.b1.tab.PAREA)), 'N': int(tab_w.N),
               'backend_tables_equal_ctx129_view': bool(all(np.array_equal(getattr(tab_w, k), getattr(self.G, k)) for k in
                                                            ('PC', 'PN', 'PT', 'PB', 'T_V0', 'T_E1', 'T_E2')))}
        out['lookup'] = SA.gpu_lookup_check(self.ctx, self.b1, n=lookup_rays, seed=seed)
        out['seconds'] = now() - t
        return out

    def chart_mass_check(self, basis=H2_BASIS):
        """Rigid invariance of the chart: piece chart coordinates and EXACT masses re-integrated on the posed pieces with the
        transported chart, against the T0 chart (all patches; mover rows reported separately)."""
        t = now()
        ch0 = self._chart0[(basis.su, basis.sv)]
        ch = self.chart(basis)
        box0, box1 = self._chart0[(1, 1)], self.chart(SCALAR)
        mov = np.isin(self.b1.tab.POBJ, self.mover_ids)
        g1 = self.G
        self.G = self.b1.tab
        pid, uv0, _ = self._piece_uv(box0)
        self.G = g1
        _, uv1, area1 = self._piece_uv(box1)
        fan = C.fan_cells(torch.as_tensor(uv1, device=DEV), torch.as_tensor(area1, device=DEV), torch.as_tensor(pid, device=DEV), basis,
                          chunk=1 << 16)
        fresh = C.Chart(ch.cen, ch.t, ch.b, ch.lo, ch.hi, basis=basis)
        _, mst = C.exact_chart_masses(fresh, fan, self.N, patch_area=g1.PAREA, level=self.cfg['mass_level'])
        dmass = np.abs(fresh.mass - ch0.mass); draw = np.abs(fresh.raw_mass - ch0.raw_mass)
        duv = np.abs(uv1 - uv0).max((1, 2))
        pm = mov[pid]
        out = {'basis': [basis.su, basis.sv, basis.az, basis.ap], 'mover_patches': int(mov.sum()),
               'piece_uv_max_abs_diff_mover': float(duv[pm].max()), 'piece_uv_max_abs_diff_stationary': float(duv[~pm].max()),
               'raw_mass_max_abs_diff_mover': float(draw[mov].max()), 'raw_mass_max_abs_diff_stationary': float(draw[~mov].max()),
               'tilde_mass_max_abs_diff_mover': float(dmass[mov].max()), 'tilde_mass_max_abs_diff_stationary': float(dmass[~mov].max()),
               'active_set_equal': bool(np.array_equal(fresh.active, ch0.active)),
               'stationary_chart_rows_bitwise_T0': bool(all(np.array_equal(getattr(ch, k)[~mov], getattr(ch0, k)[~mov]) for k in ('cen', 't', 'b'))),
               'mover_chart_rows_changed': int((np.abs(ch.cen - ch0.cen).max(1) > 0)[mov].sum()),
               'tilde_mass_level_diff_max_abs': mst.get('tilde_mass_level_diff_max_abs'),
               'area_rel_err_vs_patch_area_max': mst.get('area_rel_err_vs_patch_area_max'), 'seconds': now() - t}
        del fan
        return out

    @property
    def mover_ids(self):
        return self._mover_ids

    @mover_ids.setter
    def mover_ids(self, v):
        self._mover_ids = list(v)

    # ------------------------------------------------------------------------------------------------------------ state
    def full_state(self, lights, model, bases=(SCALAR, H2_BASIS)):
        """Full rebuild of every pose-dependent state at the current pose: relation (scalar + functional), source (s, sigma), GeoState,
        native table B. Timings per part."""
        T = {}
        st = {}
        for bas in bases:
            sync(); t = now()
            st[f'rel_{bas.su}{bas.sv}{bas.az}{bas.ap}'] = self.relation(bas, dev=None)
            T[f'relation_{bas.su}{bas.sv}{bas.az}{bas.ap}_s'] = now() - t
        sync(); t = now()
        s, sig = self.source(lights, H2_BASIS)
        T['source_s_and_sigma_s'] = now() - t
        sync(); t = now()
        gs = self.geostate(DEV)
        B = model_table(model, gs, s)
        sync(); T['geostate_and_table_s'] = now() - t
        st.update(s=s, sigma=sig, gs=gs, B=B, T=T)
        return st


# ================================================================================================================ relation delta
def relation_delta(be, ids, poses, r0, r1):
    """Changed relation records between two record sets (each: hit [NK], bin [NK], seg [NK, 6] from pt114a.Ctx.state_rays), with
    moduleG129.relation_change (unchanged: T0 classes, conservative invalidation, coverage) plus the receiver split (D_G = receivers on
    the mover, D_T = every receiver with a changed record) and the diagG129 tie classes over ALL changed records."""
    hit0, bin0, seg0 = r0
    hit1, bin1, seg1 = r1
    pad = G.PROTO['moduleG']['aabb_pad_m']
    boxes = [G.aabb(be.objs, ids, CA.identity_poses(len(be.objs)), pad), G.aabb(be.objs, ids, poses, pad)]
    tab = be.b1.tab
    rc = G.relation_change(be.objs, tab, hit0, seg0, hit1, bin0, bin1, seg1, ids, boxes, K)
    a0 = hit0.astype(np.int64); a1 = hit1.astype(np.int64)
    changed = (a0 != a1) | ((bin0 != bin1) & (a0 >= 0))
    recv = np.arange(len(a0)) // K
    mov_patch = np.isin(tab.POBJ, ids)
    rmov = mov_patch[recv]
    e0 = seg0[:, 3:].astype(np.float64); e1 = seg1[:, 3:].astype(np.float64)
    o0 = seg0[:, :3].astype(np.float64)
    dend = np.linalg.norm(e0 - e1, axis=1)
    t0 = np.linalg.norm(e0 - o0, axis=1); t1 = np.linalg.norm(e1 - o0, axis=1)
    tie = changed & (dend < TIE_EPS)
    surf = changed & ~tie & (np.abs(t0 - t1) < TIE_EPS)
    s0m = (a0 >= 0) & mov_patch[np.maximum(a0, 0)]; s1m = (a1 >= 0) & mov_patch[np.maximum(a1, 0)]
    inv = s0m | s1m | rmov
    for lo, hi in boxes:
        inv |= G.seg_box(seg0[:, :3].astype(np.float64), seg0[:, 3:].astype(np.float64), lo, hi)
        inv |= G.seg_box(seg1[:, :3].astype(np.float64), seg1[:, 3:].astype(np.float64), lo, hi)
    pobj = tab.POBJ
    obj0 = np.where(a0 >= 0, pobj[np.maximum(a0, 0)], -1); obj1 = np.where(a1 >= 0, pobj[np.maximum(a1, 0)], -1)
    stst = ~rmov & ~s0m & ~s1m                            # stationary receiver, neither endpoint a mover patch (-1 included)
    lab = tie & stst                                      # WL129 / WL129A label instability: same endpoint, other label
    rec_nontie = np.unique(recv[changed & ~lab])

    def pair_counts(m):
        pc = {}
        for x, y in zip(obj0[m], obj1[m]):
            k_ = f"{be.objs[x].sid if x >= 0 else 'none'} -> {be.objs[y].sid if y >= 0 else 'none'}"
            pc[k_] = pc.get(k_, 0) + 1
        return dict(sorted(pc.items(), key=lambda kv: -kv[1])[:8])
    cls = rc['changed_by_T0_class']
    rec_changed = np.unique(recv[changed])
    stat = ~mov_patch
    out = {'moduleG129_relation_change': rc,
           'moduleG129_relation_change_in_X3_naming': {
               'changed_receiver_on_mover': cls['sender_on_mover'],
               'changed_receiver_stationary_T0_hit_on_mover': cls['T0_receiver_on_mover'],
               'changed_receiver_stationary_T0_hit_stationary_or_miss': cls['T0_stationary_stationary_or_miss'],
               'stationary_receiver_hit_changed_to_mover': rc['stationary_sender_changed_to_mover'],
               'naming_note': 'moduleG129.relation_change calls the record ROW the "sender" (send = repeat(arange(N), K)) and the hit the '
                              '"receiver"; X3 / core132 call the row the RECEIVER (hr = hats at the row origin) and the hit the SENDER. '
                              'The keys above are moduleG129\'s values renamed to X3 naming (e.g. its sender_on_mover == X3 '
                              'changed_receiver_on_mover).'},
           'records': int(len(a0)), 'changed': int(changed.sum()),
           'changed_receiver_on_mover': int((changed & rmov).sum()), 'changed_receiver_stationary': int((changed & ~rmov).sum()),
           'changed_stationary_receiver_sender_mover_T0_or_T1': int((changed & ~rmov & (s0m | s1m)).sum()),
           'changed_stationary_receiver_no_mover_endpoint': int((changed & stst).sum()),
           'changed_stationary_receiver_no_mover_endpoint_with_minus1': int((changed & stst & ((a0 < 0) | (a1 < 0))).sum()),
           'receivers_D_G_mover_patches': int(mov_patch.sum()),
           'receivers_with_changed_records': int(len(rec_changed)),
           'receivers_with_changed_records_on_mover': int(mov_patch[rec_changed].sum()),
           'receivers_with_changed_records_stationary': int(stat[rec_changed].sum()),
           'receivers_with_changed_records_stationary_excluding_label_instability': int(stat[rec_nontie].sum()),
           'endpoint_coincident_changed_records_all': int(tie.sum()),
           'endpoint_coincident_changed_records_with_mover_endpoint': int((tie & ~stst).sum()),
           'B1_tie_label_instability_records': int(lab.sum()),
           'B1_tie_label_instability_receivers': int(len(np.unique(recv[lab]))),
           'B1_tie_label_instability_not_invalidated': int((lab & ~inv).sum()),
           'B1_tie_label_instability_object_pairs_top': pair_counts(lab),
           'B1_tie_label_instability_not_invalidated_object_pairs_top': pair_counts(lab & ~inv),
           'B1_tie_label_instability_invalidated': int((lab & inv).sum()),
           'not_invalidated_records': int((changed & ~inv).sum()), 'not_invalidated_endpoint_coincident': int((changed & ~inv & tie).sum()),
           'surface_tie_changed_records': int(surf.sum()),
           'rule': 'changed = hit differs or (bin differs and T0 hit valid) (moduleG129); endpoint coincident = changed with |e0 - e1| < '
                   '1e-4 m (diagG129 boundary_tie rule); B1 tie label instability = endpoint coincident AND stationary receiver AND neither '
                   'endpoint label a mover patch (WL129A: coincident primitives of different objects, the rebuilt acceleration structure '
                   'reports the other one); endpoint-coincident records with a mover endpoint are genuine changes, not ties (measured on '
                   'this edit: identical endpoints on the mover\'s horizontal faces, which a rotation about +y plus an xz translation keeps '
                   'in their own plane, so the same world point is hit with a different object-frame address / patch frame); surface_tie = not '
                   'endpoint coincident, |t0 - t1| < 1e-4 m; invalidated = moduleG129 conservative rule; D_G = receivers on the mover; '
                   'D_T = receivers with a changed record'}
    return out, changed


def functional_delta(be, rel1, keep0, changed, mov_patch, material_abs=1e-3):
    """Change of the FUNCTIONAL relation (H2 basis: hit, dbin, hr, hs, ga) between T0 (keep0) and the T1 rebuild (rel1), next to the
    native (hit, dbin) change. Row = receiver patch (core132: hr = receiver spatial hats at the ray origin), hit = sender patch
    (hs = sender spatial hats at x_hit, ga = sender within-bin angular hats of -w in the hit frame).
    A functional record changes if its native record changed OR any of hr / hs / ga differs bitwise; 'material' additionally requires
    max |delta| > material_abs on hr / hs / ga (descriptive split: hr on the mover's own rows changes by float32 rounding only)."""
    NK = len(changed)
    recv = np.arange(NK) // K
    rmov = mov_patch[recv]
    hit1 = rel1.hit.numpy().astype(np.int64)
    snd_mov1 = (hit1 >= 0) & mov_patch[np.maximum(hit1, 0)]
    hit_same = (hit1 == keep0['hit'].numpy()) & (rel1.dbin.numpy() == keep0['dbin'].numpy()) & (hit1 >= 0)
    dmax = {}
    out = {}
    for k in ('hr', 'hs', 'ga'):
        d = (getattr(rel1, k) - keep0[k]).abs().amax(1).numpy().astype(np.float64)
        dmax[k] = d
        out[k] = {'rows_changed_bitwise': int((d > 0).sum()), 'rows_changed_mover_receiver': int(((d > 0) & rmov).sum()),
                  'rows_changed_stationary_receiver': int(((d > 0) & ~rmov).sum()),
                  'rows_changed_stationary_receiver_native_unchanged': int(((d > 0) & ~rmov & ~changed).sum()),
                  'max_abs_change_q_mover_receiver': qd(d[rmov & (d > 0)]),
                  'max_abs_change_q_stationary_receiver_native_unchanged': qd(d[~rmov & ~changed & (d > 0)])}
    dany = np.maximum(np.maximum(dmax['hr'], dmax['hs']), dmax['ga'])
    fchg = changed | (dany > 0)
    fmat = changed | (dany > material_abs)
    fonly = fchg & ~changed

    def recs(m):
        r = np.unique(recv[m])
        return {'records': int(m.sum()), 'records_receiver_on_mover': int((m & rmov).sum()),
                'records_receiver_stationary': int((m & ~rmov).sum()), 'receivers': int(len(r)),
                'receivers_on_mover': int(mov_patch[r].sum()), 'receivers_stationary': int((~mov_patch[r]).sum())}
    native = recs(changed)
    func = recs(fchg)
    out['changed_counts'] = {
        'native_hit_dbin': native, 'functional_bitwise': func, f'functional_material_gt_{material_abs:g}': recs(fmat),
        'functional_only_records (native unchanged, hr / hs / ga differ)': recs(fonly),
        'functional_only_stationary_receiver_by_T1_sender': {'sender_on_mover': int((fonly & ~rmov & snd_mov1).sum()),
                                                             'sender_stationary_or_miss': int((fonly & ~rmov & ~snd_mov1).sum())},
        'native_receivers_subset_of_functional (plumbing: changed implies functional changed)':
            bool(np.isin(np.unique(recv[changed]), np.unique(recv[fchg])).all()),
        'D_T_functional_ge_D_T_native': func['receivers_stationary'] >= native['receivers_stationary'],
        'rule': 'D_G = receivers on the mover; D_T(native) = stationary receivers with a changed (hit, dbin) record; D_T(functional) = '
                'stationary receivers with a changed functional record (native change or any hr / hs / ga bit); D_T(functional) >= '
                'D_T(native) by construction'}
    stst_unch = ~rmov & ~changed & ~snd_mov1
    out['unchanged_records_stationary_receiver_stationary_sender'] = {
        'records': int(stst_unch.sum()),
        **{f'{k}_bitwise_T0': bool(torch.equal(getattr(rel1, k)[torch.as_tensor(stst_unch)], keep0[k][torch.as_tensor(stst_unch)]))
           for k in ('hr', 'hs', 'ga')}}
    msk = hit_same & snd_mov1 & ~rmov
    out['same_hit_dbin_mover_sender_records'] = {
        'records_all_receivers': int((hit_same & snd_mov1).sum()), 'records_stationary_receiver': int(msk.sum()),
        'stationary_receiver_records_hs_changed': int((msk & (dmax['hs'] > 0)).sum()),
        'stationary_receiver_records_ga_changed': int((msk & (dmax['ga'] > 0)).sum()),
        'stationary_receiver_max_abs_change_q': {k: qd(dmax[k][msk]) for k in ('hs', 'ga')},
        'note': 'same (hit, dbin) means the ray from the stationary receiver still lands on the same mover PATCH, not on the same '
                'point of it: the patch moved, so x_hit in the sender chart (hs) and -w in the rotated sender frame (ga) change by O(1); '
                'these are genuine functional dependency changes that the native record count does not see (all of them are inside '
                'moduleG129 invalidation, whose rule includes every record with a mover endpoint)'}
    out['hr_mover_receiver_max_abs_change'] = float(dmax['hr'][rmov].max())
    out['hr_mover_receiver_rel_q'] = qd(dmax['hr'][rmov] / np.maximum(keep0['hr'].abs().amax(1).numpy()[rmov], 1e-30))
    return out


def wl129_posed_reference(path=REPO / 'results' / 'apf129' / 'diagG_sofa.json', step='2', arm='B1'):
    """WL129's stored per-pose values for the same cumulative pose (diagG_sofa.json steps[2].B1.posed) and the WL129 predeclared
    tolerances (apf129.json acceptance.tolerances)."""
    out = {'tolerances_predeclared': G.PROTO['acceptance']['tolerances'], 'path': str(path)}
    try:
        d = json.loads(Path(path).read_text())
        out['stored_posed'] = d['steps'][step][arm]['posed']
        out['stored_sha256'] = C.sha256_file(path)
    except Exception as e:                               # noqa: BLE001
        out['error'] = repr(e)
    return out


# ================================================================================================================ frame summaries
def comp_stats(fr):
    c = fr['components']
    return {k: [float(x) for x in v.reshape(-1, 3).mean(0)] for k, v in c.items()}


def high_diff(a, b, mask=None):
    """HIGH_native of frame a vs frame b (b = reference arm): rel L1, pixels differing, max abs."""
    ha, hb = a['components']['HIGH_native'], b['components']['HIGH_native']
    if mask is not None:
        ha, hb = ha[mask], hb[mask]
    d = np.abs(ha.astype(np.float64) - hb)
    return {'rel_l1': float(d.sum() / max(np.abs(hb).sum(), 1e-300)), 'pixels_differing': int((d.reshape(-1, 3).max(1) > 0).sum()),
            'max_abs': float(d.max()), 'mean_a': float(ha.mean()), 'mean_b': float(hb.mean())}


def save_frames(path, frames):
    arrs = {}
    for nm, fr in frames.items():
        for k, v in fr['components'].items():
            arrs[f'{nm}__{k}'] = v
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrs)


# ================================================================================================================ T0 parity worker
def t0dump(kind, out):
    """One backend at T0 (no other renderer in the process): digests of tables, records, relation, chart, source, native tables and
    frames, saved for a cross-process comparison (module brief: same-process historical / integrated evidence depends on call
    history). The call sequence is identical for both backends."""
    cap = cap_torch_memory()
    pm = ProcGpuMem()
    t0 = now()
    be = LR3EditBackend() if kind == 'edit' else L.LR3Backend()
    rep = {'backend': kind, 'init_s': now() - t0, 'versions': E.versions(), 'pid': os.getpid(), 'torch_cap_gib': cap}
    pm.mark('after_init')
    if kind == 'edit':
        rep['carrier_identity_b1_vs_mesh102'] = be.carrier_identity
        rep['records_T0'] = be.records_T0
        rep['timing_init'] = be.T
    g = be.G
    rep['tables'] = {k: sha(getattr(g, k)) for k in ('PC', 'PN', 'PT', 'PB', 'PAREA', 'PMAT', 'POBJ', 'PSIDE', 'T_V0', 'T_E1', 'T_E2',
                                                    'T_CDF', 'P_TOFF', 'P_TCNT')}
    hit, bh, seg = be.ctx.state_rays()
    rep['state_rays'] = {'hit': sha(hit), 'bin': sha(bh), 'seg': sha(seg)}
    ext = be.state_rays_ext()
    rep['ext'] = {k: sha(ext[k]) for k in ('hit', 'dbin', 'o', 'phit', 'wl')}
    rep['geometry_npz_records'] = {'hit': sha(be.npz['hit']), 'dbin': sha(be.npz['dbin'])}
    arrs = {}
    for bas in (H2_BASIS, SCALAR):
        nm = f'{bas.su}{bas.sv}{bas.az}{bas.ap}'
        ch = be.chart(bas)
        rep[f'chart_{nm}'] = {**{k: sha(getattr(ch, k)) for k in ('cen', 't', 'b', 'lo', 'hi', 'mass', 'active', 'raw_mass')},
                              'digest': ch.digest()}
        rel = be.relation(bas, dev=None)
        rep[f'relation_{nm}'] = {k: sha(getattr(rel, k)) for k in ('hit', 'dbin', 'rw', 'domain', 'hr', 'hs', 'ga')}
        rep[f'relation_{nm}']['sums'] = {k: float(getattr(rel, k).double().sum()) for k in ('hr', 'hs', 'ga')}
        rep[f'relation_{nm}']['prov_revision_geometry'] = rel.prov.revisions.get('geometry')
        del rel
    release_gpu(be)
    pm.mark('source_table_frames')
    model = be.load_native_model()
    rep['model_sha256_state_dict'] = C.sha256_state_dict(model.state_dict())
    gs = be.geostate(DEV)
    lights = {'scene': P.SceneLights(64), 'point': test_point_light()[0]}
    for ln, lt in lights.items():
        s, sig = be.source(lt, H2_BASIS)
        rep[f'source_{ln}'] = {'s': sha(s), 'sigma': sha(sig), 's_sum': float(s.astype(np.float64).sum()),
                               'sigma_sum': float(sig.astype(np.float64).sum())}
        B = model_table(model, gs, s)
        rep[f'table_{ln}'] = {'B': sha(B), 'sum': float(B.double().sum())}
        arrs[f's_{ln}'] = s; arrs[f'sigma_{ln}'] = sig; arrs[f'B_{ln}'] = B.cpu().numpy()
        fr = be.frame(lt, {'B': B}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED, frozen=False)
        rep[f'frame_{ln}_eager'] = {k: sha(v) for k, v in fr['components'].items()}
        rep[f'frame_{ln}_eager']['timing'] = fr['timing']
        for k, v in fr['components'].items():
            arrs[f'frame_{ln}_eager__{k}'] = v
    if kind == 'base':        # frozen launch program (base only), LAST so that the shared call sequence above is identical
        fr = be.frame(lights['scene'], {'B': torch.as_tensor(arrs['B_scene'], device=DEV)}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED,
                      frozen=True)
        rep['frame_scene_frozen'] = {k: sha(v) for k, v in fr['components'].items()}
        rep['frame_scene_frozen']['timing'] = fr['timing']
        for k, v in fr['components'].items():
            arrs[f'frame_scene_frozen__{k}'] = v
    rep['seconds'] = now() - t0
    rep['gpu'] = {**L.gpu_mem(), 'nvidia_smi_end_device_total_all_processes': nvsmi(), 'process': pm.stop()}
    np.savez(Path(out).with_suffix('.npz'), **arrs)
    jdump(Path(out).with_suffix('.json'), rep)
    return rep


def t0_compare(base_json, edit_json):
    a = json.loads(Path(base_json).read_text()); b = json.loads(Path(edit_json).read_text())
    za = np.load(Path(base_json).with_suffix('.npz')); zb = np.load(Path(edit_json).with_suffix('.npz'))
    out = {}

    def cmp(sec, keys=None):
        da, db = a[sec], b[sec]
        ks = keys or [k for k in da if isinstance(da[k], str) and k in db]
        return {k: da[k] == db[k] for k in ks}
    for sec in ('tables', 'state_rays', 'ext', 'chart_3333', 'chart_1111', 'relation_3333', 'relation_1111', 'source_scene',
                'source_point', 'table_scene', 'table_point'):
        out[sec] = cmp(sec)
    out['geometry_npz_vs_edit_records'] = {k: a['geometry_npz_records'][k] == b['geometry_npz_records'][k] for k in ('hit', 'dbin')}
    out['model_state_dict'] = a['model_sha256_state_dict'] == b['model_sha256_state_dict']
    out['frame_scene_edit_eager_vs_base_eager'] = cmp_frames(za, zb, 'frame_scene_eager', 'frame_scene_eager')
    out['frame_scene_edit_eager_vs_base_frozen'] = cmp_frames(za, zb, 'frame_scene_frozen', 'frame_scene_eager')
    out['frame_scene_base_frozen_vs_base_eager'] = cmp_frames(za, za, 'frame_scene_frozen', 'frame_scene_eager')
    out['frame_point_edit_vs_base'] = cmp_frames(za, zb, 'frame_point_eager', 'frame_point_eager')
    for ln in ('scene', 'point'):
        out[f'numeric_{ln}'] = {'s_max_abs': float(np.abs(za[f's_{ln}'] - zb[f's_{ln}']).max()),
                                'sigma_max_abs': float(np.abs(za[f'sigma_{ln}'] - zb[f'sigma_{ln}']).max()),
                                'B_rel_l1': rel_l1(zb[f'B_{ln}'], za[f'B_{ln}'])}
    flat = []

    def walk(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f'{p}.{k}')
        elif isinstance(o, bool):
            flat.append((p, o))
    walk({k: v for k, v in out.items() if not k.startswith('numeric') and k != 'frame_scene_base_frozen_vs_base_eager'}, 't0')
    out['all_bitwise'] = all(v for _, v in flat)
    out['not_bitwise'] = [p for p, v in flat if not v]
    return out


def cmp_frames(za, zb, pa, pb):
    r = {}
    for k in ('EMIT', 'E1', 'E2', 'HIGH_native'):
        x, y = za[f'{pa}__{k}'], zb[f'{pb}__{k}']
        r[k] = bool(np.array_equal(x, y))
        if not r[k]:
            r[f'{k}_rel_l1'] = rel_l1(y, x)
    return r


# ================================================================================================================ dynamics worker
def dyn(out):
    """Stage E (LR3) dev measurement in ONE process with the edit backend only: T0 state, T1 full rebuild, stale controls, return /
    fixed-pose rebuild instability, parameter identity, illumination change."""
    cap = cap_torch_memory()
    pm = ProcGpuMem()
    rep = {'versions': E.versions(), 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'torch_cap_gib': cap,
           'nvidia_smi_start_device_total_all_processes': nvsmi()}
    T = {}
    t = now()
    be = LR3EditBackend()
    T['init_s'] = now() - t
    pm.mark('T0_state')
    rep['init'] = {'timing': be.T, 'carrier_identity_b1_vs_mesh102': be.carrier_identity, 'records_T0': be.records_T0}
    poses, ids, steps = edit_poses(be.objs)
    be.mover_ids = ids
    R1, t1 = poses[ids[0]]
    rep['edit'] = {'id': EDIT_ID, 'steps_applied': steps, 'movers': [be.objs[k].sid for k in ids], 'R': R1.tolist(), 't': t1.tolist(),
                   'rotation_deg': float(np.degrees(np.arccos(np.clip((np.trace(R1) - 1) / 2, -1, 1)))),
                   'pivot_rule': 'moduleG129.compose: rotate about the T0 area-weighted triangle centroid of the movers moved by the current pose',
                   'protocol_sha256': C.sha256_file(PROTO129_PATH), 'mover_patches': int(np.isin(be.b1.tab.POBJ, ids).sum())}
    assert C.sha256_file(L.CKPT, normalise_eol=False) == L.CKPT_SHA, 'checkpoint sha'
    model = be.load_native_model()
    h_model0 = C.sha256_state_dict(model.state_dict())
    lights = P.SceneLights(64)

    # ---------------------------------------------------------------- T0
    t = now()
    s0 = be.full_state(lights, model)
    T['T0_full_state_s'] = now() - t
    sr0 = be.ctx.state_rays()
    ext0 = be.state_rays_ext()
    rep['T0'] = {'timing': s0['T'], 'state_rays_equal_ext': bool(np.array_equal(sr0[0], ext0['hit']) and np.array_equal(sr0[1], ext0['dbin'])),
                 'records_equal_stored_npz': be.records_T0['equal_stored_npz']}
    Bs_, Bt_, _ = be.integrated_scalar_tables(model, s0['gs'], s0['rel_1111'].to(DEV), s0['s'])
    rep['T0']['integrated_scalar_vs_native_table_rel_l1'] = rel_l1(Bs_ + Bt_, s0['B'])
    del Bs_, Bt_
    fr = {}
    t = now()
    fr['T0'] = be.frame(lights, {'B': s0['B']}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED)
    T['frame_T0_s'] = now() - t
    relH0 = s0['rel_3333']
    keep0 = {k: getattr(relH0, k).clone() for k in ('hit', 'dbin', 'hr', 'hs', 'ga')}
    gs0 = s0['gs']; B0 = s0['B']; sig0 = s0['sigma']; src0 = s0['s']
    del s0['rel_1111'], s0['rel_3333'], relH0
    release_gpu(be)

    # ---------------------------------------------------------------- T1 (full rebuild)
    pm.mark('T1_rebuild_and_checks')
    tp = be.set_pose(poses, 'T1')
    T['set_pose_T1'] = tp
    rep['T1_posed_checks'] = be.posed_checks()
    rep['T1_posed_checks']['WL129'] = wl129_posed_reference()
    rep['T1_chart_mass_check'] = be.chart_mass_check(H2_BASIS)
    release_gpu(be)
    t = now()
    sr1 = be.ctx.state_rays()
    T['state_rays_pt114a_T1_s'] = now() - t
    ext1 = be.state_rays_ext()
    rd, changed = relation_delta(be, ids, poses, sr0, sr1)
    rd['state_rays_equal_ext'] = bool(np.array_equal(sr1[0], ext1['hit']) and np.array_equal(sr1[1], ext1['dbin']))
    rep['T1_relation_delta'] = rd
    t = now()
    s1 = be.full_state(lights, model)
    T['T1_full_state_s'] = now() - t
    relH1 = s1['rel_3333']
    mov_patch = np.isin(be.b1.tab.POBJ, ids)
    rep['T1_functional_relation_change'] = functional_delta(be, relH1, keep0, changed, mov_patch)
    src1 = s1['s']
    da = np.abs(src1.astype(np.float64) - src0).reshape(be.N, -1).sum(1)
    n0 = np.abs(src0.astype(np.float64)).reshape(be.N, -1).sum(1)
    lit0 = n0 > 0
    ds = np.where(lit0, da / np.where(lit0, n0, 1.0), np.inf)
    ch_ = da > 0
    rep['T1_source_change'] = {'patches_s_changed': int(ch_.sum()), 'mover_patches_s_changed': int(ch_[mov_patch].sum()),
                               'stationary_patches_s_changed': int(ch_[~mov_patch].sum()),
                               'changed_patches_unlit_at_T0': {'mover': int((ch_ & ~lit0)[mov_patch].sum()),
                                                               'stationary': int((ch_ & ~lit0)[~mov_patch].sum())},
                               'stationary_rel_l1_q_lit_T0': qd(ds[~mov_patch & ch_ & lit0]), 'mover_rel_l1_q_lit_T0': qd(ds[mov_patch & lit0]),
                               's_total_rel_change': rel_l1(src1, src0),
                               'sigma_total_rel_change': rel_l1(s1['sigma'], sig0)}
    B1t = s1['B']
    gsm = be.geostate(DEV)
    gsm.hit, gsm.dbin = gs0.hit.clone(), gs0.dbin.clone()
    B_relsrc = model_table(model, gsm, src0)
    dB = ((B1t - B0).abs().sum((1, 2)) / B0.abs().sum((1, 2)).clamp(min=1e-30)).cpu().numpy()
    B0z = (B0.abs().sum((1, 2)) <= 1e-6).cpu().numpy()
    rep['T1_table_change'] = {'rebuilt_vs_T0_rel_l1': rel_l1(B1t, B0), 'per_patch_rel_l1_mover_q': qd(dB[mov_patch]),
                              'per_patch_rel_l1_stationary_q': qd(dB[~mov_patch]),
                              'stationary_patches_gt_1pct': int((dB[~mov_patch] > 0.01).sum()),
                              'stationary_patches_gt_10pct': int((dB[~mov_patch] > 0.10).sum()),
                              'patches_T0_table_sum_le_1e-6': int(B0z.sum()),
                              'stale_relsrc_vs_rebuilt_rel_l1': rel_l1(B_relsrc, B1t),
                              'note': 'native generator: tokens carry patch position / frame and the message rounds are global, so every '
                                      'patch table moves under any edit (descriptive)'}
    del relH1, s1['rel_1111'], s1['rel_3333']
    release_gpu(be)
    pm.mark('T1_frames')
    t = now()
    fr['T1_rebuilt'] = be.frame(lights, {'B': B1t}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED)
    T['frame_T1_s'] = now() - t
    fr['T1_stale_all'] = be.frame(lights, {'B': B0}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED)
    fr['T1_stale_relsrc'] = be.frame(lights, {'B': B_relsrc}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED)
    same_e = {nm: bool(np.array_equal(fr[nm]['components']['E1'], fr['T1_rebuilt']['components']['E1']) and
                       np.array_equal(fr[nm]['components']['E2'], fr['T1_rebuilt']['components']['E2'])) for nm in ('T1_stale_all', 'T1_stale_relsrc')}
    chg_pix = np.abs(fr['T1_rebuilt']['components']['E1'] - fr['T0']['components']['E1']).max(-1) > 0
    rep['T1_frames'] = {
        'means': {nm: comp_stats(f) for nm, f in fr.items()},
        'E1_E2_identical_across_T1_arms_same_seed': same_e,
        'stale_all_vs_rebuilt_HIGH': high_diff(fr['T1_stale_all'], fr['T1_rebuilt']),
        'stale_relsrc_vs_rebuilt_HIGH': high_diff(fr['T1_stale_relsrc'], fr['T1_rebuilt']),
        'stale_all_vs_rebuilt_HIGH_on_E1_changed_pixels': high_diff(fr['T1_stale_all'], fr['T1_rebuilt'], chg_pix),
        'E1_changed_pixels_T1_vs_T0_same_seed': int(chg_pix.sum()),
        'rebuilt_T1_vs_T0_HIGH': high_diff(fr['T1_rebuilt'], fr['T0']),
        'arms': {'T1_rebuilt': 'T1 relation + T1 source + T1 patch geometry in the generator',
                 'T1_stale_all': 'T0 table reused (T0 geometry / relation / source state); only the camera tracer sees T1',
                 'T1_stale_relsrc': 'T1 patch geometry in the generator, T0 relation records and T0 source'},
        'spp': FRAME_SPP, 'seed': FRAME_SEED}

    # ---------------------------------------------------------------- return to T0, fixed-pose rebuild
    release_gpu(be)
    pm.mark('return_and_fixed_pose')
    tp = be.set_pose(CA.identity_poses(len(be.objs)), 'T0_return')
    T['set_pose_return_s'] = {k: v for k, v in tp.items() if k != 'records'}
    srr = be.ctx.state_rays()
    rep['return_to_T0'] = {'hit_equal': bool(np.array_equal(srr[0], sr0[0])), 'bin_equal': bool(np.array_equal(srr[1], sr0[1])),
                           'seg_max_abs': float(np.max(np.abs(srr[2] - sr0[2]))),
                           'records_equal_stored_npz': bool(np.array_equal(be.npz['hit'], be.npz_stored['hit']) and
                                                            np.array_equal(be.npz['dbin'], be.npz_stored['dbin']))}
    rel_r = be.relation(H2_BASIS, dev=None)
    rep['return_to_T0']['functional_relation_bitwise_T0'] = {k: bool(torch.equal(getattr(rel_r, k), keep0[k])) for k in keep0}
    del rel_r
    be.set_pose(poses, 'T1_again')
    sr1b = be.ctx.state_rays()
    rdb, _ = relation_delta(be, ids, poses, sr1, sr1b)
    rep['fixed_pose_rebuild_T1_vs_T1'] = {k: rdb[k] for k in ('changed', 'changed_receiver_on_mover', 'changed_receiver_stationary',
                                                                'endpoint_coincident_changed_records_all', 'B1_tie_label_instability_records',
                                                                'surface_tie_changed_records', 'B1_tie_label_instability_object_pairs_top')}
    rep['fixed_pose_rebuild_T1_vs_T1']['seg_max_abs'] = float(np.max(np.abs(sr1b[2] - sr1[2])))
    rep['fixed_pose_rebuild_T1_vs_T1']['note'] = ('T1 -> T0 -> T1: same pose, acceleration structure rebuilt twice; any changed record is '
                                                  'tracer label instability, not a geometric dependency')

    # ---------------------------------------------------------------- illumination change (T0 geometry)
    release_gpu(be)
    pm.mark('illumination')
    be.set_pose(CA.identity_poses(len(be.objs)), 'T0')
    pl, s_item = test_point_light()
    t = now()
    sp, sigp = be.source(pl, H2_BASIS)
    T['point_source_s'] = now() - t
    gsT0 = be.geostate(DEV)
    t = now()
    Bp = model_table(model, gsT0, sp)
    sync(); T['point_table_s'] = now() - t
    t = now()
    fr['L_point'] = be.frame(pl, {'B': Bp}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED)
    T['frame_point_s'] = now() - t
    fr['L_point_stale_scene_table'] = be.frame(pl, {'B': B0}, spp=FRAME_SPP, b=FRAME_SPP, seed=FRAME_SEED)
    rep['illumination'] = {'light': pl, 'item': str(TEST_ITEM), 'light_index': TEST_LIGHT,
                           's_vs_item_rel_l1': rel_l1(sp, s_item), 's_bitwise_item': bool(np.array_equal(sp, s_item)),
                           'means': {nm: comp_stats(fr[nm]) for nm in ('L_point', 'L_point_stale_scene_table')},
                           'stale_vs_rebuilt_HIGH': high_diff(fr['L_point_stale_scene_table'], fr['L_point']),
                           'xri': 'XRI refuses point lights: RAW only for this edit',
                           'emit_note': 'EMIT reads the scene area emitter at the first camera hit; the V0 camera does not see it (EMIT == 0); '
                                        'the reference removes the area emitter for this lighting',
                           'table_vs_scene_light_rel_l1': rel_l1(Bp, B0)}
    h_model1 = C.sha256_state_dict(model.state_dict())
    rep['parameter_identity'] = {'checkpoint_file_sha256': L.CKPT_SHA, 'state_dict_sha256_before': h_model0, 'state_dict_sha256_after': h_model1,
                                 'identical': h_model0 == h_model1, 'requires_grad_any': any(p.requires_grad for p in model.parameters()),
                                 'note': 'model in eval(); tables under torch.no_grad(); no optimiser exists in this module'}
    save_frames(WORK / 'dyn_frames.npz', fr)
    rep['frames_npz'] = str(WORK / 'dyn_frames.npz')
    rep['timing'] = T
    rep['gpu'] = {**L.gpu_mem(), 'nvidia_smi_end_device_total_all_processes': nvsmi(), 'process': pm.stop()}
    jdump(out, rep)
    return rep


# ================================================================================================================ reference
def ref_scene(pose, light, res=(640, 360), optimize=False):
    """Mitsuba scene for the reference: scene_transgi.xml (Ref65 modified scene), optimize=False; T1 = ScenePoser at the edit pose;
    light 'point' = area emitter removed + point emitter (test light). Returns (scene, sensor, info)."""
    xml = Path(L.XML)
    info = {'xml': str(xml), 'xml_lf_sha256': C.sha256_file(xml), 'pose': pose, 'light': light, 'optimize': bool(optimize)}
    if light == 'scene':
        sc = mi.load_file(str(xml), resx=res[0], resy=res[1], optimize=optimize)
    else:
        pl, _ = test_point_light()
        txt = xml.read_text(encoding='utf8')
        n_area = len(re.findall(r'<emitter type="area">', txt))
        assert n_area == 1, f'expected one area emitter, found {n_area}'
        txt = re.sub(r'<emitter type="area">.*?</emitter>', '', txt, flags=re.S)
        p, rgb = pl[0]['pos'], pl[0]['rgb']
        em = (f'<emitter type="point"><point name="position" x="{p[0]!r}" y="{p[1]!r}" z="{p[2]!r}"/>'
              f'<rgb name="intensity" value="{rgb[0]!r}, {rgb[1]!r}, {rgb[2]!r}"/></emitter>')
        txt = txt.replace('</scene>', em + '\n</scene>')
        fr_ = mi.Thread.thread().file_resolver()
        fr_.prepend(str(xml.parent))
        sc = mi.load_string(txt, resx=res[0], resy=res[1], optimize=optimize)
        info.update(point_light=pl[0], area_emitter_removed=True, modified_xml_sha256=hashlib.sha256(txt.encode()).hexdigest())
    if pose == 'T1':
        objs = CA.objects_from_scene(sc, mi)
        poses, ids, steps = edit_poses(objs)
        X.ScenePoser(sc, objs).set(poses)
        info.update(movers=[objs[k].sid for k in ids], R=poses[ids[0]][0].tolist(), t=poses[ids[0]][1].tolist(), steps=steps)
    info['emitters'] = [type(e).__name__ for e in sc.emitters()]
    return sc, sc.sensors()[0], info


def render_passes(scene, sensor, max_depth, spp, seed, chunk):
    """transgi/reference.py render_passes statements (path integrator, per-launch seed seed * 1000003 + k, float64 accumulation),
    with the launch chunk as a parameter and per-launch timings."""
    integ = mi.load_dict({'type': 'path', 'max_depth': max_depth})
    acc = None; k = 0; done = 0; tl = []
    t0 = time.time()
    while done < spp:
        s = min(chunk, spp - done)
        ta = time.time()
        img = mi.render(scene, sensor=sensor, integrator=integ, spp=s, seed=seed * 1000003 + k)
        a = np.array(img, dtype=np.float64) * s
        tl.append((s, time.time() - ta))
        acc = a if acc is None else acc + a
        done += s; k += 1
    return (acc / spp).astype(np.float32), time.time() - t0, tl


def reference(scene, sensor, spp_total, max_depth=65, seeds=(11, 12), chunk=128):
    """transgi/reference.py reference statements: FULL (max_depth) and DI (2) with the same seeds (CRN), halves A / B."""
    half = spp_total // 2
    out, tm, launches = {}, {}, {}
    for name, md in (('full', max_depth), ('di', 2)):
        a, ta, la = render_passes(scene, sensor, md, half, seeds[0], chunk)
        b, tb, lb = render_passes(scene, sensor, md, half, seeds[1], chunk)
        out[name] = 0.5 * (a + b)
        out[name + '_A'], out[name + '_B'] = a, b
        tm[name + '_s'] = ta + tb
        launches[name] = la + lb
    out['gi'] = out['full'] - out['di']
    out['gi_A'] = out['full_A'] - out['di_A']
    out['gi_B'] = out['full_B'] - out['di_B']
    return out, tm, launches


def noise_rmse(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b) ** 2)) / 2)


def compare_to(img, ref, block=16, objmap=None):
    """Statistical agreement of two independent estimates (each with halves A / B): per-pixel variance of the mean estimated as
    (A - B)^2 / 4. Reports, per quantity: ratio mean(d^2) / mean(var_a + var_b) (1 if unbiased), channel-mean z, and the z-scores of
    block means (block x block pixels; SD ~ 1 and |z| > 3 fraction ~ 0.3 % if unbiased and the variance estimate is adequate)."""
    out = {}
    for q in ('full', 'di', 'gi'):
        a, b = img[q].astype(np.float64), ref[q].astype(np.float64)
        va = (img[q + '_A'].astype(np.float64) - img[q + '_B']) ** 2 / 4
        vb = (ref[q + '_A'].astype(np.float64) - ref[q + '_B']) ** 2 / 4
        d = a - b
        npx = d.shape[0] * d.shape[1]
        cm = d.reshape(-1, 3).mean(0); cse = np.sqrt((va + vb).reshape(-1, 3).sum(0)) / npx
        H, W = d.shape[0] // block * block, d.shape[1] // block * block
        bl = lambda x: x[:H, :W].reshape(H // block, block, W // block, block, 3)
        bd = bl(d).mean((1, 3)); bse = np.sqrt(bl(va + vb).sum((1, 3))) / block ** 2
        z = (bd / np.maximum(bse, 1e-300)).ravel()
        am, bm_ = a.mean(-1), b.mean(-1)
        pos = bm_ > 1e-6
        out[q] = {'mse_over_expected': float((d ** 2).mean() / max((va + vb).mean(), 1e-300)),
                  'median_pixel_ratio_channel_mean': float(np.median(am[pos] / bm_[pos])) if pos.any() else None,
                  'median_pixel_ratio_pixels': int(pos.sum()),
                  'channel_mean_diff': cm.tolist(), 'channel_mean_rel_diff': (cm / np.maximum(np.abs(b.reshape(-1, 3).mean(0)), 1e-300)).tolist(),
                  'channel_mean_z': (cm / np.maximum(cse, 1e-300)).tolist(),
                  'block_z_sd': float(z.std()), 'block_z_mean': float(z.mean()), 'block_abs_z_gt3_frac': float((np.abs(z) > 3).mean()),
                  'block_abs_z_gt5_frac': float((np.abs(z) > 5).mean()), 'blocks': int(z.size), 'block_px': block}
        if objmap is not None:                           # localisation: share of the summed difference per Ref65 object-map id
            dm, vm, bm = d.mean(-1), (va + vb).mean(-1), b.mean(-1)
            tot = dm.sum()
            rows = []
            for o in np.unique(objmap):
                m = objmap == o
                rows.append({'objmap_id': int(o), 'pixels': int(m.sum()), 'share_of_diff': float(dm[m].sum() / tot) if tot != 0 else None,
                             'rel_diff': float(dm[m].sum() / max(abs(bm[m].sum()), 1e-300)),
                             'z_approx': float(dm[m].sum() / max(np.sqrt(vm[m].sum()), 1e-300))})
            out[q]['by_objmap_top'] = sorted(rows, key=lambda r: -abs(r['z_approx']))[:6]
    return out


def primary_shape_map(scene, sensor, res):
    """Primary-hit shape index per pixel centre on THIS stack (the TransGI error_by_object.py ray statement: sensor.sample_ray(0, 0.5,
    pixel centre, aperture 0.5), -1 = miss) and the shape ids. Used to name Ref65 objmap ids (static_V0_objmap.npy was written by
    TransGI's own object index, whose id -> name table is not stored with Ref65)."""
    W, H = res
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    u = mi.Float(((xs + 0.5) / W).ravel().astype(np.float32)); v = mi.Float(((ys + 0.5) / H).ravel().astype(np.float32))
    ray, _ = sensor.sample_ray(0.0, 0.5, mi.Point2f(u, v), mi.Point2f(0.5, 0.5))
    si = scene.ray_intersect(mi.Ray3f(ray))
    key = dr.full(mi.Int32, -1, dr.width(u))
    shapes = list(scene.shapes())
    for i, sh in enumerate(shapes):
        key = dr.select(si.is_valid() & dr.eq(si.shape, mi.ShapePtr(sh)), mi.Int32(i), key)
    return np.asarray(key).reshape(H, W), [sh.id() for sh in shapes]


def objmap_names(objmap, shape_map, names):
    """Ref65 objmap id -> majority primary-hit shape of this stack over that id's pixels, with the agreement fraction."""
    rows = {}
    for o in np.unique(objmap):
        m = objmap == o
        sm = shape_map[m]
        vals, cnt = np.unique(sm, return_counts=True)
        j = int(np.argmax(cnt))
        rows[int(o)] = {'pixels': int(m.sum()), 'majority_shape': names[vals[j]] if vals[j] >= 0 else 'miss',
                        'majority_frac': float(cnt[j] / m.sum()),
                        'shapes': {(names[x] if x >= 0 else 'miss'): int(c) for x, c in sorted(zip(vals, cnt), key=lambda t: -t[1])[:4]}}
    return rows


def compare_npz(imgs, path):
    """Same-seed comparison with another run of this CLI (e.g. optimize=True vs False): bitwise / max abs / rel L1 per quantity."""
    z = np.load(path)
    out = {'npz': str(path)}
    for q in ('full', 'di', 'gi'):
        a, b = imgs[q].astype(np.float64), z[q].astype(np.float64)
        out[q] = {'bitwise': bool(np.array_equal(imgs[q], z[q])), 'max_abs': float(np.abs(a - b).max()),
                  'rel_l1': float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300)),
                  'channel_mean_rel_diff': ((a - b).reshape(-1, 3).mean(0) / np.maximum(np.abs(b.reshape(-1, 3).mean(0)), 1e-300)).tolist()}
    return out


def ref_main(a):
    t_all = now()
    dr.eval(mi.Float(0.0)); dr.sync_thread()             # CUDA context exists before the process counter is sampled
    pm = ProcGpuMem()
    info = {'versions': {'mitsuba': mi.__version__, 'drjit': dr.__version__},
            'nvidia_smi_start_device_total_all_processes': nvsmi(), 'code_sha256': code_sha(),
            'settings': {'spp_total': a.spp, 'seeds': list(a.seeds), 'chunk': a.chunk, 'max_depth': a.max_depth, 'di_max_depth': 2,
                         'res': list(a.res), 'integrator': 'mitsuba stock path (scene sensor: independent sampler, box filter)',
                         'crn_full_di': True, 'optimize': bool(a.optimize), 'ref65_settings': REF65_SETTINGS}}
    if a.pose == 'T0' and a.light == 'scene' and tuple(a.seeds) == REF65_SETTINGS['seeds'] and a.compare_ref65:
        print('WARNING: Ref65 seeds with --compare-ref65: the two estimates are not independent', flush=True)
    t = now()
    sc, sensor, si = ref_scene(a.pose, a.light, tuple(a.res), optimize=a.optimize)
    info['scene'] = si; info['load_s'] = now() - t
    sens_p = mi.traverse(sensor)
    info['sensor'] = {'class': str(sensor).split('[')[0], 'sampler': str(sensor.sampler()).split('[')[0],
                      'film_size': list(sensor.film().crop_size()), 'rfilter': str(sensor.film().rfilter()).split('[')[0], 'x_fov': float(np.asarray(sens_p['x_fov']).ravel()[0]) if 'x_fov' in sens_p else None}
    if a.warmup:
        t = now()
        for md in (a.max_depth, 2):
            render_passes(sc, sensor, md, min(a.chunk, 16), 999, a.chunk)
        info['warmup_s'] = now() - t
    pm.mark('render')
    imgs, tm, launches = reference(sc, sensor, a.spp, a.max_depth, tuple(a.seeds), a.chunk)
    info['timings'] = tm
    info['launches'] = {k: [[int(s), float(x)] for s, x in v] for k, v in launches.items()}
    per_spp = {}
    for k, v in launches.items():
        steady = v[1:] if len(v) > 1 else v
        per_spp[k] = sum(x for _, x in steady) / max(sum(s for s, _ in steady), 1)
    info['seconds_per_spp_steady'] = per_spp
    info['projected_65536_spp_s_short_run'] = {
        'full': per_spp['full'] * 65536, 'di': per_spp['di'] * 65536, 'total': (per_spp['full'] + per_spp['di']) * 65536,
        'rule': 'steady-state seconds per spp of THIS short run (first launch of each quantity excluded) x 65536; a point estimate '
                'from a few ~0.1 s launches, varies by 15-30 % between runs: use projected_65536_spp_s_range'}
    if a.timing_reps:
        pm.mark('timing_reps')
        reps = []
        for r in range(a.timing_reps):
            _, tm_r, la_r = reference(sc, sensor, a.timing_spp, a.max_depth, (a.seeds[0] + 1000 + r, a.seeds[1] + 1000 + r), a.chunk)
            tot = tm_r['full_s'] + tm_r['di_s']
            reps.append({'spp': a.timing_spp, 'launches': len(la_r['full']) + len(la_r['di']), 'full_s': tm_r['full_s'], 'di_s': tm_r['di_s'],
                         'projected_65536_full_s': tm_r['full_s'] / a.timing_spp * 65536,
                         'projected_65536_di_s': tm_r['di_s'] / a.timing_spp * 65536,
                         'projected_65536_total_s': tot / a.timing_spp * 65536})
            dr.flush_malloc_cache()
        info['timing_reps'] = reps
        tots = [r_['projected_65536_total_s'] for r_ in reps]
        info['projected_65536_spp_s_range'] = {
            'total_min': min(tots), 'total_max': max(tots), 'total_median': float(np.median(tots)),
            'full_min': min(r_['projected_65536_full_s'] for r_ in reps), 'full_max': max(r_['projected_65536_full_s'] for r_ in reps),
            'di_min': min(r_['projected_65536_di_s'] for r_ in reps), 'di_max': max(r_['projected_65536_di_s'] for r_ in reps),
            'rule': f'{a.timing_reps} repeats of a {a.timing_spp}-spp FULL + DI render (after warm-up and the main render, other seeds), '
                    'whole-render wall time / spp x 65536; shared GPU: other processes may load it; not validated at full spp'}
    pm.mark('post')
    info['noise_rmse'] = {k: noise_rmse(imgs[k + '_A'], imgs[k + '_B']) for k in ('full', 'di', 'gi')}
    info['noise_rmse_projected_65536'] = {k: v * math.sqrt(a.spp / 65536) for k, v in info['noise_rmse'].items()}
    info['mean'] = {k: imgs[k].mean((0, 1)).tolist() for k in ('full', 'di', 'gi')}
    if a.compare_ref65:
        z = np.load(REF65_NPZ)
        ref = {k: z[k] for k in z.files}
        rj = json.loads(REF65_JSON.read_text())
        info['ref65'] = {'npz': str(REF65_NPZ), 'spp_total': rj['spp_total'], 'seeds': rj['seeds'], 'max_depth': rj['max_depth'],
                         'mitsuba': rj['mitsuba'], 'gpu': rj['gpu'], 'scene_sha256': rj['scene_manifest']['modified_sha256'],
                         'scene_sha_equal': rj['scene_manifest']['modified_sha256'] == si['xml_lf_sha256'], 'noise_rmse': rj['noise_rmse'],
                         'timings_3090': rj['timings']}
        om = REF_DIR / 'static_V0_objmap.npy'
        objmap = np.load(om) if om.exists() else None
        info['vs_ref65'] = compare_to(imgs, ref, objmap=objmap)
        if objmap is not None:
            smap, names = primary_shape_map(sc, sensor, tuple(a.res))
            info['ref65_objmap_names'] = objmap_names(objmap, smap, names)
            info['ref65_objmap_names_rule'] = ('Ref65 objmap id -> majority primary-hit shape id of this stack (pixel-centre rays, '
                                               'TransGI error_by_object.py statement) over the id\'s pixels; majority_frac = agreement')
        info['vs_ref65_note'] = ('objmap ids are those of static_V0_objmap.npy; z_approx uses the channel-mean per-pixel variance '
                                 'estimate (A - B)^2 / 4 of both estimates; block_abs_z_gt3_frac / gt5 next to block_z_sd show whether a '
                                 'large SD comes from a few blocks')
    if a.compare_npz:
        info['vs_npz'] = compare_npz(imgs, a.compare_npz)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.no_images:
        np.savez_compressed(out.with_suffix('.npz'), **imgs)
        info['npz'] = str(out.with_suffix('.npz'))
    info['nvidia_smi_end_device_total_all_processes'] = nvsmi()
    info['gpu_process'] = pm.stop()
    info['seconds'] = now() - t_all
    jdump(out.with_suffix('.json'), info)
    print(json.dumps({k: info.get(k) for k in ('timings', 'projected_65536_spp_s_range', 'noise_rmse', 'mean')}, indent=1), flush=True)
    return info


# ================================================================================================================ selftest
def _run(args, log, timeout):
    t = now()
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    with open(log, 'w', encoding='utf8') as f:
        try:
            p = subprocess.run([sys.executable, str(Path(__file__).resolve())] + args, stdout=f, stderr=subprocess.STDOUT, env=env,
                               timeout=timeout, cwd=str(REPO))
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    return {'args': args, 'returncode': rc, 'seconds': now() - t, 'log': str(log)}


def selftest(out_json, ref_spp=1024, ref_spp_other=512, keep_npz=False, timing_reps=3, timing_spp=4096):
    WORK.mkdir(parents=True, exist_ok=True)
    res = {'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'code_sha256': code_sha(), 'python': sys.executable,
           'nvidia_smi_start_device_total_all_processes': nvsmi()}
    runs = {}
    gpu = {}

    def save():
        jdump(out_json, res)
    # (2) T0 parity: two processes, one backend each, identical call sequence
    for f in WORK.glob('*.json'):                        # no stale worker output can be read as this run's result
        f.unlink()
    for kind in ('base', 'edit'):
        runs[f't0_{kind}'] = _run(['t0dump', '--backend', kind, '--out', str(WORK / f't0_{kind}.json')], WORK / f't0_{kind}.log', 900)
    res['runs'] = runs; res['gpu_process'] = gpu; save()
    for kind in ('base', 'edit'):
        try:
            gpu[f't0_{kind}'] = json.loads((WORK / f't0_{kind}.json').read_text())['gpu']
        except Exception as e:                           # noqa: BLE001
            gpu[f't0_{kind}'] = {'error': repr(e)}
    try:
        res['T0_check'] = t0_compare(WORK / 't0_base.json', WORK / 't0_edit.json')
        eb = json.loads((WORK / 't0_edit.json').read_text())
        bb = json.loads((WORK / 't0_base.json').read_text())
        res['T0_check']['edit_backend_carrier_identity'] = eb.get('carrier_identity_b1_vs_mesh102')
        res['T0_check']['edit_backend_records_T0'] = eb.get('records_T0')
        res['T0_check']['timing'] = {'base_worker_s': bb['seconds'], 'base_init_s': bb['init_s'], 'edit_worker_s': eb['seconds'],
                                     'edit_init_s': eb['init_s'], 'edit_init_parts': eb.get('timing_init')}
    except Exception as e:                               # noqa: BLE001
        res['T0_check'] = {'error': repr(e)}
    if not keep_npz:
        for kind in ('base', 'edit'):
            (WORK / f't0_{kind}.npz').unlink(missing_ok=True)
    save()
    # (3) + (1) + (5) dynamics / illumination: edit backend alone
    runs['dyn'] = _run(['dyn', '--out', str(WORK / 'dyn.json')], WORK / 'dyn.log', 900)
    try:
        res['dynamics'] = json.loads((WORK / 'dyn.json').read_text())
        gpu['dyn'] = res['dynamics']['gpu']
    except Exception as e:                               # noqa: BLE001
        res['dynamics'] = {'error': repr(e)}
        gpu['dyn'] = {'error': repr(e)}
    save()
    # (4) + (5) references: reduced-spp smokes, one process each; timing repeats for the projection range; optimize probe
    tr = ['--timing-reps', str(timing_reps), '--timing-spp', str(timing_spp)]
    t0args = ['--pose', 'T0', '--light', 'scene', '--spp', str(ref_spp), '--seeds', '1101', '1102', '--compare-ref65']
    refs = {'T0_scene_vs_ref65': t0args + tr,
            'T1_scene': ['--pose', 'T1', '--light', 'scene', '--spp', str(ref_spp_other), '--seeds', '1201', '1202'] + tr,
            'T0_point': ['--pose', 'T0', '--light', 'point', '--spp', str(ref_spp_other), '--seeds', '1301', '1302'] + tr,
            'T0_scene_optimize_true_probe': t0args + ['--optimize', '--compare-npz', str(WORK / 'ref_T0_scene_vs_ref65.npz'), '--no-images']}
    res['reference_smoke'] = {}
    for nm, args in refs.items():
        runs[f'ref_{nm}'] = _run(['ref', '--out', str(WORK / f'ref_{nm}.json'), '--warmup'] + args, WORK / f'ref_{nm}.log', 300)
        try:
            res['reference_smoke'][nm] = json.loads((WORK / f'ref_{nm}.json').read_text())
            gpu[f'ref_{nm}'] = {'process': res['reference_smoke'][nm]['gpu_process']}
        except Exception as e:                           # noqa: BLE001
            res['reference_smoke'][nm] = {'error': repr(e)}
            gpu[f'ref_{nm}'] = {'error': repr(e)}
        save()
    finish(res)
    res['nvidia_smi_end_device_total_all_processes'] = nvsmi()
    save()
    return res


def finish(res):
    try:
        res['checks'] = checks(res)
    except Exception as e:                               # noqa: BLE001
        res['checks'] = [{'name': 'checks evaluation', 'value': repr(e), 'pass': False, 'kind': 'test'}]
    try:
        res['summary'] = summary(res)
    except Exception as e:                               # noqa: BLE001
        res['summary'] = {'error': repr(e)}
    res['selftest_failures'] = [c for c in res['checks'] if c['kind'] == 'test' and not c['pass']] + \
        [{'name': f'run {k}', 'value': v['returncode']} for k, v in res.get('runs', {}).items() if v['returncode'] != 0]
    return res


def summary(res):
    """Numbers to quote (copied from the worker artifacts, no new computation)."""
    out = {}
    d = res.get('dynamics', {})
    if 'T1_functional_relation_change' in d:
        out['relation_change_native_vs_functional'] = d['T1_functional_relation_change']['changed_counts']
        rd = d['T1_relation_delta']
        out['label_instability'] = {k: rd[k] for k in ('B1_tie_label_instability_records', 'B1_tie_label_instability_receivers',
                                                       'B1_tie_label_instability_invalidated', 'B1_tie_label_instability_not_invalidated',
                                                       'B1_tie_label_instability_object_pairs_top',
                                                       'B1_tie_label_instability_not_invalidated_object_pairs_top')}
        out['dyn_init_s'] = d['timing']['init_s']
    tc = res.get('T0_check', {}).get('timing')
    if tc:
        out['t0dump_timing'] = tc
    out['gpu_process_peak_mib'] = {k: (v.get('process') or {}).get('peak_mib') for k, v in res.get('gpu_process', {}).items()}
    out['gpu_torch_max_reserved_mib'] = {k: v.get('torch_max_reserved_mib') for k, v in res.get('gpu_process', {}).items()
                                         if 'torch_max_reserved_mib' in v}
    out['reference_projection_65536_spp_s'] = {nm: {'range': r.get('projected_65536_spp_s_range'),
                                                    'short_run_point': r.get('projected_65536_spp_s_short_run')}
                                               for nm, r in res.get('reference_smoke', {}).items() if 'timing_reps' in r}
    rs = res.get('reference_smoke', {}).get('T0_scene_vs_ref65', {})
    if 'vs_ref65' in rs:
        v = rs['vs_ref65']
        out['vs_ref65'] = {q: {k: v[q][k] for k in ('channel_mean_z', 'channel_mean_rel_diff', 'block_z_sd', 'block_abs_z_gt3_frac',
                                                   'block_abs_z_gt5_frac', 'median_pixel_ratio_channel_mean', 'mse_over_expected')}
                           for q in ('full', 'di', 'gi')}
        out['vs_ref65_di_by_objmap_top'] = v['di'].get('by_objmap_top')
        nm = rs.get('ref65_objmap_names') or {}
        out['ref65_objmap_names_of_di_top'] = {r['objmap_id']: nm.get(str(r['objmap_id']), nm.get(r['objmap_id']))
                                               for r in (v['di'].get('by_objmap_top') or [])[:3]}
    pr = res.get('reference_smoke', {}).get('T0_scene_optimize_true_probe', {})
    if 'vs_npz' in pr:
        out['optimize_true_vs_false_same_seeds'] = pr['vs_npz']
    return out


def checks(res):
    """Named checks with exact values. kind 'test' = can fail on a defect; 'plumbing' = holds by construction (reported, not evidence);
    'descriptive' = a measured property reported for the record, not a pass / fail criterion of this selftest. A missing or failed
    input group adds an explicit failing test (no group is skipped silently)."""
    out = []

    def add(name, value, ok, kind='test'):
        out.append({'name': name, 'value': value, 'pass': bool(ok), 'kind': kind})
    t0 = res.get('T0_check', {})
    if 'all_bitwise' in t0:
        add('T0 edit backend vs LR3Backend (separate processes): tables / records / chart / relation / source / table / frames bitwise',
            {'not_bitwise': t0['not_bitwise']}, t0['all_bitwise'])
        add('T0 B1 carrier tables == mesh102 MeshGeom tables (bitwise)', t0.get('edit_backend_carrier_identity'),
            all((t0.get('edit_backend_carrier_identity') or {'x': False}).values()))
        add('T0 recomputed records == stored geometry.npz', (t0.get('edit_backend_records_T0') or {}).get('equal_stored_npz'),
            all(((t0.get('edit_backend_records_T0') or {}).get('equal_stored_npz') or {'x': False}).values()))
    else:
        add('T0 parity evaluated', t0.get('error', 'T0_check missing'), False)
    d = res.get('dynamics', {})
    if 'T1_posed_checks' in d:
        pc = d['T1_posed_checks']
        w = pc.get('WL129', {})
        tol = w.get('tolerances_predeclared', {})
        add('T1 GPU vs CPU B1 lookup agreement', pc['lookup'], pc['lookup']['disagree'] == 0)
        add('T1 posed plane distance <= WL129 predeclared tolerance (apf129.json acceptance.tolerances.posed_plane_dist_max_m)',
            {'value_m': pc['posed_plane_dist_max_m'], 'tolerance_m': tol.get('posed_plane_dist_max_m')},
            tol.get('posed_plane_dist_max_m') is not None and pc['posed_plane_dist_max_m'] <= tol['posed_plane_dist_max_m'])
        st = w.get('stored_posed', {})
        add('T1 posed plane distance and barycentric excess == WL129 stored values for the same pose (diagG_sofa.json steps.2.B1.posed; '
            'check added after review)',
            {'this': [pc['posed_plane_dist_max_m'], pc['posed_bary_excess_max']], 'WL129': [st.get('plane_dist_max_m'), st.get('bary_excess_max')]},
            bool(st) and pc['posed_plane_dist_max_m'] == st.get('plane_dist_max_m') and pc['posed_bary_excess_max'] == st.get('bary_excess_max'))
        add('T1 posed barycentric excess <= WL129 predeclared 1e-5 (known WL129 contract failure on the sofa slivers; not a selftest '
            'criterion)', {'value': pc['posed_bary_excess_max'], 'tolerance': tol.get('posed_bary_excess_max')},
            tol.get('posed_bary_excess_max') is not None and pc['posed_bary_excess_max'] <= tol['posed_bary_excess_max'], 'descriptive')
        add('T1 frame transport error == 0 and area identical', [pc['frame_transport_err_max'], pc['area_identical']],
            pc['frame_transport_err_max'] == 0 and pc['area_identical'], 'plumbing')
        cm = d['T1_chart_mass_check']
        add('T1 chart masses pose-invariant (re-integrated on posed pieces; max abs diff mover / stationary <= 1e-9)',
            [cm['tilde_mass_max_abs_diff_mover'], cm['tilde_mass_max_abs_diff_stationary'], cm['raw_mass_max_abs_diff_mover']],
            max(cm['tilde_mass_max_abs_diff_mover'], cm['tilde_mass_max_abs_diff_stationary'], cm['raw_mass_max_abs_diff_mover']) <= 1e-9
            and cm['active_set_equal'])
        add('T1 stationary chart rows bitwise T0', cm['stationary_chart_rows_bitwise_T0'], cm['stationary_chart_rows_bitwise_T0'], 'plumbing')
        rd = d['T1_relation_delta']
        add('T1 pt114a state_rays == extended state rays (hit / bin)', rd['state_rays_equal_ext'], rd['state_rays_equal_ext'])
        add('T1 relation records changed (> 0; cannot fail once the sofa moves)', rd['changed'], rd['changed'] > 0, 'descriptive')
        fd = d['T1_functional_relation_change']
        fu = fd['unchanged_records_stationary_receiver_stationary_sender']
        add('T1 functional records (hr / hs / ga) bitwise T0 on unchanged stationary-receiver / stationary-sender records', fu,
            fu['hr_bitwise_T0'] and fu['hs_bitwise_T0'] and fu['ga_bitwise_T0'])
        cc = fd['changed_counts']
        add('T1 functional relation change vs native (records / receivers; D_T(functional) >= D_T(native) holds by construction)',
            {'native': cc['native_hit_dbin'], 'functional_bitwise': cc['functional_bitwise']}, cc['D_T_functional_ge_D_T_native'], 'plumbing')
        add('fixed-pose rebuild (T1 -> T0 -> T1) changes no record', d['fixed_pose_rebuild_T1_vs_T1']['changed'],
            d['fixed_pose_rebuild_T1_vs_T1']['changed'] == 0)
        rt = d['return_to_T0']
        add('return to T0: records bitwise T0', rt, rt['hit_equal'] and rt['bin_equal'] and all(rt['functional_relation_bitwise_T0'].values()))
        add('T1 E1 / E2 identical across rebuilt / stale arms (same seed, same geometry)', d['T1_frames']['E1_E2_identical_across_T1_arms_same_seed'],
            all(d['T1_frames']['E1_E2_identical_across_T1_arms_same_seed'].values()))
        add('stale_all differs from rebuilt in HIGH (> 0; cannot fail once B changes)', d['T1_frames']['stale_all_vs_rebuilt_HIGH']['rel_l1'],
            d['T1_frames']['stale_all_vs_rebuilt_HIGH']['rel_l1'] > 0, 'descriptive')
        pi = d['parameter_identity']
        add('frozen model parameters identical before / after', [pi['state_dict_sha256_before'], pi['state_dict_sha256_after']], pi['identical'])
        add('T0 integrated scalar path == native table (rel L1 <= 1.3e-7)', d['T0']['integrated_scalar_vs_native_table_rel_l1'],
            d['T0']['integrated_scalar_vs_native_table_rel_l1'] <= 1.3e-7)
    else:
        add('dynamics evaluated', d.get('error', 'dynamics missing'), False)
    rs = res.get('reference_smoke', {}).get('T0_scene_vs_ref65', {})
    if 'vs_ref65' in rs:
        v = rs['vs_ref65']
        zmax = max(abs(z) for q in ('full', 'di', 'gi') for z in v[q]['channel_mean_z'])
        add('T0 reference smoke vs Ref65: channel-mean |z| <= 4 (full / di / gi)', {q: v[q]['channel_mean_z'] for q in v}, zmax <= 4)
        add('T0 reference smoke vs Ref65: block z SD in [0.8, 1.25] (full / di / gi)',
            {q: {'sd': v[q]['block_z_sd'], 'abs_z_gt3_frac': v[q]['block_abs_z_gt3_frac'], 'abs_z_gt5_frac': v[q]['block_abs_z_gt5_frac']}
             for q in v}, all(0.8 <= v[q]['block_z_sd'] <= 1.25 for q in v))
        add('Ref65 scene sha equals the loaded XML', rs['ref65']['scene_sha_equal'], rs['ref65']['scene_sha_equal'], 'plumbing')
    else:
        add('Ref65 comparison evaluated', rs.get('error', 'T0_scene_vs_ref65 missing'), False)
    pr = res.get('reference_smoke', {}).get('T0_scene_optimize_true_probe', {})
    if 'vs_npz' in pr:
        add('optimize=True vs optimize=False reference, same seeds: bitwise (probe of one DI-offset explanation)',
            {q: {k: pr['vs_npz'][q][k] for k in ('bitwise', 'max_abs', 'rel_l1')} for q in ('full', 'di', 'gi')},
            all(pr['vs_npz'][q]['bitwise'] for q in ('full', 'di', 'gi')), 'descriptive')
    else:
        add('optimize probe evaluated', pr.get('error', 'probe missing'), False)
    for nm, g in res.get('gpu_process', {}).items():
        pk = (g.get('process') or {}).get('peak_mib')
        add(f'GPU whole-process peak <= {GPU_PROCESS_LIMIT_MIB} MiB: {nm} (Windows per-process dedicated counter, 1 s sampling)',
            {'peak_mib': pk, 'samples': (g.get('process') or {}).get('samples'), 'torch_max_reserved_mib': g.get('torch_max_reserved_mib'),
             'error': g.get('error') or (g.get('process') or {}).get('error')},
            pk is not None and pk <= GPU_PROCESS_LIMIT_MIB)
    return out


# ================================================================================================================ CLI
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', default=None, choices=[None, 'ref', 't0dump', 'dyn'])
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--backend', default='edit', choices=['base', 'edit'])
    ap.add_argument('--pose', default='T0', choices=['T0', 'T1'])
    ap.add_argument('--light', default='scene', choices=['scene', 'point'])
    ap.add_argument('--spp', type=int, default=512)
    ap.add_argument('--seeds', type=int, nargs=2, default=list(REF65_SETTINGS['seeds']))
    ap.add_argument('--chunk', type=int, default=128)
    ap.add_argument('--max-depth', type=int, default=REF65_SETTINGS['max_depth'])
    ap.add_argument('--res', type=int, nargs=2, default=list(REF65_SETTINGS['res']))
    ap.add_argument('--compare-ref65', action='store_true')
    ap.add_argument('--warmup', action='store_true')
    ap.add_argument('--no-images', action='store_true')
    ap.add_argument('--ref-spp', type=int, default=1024)
    ap.add_argument('--keep-npz', action='store_true')
    ap.add_argument('--optimize', action='store_true', help='load the reference scene with optimize=True (default False, as Ref65)')
    ap.add_argument('--compare-npz', default=None, help='same-seed comparison with another ref output npz')
    ap.add_argument('--timing-reps', type=int, default=0, help='repeat a --timing-spp render N times for the projection range')
    ap.add_argument('--timing-spp', type=int, default=4096)
    ap.add_argument('--recheck', action='store_true', help='re-evaluate checks() on the stored selftest JSON (no GPU work)')
    a = ap.parse_args()
    rc = 0
    if a.cmd == 'ref':
        ref_main(a)
    elif a.cmd == 't0dump':
        t0dump(a.backend, a.out)
    elif a.cmd == 'dyn':
        dyn(a.out)
    elif a.recheck:
        pth = Path(a.out or OUT / 'lr3_edit132_selftest.json')
        r = json.loads(pth.read_text())
        finish(r)
        r['rechecked'] = time.strftime('%Y-%m-%d %H:%M:%S')
        r['recheck_code_sha256'] = code_sha()['lr3_edit132']
        jdump(pth, r)
        print(json.dumps(r['selftest_failures'], indent=1, default=L._json_default))
        rc = 1 if r['selftest_failures'] else 0
    elif a.selftest:
        r = selftest(Path(a.out or OUT / 'lr3_edit132_selftest.json'), ref_spp=a.ref_spp, keep_npz=a.keep_npz)
        print(json.dumps(r['checks'], indent=1, default=L._json_default))
        if r['selftest_failures']:
            print('SELFTEST FAILURES:', json.dumps(r['selftest_failures'], indent=1, default=L._json_default), flush=True)
            rc = 1
    sys.stdout.flush()
    os._exit(rc)
