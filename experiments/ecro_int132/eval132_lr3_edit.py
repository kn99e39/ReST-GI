"""WL132 Stage E, LR3 frozen-weight edits (protocol int132_v1 stages.E E_LR3_geo / E_LR3_light, verdict V13 inputs; new stack:
rest_rt117_venv + env117 -> Mitsuba 3.9.1). Evaluation code: implements the frozen rules without discretion; every reading of an
ambiguous clause is listed in INTERPRETATIONS and copied into the output JSON.

Edits (frozen weights, no retraining, no optimiser exists in this module):
  E_LR3_geo    Sofa_0001 at the cumulative pose of WL129 sofa_consecutive steps 0-2 (lr3_edit132.edit_poses, unchanged); FULL
               rebuild with the B1 object-frame lookup (lr3_edit132.LR3EditBackend.set_pose: posed tables, transported charts,
               recomputed relation records; then relation / source / GeoState / generator tables at the pose).
               Arms: C3 = train132 h2 seed 13201, C3s = train132 scalar seed 13201 (model.pt of each run, frozen).
  E_LR3_light  gen114a test item g000 point light 0 replacing the scene emitter (lr3_edit132.test_point_light), T0 geometry; RAW only.

States per arm (tables = train132 code path: ECROH2.factors -> train132.apply_functional statements (core132.node_activations,
core132.flight per receiver block, core132.tail) -> core132.outgoing_coeffs (lr3_132.outgoing_coeffs_blocked) /
core132.bin_mean_tables; read at x2 by lr3_132.LR3Backend.frame {'b_single', 'tail', 'chart'}):
  T0            T0 relation (H2 basis, = the training relation file, checked bitwise), T0 source (scene emitter), T0 GeoState
  T1_rebuilt    T1 relation records + functional records, T1 source, T1 GeoState (patch geometry + records)
  T1_stale      stale state = T0 relation / source reused (protocol 'T0 relation / source reused'): T1 patch geometry in the
                generator, T0 relation records (GeoState hit / dbin and the functional relation) and the T0 source (s, sigma)
  T1_stale_all  descriptive second control: the complete T0 tables (generator on T0 geometry); only the camera sees T1
  L_point       T0 geometry, point-light source (s, sigma) rebuilt; L_point_stale (descriptive): T0 scene-emitter tables, point light
Frames: V0 640 x 360 (scene sensor), 2 halves x 512 spp, launch seeds 5001 / 5002 (pt114a / LR3Backend.frame launch rule
seed * 1000003 + launch), b = 4 spp per launch (WL114C eval114a.readout), GI_est = E2 + HIGH (HIGH = HIGH_single + HIGH_tail).

  python -B eval132_lr3_edit.py --out DIR --ref-t0 T0_scene.npz --ref-t1 T1_scene.npz --ref-point T0_point.npz
         [--c3-ckpt PATH] [--c3s-ckpt PATH] [--dev] [--spp N] [--torch-cap-gib G]
  python -B eval132_lr3_edit.py --make-dev-fixtures DIR      (dev only: native F_10202 trunk + seeded phi head in train132 format)
Exit: 0 ran and every internal check passed, 1 ran and an internal check failed, 2 error.
"""
from __future__ import annotations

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
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import lr3_edit132 as LE  # noqa: E402  (imports lr3_132 -> env117 -> Mitsuba 3.9.1 before anything else)

L = LE.L
C, P, CA, mi, dr = LE.C, LE.P, LE.CA, LE.mi, LE.dr
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train132 as TR  # noqa: E402  (torch only; shares core132 with lr3_132)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = L.DEV
H2_BASIS, SCALAR = L.H2_BASIS, C.SCALAR
MODULE = 'lr3edit'
PROTOCOL = HERE / 'protocol' / 'protocol132.json'
SOURCES132 = HERE / 'protocol' / 'sources132.json'
TRAIN_ROOT = REPO / 'results' / 'int132' / 'primary' / 'train'
DEFAULT_CKPT = {'C3': TRAIN_ROOT / 'lr3_h2_s13201' / 'model.pt', 'C3s': TRAIN_ROOT / 'lr3_scalar_s13201' / 'model.pt'}
ARM_SPEC = {'C3': {'train_arm': 'h2', 'basis': H2_BASIS, 'seed': 13201}, 'C3s': {'train_arm': 'scalar', 'basis': SCALAR, 'seed': 13201}}
PRIMARY_ARM = 'C3'
TRAIN_RELATION = REPO / 'results' / 'int132' / 'relation132_lr3.pt'
# protocol constants (stages.C.metrics.frames / stages.E / verdicts.V13)
FRAME_SEEDS = (5001, 5002)
FRAME_SPP_HALF = 512
FRAME_B = 4
FRAME_RES = (640, 360)
REF_SPP = 65536
REF_MAX_DEPTH = 65
CHANGE_K = 3.0             # changed region: |ref_T1 - ref_T0| > 3 x pooled half-difference noise
SE_K = 2.0                 # geometry edit: paired-halves difference > 2 SE
LIGHT_RATIO_MAX = 1.25     # light edit: rebuilt-state GI error ratio T1 / T0 <= 1.25
DEV_SPP_HALF = 16
DEV_TORCH_CAP_GIB = 2.25

INTERPRETATIONS = [
    'Arms: V13 is stated per edit, the LR3 edits name both C3 (seed 13201) and C3s (seed 13201). The edit pass flag is decided on '
    'C3 (the integrated learned H2 arm, the subject of the framework; the D01 edits name D3 only); the same rule evaluated on C3s is '
    'reported as a control flag (pass_rule_C3s) and does not enter the edit pass flag.',
    'Parameter identity per edit = sha256 of the state dict (core132.sha256_state_dict) equal before (after loading) and after all '
    'evaluation, for EVERY model used in that edit (C3 and C3s); the match with the trainer\'s model_meta.json param_sha256 is reported '
    'separately (internal check), not part of the identity clause.',
    'Frame error metric: the Stage C primary frame metric, GI LDR RMSE (WL114C / metrics102 ldr(x) = clip(x, 0, 1)^(1/2.2)) of '
    'GI_est = E2 + HIGH against the reference GI = FULL - DI; rel L1 and HDR RMSE are reported alongside (descriptive).',
    'Geometry edit, "error vs the edited reference on the changed region < stale-state error": GI LDR RMSE of the two-half average '
    'frame (the Stage C estimator) restricted to the changed region, rebuilt < stale (stale = T0 relation / source reused, '
    'T1_stale); AND "paired-halves difference > 2 SE": per half h (seed 5001 / 5002; the rebuilt and stale frames of one half share the '
    'launch seeds) d_h = err_stale,h - err_rebuilt,h (each half frame vs the averaged reference GI, changed region), mean(d) > 2 SE '
    'with SE = sample SD of the two d_h / sqrt(2) = |d_0 - d_1| / 2. Both conditions are required. A pixel-block SE (16 x 16 '
    'blocks of the per-pixel squared LDR error difference) is reported as descriptive only.',
    'Changed region: computed on the GI images of the T0 scene reference (C0) and the T1 scene reference; pooled half-difference '
    'noise = sqrt(n_T0^2 + n_T1^2) with n = lr3_edit132.noise_rmse(gi_A, gi_B) = sqrt(mean over all pixels and channels of '
    '(A - B)^2) / 2 (the image-pooled SD of each reference mean); a pixel is changed iff max over channels |gi_T1 - gi_T0| > 3 x that '
    'pooled noise. Variants (channel-mean test, per-pixel pooled noise) are reported as descriptive mask sizes.',
    'Light edit: T0 error = C3 scene-emitter frame (T0 state) vs the T0 scene reference (C0) GI; T1 error = C3 point-light frame '
    '(rebuilt point-light source and tables, T0 geometry) vs the T0 point reference GI; both full frame (no mask); ratio = T1 / T0 '
    'of GI LDR RMSE; pass iff <= 1.25 (and parameter identity).',
    'Stale-state frame for the geometry edit (protocol "T0 relation / source reused"): generator GeoState at T1 patch geometry with the '
    'T0 hit / dbin records, the T0 functional relation (hit / dbin / hr / hs / ga) in the flight and the T0 source (s, sigma) '
    '(lr3_edit132 dyn arm T1_stale_relsrc, applied to the functional model). T1_stale_all (complete T0 tables) is descriptive.',
    'Frames: 2 x 512 spp halves at b = 4 spp per launch (WL114C eval114a.readout: ctx.render(L, 512, seed, b=4)); the protocol fixes '
    'spp / seeds / resolution, not the launch size (statistically identical estimator).',
    'Relation for the scalar arm: the H2-basis relation (the file both LR3 arms trained with, chain132 LR3COMMON --relation); with '
    'S = A = 1 core132.flight reads hit / dbin / rw only. Readout chart: the backend chart of the arm basis (T1: rigidly transported).',
    'Flight blocks: train132.flight_blocks statements with each receiver-block sub-relation copied to the device on use (same blocks, '
    'same core132.flight call per block, identical arithmetic; bounds GPU memory).',
    'Stationary receivers with changed records: lr3_edit132.relation_delta (native hit / dbin records, D_G = mover receivers, '
    'D_T = receivers with a changed record) and lr3_edit132.functional_delta (hr / hs / ga) between the T0 and T1 rebuilds; per-patch '
    'table change of each arm reported descriptively.',
    'Rebuild cost: wall time of every rebuild part (pose application, chart transport, records, functional relation, source, GeoState, '
    'generator + flight + tables per arm) measured in this process (GPU shared with nothing else in phase 2 is not guaranteed: stated). '
    'Selective update: NOT MEASURED (the backend has none).',
    'References are inputs (lr3_edit132 ref outputs: npz with full / di / gi and halves _A / _B, json sidecar). Full mode requires '
    'spp_total 65,536, max_depth 65, res 640 x 360 and the expected pose / light; the T0 scene reference must use seeds (11, 12) '
    '(protocol C0). Dev mode records but does not enforce spp / seeds.',
]


# ================================================================================================================ helpers
def now():
    return time.perf_counter()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def sha_file(p):
    return C.sha256_file(p, normalise_eol=False) if p and Path(p).exists() else None


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=str(REPO), timeout=20).stdout.strip()
    except Exception as e:                               # noqa: BLE001
        return repr(e)


def git_dirty(paths):
    try:
        out = subprocess.run(['git', 'status', '--porcelain', '--'] + [str(p) for p in paths], capture_output=True, text=True,
                             cwd=str(REPO), timeout=20).stdout
        return out.strip().splitlines()
    except Exception as e:                               # noqa: BLE001
        return [repr(e)]


def ldr(x):
    return np.clip(np.asarray(x, np.float64), 0, 1) ** (1 / 2.2)


def err_metrics(est, ref, mask=None):
    """WL114C / metrics102 frame metrics (subset): LDR RMSE, LDR L1, HDR RMSE, rel L1, bias, means; optional [H, W] mask."""
    x = np.asarray(est, np.float64); r = np.asarray(ref, np.float64)
    e = ldr(x) - ldr(r)
    if mask is not None:
        x, r, e = x[mask], r[mask], e[mask]
    eh = x - r
    n = int(e.shape[0]) if mask is not None else int(e.shape[0] * e.shape[1])
    if n == 0:
        return {'pixels': 0}
    return {'pixels': n, 'ldr_rmse': float(np.sqrt((e ** 2).mean())), 'ldr_l1': float(np.abs(e).mean()),
            'hdr_rmse': float(np.sqrt((eh ** 2).mean())), 'rel_l1': float(np.abs(eh).sum() / max(np.abs(r).sum(), 1e-300)),
            'bias_rel': float(eh.mean() / max(abs(r.mean()), 1e-300)), 'mean_est': float(x.mean()), 'mean_ref': float(r.mean())}


def half_noise(a, b, mask=None):
    """Stage C half-difference noise: sqrt(mean((h0 - h1)^2)) / 2 (HDR) and the same on LDR images."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    da, dl = a - b, ldr(a) - ldr(b)
    if mask is not None:
        da, dl = da[mask], dl[mask]
    return {'hdr_rmse': float(np.sqrt((da ** 2).mean()) / 2), 'ldr_rmse': float(np.sqrt((dl ** 2).mean()) / 2)}


def block_se_sqdiff(est_a, est_b, ref, mask, block=16):
    """Descriptive: per-pixel d = (ldr(a) - ldr(ref))^2 - (ldr(b) - ldr(ref))^2 averaged over channels; mean over the mask and an
    SE from 16 x 16 pixel blocks (block sums of d and of mask counts; ratio-estimator SE over blocks with >= 1 masked pixel)."""
    d = ((ldr(est_a) - ldr(ref)) ** 2 - (ldr(est_b) - ldr(ref)) ** 2).mean(-1)
    H, W = d.shape
    Hb, Wb = H // block * block, W // block * block
    dm = np.where(mask, d, 0.0)[:Hb, :Wb].reshape(Hb // block, block, Wb // block, block).sum((1, 3)).ravel()
    cm = mask[:Hb, :Wb].reshape(Hb // block, block, Wb // block, block).sum((1, 3)).ravel().astype(np.float64)
    k = cm > 0
    dm, cm = dm[k], cm[k]
    if len(cm) < 2:
        return {'blocks': int(len(cm))}
    rbar = dm.sum() / cm.sum()
    resid = dm - rbar * cm
    se = math.sqrt(len(cm) / (len(cm) - 1) * (resid ** 2).sum()) / cm.sum()
    return {'mean_sq_diff_a_minus_b': float(rbar), 'block_se': float(se), 'z': float(rbar / se) if se > 0 else None,
            'blocks': int(len(cm)), 'block_px': block, 'note': 'pixels outside the 16-pixel grid are dropped; descriptive only'}


def load_ref(path):
    """lr3_edit132 ref output: PATH.npz (full / di / gi and halves) + PATH.json sidecar."""
    p = Path(path)
    npz = p.with_suffix('.npz')
    js = p.with_suffix('.json')
    z = np.load(npz)
    imgs = {k: z[k].astype(np.float32) for k in z.files}
    info = json.loads(js.read_text(encoding='utf8')) if js.exists() else {}
    prov = {'npz': str(npz), 'npz_sha256': sha_file(npz), 'json': str(js) if js.exists() else None, 'json_sha256': sha_file(js),
            'settings': info.get('settings'), 'scene': {k: info.get('scene', {}).get(k) for k in ('pose', 'light', 'xml_lf_sha256', 'movers',
                                                                                                   'R', 't', 'emitters', 'point_light')},
            'noise_rmse': info.get('noise_rmse'), 'versions': info.get('versions'), 'code_sha256_lr3_edit132':
                (info.get('code_sha256') or {}).get('lr3_edit132')}
    return imgs, info, prov


def check_ref(name, info, imgs, pose, light, full, need_seeds=None):
    """-> list of (check name, value, ok, enforced)."""
    st = info.get('settings') or {}; sc = info.get('scene') or {}
    out = [(f'ref {name}: pose == {pose}', sc.get('pose'), sc.get('pose') == pose, True),
           (f'ref {name}: light == {light}', sc.get('light'), sc.get('light') == light, True),
           (f'ref {name}: keys gi / gi_A / gi_B present', sorted(imgs), all(k in imgs for k in ('gi', 'gi_A', 'gi_B')), True),
           (f'ref {name}: finite', None, all(bool(np.isfinite(v).all()) for v in imgs.values()), True),
           (f'ref {name}: spp_total == {REF_SPP}', st.get('spp_total'), st.get('spp_total') == REF_SPP, full),
           (f'ref {name}: max_depth == {REF_MAX_DEPTH}', st.get('max_depth'), st.get('max_depth') == REF_MAX_DEPTH, full),
           (f'ref {name}: res == {list(FRAME_RES)}', st.get('res'), list(st.get('res') or []) == list(FRAME_RES), full)]
    if need_seeds is not None:
        out.append((f'ref {name}: seeds == {list(need_seeds)}', st.get('seeds'), list(st.get('seeds') or []) == list(need_seeds), full))
    if pose == 'T1':
        out.append((f'ref {name}: mover Sofa_0001', sc.get('movers'), sc.get('movers') == [LE.MOVER], True))
    return out


# ================================================================================================================ models / tables
def load_arm(arm, ckpt, rows_backend):
    """train132 model.pt (state_dict) + model_meta.json -> frozen eval model (train132.load_model_for_eval, unchanged)."""
    spec = ARM_SPEC[arm]
    ckpt = Path(ckpt)
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    mp = ckpt.with_name('model_meta.json')
    meta = json.loads(mp.read_text(encoding='utf-8')) if mp.exists() else {}
    cfg = meta.get('cfg', {})
    basis = C.Basis(*cfg['basis']) if cfg.get('basis') else None
    model, flags = TR.load_model_for_eval(state, spec['train_arm'], basis)
    model = model.to(DEV).eval()
    tj = ckpt.with_name('training.json')
    tinfo = {}
    if tj.exists():
        try:
            t = json.loads(tj.read_text(encoding='utf-8'))
            tinfo = {k: t.get(k) for k in ('status', 'last_step', 'failure', 'param_sha256', 'checkpoint_sha256', 'collapsed_wl114c')}
        except Exception as e:                           # noqa: BLE001
            tinfo = {'error': repr(e)}
    rows_m = TR.native_of(model).mat_states.detach().cpu()
    rec = {'arm': arm, 'train_arm': spec['train_arm'], 'ckpt': str(ckpt), 'ckpt_sha256': sha_file(ckpt), 'model_meta': str(mp) if mp.exists() else None,
           'model_meta_sha256': sha_file(mp), 'cfg': {k: cfg.get(k) for k in ('arm', 'seed', 'basis', 'steps', 'recipe', 'depth', 'relation', 'stop_at')},
           'meta_param_sha256': meta.get('param_sha256'), 'meta_relation_digest': meta.get('relation_digest'), 'load_flags': flags,
           'training_json': tinfo, 'basis': [model.basis.su, model.basis.sv, model.basis.az, model.basis.ap],
           'rows_equal_backend_rows': bool(torch.equal(rows_m, torch.as_tensor(rows_backend).to(rows_m.dtype))),
           'state_dict_sha256_before': C.sha256_state_dict(model.state_dict())}
    return model, rec


def flight_blocks_dev(f, rel, u, basis):
    """train132.flight_blocks statements without checkpointing (no grad), each receiver-block sub-relation copied to the device."""
    N, K = rel.N, rel.K
    chunk = (1 << 16) if basis.S > 1 else (1 << 19)
    blk = max(1, chunk // K)
    a, phi = f['a'], f.get('phi')
    outs = []
    for i0 in range(0, N, blk):
        i1 = min(N, i0 + blk); r0, r1 = i0 * K, i1 * K
        sl = (lambda x: None if x is None else x[r0:r1].to(u.device, non_blocking=False))
        sub = C.Relation(i1 - i0, K, rel.kappa, sl(rel.hit), sl(rel.dbin), sl(rel.rw), sl(rel.domain), sl(rel.hr), sl(rel.hs), sl(rel.ga))
        fd = {'a': a} if phi is None else {'a': a, 'phi': phi}
        outs.append(C.flight(fd, sub, u, basis))
    return torch.cat(outs, 1)


def arm_tables(model, gs, rel_cpu, s, sigma, chart):
    """Frozen-model tables at one state: train132.apply_functional statements (core132.node_activations -> flight per receiver block
    -> node_activations; core132.tail on the node-mass mean) -> b_single (lr3_132.outgoing_coeffs_blocked) and the bin-mean tables
    (core132.bin_mean_tables). Scalar arm: sigma = s[:, None], mass = 1 (train132.forward). Returns CPU tensors + timing."""
    basis = model.basis
    T = {}
    with torch.no_grad():
        sync(); t = now()
        f = model.factors(gs)
        sync(); T['factors_s'] = now() - t
        st = torch.as_tensor(s, device=DEV).float()[None]
        if basis.S == 1:
            sig, mass = st.unsqueeze(2), torch.ones(gs.N, 1, device=DEV, dtype=st.dtype)
        else:
            sig = torch.as_tensor(sigma, device=DEV).float()[None]
            mass = torch.as_tensor(chart.mass, device=DEV, dtype=torch.float32)
        t = now()
        u = C.node_activations(f, sig)
        e = flight_blocks_dev(f, rel_cpu, u, basis)
        y = torch.zeros_like(u)
        y = y + C.node_activations(f, e)
        um = torch.einsum('ns,lnscr->lncr', mass.to(u.dtype), u)
        y_tail = C.tail(f, gs, um)
        sync(); T['flight_s'] = now() - t
        t = now()
        b = L.outgoing_coeffs_blocked(f, y)[0]
        Bs, Bt = C.bin_mean_tables(f, y, y_tail, mass)
        sync(); T['tables_s'] = now() - t
        out = {'b_single': b.cpu(), 'tail': Bt[0].cpu(), 'Bs': Bs[0].cpu(), 'Bt': Bt[0].cpu()}
        del f, u, e, y, um, y_tail, b, Bs, Bt, sig, mass, st
    torch.cuda.empty_cache()
    out['finite'] = bool(torch.isfinite(out['b_single']).all() and torch.isfinite(out['tail']).all())
    out['sums'] = {'Bs': float(out['Bs'].double().sum()), 'Bt': float(out['Bt'].double().sum()), 'b_single': float(out['b_single'].double().sum())}
    out['T'] = T
    return out


def render_halves(be, lights, tabs, chart, spp, b, seeds=FRAME_SEEDS):
    """Two half frames (launch seeds 5001 / 5002). Returns per half {'GI', 'E1', 'E2', 'HIGH', 'EMIT'} numpy + timing."""
    td = {'b_single': tabs['b_single'].to(DEV), 'tail': tabs['tail'].to(DEV), 'chart': chart}
    halves, tm = [], []
    for sd in seeds:
        fr = be.frame(lights, td, spp=spp, seed=sd, b=b)
        c = fr['components']
        high = c['HIGH_single'] + c['HIGH_tail']
        halves.append({'E1': c['E1'], 'E2': c['E2'], 'HIGH': high, 'EMIT': c['EMIT'], 'GI': (c['E2'] + high).astype(np.float32),
                       'xri_high_equal': bool(np.array_equal(fr['frame_xri'][6:9].transpose(1, 2, 0), high.astype(np.float32)))})
        tm.append(fr['timing'])
    del td
    torch.cuda.empty_cache()
    return halves, tm


def table_change(Ba, Bb, mov_patch):
    """Per-patch rel L1 of (Bs + Bt) a vs b (b = reference state), split mover / stationary (descriptive)."""
    a = (Ba['Bs'] + Ba['Bt']).double(); bb = (Bb['Bs'] + Bb['Bt']).double()
    d = ((a - bb).abs().sum((1, 2)) / bb.abs().sum((1, 2)).clamp(min=1e-30)).numpy()
    return {'total_rel_l1': float((a - bb).abs().sum() / bb.abs().sum().clamp(min=1e-300)), 'per_patch_rel_l1_mover_q': L.qd(d[mov_patch]),
            'per_patch_rel_l1_stationary_q': L.qd(d[~mov_patch]), 'stationary_patches_gt_1pct': int((d[~mov_patch] > 0.01).sum()),
            'stationary_patches_gt_10pct': int((d[~mov_patch] > 0.10).sum()), 'stationary_patches': int((~mov_patch).sum()),
            'mover_patches': int(mov_patch.sum())}


# ================================================================================================================ dev fixtures
def make_dev_fixtures(out):
    """DEV ONLY: train132-format checkpoints that stand in for the not-yet-trained C3 / C3s: ECROH2(basis) with the native VDEN F_10202
    trunk (+ head_phi drawn with torch.manual_seed(13201) for h2, as lr3_132 selftest G). Never used by the full-mode default paths."""
    out = Path(out)
    be_rows = np.load(L.DATA / 'geometry.npz')['rows']
    nat = TR.build_model('native')
    nat.mat_states = torch.as_tensor(be_rows)
    nat.load_state_dict(torch.load(L.CKPT, map_location='cpu'))
    recs = {}
    for arm, tarm in (('h2', 'h2'), ('scalar', 'scalar')):
        torch.manual_seed(13201)
        m = C.ECROH2(TR.ARM_BASIS[tarm], native=nat)
        d = out / f'lr3_{arm}_s13201'
        d.mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), d / 'model.pt')
        cfg = TR.default_cfg(arm=tarm, seed=13201, basis=None, relation=str(TRAIN_RELATION), steps=0)
        mm = {'cfg': cfg, 'param_sha256': C.sha256_state_dict(m.state_dict()), 'relation_digest': None,
              'note': 'DEV FIXTURE (eval132_lr3_edit --make-dev-fixtures): native F_10202 trunk, untrained phi; not a trained checkpoint'}
        (d / 'model_meta.json').write_text(json.dumps(mm, indent=1, default=str), encoding='utf-8')
        recs[arm] = str(d / 'model.pt')
    print(json.dumps(recs, indent=1))
    return recs


# ================================================================================================================ main evaluation
def run(a):
    t_all = now()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full = not a.dev
    spp = FRAME_SPP_HALF if full else (a.spp or DEV_SPP_HALF)
    if full and a.spp not in (None, FRAME_SPP_HALF):
        raise SystemExit('full mode: --spp is fixed by the protocol (512 per half)')
    res = {'module': MODULE, 'mode': 'full' if full else 'dev', 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'argv': sys.argv,
           'python': sys.executable, 'versions': LE.E.versions(), 'interpretations': INTERPRETATIONS,
           'protocol': {'path': str(PROTOCOL), 'sha256_lf': C.sha256_file(PROTOCOL), 'sources132_sha256_lf': C.sha256_file(SOURCES132)},
           'git': {'head': git_head(), 'dirty_inputs': git_dirty([PROTOCOL, Path(__file__), HERE / 'lr3_edit132.py', HERE / 'lr3_132.py',
                                                                   HERE / 'train132.py', HERE / 'core132.py'])},
           'code_sha256': {'eval132_lr3_edit': C.sha256_file(Path(__file__)), **LE.code_sha(), 'train132': C.sha256_file(HERE / 'train132.py')},
           'settings': {'frame_res': list(FRAME_RES), 'frame_seeds': list(FRAME_SEEDS), 'spp_per_half': spp, 'spp_per_launch': FRAME_B,
                        'ref_spp_required': REF_SPP if full else None, 'change_k': CHANGE_K, 'se_k': SE_K, 'light_ratio_max': LIGHT_RATIO_MAX,
                        'primary_arm': PRIMARY_ARM}}
    proto = json.loads(PROTOCOL.read_text(encoding='utf8'))
    res['protocol']['stages_E'] = proto['stages']['E']
    res['protocol']['V13'] = proto['verdicts']['V13']
    res['protocol']['frames_rule'] = proto['stages']['C']['metrics']['frames']
    checks = []

    def add(name, value, ok, enforced=True):
        checks.append({'name': name, 'value': value, 'pass': bool(ok), 'enforced': bool(enforced)})

    def save():
        res['checks'] = checks
        res['internal_checks_pass'] = all(c['pass'] for c in checks if c['enforced'])
        LE.jdump(out / f'{MODULE}_result.json', res)

    cap = LE.cap_torch_memory(a.torch_cap_gib) if a.torch_cap_gib else None
    res['settings']['torch_cap_gib'] = cap
    dr.eval(mi.Float(0.0)); dr.sync_thread()
    pm = LE.ProcGpuMem()
    T = {}

    # ---------------------------------------------------------------- references
    refs, rprov = {}, {}
    for nm, pth, pose, light, seeds in (('T0_scene', a.ref_t0, 'T0', 'scene', (11, 12)), ('T1_scene', a.ref_t1, 'T1', 'scene', None),
                                        ('T0_point', a.ref_point, 'T0', 'point', None)):
        imgs, info, prov = load_ref(pth)
        refs[nm] = imgs; rprov[nm] = prov
        for cn, v, ok, enf in check_ref(nm, info, imgs, pose, light, full, seeds):
            add(cn, v, ok, enf)
    res['references'] = rprov
    H, W = refs['T0_scene']['gi'].shape[:2]
    res_frame = (W, H)
    add('references share one resolution', {k: list(v['gi'].shape) for k, v in refs.items()},
        all(v['gi'].shape == refs['T0_scene']['gi'].shape for v in refs.values()))
    if full:
        add('frame resolution == protocol V0 640 x 360', list(res_frame), res_frame == FRAME_RES)

    # ---------------------------------------------------------------- backend + models
    pm.mark('init')
    t = now()
    be = LE.LR3EditBackend(config={'res': res_frame})
    T['backend_init_s'] = now() - t
    T['backend_init_parts'] = be.T
    add('T0 recomputed records == stored geometry.npz (edit backend)', be.records_T0.get('equal_stored_npz'),
        all((be.records_T0.get('equal_stored_npz') or {'x': False}).values()))
    add('B1 carrier tables == mesh102 tables at T0', be.carrier_identity, all(be.carrier_identity.values()))
    models, mrec = {}, {}
    for arm in ('C3', 'C3s'):
        ck = Path(getattr(a, f'{arm.lower()}_ckpt') or DEFAULT_CKPT[arm])
        models[arm], mrec[arm] = load_arm(arm, ck, be.npz['rows'])
        r = mrec[arm]
        add(f'{arm}: checkpoint arm / basis', [r['cfg'].get('arm'), r['basis']],
            r['cfg'].get('arm') == ARM_SPEC[arm]['train_arm'] and tuple(r['basis']) == (ARM_SPEC[arm]['basis'].su, ARM_SPEC[arm]['basis'].sv,
                                                                                       ARM_SPEC[arm]['basis'].az, ARM_SPEC[arm]['basis'].ap))
        add(f'{arm}: checkpoint seed == {ARM_SPEC[arm]["seed"]}', r['cfg'].get('seed'), r['cfg'].get('seed') == ARM_SPEC[arm]['seed'], full)
        add(f'{arm}: state dict sha == model_meta param_sha256', [r['state_dict_sha256_before'], r['meta_param_sha256']],
            r['meta_param_sha256'] == r['state_dict_sha256_before'])
        add(f'{arm}: material rows == backend rows', r['rows_equal_backend_rows'], r['rows_equal_backend_rows'])
        add(f'{arm}: no load flags (train132-format functional checkpoint)', r['load_flags'], not r['load_flags'])
        if full:
            add(f'{arm}: training.json status COMPLETED-type (reported; 24,000 steps)', r['training_json'],
                (r['training_json'] or {}).get('last_step') == 24000, False)
    res['models'] = mrec
    save()

    # ---------------------------------------------------------------- T0 state
    pm.mark('T0_state')
    lights_scene = P.SceneLights(64)
    TT0 = {}
    sync(); t = now()
    rel0 = be.relation(H2_BASIS, dev=None)
    TT0['relation_H2_s'] = now() - t
    t = now()
    s0, sig0 = be.source(lights_scene, H2_BASIS)
    TT0['source_s'] = now() - t
    t = now()
    gs0 = be.geostate(DEV)
    sync(); TT0['geostate_s'] = now() - t
    sr0 = be.ctx.state_rays()
    keep0 = {k: getattr(rel0, k).clone() for k in ('hit', 'dbin', 'hr', 'hs', 'ga')}
    chart0 = {arm: be.chart(ARM_SPEC[arm]['basis']) for arm in models}
    # T0 state == training relation file (bitwise)
    t = now()
    dtr = torch.load(TRAIN_RELATION, map_location='cpu', weights_only=True)
    dig = TR.relation_digest(dtr)
    srcj = json.loads(SOURCES132.read_text(encoding='utf8')).get('relation_lr3', {})
    ch_h2 = chart0['C3']
    trc = {'file_sha256': sha_file(TRAIN_RELATION), 'digest_recomputed': dig, 'digest_stored': dtr['digest'],
           'digest_sources132': srcj.get('digest'), 'basis': dtr['basis'],
           'hit': bool(torch.equal(dtr['hit'].long(), rel0.hit.long())), 'dbin': bool(torch.equal(dtr['dbin'].long(), rel0.dbin.long())),
           'rw': bool(torch.equal(dtr['rw'].float(), rel0.rw.float())),
           **{k: bool(torch.equal(dtr[k], getattr(rel0, k))) for k in ('hr', 'hs', 'ga')},
           'mass': bool(np.array_equal(dtr['mass'].numpy(), np.asarray(ch_h2.mass, np.float64))),
           'active': bool(np.array_equal(dtr['active'].numpy(), np.asarray(ch_h2.active))), 'seconds': now() - t}
    del dtr
    res['T0_state_vs_training_relation'] = trc
    add('T0 rebuilt functional relation == training relation file (hit / dbin / rw / hr / hs / ga / mass / active bitwise; digest)',
        trc, all(trc[k] for k in ('hit', 'dbin', 'rw', 'hr', 'hs', 'ga', 'mass', 'active')) and dig == trc['digest_stored'] == trc['digest_sources132'])
    tabs0 = {}
    for arm, m in models.items():
        tabs0[arm] = arm_tables(m, gs0, rel0, s0, sig0, chart0[arm])
        TT0[f'tables_{arm}'] = tabs0[arm]['T']
        add(f'T0 tables finite: {arm}', tabs0[arm]['sums'], tabs0[arm]['finite'])
    T['T0_state'] = TT0
    pm.mark('T0_frames')
    fr = {}
    tfr = {}
    for arm in models:
        t = now()
        fr[(arm, 'T0')], tfr[(arm, 'T0')] = render_halves(be, lights_scene, tabs0[arm], chart0[arm], spp, FRAME_B)
        T[f'frames_{arm}_T0_s'] = now() - t
    save()

    # ---------------------------------------------------------------- T1 full rebuild
    pm.mark('T1_rebuild')
    poses, ids, steps = LE.edit_poses(be.objs)
    be.mover_ids = ids
    R1, t1v = poses[ids[0]]
    res['edit_geo'] = {'id': LE.EDIT_ID, 'steps_applied': steps, 'movers': [be.objs[k].sid for k in ids], 'R': R1.tolist(), 't': t1v.tolist(),
                       'rotation_deg': float(np.degrees(np.arccos(np.clip((np.trace(R1) - 1) / 2, -1, 1)))),
                       'apf129_sha256': C.sha256_file(LE.PROTO129_PATH), 'pose_digest': LE.pose_digest(poses)}
    ref_sc = rprov['T1_scene']['scene']
    add('T1 reference pose == evaluation pose (R, t of the mover)', {'ref_R': ref_sc.get('R'), 'ref_t': ref_sc.get('t')},
        ref_sc.get('R') is not None and np.allclose(np.asarray(ref_sc['R']), R1, rtol=0, atol=1e-12)
        and np.allclose(np.asarray(ref_sc['t']), t1v, rtol=0, atol=1e-12))
    TT1 = {}
    sync(); t = now()
    tp = be.set_pose(poses, 'T1')
    TT1['set_pose'] = tp
    sync(); t = now()
    rel1 = be.relation(H2_BASIS, dev=None)
    TT1['relation_H2_s'] = now() - t
    TT1['relation_H2_stats'] = {k: rel1.stats.get(k) for k in ('state_rays_s', 'hats_s', 'seconds', 'hit_frac', 'mismatch_vs_npz_frac')}
    t = now()
    s1, sig1 = be.source(lights_scene, H2_BASIS)
    TT1['source_s'] = now() - t
    t = now()
    gs1 = be.geostate(DEV)
    sync(); TT1['geostate_s'] = now() - t
    chart1 = {arm: be.chart(ARM_SPEC[arm]['basis']) for arm in models}
    tabs1 = {}
    for arm, m in models.items():
        tabs1[arm] = arm_tables(m, gs1, rel1, s1, sig1, chart1[arm])
        TT1[f'tables_{arm}'] = tabs1[arm]['T']
        add(f'T1 rebuilt tables finite: {arm}', tabs1[arm]['sums'], tabs1[arm]['finite'])
    rb_parts = ['relation_H2_s', 'source_s', 'geostate_s']
    TT1['rebuild_total_s_per_arm'] = {arm: tp['scene_and_tables_s'] + tp['backend_tables_s'] + tp['chart_transport_s'] + tp['records_s']
                                      + sum(TT1[k] for k in rb_parts) + sum(TT1[f'tables_{arm}'].values()) for arm in models}
    TT1['rebuild_rule'] = ('pose application (scene vertices + ctx129 tables) + backend tables + chart transport + relation records '
                           '(state rays) + functional relation (H2 basis; records re-traced inside be.relation) + source (s + sigma) + '
                           'GeoState + generator factors + flight + tables for that arm; frames excluded')
    T['T1_rebuild'] = TT1
    # stale state: T1 patch geometry in the generator, T0 records / relation / source
    pm.mark('T1_stale_state')
    gsm = be.geostate(DEV)
    gsm.hit, gsm.dbin = gs0.hit.clone(), gs0.dbin.clone()
    tabs1s = {}
    for arm, m in models.items():
        tabs1s[arm] = arm_tables(m, gsm, rel0, s0, sig0, chart1[arm])
        add(f'T1 stale tables finite: {arm}', tabs1s[arm]['sums'], tabs1s[arm]['finite'])
    del gsm
    # relation / receiver change (D_T vs D_G)
    pm.mark('T1_delta')
    t = now()
    sr1 = be.ctx.state_rays()
    rd, changed = LE.relation_delta(be, ids, poses, sr0, sr1)
    mov_patch = np.isin(be.b1.tab.POBJ, ids)
    fd = LE.functional_delta(be, rel1, keep0, changed, mov_patch)
    T['relation_delta_s'] = now() - t
    res['D_T_vs_D_G'] = {
        'summary': {'receivers_D_G_mover_patches': rd['receivers_D_G_mover_patches'],
                    'receivers_with_changed_records': rd['receivers_with_changed_records'],
                    'stationary_receivers_with_changed_records_native': rd['receivers_with_changed_records_stationary'],
                    'stationary_receivers_with_changed_records_native_excluding_label_instability':
                        rd['receivers_with_changed_records_stationary_excluding_label_instability'],
                    'stationary_receivers_with_changed_records_functional': fd['changed_counts']['functional_bitwise']['receivers_stationary'],
                    'records': rd['records'], 'changed_records': rd['changed'],
                    'changed_records_stationary_receiver': rd['changed_receiver_stationary'],
                    'N': int(be.N), 'mover_patches': int(mov_patch.sum())},
        'relation_delta': rd, 'functional_delta': fd,
        'source_change': {'s_total_rel_l1': L.rel_l1(s1, s0), 'sigma_total_rel_l1': L.rel_l1(sig1, sig0),
                          'patches_s_changed_stationary': int(((np.abs(s1.astype(np.float64) - s0).reshape(be.N, -1).sum(1) > 0) & ~mov_patch).sum()),
                          'patches_s_changed_mover': int(((np.abs(s1.astype(np.float64) - s0).reshape(be.N, -1).sum(1) > 0) & mov_patch).sum())},
        'table_change_rebuilt_vs_T0': {arm: table_change(tabs1[arm], tabs0[arm], mov_patch) for arm in models},
        'table_change_stale_vs_rebuilt': {arm: table_change(tabs1s[arm], tabs1[arm], mov_patch) for arm in models}}
    add('T1 relation records changed (> 0 once the sofa moves)', rd['changed'], rd['changed'] > 0)
    add('functional records bitwise T0 on unchanged stationary-receiver / stationary-sender records',
        fd['unchanged_records_stationary_receiver_stationary_sender'],
        all(fd['unchanged_records_stationary_receiver_stationary_sender'][f'{k}_bitwise_T0'] for k in ('hr', 'hs', 'ga')))
    del sr1
    save()
    # T1 frames
    pm.mark('T1_frames')
    for arm in models:
        for kind, tb in (('T1_rebuilt', tabs1[arm]), ('T1_stale', tabs1s[arm]), ('T1_stale_all', tabs0[arm])):
            t = now()
            fr[(arm, kind)], tfr[(arm, kind)] = render_halves(be, lights_scene, tb, chart1[arm], spp, FRAME_B)
            T[f'frames_{arm}_{kind}_s'] = now() - t
    e_same = {}
    for arm in models:
        for kind in ('T1_stale', 'T1_stale_all'):
            e_same[f'{arm}:{kind}'] = all(np.array_equal(fr[(arm, kind)][h][c], fr[(arm, 'T1_rebuilt')][h][c]) for h in (0, 1) for c in ('E1', 'E2'))
    e_same['C3s_vs_C3:T1_rebuilt'] = all(np.array_equal(fr[('C3s', 'T1_rebuilt')][h][c], fr[('C3', 'T1_rebuilt')][h][c]) for h in (0, 1) for c in ('E1', 'E2'))
    add('T1 E1 / E2 identical across arms and states (same seeds, same posed geometry)', e_same, all(e_same.values()))
    del tabs1s
    save()

    # ---------------------------------------------------------------- light edit (T0 geometry)
    pm.mark('light')
    TL = {}
    sync(); t = now()
    tpr = be.set_pose(CA.identity_poses(len(be.objs)), 'T0')
    TL['set_pose_return_s'] = {k: v for k, v in tpr.items() if k != 'records'}
    rel0b = be.relation(H2_BASIS, dev=None)
    rb = {k: bool(torch.equal(getattr(rel0b, k), keep0[k])) for k in keep0}
    add('return to T0: functional relation bitwise the T0 relation', rb, all(rb.values()))
    del rel0b
    gsT0 = be.geostate(DEV)
    add('return to T0: GeoState records bitwise T0', None, bool(torch.equal(gsT0.hit, gs0.hit) and torch.equal(gsT0.dbin, gs0.dbin)))
    pl, s_item = LE.test_point_light()
    res['edit_light'] = {'light': pl, 'item': str(LE.TEST_ITEM), 'item_sha256': sha_file(LE.TEST_ITEM), 'light_index': LE.TEST_LIGHT,
                         'xri': 'RAW only (XRI refuses point lights)'}
    ref_pl = rprov['T0_point']['scene'].get('point_light') or {}
    add('point reference light == evaluation light (pos / rgb)', {'ref': ref_pl, 'eval': pl[0]},
        bool(ref_pl) and list(ref_pl.get('pos', [])) == list(pl[0]['pos']) and list(ref_pl.get('rgb', [])) == list(pl[0]['rgb']))
    t = now()
    sp, sigp = be.source(pl, H2_BASIS)
    TL['source_s'] = now() - t
    res['edit_light']['s_vs_item_rel_l1'] = L.rel_l1(sp, s_item)
    tabsP = {}
    for arm, m in models.items():
        tabsP[arm] = arm_tables(m, gsT0, rel0, sp, sigp, chart0[arm])
        TL[f'tables_{arm}'] = tabsP[arm]['T']
        add(f'point-light tables finite: {arm}', tabsP[arm]['sums'], tabsP[arm]['finite'])
    TL['rebuild_total_s_per_arm'] = {arm: TL['source_s'] + sum(TL[f'tables_{arm}'].values()) for arm in models}
    TL['rebuild_rule'] = 'source (s + sigma) for the point light + generator factors + flight + tables (geometry / relation unchanged)'
    T['light_rebuild'] = TL
    for arm in models:
        for kind, tb in (('L_point', tabsP[arm]), ('L_point_stale', tabs0[arm])):
            t = now()
            fr[(arm, kind)], tfr[(arm, kind)] = render_halves(be, pl, tb, chart0[arm], spp, FRAME_B)
            T[f'frames_{arm}_{kind}_s'] = now() - t
    del tabsP, tabs0, tabs1
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- parameter identity
    pid = {}
    for arm, m in models.items():
        after = C.sha256_state_dict(m.state_dict())
        mrec[arm]['state_dict_sha256_after'] = after
        pid[arm] = {'before': mrec[arm]['state_dict_sha256_before'], 'after': after, 'identical': after == mrec[arm]['state_dict_sha256_before'],
                    'ckpt_sha256': mrec[arm]['ckpt_sha256'], 'ckpt_sha256_after': sha_file(mrec[arm]['ckpt']),
                    'requires_grad_any': any(p_.requires_grad for p_ in m.parameters()),
                    'note': 'eval(); every table under torch.no_grad(); no optimiser exists in this module'}
    res['parameter_identity'] = pid

    # ---------------------------------------------------------------- metrics
    pm.mark('metrics')
    fin = {f'{k[0]}:{k[1]}': all(bool(np.isfinite(h['GI']).all()) for h in v) for k, v in fr.items()}
    add('all frames finite', fin, all(fin.values()))
    xh = {f'{k[0]}:{k[1]}': all(h['xri_high_equal'] for h in v) for k, v in fr.items()}
    add('frame_xri HIGH slot == HIGH_single + HIGH_tail (plumbing)', xh, all(xh.values()))
    rT0, rT1, rP = refs['T0_scene'], refs['T1_scene'], refs['T0_point']
    nT0 = LE.noise_rmse(rT0['gi_A'], rT0['gi_B']); nT1 = LE.noise_rmse(rT1['gi_A'], rT1['gi_B'])
    pooled = math.sqrt(nT0 ** 2 + nT1 ** 2)
    dref = np.abs(rT1['gi'].astype(np.float64) - rT0['gi'])
    chg = dref.max(-1) > CHANGE_K * pooled
    vT0 = (rT0['gi_A'].astype(np.float64) - rT0['gi_B']) ** 2 / 4; vT1 = (rT1['gi_A'].astype(np.float64) - rT1['gi_B']) ** 2 / 4
    pp = np.sqrt(vT0 + vT1)
    region = {'rule': f'max_c |gi_T1 - gi_T0| > {CHANGE_K:g} x sqrt(n_T0^2 + n_T1^2), n = lr3_edit132.noise_rmse(gi_A, gi_B)',
              'noise_T0': nT0, 'noise_T1': nT1, 'pooled_noise': pooled, 'threshold': CHANGE_K * pooled, 'pixels': int(chg.sum()),
              'pixels_total': int(chg.size), 'fraction': float(chg.mean()),
              'variants_descriptive': {
                  'channel_mean_abs_diff_gt_threshold': int((dref.mean(-1) > CHANGE_K * pooled).sum()),
                  'per_pixel_pooled_noise_any_channel': int((dref > CHANGE_K * pp).any(-1).sum()),
                  'exactly_zero_diff_pixels (CRN seeds)': int((dref.max(-1) == 0).sum()),
                  'ref_seeds': {'T0': (rprov['T0_scene']['settings'] or {}).get('seeds'), 'T1': (rprov['T1_scene']['settings'] or {}).get('seeds')}},
              'ref_mean_abs_diff_in_region': float(dref.mean(-1)[chg].mean()) if chg.any() else None,
              'ref_T1_gi_mean_in_region': float(rT1['gi'].mean(-1)[chg].mean()) if chg.any() else None}
    res['changed_region'] = region
    add('changed region non-empty', region['pixels'], region['pixels'] > 0)
    gi = lambda k, h=None: (0.5 * (fr[k][0]['GI'].astype(np.float64) + fr[k][1]['GI']) if h is None else fr[k][h]['GI'])

    geo = {'per_arm': {}, 'reference': 'T1 scene reference GI (two-half mean)', 'region': 'changed region'}
    for arm in models:
        per = {'errors': {}, 'errors_full_frame': {}, 'half_errors': {}, 'frame_half_noise': {}, 'T0_frame_vs_C0_in_region': None}
        for kind in ('T1_rebuilt', 'T1_stale', 'T1_stale_all'):
            k = (arm, kind)
            per['errors'][kind] = err_metrics(gi(k), rT1['gi'], chg)
            per['errors_full_frame'][kind] = err_metrics(gi(k), rT1['gi'])
            per['half_errors'][kind] = [err_metrics(gi(k, h), rT1['gi'], chg) for h in (0, 1)]
            per['frame_half_noise'][kind] = {'full_frame': half_noise(gi(k, 0), gi(k, 1)), 'region': half_noise(gi(k, 0), gi(k, 1), chg)}
        per['T0_frame_vs_C0_in_region'] = err_metrics(gi((arm, 'T0')), rT0['gi'], chg)
        tests = {}
        for stale in ('T1_stale', 'T1_stale_all'):
            tm = {}
            for met in ('ldr_rmse', 'rel_l1', 'hdr_rmse'):
                eb, es = per['errors']['T1_rebuilt'][met], per['errors'][stale][met]
                dh = [per['half_errors'][stale][h][met] - per['half_errors']['T1_rebuilt'][h][met] for h in (0, 1)]
                dm = 0.5 * (dh[0] + dh[1]); se = abs(dh[0] - dh[1]) / 2
                tm[met] = {'err_rebuilt': eb, 'err_stale': es, 'rebuilt_lt_stale': bool(eb < es), 'd_halves': dh, 'd_mean': dm, 'se': se,
                           'd_gt_2se': bool(dm > SE_K * se), 'pass': bool(eb < es and dm > SE_K * se)}
            tm['block_se_descriptive_ldr_sq'] = block_se_sqdiff(gi((arm, stale)), gi((arm, 'T1_rebuilt')), rT1['gi'], chg)
            tests[f'rebuilt_vs_{stale}'] = tm
        per['tests'] = tests
        per['pass_rule'] = tests['rebuilt_vs_T1_stale']['ldr_rmse']['pass']
        geo['per_arm'][arm] = per
    pid_geo = all(pid[arm]['identical'] for arm in models)
    geo['parameter_identity'] = pid_geo
    geo['pass_rule_C3'] = geo['per_arm']['C3']['pass_rule']
    geo['pass_rule_C3s'] = geo['per_arm']['C3s']['pass_rule']
    geo['pass'] = bool(pid_geo and geo['pass_rule_C3'])
    geo['rule'] = ('pass iff parameter identity (C3 and C3s) AND for C3: GI LDR RMSE(rebuilt, changed region) < GI LDR RMSE(stale = T0 '
                   'relation / source reused) AND paired-halves mean difference > 2 SE (SE = |d_0 - d_1| / 2)')

    light = {'per_arm': {}}
    for arm in models:
        e0 = err_metrics(gi((arm, 'T0')), rT0['gi'])
        e1 = err_metrics(gi((arm, 'L_point')), rP['gi'])
        es = err_metrics(gi((arm, 'L_point_stale')), rP['gi'])
        ratios = {met: (e1[met] / e0[met] if e0[met] > 0 else None) for met in ('ldr_rmse', 'rel_l1', 'hdr_rmse')}
        light['per_arm'][arm] = {
            'T0_scene_vs_C0': e0, 'T1_point_vs_point_ref': e1, 'T1_point_stale_scene_tables_vs_point_ref': es,
            'ratio_T1_over_T0': ratios, 'pass_rule': bool(ratios['ldr_rmse'] is not None and ratios['ldr_rmse'] <= LIGHT_RATIO_MAX),
            'half_errors': {'T0': [err_metrics(gi((arm, 'T0'), h), rT0['gi']) for h in (0, 1)],
                            'L_point': [err_metrics(gi((arm, 'L_point'), h), rP['gi']) for h in (0, 1)]},
            'frame_half_noise': {k: half_noise(gi((arm, k), 0), gi((arm, k), 1)) for k in ('T0', 'L_point', 'L_point_stale')}}
    light['parameter_identity'] = pid_geo
    light['pass_rule_C3'] = light['per_arm']['C3']['pass_rule']
    light['pass_rule_C3s'] = light['per_arm']['C3s']['pass_rule']
    light['pass'] = bool(pid_geo and light['pass_rule_C3'])
    light['rule'] = 'pass iff parameter identity AND for C3: GI LDR RMSE(point frame vs point ref) / GI LDR RMSE(T0 scene frame vs C0) <= 1.25'
    res['reference_noise'] = {nm: {'gi_hdr_noise_rmse': LE.noise_rmse(r['gi_A'], r['gi_B']),
                                   'gi_ldr_noise_rmse': float(np.sqrt(((ldr(r['gi_A']) - ldr(r['gi_B'])) ** 2).mean()) / 2)} for nm, r in refs.items()}
    res['V13_inputs'] = {
        'E_LR3_geo': {'pass': geo['pass'], 'parameter_identity': geo['parameter_identity'], 'pass_rule_C3': geo['pass_rule_C3'],
                      'pass_rule_C3s': geo['pass_rule_C3s'], 'primary_arm': PRIMARY_ARM, 'rule': geo['rule']},
        'E_LR3_light': {'pass': light['pass'], 'parameter_identity': light['parameter_identity'], 'pass_rule_C3': light['pass_rule_C3'],
                        'pass_rule_C3s': light['pass_rule_C3s'], 'primary_arm': PRIMARY_ARM, 'rule': light['rule']},
        'selective_update': 'NOT MEASURED (backend has none)',
        'valid_for_verdict': None}
    res['E_LR3_geo'] = geo
    res['E_LR3_light'] = light
    res['rebuild_cost'] = {'geometry_edit_s_per_arm': T['T1_rebuild']['rebuild_total_s_per_arm'],
                           'light_edit_s_per_arm': T['light_rebuild']['rebuild_total_s_per_arm'],
                           'parts_geometry': T['T1_rebuild'], 'parts_light': T['light_rebuild'],
                           'T0_build_parts_for_comparison': T['T0_state'],
                           'selective_update': 'NOT MEASURED (backend has none)',
                           'note': 'single process, eager frames; phase 2 may share the GPU with other evaluation steps (stated)'}
    res['frame_timing'] = {f'{k[0]}:{k[1]}': [{kk: t_.get(kk) for kk in ('wall_s', 'drjit_launch_s', 'torch_readout_s', 'launches', 'spp')}
                                              for t_ in v] for k, v in tfr.items()}
    res['timing'] = T
    # frames for the reviewer package (GI halves + region)
    arrs = {'changed_region': chg, 'ref_T0_gi': rT0['gi'], 'ref_T1_gi': rT1['gi'], 'ref_point_gi': rP['gi']}
    for (arm, kind), hv in fr.items():
        for h in (0, 1):
            arrs[f'{arm}__{kind}__GI_h{h}'] = hv[h]['GI']
            arrs[f'{arm}__{kind}__HIGH_h{h}'] = hv[h]['HIGH'].astype(np.float32)
    np.savez_compressed(out / f'{MODULE}_frames.npz', **arrs)
    res['frames_npz'] = {'path': str(out / f'{MODULE}_frames.npz'), 'sha256': sha_file(out / f'{MODULE}_frames.npz')}
    res['gpu'] = {**L.gpu_mem(), 'nvidia_smi_end_device_total_all_processes': LE.nvsmi(), 'process': pm.stop()}
    res['seconds'] = now() - t_all
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    res['checks'] = checks
    res['internal_checks_pass'] = all(c['pass'] for c in checks if c['enforced'])
    res['V13_inputs']['valid_for_verdict'] = bool(full and res['internal_checks_pass'])
    save()
    summ = {'mode': res['mode'], 'internal_checks_pass': res['internal_checks_pass'], 'V13_inputs': res['V13_inputs'],
            'changed_region_px': region['pixels'], 'seconds': res['seconds'],
            'failed_checks': [c['name'] for c in checks if c['enforced'] and not c['pass']]}
    print(json.dumps(summ, indent=1, default=L._json_default), flush=True)
    return 0 if res['internal_checks_pass'] else 1


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=None, help='output directory (phase 2: results/int132/primary/eval/lr3edit)')
    ap.add_argument('--ref-t0', default=None, help='T0 scene reference (C0; lr3_edit132 ref --pose T0 --light scene) json/npz path')
    ap.add_argument('--ref-t1', default=None, help='T1 scene reference (lr3_edit132 ref --pose T1 --light scene)')
    ap.add_argument('--ref-point', default=None, help='T0 point-light reference (lr3_edit132 ref --pose T0 --light point)')
    ap.add_argument('--c3-ckpt', default=None, help=f'default {DEFAULT_CKPT["C3"]}')
    ap.add_argument('--c3s-ckpt', default=None, help=f'default {DEFAULT_CKPT["C3s"]}')
    ap.add_argument('--dev', '--quick', dest='dev', action='store_true', help='reduced spp, reference spp / seeds not enforced')
    ap.add_argument('--spp', type=int, default=None, help='dev only: spp per half (full mode: 512)')
    ap.add_argument('--torch-cap-gib', type=float, default=None, help='cap torch allocator (dev default 2.25)')
    ap.add_argument('--make-dev-fixtures', default=None, help='DEV: write train132-format stand-in checkpoints into DIR and exit')
    a = ap.parse_args()
    rc = 2
    try:
        if a.make_dev_fixtures:
            make_dev_fixtures(a.make_dev_fixtures)
            rc = 0
        else:
            if not (a.out and a.ref_t0 and a.ref_t1 and a.ref_point):
                raise SystemExit('--out, --ref-t0, --ref-t1 and --ref-point are required')
            if a.dev and a.torch_cap_gib is None:
                a.torch_cap_gib = DEV_TORCH_CAP_GIB
            rc = run(a)
    except SystemExit as e:
        print('ERROR:', e, flush=True)
        rc = 2
    except Exception:                                    # noqa: BLE001
        traceback.print_exc()
        rc = 2
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)
