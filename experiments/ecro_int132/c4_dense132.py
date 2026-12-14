"""WL132 Stage C arm C4: C3 checkpoints with DENSE coupling on the prospectively fixed receiver cohorts (protocol int132_v1,
stages.C.arms.C4 and stages.C.c4_cohorts; feeds V4 "C4 is measured" and V16 "the dense diagnostic runs"). New stack
(rest_rt117_venv, Mitsuba 3.9.1 via lr3_132 / env117). No retraining, no frozen module edited.

What it does
  1. Loads the native relation results/int132/relation132_lr3.pt (digest and file sha256 checked against sources132.json) and
     rebuilds the LR3 H2 chart with lr3_132.LR3Backend.chart (same box, exact masses, M_MIN active-node rule); the rebuilt box /
     masses / active set must equal the file's bitwise, and a fresh exact re-integration (core132.exact_chart_masses on the same
     fan) must reproduce the masses.
  2. Builds a DENSE relation for the cohort receivers only (union of the 'random' and 'near' cohorts of c4_cohorts132.json), all
     senders: kappa_dense = 32 rays per incident bin (K_d = 64 x 32 = 2,048 rays per receiver) with the SAME measure as the native
     relation, rw = cos(theta) dOmega_bin / kappa_dense (model86.ray_weights formula with kappa_dense), and the SAME conventions as
     relation132_lr3.pt: pt114a.Ctx.state_rays statements (patch_point area-uniform origin from (u0, u1), dir_in_bin direction from
     (u2, u3), 1e-4 m normal offset, Ctx.patch_bin hit / outgoing bin), receiver records hr = h~_s(chart(origin)) / m~_s, sender
     hats hs = h~_s(chart(hit)), ga = within-bin angular hats of -w in the hit frame relative to the hit's outgoing bin (exactly the
     torch statements of lr3_132.LR3Backend.relation). Ray layout rule: the pt114a.Ctx draw rule generalised to kappa,
     u = default_rng(table_seed = 86001).random((4, 1, 64 * kappa), float32), shared by all receivers (as the native layout); at
     kappa = 8 this IS the native layout (checked bitwise), which gives the validation of item 3.
  3. Validation: the same builder at kappa = 8 with the native layout must reproduce the native relation's records (hit, dbin, rw,
     hr, hs, ga) for every cohort receiver; masses used by the dense records equal the exact chart masses; sum_s m~_s hr_s = 1 on
     every dense ray.
  4. For every C3 checkpoint (train132 --arm h2, seeds 13201 / 13202) and the C3s controls (--arm scalar, same seeds), on the val
     split (16 items x 4 lights; sidecar sigma for the h2 arm, item s for the scalar arm): the generator factors are the checkpoint's
     on the native geometry state (the training state: relation132_lr3.pt GeoState), the senders' once-scattered states u are those
     of all N patches, and ONLY the flight records of the cohort receivers are swapped (native records from relation132_lr3.pt vs
     the dense records). Per cohort, per arm and seed:
       incident state  e (functional [L, n, S, 64, 3]) and its node-mass mean Ebar = sum_s m~_s e_s: dense vs native rel L1 and ratio
       outgoing        bin-mean single table Bs (core132.bin_mean_tables arithmetic) and whole = Bs + Bt (Bt: the native Q/P
                       tail, identical under both couplings by construction): dense vs native rel L1 and ratio
       error vs val    bin-mean rel L1 / rel L2 of Bs vs f2 and of whole vs f2 + fhF (val halves averaged, train132.Item.load),
                       native and dense, with per-item rows and a paired bootstrap of (dense - native) over the val items
       pointwise       (descriptive) held-out val sidecar samples at the cohort receivers: L_single(x, w) = Bs[p, d] + D (train132
                       deviation_chunk) vs val; SSE native / dense; within-bin deviation explained; cohort VE of C3 vs C3s per
                       seed under each coupling (protocol VE formula, restricted to the cohort; NOT the V5 VE)
     plus the dense build cost (time, memory, records).
  5. Internal checks (exit 1 if one fails): validation of item 3, chart identity, the cohort sub-relation flight equals the full
     relation flight restricted to the cohort receivers (train132.apply_functional on the full relation, first item), the cohort
     Bs / Bt equal the full core132.bin_mean_tables restricted to the cohort, everything finite.

CLI
  python c4_dense132.py --out results/int132/primary/eval/c4                 (full: protocol values)
  python c4_dense132.py --out results/int132/dev/eval_c4 --dev [--items 0:1] [--split train] [--sidecar-root DIR]
                        [--ckpt C3:13201=PATH ...]                            (development)
Exit: 0 ran and internal checks pass; 1 ran and an internal check failed (or no C3 checkpoint could be measured); 2 error.
"""
from __future__ import annotations

import argparse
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
import lr3_132 as L3  # noqa: E402  (selects the env117 Mitsuba 3.9.1 build before anything else imports mitsuba)

mi, dr = L3.mi, L3.dr
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import core132 as C  # noqa: E402
import train132 as TR  # noqa: E402

M86 = C.M86
S86 = M86.S
P = L3.P
F, U, I32 = L3.F, L3.U, L3.I32
NB, K_NAT, KAPPA_NAT = C.NB, L3.K, L3.KAPPA
DEV = torch.device('cuda')

MODULE = 'c4_dense132'
PROTOCOL = REPO / 'experiments' / 'ecro_int132' / 'protocol' / 'protocol132.json'
SOURCES = REPO / 'experiments' / 'ecro_int132' / 'protocol' / 'sources132.json'
COHORTS = REPO / 'experiments' / 'ecro_int132' / 'protocol' / 'c4_cohorts132.json'
REL_DEFAULT = REPO / 'results' / 'int132' / 'relation132_lr3.pt'
DATA_DEFAULT = REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data'
SIDECAR_DEFAULT = REPO / 'results' / 'int132' / 'primary' / 'lr3_sidecar'
TRAIN_DEFAULT = REPO / 'results' / 'int132' / 'primary' / 'train'
# protocol values (stages.C): C4 kappa_dense 32; C3 / C3s seeds 13201, 13202; val 16 items; VE bootstrap 2,000 resamples seed 13261
KAPPA_DENSE = 32
SEEDS = (13201, 13202)
RUNS = [('C3', 'h2', s) for s in SEEDS] + [('C3s', 'scalar', s) for s in SEEDS]
VAL_ITEMS = '0:16'
N_BOOT, BOOT_SEED = 2000, 13261
H2_BASIS = L3.H2_BASIS
TABLE_SEED = S86.P['representation'].get('table_seed', 86001)      # pt114a.Ctx / model86.ray_weights layout seed

INTERPRETATIONS = [
    'Dense ray layout: the pt114a.Ctx native draw rule generalised to kappa, u = numpy default_rng(table_seed 86001).random((4, 1, '
    '64 * kappa), float32), shared by every receiver like the native layout (same rule as d01_132 dense: the native seed with a '
    'larger table). At kappa = 8 it is the native layout bitwise; at kappa = 32 its first 512 values of row 0 coincide with the '
    'native row-0 values (a pseudo-random-number overlap of the u0 position coordinate for 512 of 2,048 dense rays; the dense '
    'rays are otherwise distinct draws). The protocol fixes kappa_dense = 32 and "same measure" but no dense seed.',
    '"Same measure": every dense ray carries rw = cos(theta_ray) dOmega_bin / kappa_dense (the model86.ray_weights formula with '
    'kappa_dense in place of kappa), so each receiver bin integrates the same cos-weighted solid angle as the native 8 rays.',
    'Dense records follow relation132_lr3.pt conventions exactly (lr3_132.LR3Backend.relation torch statements, same chart / exact '
    'masses / active nodes); hit and dbin of dense rays are the recomputed values (no stored geometry.npz values exist for them); the '
    'native records compared against are the stored relation132_lr3.pt records.',
    '"No retraining" / coupling swap: the checkpoint generator factors (c, a, phi, Q, P) are evaluated once on the native training '
    'geometry state (relation132_lr3.pt GeoState, model86 form factors from the native hit / dbin); only the receiver flight records '
    'of the cohort receivers are replaced by the dense ones. Sender states u are those of all N patches (dense relation: cohort '
    'receivers, ALL senders). The Q/P tail does not depend on the relation records, so Bt is identical under both couplings.',
    'Incident state compared as the functional e [L, n, S, 64, 3] (rel L1 over all entries) and as its node-mass mean '
    'Ebar = sum_s m~_s e_s (the scalar-compatible incident irradiance); ratio = sum(dense) / sum(native).',
    'Predicted outgoing bin means: the single-flight table Bs (the part that depends on the coupling) and whole = Bs + Bt.',
    'Error vs val targets: bin-mean rel L1 = sum |pred - target| / sum target over (items, lights, cohort receivers, bins, '
    'channels) on the val split, targets = train132.Item.load (depth F; halves averaged): single Bs vs f2, whole vs f2 + fhF '
    '(train132.eval_items definitions restricted to the cohort receivers).',
    'C3s (scalar) checkpoints are run as the control with the scalar flight (hit / dbin / rw records only; S = A = 1).',
    'V4 input "C4 is measured" is set iff at least one C3 seed checkpoint was evaluated with finite metrics on both cohorts under '
    'native and dense coupling and the dense relation validation passed; V16 input "the dense diagnostic runs" is set iff the dense '
    'relation was built and evaluated on both cohorts for at least one C3 seed. Both C3 seeds measured is reported separately '
    '(all_c3_seeds_measured).',
    'Pointwise block, cohort VE and the paired bootstraps are descriptive (no protocol rule consumes them); the bootstrap uses the '
    'protocol VE resampling (2,000 resamples over val items, seed 13261).',
    'Model checkpoint per run: <train-root>/lr3_<arm>_s<seed>/model.pt (the final state written by train132 at the end of training) '
    'unless --ckpt overrides it.',
]


# ====================================================================================================================== utilities
def now():
    return time.perf_counter()


def sync():
    dr.sync_thread(); torch.cuda.synchronize()


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f'unavailable: {e}'


def git_dirty(paths):
    try:
        r = subprocess.run(['git', 'status', '--porcelain', '--'] + [str(p) for p in paths], cwd=REPO, capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip().splitlines()
    except Exception as e:  # noqa: BLE001
        return [f'unavailable: {e}']


def sha_raw(path):
    return TR.sha256_bytes_file(path)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return repr(x)
    return x


def gpu_snapshot():
    out = {'torch_max_alloc_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
           'torch_max_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20}
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=30)
        u, t = [float(x) for x in r.stdout.strip().splitlines()[0].split(',')]
        out.update(device_used_mib_all_processes=u, device_total_mib=t)
    except Exception:  # noqa: BLE001
        pass
    return out


def parse_span(spec):
    a, b = spec.split(':')
    return int(a), int(b)


def boot_paired(d, n_boot=N_BOOT, seed=BOOT_SEED):
    d = np.asarray(d, np.float64)
    if d.size == 0:
        return None
    g = np.random.default_rng(seed)
    idx = g.integers(0, d.size, (n_boot, d.size))
    bs = d[idx].mean(1)
    return {'mean': float(d.mean()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], 'n': int(d.size),
            'n_neg': int((d < 0).sum()), 'resamples': n_boot, 'seed': seed}


def boot_ratio(num, den, n_boot=N_BOOT, seed=BOOT_SEED):
    """1 - sum(num) / sum(den) with a percentile bootstrap over items (paired: the same resampled items for num and den)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    if num.size == 0 or den.sum() <= 0:
        return None
    g = np.random.default_rng(seed)
    idx = g.integers(0, num.size, (n_boot, num.size))
    bs = 1.0 - num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-300)
    return {'value': float(1.0 - num.sum() / den.sum()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            'n_items': int(num.size), 'resamples': n_boot, 'seed': seed}


# ====================================================================================================================== dense relation
def layout(kappa):
    """pt114a.Ctx draw rule (rs.random((4, 1, K), float32) with rs = default_rng(table_seed)), generalised to K = 64 * kappa."""
    rs = np.random.default_rng(TABLE_SEED)
    return rs.random((4, 1, NB * kappa), np.float32)[:, 0]


def ray_weights(kappa, us):
    """model86.ray_weights statements with kappa in place of KAPPA and the given layout: cos(theta) dOmega / kappa -> [64 kappa]."""
    Kd = NB * kappa
    k = np.arange(Kd)
    z = ((k // kappa) // S86.NPHI + us[2]) / S86.NZ
    return (z * S86.DOMEGA / kappa).astype(np.float32)


def trace_rays(be, recv, kappa, us, lane_chunk=1 << 20):
    """pt114a.Ctx.state_rays statements (as lr3_132.LR3Backend._state_prog_ext: + hit point and -w in the hit patch frame) for
    receivers `recv` (global patch ids) with kappa rays per bin and layout us [4, 64 kappa]. Receiver-major: lane = i * Kd + k."""
    c = be.ctx
    Kd = NB * kappa
    n = len(recv) * Kd
    cols = [[] for _ in range(11)]
    t0 = now()
    for a in range(0, n, lane_chunk):
        m = min(lane_chunk, n - a)
        lane = np.arange(a, a + m, dtype=np.int64)
        pid_np = recv[lane // Kd].astype(np.uint32)
        k_np = (lane % Kd).astype(np.uint32)
        pid = U(pid_np); k = U(k_np)
        ug = [F(np.ascontiguousarray(us[j][k_np])) for j in range(4)]
        p, nn, (t, bv, nf) = c.patch_point(pid, ug[0], ug[1])
        wl = c.dir_in_bin(k // kappa, ug[2], ug[3])
        w = t * wl.x + bv * wl.y + nf * wl.z
        ok = dr.dot(w, nn) > 1e-3
        o = p + nn * 1e-4
        si = c.scene.ray_intersect(mi.Ray3f(o, w), ok)
        sid = c.shape_id(si)
        ph, bh = c.patch_bin(si, sid, -w)
        valid = ok & si.is_valid()
        hit = dr.select(valid & (ph >= 0), ph, I32(-1))
        th, bvh, nh = c.patch_frame(U(dr.maximum(ph, 0)))
        wm = -w
        out = [hit, bh, o.x, o.y, o.z, si.p.x, si.p.y, si.p.z, dr.dot(wm, th), dr.dot(wm, bvh), dr.dot(wm, nh)]
        dr.eval(out); dr.sync_thread()
        for i, x in enumerate(out):
            cols[i].append(np.asarray(x))
    dr.flush_malloc_cache()
    cc = [np.concatenate(x) for x in cols]
    return {'hit': cc[0].astype(np.int64), 'dbin': cc[1].astype(np.int64), 'o': np.stack(cc[2:5], 1).astype(np.float32),
            'phit': np.stack(cc[5:8], 1).astype(np.float32), 'wl': np.stack(cc[8:11], 1).astype(np.float32), 'seconds': now() - t0,
            'rays': int(n)}


def build_records(chart, basis, recv, Kd, tr, chunk=1 << 20):
    """Functional records with the torch statements of lr3_132.LR3Backend.relation (receiver hr from the ray origin, sender hs at the
    hit point, ga = angular hats of -w relative to the hit's outgoing bin), on the device, per ray chunk. -> CPU float32 tensors."""
    n = len(recv) * Kd
    S, A = basis.S, basis.A
    hit_n, dbin_n = tr['hit'], tr['dbin']
    hr = torch.empty(n, S, dtype=torch.float32); hs = torch.zeros(n, S, dtype=torch.float32); ga = torch.zeros(n, A, dtype=torch.float32)
    dg_r, dg_s = L3.DiagAcc(), L3.DiagAcc()
    nbin_eq = 0; nhit = 0; hr_max = 0.0
    recv_t = torch.as_tensor(recv, device=DEV)
    t0 = now()
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        pr = recv_t[torch.arange(a, b, device=DEV) // Kd]
        o = torch.as_tensor(tr['o'][a:b], device=DEV).double()
        h, lk, fb, oob = L3.LR3Backend.hats_diag(chart, pr, o)
        w = L3.LR3Backend.deposit_weights(chart, pr, h)
        hr[a:b] = w.float().cpu(); dg_r.add(lk, fb, oob); hr_max = max(hr_max, float(w.max()))
        hn = torch.as_tensor(hit_n[a:b], device=DEV); ok = hn >= 0
        if ok.any():
            j = hn[ok]
            ph = torch.as_tensor(tr['phit'][a:b], device=DEV)[ok].double()
            hh, lk2, fb2, oob2 = L3.LR3Backend.hats_diag(chart, j, ph)
            dg_s.add(lk2, fb2, oob2)
            wl = torch.as_tensor(tr['wl'][a:b], device=DEV)[ok]
            dn = torch.as_tensor(dbin_n[a:b], device=DEV)[ok]
            bl, _, _ = C.bin_local(wl[:, 0], wl[:, 1], wl[:, 2])
            nbin_eq += int((bl == dn).sum()); nhit += int(ok.sum())
            tz, tp = L3.within_bin(wl[:, 0], wl[:, 1], wl[:, 2], dn)
            idx = torch.arange(a, b)[ok.cpu()]
            hs[idx] = hh.float().cpu(); ga[idx] = basis.angular(tz, tp).float().cpu()
    sync()
    st = {'hats_s': now() - t0, 'receiver_origin_diag': dg_r.out(), 'sender_hit_diag': dg_s.out(), 'hr_max': hr_max,
          'ga_bin_equals_dbin_frac': nbin_eq / max(nhit, 1), 'hit_rays': nhit}
    return hr, hs, ga, st


def build_relation(be, chart, basis, recv, kappa, us):
    torch.cuda.reset_peak_memory_stats()
    sync(); t0 = now()
    tr = trace_rays(be, recv, kappa, us)
    Kd = NB * kappa
    hr, hs, ga, st = build_records(chart, basis, recv, Kd, tr)
    rw1 = ray_weights(kappa, us)
    rw = torch.as_tensor(np.tile(rw1, len(recv)))
    rel = C.Relation(len(recv), Kd, kappa, torch.as_tensor(tr['hit']), torch.as_tensor(tr['dbin']),
                     rw, domain=torch.zeros(len(recv) * Kd, dtype=torch.bool), hr=hr, hs=hs, ga=ga)
    sync()
    st.update(trace_s=tr['seconds'], total_s=now() - t0, rays=int(len(recv) * Kd), receivers=int(len(recv)), kappa=int(kappa), K=int(Kd),
              hit_frac=float((tr['hit'] >= 0).mean()), memory=gpu_snapshot(),
              record_bytes=int(sum(x.numel() * x.element_size() for x in (rel.hit, rel.dbin, rel.rw, rel.domain, hr, hs, ga))))
    rel.prov = C.Prov(producer='c4_dense132.build_relation', representation='functional',
                      revisions={**be.revision(), 'chart': chart.digest()},
                      note=f'cohort receivers {len(recv)}, kappa {kappa}, layout default_rng({TABLE_SEED}).random((4,1,{Kd}))')
    return rel, tr, st


def sub_relation(Rfull, recv):
    """Native records of receivers `recv` (receiver-major rows i * K + k) as a Relation over those receivers (senders global)."""
    K = Rfull.K
    r = (torch.as_tensor(recv).view(-1, 1) * K + torch.arange(K).view(1, -1)).reshape(-1)
    g = (lambda x: None if x is None else x[r])
    return C.Relation(len(recv), K, Rfull.kappa, Rfull.hit[r], Rfull.dbin[r], Rfull.rw[r], g(Rfull.domain), g(Rfull.hr), g(Rfull.hs),
                      g(Rfull.ga)), r


def tdiff(a, b):
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    if a.shape != b.shape:
        return {'shape_equal': False}
    if a.dtype == torch.bool or not a.is_floating_point():
        ne = (a != b)
        return {'shape_equal': True, 'bitwise_equal': bool(not ne.any()), 'mismatch': int(ne.sum()), 'n': int(a.numel())}
    d = (a.double() - b.double()).abs()
    return {'shape_equal': True, 'bitwise_equal': bool(torch.equal(a, b)), 'max_abs': float(d.max()) if d.numel() else 0.0,
            'mismatch': int((d > 0).sum()), 'n': int(a.numel())}


# ====================================================================================================================== evaluation
def find_ckpt(train_root, arm, seed, name):
    return Path(train_root) / f'lr3_{arm}_s{seed}' / name


def load_run(path, arm_expected, B, dev):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    cfg = {}
    if isinstance(obj, dict) and 'model' in obj and 'cfg' in obj:
        cfg, state = obj['cfg'], obj['model']
    else:
        state = obj
        mp = Path(path).with_name('model_meta.json')
        if mp.exists():
            cfg = json.loads(mp.read_text(encoding='utf-8')).get('cfg', {})
    arm = cfg.get('arm', arm_expected)
    basis = C.Basis(*cfg['basis']) if cfg.get('basis') else TR.ARM_BASIS[arm_expected]
    flags = {'cfg_arm': cfg.get('arm'), 'cfg_basis': cfg.get('basis'), 'cfg_relation': cfg.get('relation'),
             'cfg_seed': cfg.get('seed'), 'cfg_steps': cfg.get('steps'), 'cfg_present': bool(cfg)}
    model, mflags = TR.load_model_for_eval(state, arm_expected, basis)
    flags.update(mflags)
    model = model.to(dev).eval()
    if B.rows is not None:
        flags['rows_equal_checkpoint'] = bool(torch.equal(TR.native_of(model).mat_states.cpu(), B.rows.cpu()))
        TR.set_rows(model, B.rows.to(dev))
    flags['arm_matches'] = (arm == arm_expected)
    flags['basis_matches'] = tuple(dataclasses_astuple(model.basis)) == tuple(dataclasses_astuple(TR.ARM_BASIS[arm_expected]))
    return model, flags


def dataclasses_astuple(b):
    return (b.su, b.sv, b.az, b.ap)


class Acc:
    """Float64 sums per (cohort, item) for one run."""

    KEYS = ('e_absdiff', 'e_abs_n', 'e_sum_n', 'e_sum_d', 'eb_absdiff', 'eb_abs_n', 'eb_sum_n', 'eb_sum_d',
            'bs_absdiff', 'bs_abs_n', 'bs_sum_n', 'bs_sum_d', 'w_absdiff', 'w_abs_n', 'w_sum_n', 'w_sum_d',
            'err_s_n', 'err_s_d', 'sq_s_n', 'sq_s_d', 't_s', 't_s_sq', 'err_w_n', 'err_w_d', 'sq_w_n', 'sq_w_d', 't_w', 't_w_sq',
            'pt_n', 'pt_sse_pred_n', 'pt_sse_pred_d', 'pt_sse_dev_n', 'pt_sse_dev_d', 'pt_sst_dev', 'pt_val_sq',
            'tgt_half_absdiff_s', 'tgt_half_sum_s', 'tgt_half_absdiff_w', 'tgt_half_sum_w')

    def __init__(self, cohorts):
        self.rows = {c: [] for c in cohorts}

    def new_row(self, item):
        return {'item': item, **{k: 0.0 for k in self.KEYS}}


def f64sum(x):
    return float(x.double().sum())


def summarize(rows):
    """Metrics from the per-item float64 sums of one (run, cohort)."""
    tot = {k: sum(r[k] for r in rows) for k in Acc.KEYS}
    q = lambda a, b: a / b if b > 0 else float('nan')
    out = {
        'items': len(rows),
        'incident_e': {'rel_l1_dense_vs_native': q(tot['e_absdiff'], tot['e_abs_n']), 'ratio_dense_over_native': q(tot['e_sum_d'], tot['e_sum_n']),
                       'sum_native': tot['e_sum_n'], 'sum_dense': tot['e_sum_d']},
        'incident_ebar': {'rel_l1_dense_vs_native': q(tot['eb_absdiff'], tot['eb_abs_n']), 'ratio_dense_over_native': q(tot['eb_sum_d'], tot['eb_sum_n']),
                          'sum_native': tot['eb_sum_n'], 'sum_dense': tot['eb_sum_d']},
        'outgoing_single_Bs': {'rel_l1_dense_vs_native': q(tot['bs_absdiff'], tot['bs_abs_n']), 'ratio_dense_over_native': q(tot['bs_sum_d'], tot['bs_sum_n']),
                               'sum_native': tot['bs_sum_n'], 'sum_dense': tot['bs_sum_d']},
        'outgoing_whole': {'rel_l1_dense_vs_native': q(tot['w_absdiff'], tot['w_abs_n']), 'ratio_dense_over_native': q(tot['w_sum_d'], tot['w_sum_n']),
                           'sum_native': tot['w_sum_n'], 'sum_dense': tot['w_sum_d']},
        'error_vs_val': {
            'single_Bs_vs_f2': {'native_rel_l1': q(tot['err_s_n'], tot['t_s']), 'dense_rel_l1': q(tot['err_s_d'], tot['t_s']),
                                'native_rel_l2': math.sqrt(q(tot['sq_s_n'], tot['t_s_sq'])) if tot['t_s_sq'] > 0 else float('nan'),
                                'dense_rel_l2': math.sqrt(q(tot['sq_s_d'], tot['t_s_sq'])) if tot['t_s_sq'] > 0 else float('nan'),
                                'pred_over_target_native': q(tot['bs_sum_n'], tot['t_s']), 'pred_over_target_dense': q(tot['bs_sum_d'], tot['t_s']),
                                'target_half_diff_rel_l1': q(tot['tgt_half_absdiff_s'], tot['tgt_half_sum_s'])},
            'whole_vs_f2_plus_fhF': {'native_rel_l1': q(tot['err_w_n'], tot['t_w']), 'dense_rel_l1': q(tot['err_w_d'], tot['t_w']),
                                     'native_rel_l2': math.sqrt(q(tot['sq_w_n'], tot['t_w_sq'])) if tot['t_w_sq'] > 0 else float('nan'),
                                     'dense_rel_l2': math.sqrt(q(tot['sq_w_d'], tot['t_w_sq'])) if tot['t_w_sq'] > 0 else float('nan'),
                                     'pred_over_target_native': q(tot['w_sum_n'], tot['t_w']), 'pred_over_target_dense': q(tot['w_sum_d'], tot['t_w']),
                                     'target_half_diff_rel_l1': q(tot['tgt_half_absdiff_w'], tot['tgt_half_sum_w'])}},
        'pointwise': {'samples': int(tot['pt_n']), 'sse_pred_native': tot['pt_sse_pred_n'], 'sse_pred_dense': tot['pt_sse_pred_d'],
                      'pred_rel_l2_native': math.sqrt(q(tot['pt_sse_pred_n'], tot['pt_val_sq'])) if tot['pt_val_sq'] > 0 else float('nan'),
                      'pred_rel_l2_dense': math.sqrt(q(tot['pt_sse_pred_d'], tot['pt_val_sq'])) if tot['pt_val_sq'] > 0 else float('nan'),
                      'dev_explained_native': 1 - q(tot['pt_sse_dev_n'], tot['pt_sst_dev']) if tot['pt_sst_dev'] > 0 else float('nan'),
                      'dev_explained_dense': 1 - q(tot['pt_sse_dev_d'], tot['pt_sst_dev']) if tot['pt_sst_dev'] > 0 else float('nan'),
                      'note': 'L_single(x, w) = Bs[p, d] + D (train132.deviation_chunk) vs the val sidecar sample; D == 0 for the scalar arm'},
        'sums': tot}
    per_item = []
    for r in rows:
        per_item.append({'item': r['item'],
                         'single_native_rel_l1': q(r['err_s_n'], r['t_s']), 'single_dense_rel_l1': q(r['err_s_d'], r['t_s']),
                         'whole_native_rel_l1': q(r['err_w_n'], r['t_w']), 'whole_dense_rel_l1': q(r['err_w_d'], r['t_w']),
                         'incident_e_rel_l1': q(r['e_absdiff'], r['e_abs_n']), 'bs_rel_l1': q(r['bs_absdiff'], r['bs_abs_n']),
                         'pt_sse_pred_native': r['pt_sse_pred_n'], 'pt_sse_pred_dense': r['pt_sse_pred_d']})
    out['per_item'] = per_item
    out['paired_dense_minus_native'] = {
        'single_rel_l1': boot_paired([p['single_dense_rel_l1'] - p['single_native_rel_l1'] for p in per_item]),
        'whole_rel_l1': boot_paired([p['whole_dense_rel_l1'] - p['whole_native_rel_l1'] for p in per_item]),
        'note': 'descriptive; per-item rel L1 differences, bootstrap over val items (protocol VE resampling rule)'}
    return out


@torch.no_grad()
def evaluate(args, be, B, Rfull, chart, cohorts, recv, rel_nat_c, rel_den_c, runs, items, item_paths, R):
    """Item-outer, run-inner. Fills R['arms'] and R['checks']['flight_consistency']."""
    N = B.rel.N
    ridx = torch.as_tensor(recv, device=DEV)
    lmask = {c: torch.as_tensor(np.isin(recv, np.asarray(cohorts[c])), device=DEV) for c in cohorts}
    gl = -np.ones(N, np.int64); gl[recv] = np.arange(len(recv))
    glob2loc = torch.as_tensor(gl, device=DEV)
    in_coh = {c: torch.zeros(N, dtype=torch.bool, device=DEV) for c in cohorts}
    for c in cohorts:
        in_coh[c][torch.as_tensor(np.asarray(cohorts[c]), device=DEV)] = True
    relN = rel_nat_c.to(DEV); relD = rel_den_c.to(DEV)
    gs = B.gs
    mass_h2 = B.mass.to(DEV)
    act_h2 = B.active.to(DEV) if B.active is not None else None
    # factors once per run (geometry only)
    for rn in runs:
        rn['f'] = rn['model'].factors(gs)
        rn['acc'] = Acc(cohorts)
        S = rn['model'].basis.S
        rn['mass'] = mass_h2 if S > 1 else torch.ones(N, 1, device=DEV)
        rn['active'] = act_h2 if S > 1 else None
    need_sigma = any(rn['model'].basis.S > 1 for rn in runs)
    fc = R['checks'].setdefault('flight_consistency', {})
    t_items = now()
    for ii, it in enumerate(items):
        t0 = now()
        d = it.load(need_sigma, True)
        with np.load(item_paths[ii]) as z:                 # val halves of the cohort receivers (target noise, descriptive)
            halves = 'f2b' in z.files
            if halves:
                f2a, f2b = z['f2'][:, recv], z['f2b'][:, recv]
                fha, fhb = z['fhF'][:, recv], z['fhFb'][:, recv]
        batch = TR.to_device(d, DEV)
        t_load = now() - t0
        t2c = batch['f2'][:, ridx]; thc = batch['fh'][:, ridx]
        twc = t2c + thc
        for rn in runs:
            f, model = rn['f'], rn['model']
            basis = model.basis
            mass = rn['mass']
            sigma = batch['sigma'] if basis.S > 1 else batch['s'].unsqueeze(2)
            u = C.node_activations(f, sigma)
            um = torch.einsum('ns,lnscr->lncr', mass.to(u.dtype), u)
            yt = C.tail(f, gs, um)
            e_n = C.flight(f, relN, u, basis)
            e_d = C.flight(f, relD, u, basis)
            cR, aR, mR = f['c'][ridx], f['a'][ridx], mass[ridx]
            Bt = torch.einsum('ndcr,lncr->lndc', aR, yt[:, ridx])
            outs = {}
            for tag, e in (('n', e_n), ('d', e_d)):
                y = torch.einsum('nmcr,lnsmc->lnscr', cR, e)
                ym = torch.einsum('ns,lnscr->lncr', mR.to(y.dtype), y)
                Bs = torch.einsum('ndcr,lncr->lndc', aR, ym)
                Eb = torch.einsum('ns,lnsmc->lnmc', mR.to(e.dtype), e)
                outs[tag] = {'e': e, 'y': y, 'ym': ym, 'Bs': Bs, 'Eb': Eb, 'W': Bs + Bt}
            if ii == 0:                                        # internal check: cohort flight == full flight restricted
                tf = now()
                full = TR.apply_functional(f, gs, Rfull, sigma, mass, basis, ckpt=False)
                Bs_f, Bt_f = C.bin_mean_tables(f, full['y_single'], full['y_tail'], mass)
                ef = full['e'][:, ridx]
                rel_e = float((ef - e_n).abs().max() / ef.abs().max().clamp(min=1e-30))
                rel_bs = float((Bs_f[:, ridx] - outs['n']['Bs']).abs().max() / Bs_f[:, ridx].abs().max().clamp(min=1e-30))
                rel_bt = float((Bt_f[:, ridx] - Bt).abs().max() / Bt_f[:, ridx].abs().max().clamp(min=1e-30))
                fc[rn['label']] = {'e_cohort_vs_full_max_rel': rel_e, 'Bs_cohort_vs_full_max_rel': rel_bs, 'Bt_cohort_vs_full_max_rel': rel_bt,
                                   'tol': 1e-5, 'pass': bool(rel_e <= 1e-5 and rel_bs <= 1e-5 and rel_bt <= 1e-5), 'seconds': now() - tf}
                del full, Bs_f, Bt_f, ef
            # pointwise samples at cohort receivers
            pt = {}
            Ls = batch['s'].shape[0]
            ybar = {tag: outs[tag]['ym'] if 'phi' in f else None for tag in outs}
            aL = aR; phL = f['phi'][ridx] if 'phi' in f else None
            actL = rn['active'][ridx] if rn['active'] is not None else None
            for c in cohorts:
                pt[c] = dict(n=0.0, sse_pred_n=0.0, sse_pred_d=0.0, sse_dev_n=0.0, sse_dev_d=0.0, sst_dev=0.0, val_sq=0.0)
            for l in range(Ls):
                ok = batch['ok'][l]
                pid = batch['pid'][l].long()
                sel = ok & (glob2loc[pid] >= 0)
                if not bool(sel.any()):
                    continue
                pg = pid[sel]; pl = glob2loc[pg]
                bn = batch['bn'][l][sel].long()
                uu, vv = batch['u'][l][sel].float(), batch['v'][l][sel].float()
                tz, tp = batch['tz'][l][sel].float(), batch['tp'][l][sel].float()
                val = batch['val'][l][sel]
                T = val - batch['f2'][l, pg, bn]
                Dd = {}
                for tag in outs:
                    Dd[tag] = TR.deviation_chunk(aL, phL, outs[tag]['y'][l], None if ybar[tag] is None else ybar[tag][l], mR, basis,
                                                 pl, bn, uu, vv, tz, tp, active=actL)
                pred = {tag: outs[tag]['Bs'][l, pl, bn] + Dd[tag] for tag in outs}
                for c in cohorts:
                    mk = in_coh[c][pg]
                    if not bool(mk.any()):
                        continue
                    q_ = pt[c]
                    q_['n'] += float(mk.sum())
                    q_['sse_pred_n'] += f64sum((pred['n'][mk] - val[mk]) ** 2); q_['sse_pred_d'] += f64sum((pred['d'][mk] - val[mk]) ** 2)
                    q_['sse_dev_n'] += f64sum((Dd['n'][mk] - T[mk]) ** 2); q_['sse_dev_d'] += f64sum((Dd['d'][mk] - T[mk]) ** 2)
                    q_['sst_dev'] += f64sum(T[mk] ** 2); q_['val_sq'] += f64sum(val[mk] ** 2)
            # accumulate per cohort
            for c in cohorts:
                m = lmask[c]
                row = rn['acc'].new_row(d.get('name'))
                en, ed = outs['n']['e'][:, m], outs['d']['e'][:, m]
                row['e_absdiff'] = f64sum((ed - en).abs()); row['e_abs_n'] = f64sum(en.abs()); row['e_sum_n'] = f64sum(en); row['e_sum_d'] = f64sum(ed)
                bn_, bd_ = outs['n']['Eb'][:, m], outs['d']['Eb'][:, m]
                row['eb_absdiff'] = f64sum((bd_ - bn_).abs()); row['eb_abs_n'] = f64sum(bn_.abs()); row['eb_sum_n'] = f64sum(bn_); row['eb_sum_d'] = f64sum(bd_)
                sn, sd = outs['n']['Bs'][:, m], outs['d']['Bs'][:, m]
                row['bs_absdiff'] = f64sum((sd - sn).abs()); row['bs_abs_n'] = f64sum(sn.abs()); row['bs_sum_n'] = f64sum(sn); row['bs_sum_d'] = f64sum(sd)
                wn, wd = outs['n']['W'][:, m], outs['d']['W'][:, m]
                row['w_absdiff'] = f64sum((wd - wn).abs()); row['w_abs_n'] = f64sum(wn.abs()); row['w_sum_n'] = f64sum(wn); row['w_sum_d'] = f64sum(wd)
                ts, tw = t2c[:, m], twc[:, m]
                row['err_s_n'] = f64sum((sn - ts).abs()); row['err_s_d'] = f64sum((sd - ts).abs())
                row['sq_s_n'] = f64sum((sn - ts) ** 2); row['sq_s_d'] = f64sum((sd - ts) ** 2)
                row['t_s'] = f64sum(ts); row['t_s_sq'] = f64sum(ts ** 2)
                row['err_w_n'] = f64sum((wn - tw).abs()); row['err_w_d'] = f64sum((wd - tw).abs())
                row['sq_w_n'] = f64sum((wn - tw) ** 2); row['sq_w_d'] = f64sum((wd - tw) ** 2)
                row['t_w'] = f64sum(tw); row['t_w_sq'] = f64sum(tw ** 2)
                q_ = pt[c]
                row.update(pt_n=q_['n'], pt_sse_pred_n=q_['sse_pred_n'], pt_sse_pred_d=q_['sse_pred_d'], pt_sse_dev_n=q_['sse_dev_n'],
                           pt_sse_dev_d=q_['sse_dev_d'], pt_sst_dev=q_['sst_dev'], pt_val_sq=q_['val_sq'])
                if halves:
                    mc = lmask[c].cpu().numpy()
                    row['tgt_half_absdiff_s'] = float(np.abs(f2a[:, mc].astype(np.float64) - f2b[:, mc]).sum())
                    row['tgt_half_sum_s'] = float(np.abs(f2a[:, mc].astype(np.float64) + f2b[:, mc]).sum())
                    wa, wb = f2a[:, mc].astype(np.float64) + fha[:, mc], f2b[:, mc].astype(np.float64) + fhb[:, mc]
                    row['tgt_half_absdiff_w'] = float(np.abs(wa - wb).sum()); row['tgt_half_sum_w'] = float(np.abs(wa + wb).sum())
                rn['acc'].rows[c].append(row)
                fin = all(math.isfinite(row[k]) for k in Acc.KEYS)
                rn.setdefault('finite', True)
                rn['finite'] = rn['finite'] and fin
            del outs, u, um, yt, e_n, e_d
        del batch, d
        print(f'[c4] item {ii + 1}/{len(items)} load {t_load:.1f}s total {now() - t0:.1f}s', flush=True)
    R['timings']['evaluation_s'] = now() - t_items
    R['timings']['evaluation_items'] = len(items)


# ====================================================================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--dev', action='store_true', help='development mode (default items 0:1; overrides allowed)')
    ap.add_argument('--data', default=str(DATA_DEFAULT))
    ap.add_argument('--split', default='val')
    ap.add_argument('--items', default=None, help=f'item span a:b (full: {VAL_ITEMS})')
    ap.add_argument('--sidecar-root', default=str(SIDECAR_DEFAULT))
    ap.add_argument('--relation', default=str(REL_DEFAULT))
    ap.add_argument('--cohorts', default=str(COHORTS))
    ap.add_argument('--train-root', default=str(TRAIN_DEFAULT))
    ap.add_argument('--ckpt-name', default='model.pt')
    ap.add_argument('--ckpt', action='append', default=[], help='LABEL:SEED=PATH override, LABEL in {C3, C3s} (dev)')
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full_mode = not a.dev
    items_spec = a.items or ('0:1' if a.dev else VAL_ITEMS)
    R = {'module': MODULE, 'protocol': 'int132_v1', 'mode': 'full' if full_mode else 'dev', 'stack': {}, 'provenance': {}, 'timings': {},
         'interpretations': INTERPRETATIONS, 'checks': {}, 'arms': {}, 'cohorts': {}, 'relation_build': {}, 'limitations': [],
         'args': vars(a)}
    t_all = now()
    try:
        if full_mode:
            bad = []
            if items_spec != VAL_ITEMS: bad.append(f'--items {items_spec} != {VAL_ITEMS}')
            if a.split != 'val': bad.append(f'--split {a.split} != val')
            if a.ckpt: bad.append('--ckpt overrides are dev-only')
            if Path(a.relation).resolve() != REL_DEFAULT.resolve(): bad.append('--relation differs from the protocol relation')
            if Path(a.cohorts).resolve() != COHORTS.resolve(): bad.append('--cohorts differs from the protocol cohort file')
            if bad:
                raise SystemExit('full mode refuses non-protocol settings: ' + '; '.join(bad))
        R['stack'] = {'python': sys.version.split()[0], 'torch': torch.__version__, 'mitsuba': mi.__version__, 'drjit': dr.__version__,
                      'cuda_device': torch.cuda.get_device_name(0), 'variant': mi.variant()}
        # ---------------------------------------------------------------------------------------------- provenance
        prot = json.loads(PROTOCOL.read_text(encoding='utf-8'))
        src = json.loads(SOURCES.read_text(encoding='utf-8'))
        c4txt = prot['stages']['C']['arms']['C4']
        R['checks']['protocol_text'] = {'C4': c4txt, 'kappa_dense_32_in_text': 'kappa_dense 32' in c4txt,
                                        'c3_seeds_in_text': all(str(s) in prot['stages']['C']['arms']['C3'] for s in SEEDS),
                                        'protocol_status_frozen': str(prot.get('status', '')).startswith('FROZEN')}
        frozen = {}
        for rel_path, sha in src['files'].items():
            p = REPO / rel_path
            frozen[rel_path] = {'expected': sha, 'actual': C.sha256_file(p) if p.exists() else None}
            frozen[rel_path]['equal'] = frozen[rel_path]['actual'] == sha
        R['provenance'].update(git_head=git_head(), script=str(Path(__file__).resolve().relative_to(REPO)),
                               script_sha256_lf=C.sha256_file(__file__), script_git_status=git_dirty([Path(__file__)]),
                               frozen_sources=frozen, frozen_sources_all_equal=all(v['equal'] for r, v in frozen.items() if not r.startswith('docs/')),
                               frozen_docs_changed=sorted(r for r, v in frozen.items() if r.startswith('docs/') and not v['equal']),
                               lr3_132_code_sha256=L3.code_sha(), train132_sha256_lf=C.sha256_file(HERE / 'train132.py'),
                               cohorts_file_sha256_lf=C.sha256_file(a.cohorts), protocol_sha256_lf=C.sha256_file(PROTOCOL))
        # ---------------------------------------------------------------------------------------------- cohorts
        coh = json.loads(Path(a.cohorts).read_text(encoding='utf-8'))
        cohorts = {'random': [int(x) for x in coh['random']], 'near': [int(x) for x in coh['near']]}
        recv = np.array(sorted(set(cohorts['random']) | set(cohorts['near'])), np.int64)
        R['cohorts'] = {'random': len(cohorts['random']), 'near': len(cohorts['near']), 'union': int(len(recv)),
                        'overlap': len(set(cohorts['random']) & set(cohorts['near'])), 'rule': coh.get('rule'),
                        'near_median_dist_max_m_file': coh.get('near_median_dist_max_m')}
        R['checks']['cohort_sizes'] = {'pass': len(cohorts['random']) == 258 and len(cohorts['near']) == 256,
                                       'random': len(cohorts['random']), 'near': len(cohorts['near'])}
        # ---------------------------------------------------------------------------------------------- native relation
        t0 = now()
        rsha = sha_raw(a.relation)
        d = torch.load(a.relation, map_location='cpu', weights_only=True)
        dig = TR.relation_digest(d)
        R['provenance']['relation'] = {'path': str(a.relation), 'file_sha256': rsha, 'digest': dig, 'stored_digest': d['digest'],
                                       'expected_file_sha256': src['relation_lr3']['file_sha256'], 'expected_digest': src['relation_lr3']['digest']}
        # identity = content digest (train132.relation_digest); the file bytes are rewritten with the same content by lr3_132
        # --selftest (torch.save serialisation), so a file-sha difference is reported, not gated
        R['checks']['relation_identity'] = {'pass': bool(dig == d['digest'] == src['relation_lr3']['digest']),
                                            'digest_ok': dig == d['digest'], 'matches_sources132': dig == src['relation_lr3']['digest'],
                                            'file_sha_matches_sources132': rsha == src['relation_lr3']['file_sha256']}
        B = TR._bundle_from_dict(d, 'cpu', a.relation)
        mass64, active_f = d['mass'].numpy(), d['active'].numpy()
        meta = json.loads(d['meta'])
        Rfull_cpu = B.rel
        assert tuple(B.basis) == (3, 3, 3, 3) and B.rel.K == K_NAT and B.rel.kappa == KAPPA_NAT, (B.basis, B.rel.K, B.rel.kappa)
        N = B.rel.N
        assert recv.min() >= 0 and recv.max() < N
        R['timings']['relation_load_s'] = now() - t0
        # near-cohort rule recomputed from geometry.npz (provenance check of the prospectively fixed cohort; informational)
        try:
            z = np.load(Path(a.data) / 'geometry.npz')
            hit = z['hit'].reshape(N, -1).astype(np.int64); pc = z['pc'].astype(np.float64)
            valid = hit >= 0
            frac = valid.mean(1)
            dist = np.linalg.norm(pc[np.where(valid, hit, 0)] - pc[:, None, :], axis=-1)
            med = np.array([np.median(dist[i][valid[i]]) if valid[i].any() else np.inf for i in range(N)])
            elig = np.nonzero(frac >= 0.25)[0]
            near_re = np.sort(elig[np.argsort(med[elig], kind='stable')[:256]])
            R['cohorts']['near_recomputed'] = {'equal_to_file': bool(np.array_equal(near_re, np.sort(cohorts['near']))),
                                               'symmetric_difference': int(len(set(near_re.tolist()) ^ set(cohorts['near']))),
                                               'max_median_dist_m': float(med[np.asarray(cohorts['near'])].max()),
                                               'min_valid_frac': float(frac[np.asarray(cohorts['near'])].min()),
                                               'random_cohort_median_dist_m_median': float(np.median(med[np.asarray(cohorts['random'])][np.isfinite(med[np.asarray(cohorts['random'])])]))}
            del z, hit, dist
        except Exception as e:  # noqa: BLE001
            R['cohorts']['near_recomputed'] = {'error': repr(e)}
        # ---------------------------------------------------------------------------------------------- backend + chart
        t0 = now()
        be = L3.LR3Backend()
        R['timings']['backend_init_s'] = now() - t0
        R['provenance']['backend_revision'] = be.revision()
        t0 = now()
        chart = be.chart(H2_BASIS)
        R['timings']['chart_s'] = now() - t0
        ch_chk = {'mass_vs_file': tdiff(torch.as_tensor(chart.mass), torch.as_tensor(mass64)),
                  'active_vs_file': tdiff(torch.as_tensor(chart.active), torch.as_tensor(active_f)),
                  'box_lo_vs_file_meta_max_abs': float(np.abs(chart.lo - np.asarray(meta['chart_box_lo'])).max()),
                  'box_hi_vs_file_meta_max_abs': float(np.abs(chart.hi - np.asarray(meta['chart_box_hi'])).max()),
                  'chart_digest': chart.digest(),
                  'chart_digest_file_prov': json.loads(d['prov']).get('revisions', {}).get('chart')}
        # fresh exact re-integration on the same box / fan (exact chart masses, M_MIN rule)
        t0 = now()
        ch2 = C.Chart(chart.cen, chart.t, chart.b, chart.lo, chart.hi, basis=H2_BASIS)
        _, mst = C.exact_chart_masses(ch2, be.fan(H2_BASIS), N, patch_area=be.G.PAREA, level=be.cfg['mass_level'])
        ch_chk['fresh_exact_mass_vs_chart'] = tdiff(torch.as_tensor(ch2.mass), torch.as_tensor(chart.mass))
        ch_chk['fresh_exact_active_vs_chart'] = tdiff(torch.as_tensor(ch2.active), torch.as_tensor(chart.active))
        ch_chk['fresh_exact_stats'] = mst
        ch_chk['fresh_exact_s'] = now() - t0
        ch_chk['pass'] = bool(ch_chk['mass_vs_file']['bitwise_equal'] and ch_chk['active_vs_file']['bitwise_equal']
                              and ch_chk['box_lo_vs_file_meta_max_abs'] == 0.0 and ch_chk['box_hi_vs_file_meta_max_abs'] == 0.0
                              and ch_chk['fresh_exact_mass_vs_chart']['bitwise_equal'] and ch_chk['fresh_exact_active_vs_chart']['bitwise_equal']
                              and ch_chk['chart_digest'] == ch_chk['chart_digest_file_prov'])
        R['checks']['chart_identity'] = ch_chk
        del ch2
        be.release_caches()
        # ---------------------------------------------------------------------------------------------- validation (kappa = 8, native layout)
        us8 = layout(KAPPA_NAT)
        lay_eq = bool(np.array_equal(us8, be.ctx.u_state_np[:, 0]))
        rw8 = ray_weights(KAPPA_NAT, us8)
        rw_eq = bool(np.array_equal(rw8, M86.ray_weights()))
        rel8, tr8, st8 = build_relation(be, chart, H2_BASIS, recv, KAPPA_NAT, us8)
        sub, rows_idx = sub_relation(Rfull_cpu, recv)
        val = {'layout_equals_native_u_state': lay_eq, 'ray_weights_equal_model86': rw_eq,
               'hit': tdiff(rel8.hit, sub.hit), 'dbin_all': tdiff(rel8.dbin, sub.dbin),
               'dbin_on_hits': tdiff(rel8.dbin[sub.hit >= 0], sub.dbin[sub.hit >= 0]), 'rw': tdiff(rel8.rw, sub.rw),
               'hr': tdiff(rel8.hr, sub.hr), 'hs': tdiff(rel8.hs, sub.hs), 'ga': tdiff(rel8.ga, sub.ga),
               'domain': tdiff(rel8.domain, sub.domain), 'build': st8, 'receivers': int(len(recv)), 'rays': int(rel8.hit.numel())}
        val['pass'] = bool(lay_eq and rw_eq and all(val[k]['bitwise_equal'] for k in ('hit', 'dbin_all', 'rw', 'hr', 'hs', 'ga', 'domain')))
        if not val['pass']:
            mis = (rel8.hit != sub.hit)
            val['explain'] = {'hit_mismatch_rays': int(mis.sum()),
                              'hr_max_abs': val['hr'].get('max_abs'), 'hs_max_abs_on_equal_hits': float((rel8.hs[~mis] - sub.hs[~mis]).abs().max()) if (~mis).any() else None,
                              'ga_max_abs_on_equal_hits': float((rel8.ga[~mis] - sub.ga[~mis]).abs().max()) if (~mis).any() else None}
        R['relation_build']['validation_kappa8_native_layout'] = val
        R['checks']['dense_validation_kappa8'] = {'pass': val['pass']}
        del rel8, tr8
        # ---------------------------------------------------------------------------------------------- dense relation (kappa 32)
        usd = layout(KAPPA_DENSE)
        relD, trD, stD = build_relation(be, chart, H2_BASIS, recv, KAPPA_DENSE, usd)
        Kd = NB * KAPPA_DENSE
        pid_d = torch.as_tensor(recv).repeat_interleave(Kd)
        mass_t = torch.as_tensor(chart.mass)
        hr_id = ((relD.hr.double() * mass_t[pid_d]).sum(1) - 1).abs()
        rw_rb_d = relD.rw.view(len(recv), NB, KAPPA_DENSE).double().sum(-1)
        rw_rb_n = sub.rw.view(len(recv), NB, KAPPA_NAT).double().sum(-1)
        iz = torch.arange(NB) // S86.NPHI
        rw_exact = (S86.DOMEGA * (iz.double() + 0.5) / S86.NZ).view(1, NB)
        hd = relD.hit.view(len(recv), Kd)
        dist_d = None
        okD = trD['hit'] >= 0
        if okD.any():
            pc = be.G.PC.astype(np.float64)
            dd = np.linalg.norm(pc[np.where(okD, trD['hit'], 0)] - pc[np.repeat(recv, Kd)], axis=1)
            dist_d = {c: float(np.median(dd[okD & np.isin(np.repeat(recv, Kd), cohorts[c])])) for c in cohorts}
        dstats = {**stD, 'masses_used': 'chart.mass (exact; equal to relation132_lr3.pt mass, see checks.chart_identity)',
                  'hr_mass_identity_max_abs': float(hr_id.max()),
                  'rw_per_receiver_bin_dense_minus_exact_rel': {'max_abs': float(((rw_rb_d - rw_exact) / rw_exact).abs().max()),
                                                                 'mean': float(((rw_rb_d - rw_exact) / rw_exact).mean())},
                  'rw_per_receiver_bin_native_minus_exact_rel': {'max_abs': float(((rw_rb_n - rw_exact) / rw_exact).abs().max()),
                                                                  'mean': float(((rw_rb_n - rw_exact) / rw_exact).mean())},
                  'rw_sum_per_receiver_dense': float(relD.rw.view(len(recv), Kd).double().sum(1).mean()),
                  'rw_sum_per_receiver_native': float(sub.rw.view(len(recv), K_NAT).double().sum(1).mean()),
                  'rw_sum_exact_pi': math.pi,
                  'hit_frac_by_cohort': {c: float((hd[torch.as_tensor(np.isin(recv, cohorts[c]))] >= 0).double().mean()) for c in cohorts},
                  'native_hit_frac_by_cohort': {c: float((sub.hit.view(len(recv), K_NAT)[torch.as_tensor(np.isin(recv, cohorts[c]))] >= 0).double().mean()) for c in cohorts},
                  'median_hit_centroid_distance_m_by_cohort': dist_d,
                  'layout': f'default_rng({TABLE_SEED}).random((4, 1, {Kd}), float32)[:, 0]',
                  'layout_sha256': hashlib.sha256(usd.tobytes()).hexdigest(),
                  'extrapolated_full_scene': {'rays': int(N * Kd), 'record_bytes': int(stD['record_bytes'] * N / len(recv)),
                                              'build_s_linear': stD['total_s'] * N / len(recv),
                                              'note': 'linear extrapolation of the cohort build to all N receivers (descriptive)'}}
        R['relation_build']['dense'] = dstats
        R['checks']['dense_records'] = {'pass': bool(dstats['hr_mass_identity_max_abs'] <= 1e-5 and torch.isfinite(relD.hr).all()
                                                     and torch.isfinite(relD.hs).all() and torch.isfinite(relD.ga).all()
                                                     and torch.isfinite(relD.rw).all() and int(relD.hit.max()) < N),
                                        'hr_mass_identity_tol': 1e-5}
        if a.dev:
            torch.save({'recv': torch.as_tensor(recv), 'hit': relD.hit, 'dbin': relD.dbin, 'rw': relD.rw}, out / 'c4_dense_relation_core.pt')
        # ---------------------------------------------------------------------------------------------- checkpoints
        over = {}
        for s_ in a.ckpt:
            lab, pth = s_.split('=', 1)
            l_, sd_ = lab.split(':')
            over[(l_, int(sd_))] = Path(pth)
        runs, missing = [], []
        for lab, arm, seed in RUNS:
            pth = over.get((lab, seed), find_ckpt(a.train_root, arm, seed, a.ckpt_name))
            key = f'{lab}_s{seed}'
            if not pth.exists():
                missing.append({'run': key, 'path': str(pth)})
                R['arms'][key] = {'label': lab, 'arm': arm, 'seed': seed, 'ckpt': str(pth), 'status': 'MISSING'}
                continue
            model, fl = load_run(pth, arm, B, DEV)
            meta_p = pth.with_name('model_meta.json')
            info = {'label': lab, 'arm': arm, 'seed': seed, 'ckpt': str(pth), 'ckpt_sha256': sha_raw(pth),
                    'param_sha256': C.sha256_state_dict(model.state_dict()), 'flags': fl,
                    'model_meta_sha256': sha_raw(meta_p) if meta_p.exists() else None, 'status': 'LOADED'}
            if meta_p.exists():
                mm = json.loads(meta_p.read_text(encoding='utf-8'))
                info['training_relation_digest'] = mm.get('relation_digest')
                info['training_relation_matches'] = mm.get('relation_digest') in (None, dig)
            R['arms'][key] = info
            runs.append({'label': key, 'model': model})
        R['missing_checkpoints'] = missing
        # ---------------------------------------------------------------------------------------------- items
        i0, i1 = parse_span(items_spec)
        paths = TR.list_items(a.data, a.split)[i0:i1]
        items = [TR.Item(p, 'F', a.sidecar_root) for p in paths]
        nosc = [str(it.path) for it in items if it.sidecar is None]
        R['provenance']['items'] = []
        if runs:
            if nosc and any(r['model'].basis.S > 1 for r in runs):
                raise SystemExit(f'sidecar missing for {len(nosc)} items (h2 arm needs sigma; pointwise needs samples): {nosc[:3]}')
            t0 = now()
            for it in items:
                R['provenance']['items'].append({'item': str(it.path), 'item_sha256': sha_raw(it.path),
                                                 'sidecar': str(it.sidecar) if it.sidecar else None,
                                                 'sidecar_sha256': sha_raw(it.sidecar) if it.sidecar else None})
            R['timings']['hash_items_s'] = now() - t0
            relN_c, _ = sub_relation(Rfull_cpu, recv)
            Rfull_dev = Rfull_cpu.to(DEV)
            B.gs = TR.GeoT(N, B.rel.K, B.gs.cen.to(DEV), B.gs.nrm.to(DEV), B.gs.tan.to(DEV), B.gs.area.to(DEV), B.gs.mat.to(DEV),
                           Rfull_dev.hit, Rfull_dev.dbin)
            torch.cuda.reset_peak_memory_stats()
            evaluate(a, be, B, Rfull_dev, chart, cohorts, recv, relN_c, relD, runs, items, paths, R)
            R['memory_evaluation'] = gpu_snapshot()
            for rn in runs:
                key = rn['label']
                R['arms'][key]['cohorts'] = {c: summarize(rn['acc'].rows[c]) for c in cohorts}
                R['arms'][key]['finite'] = bool(rn.get('finite', False))
                R['arms'][key]['status'] = 'MEASURED'
            # descriptive cohort VE (protocol VE formula restricted to the cohort): C3 seed s vs C3s seed s, per coupling
            ve = {}
            for s in SEEDS:
                k3, ks = f'C3_s{s}', f'C3s_s{s}'
                if R['arms'].get(k3, {}).get('status') == 'MEASURED' and R['arms'].get(ks, {}).get('status') == 'MEASURED':
                    for c in cohorts:
                        p3 = R['arms'][k3]['cohorts'][c]['per_item']; ps = R['arms'][ks]['cohorts'][c]['per_item']
                        for tag, key in (('native', 'pt_sse_pred_native'), ('dense', 'pt_sse_pred_dense')):
                            ve[f's{s}_{c}_{tag}'] = boot_ratio([r[key] for r in p3], [r[key] for r in ps])
            R['cohort_VE_descriptive'] = {'values': ve, 'definition': 'VE = 1 - sum (val - pred_C3)^2 / sum (val - pred_C3s)^2 over the ok '
                                          'val sidecar samples of the cohort receivers, pred = L_single(x, w) under the stated coupling; '
                                          'bootstrap over val items (2,000, seed 13261); descriptive, NOT the V5 VE'}
        # ---------------------------------------------------------------------------------------------- verdict inputs / checks
        measured_c3 = [k for k, v in R['arms'].items() if v.get('label') == 'C3' and v.get('status') == 'MEASURED' and v.get('finite')
                       and all(c in v.get('cohorts', {}) for c in cohorts)]
        fcons = R['checks'].get('flight_consistency', {})
        R['checks']['flight_consistency_pass'] = bool(fcons) and all(v['pass'] for v in fcons.values())
        R['checks']['all_runs_finite'] = all(v.get('finite', True) for v in R['arms'].values() if v.get('status') == 'MEASURED')
        R['checks']['checkpoint_flags_ok'] = all(v['flags'].get('arm_matches') and v['flags'].get('basis_matches')
                                                 for v in R['arms'].values() if v.get('status') == 'MEASURED')
        dense_valid = bool(R['checks']['dense_validation_kappa8']['pass'] and R['checks']['dense_records']['pass']
                           and R['checks']['chart_identity']['pass'])
        R['verdict_inputs'] = {
            'V4_C4_measured': bool(measured_c3) and dense_valid,
            'V16_dense_diagnostic_runs': bool(measured_c3) and stD['rays'] > 0,
            'c3_seeds_measured': measured_c3,
            'all_c3_seeds_measured': len(measured_c3) == len(SEEDS),
            'c3s_controls_measured': [k for k, v in R['arms'].items() if v.get('label') == 'C3s' and v.get('status') == 'MEASURED'],
            'dense_relation_valid': dense_valid,
            'selective_update': 'NOT MEASURED (the LR3 backend has no selective relation update; C4 builds the cohort relation in full)',
            'rule_text': {'V4': prot['verdicts']['V4'], 'V16': prot['verdicts']['V16']}}
        gate_keys = ('relation_identity', 'chart_identity', 'dense_validation_kappa8', 'dense_records', 'cohort_sizes')
        R['all_pass'] = bool(all(R['checks'][k]['pass'] for k in gate_keys) and R['checks']['all_runs_finite']
                             and R['checks']['checkpoint_flags_ok'] and (R['checks']['flight_consistency_pass'] if runs else True)
                             and bool(measured_c3) and (R['provenance']['frozen_sources_all_equal'] or not full_mode))
        R['internal_check_keys'] = list(gate_keys) + ['all_runs_finite', 'checkpoint_flags_ok', 'flight_consistency_pass',
                                                      'at_least_one_C3_seed_measured', 'frozen_sources_all_equal (full mode)']
        R['limitations'] = [
            'Dense coupling is evaluated on the cohort receivers only; the senders are unchanged and the generator factors stay those of '
            'the native training geometry state (no retraining, as the protocol states).',
            'Pointwise and cohort-VE blocks are restricted to the cohort receivers (6 % of the patches) and are descriptive.',
            'Build memory: torch peak only; Dr.Jit allocations are not separately instrumented (device total is all processes).']
        R['timings']['total_s'] = now() - t_all
        (out / f'{MODULE}_result.json').write_text(json.dumps(jsonable(R), indent=1), encoding='utf-8')
        print(f'[c4] all_pass={R["all_pass"]} V4_C4_measured={R["verdict_inputs"]["V4_C4_measured"]} '
              f'V16={R["verdict_inputs"]["V16_dense_diagnostic_runs"]} total {R["timings"]["total_s"]:.1f}s', flush=True)
        return 0 if R['all_pass'] else 1
    except SystemExit as e:
        R['error'] = str(e); R['timings']['total_s'] = now() - t_all
        (out / f'{MODULE}_result.json').write_text(json.dumps(jsonable(R), indent=1), encoding='utf-8')
        print(f'[c4] ERROR {e}', flush=True)
        return 2
    except Exception:  # noqa: BLE001
        R['error'] = traceback.format_exc(); R['timings']['total_s'] = now() - t_all
        (out / f'{MODULE}_result.json').write_text(json.dumps(jsonable(R), indent=1), encoding='utf-8')
        print(R['error'], flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
