"""WL132 integrated trainer (stack-independent torch; runs in the 'new' and 'legacy' profiles of IFACE132).

Arms (the 'h2' and 'scalar' arms share one code path):
  h2      core132.ECROH2(Basis(3, 3, 3, 3)). Functional source sigma (IFACE132 sidecar) -> node activations -> one learned flight
          over the relation records (hr / hs / ga) -> functional single-flight latent y_s; native Q/P tail as a broadcast.
  scalar  core132.ECROH2(core132.SCALAR). The matched control: same code, data, schedule, seeds and relation; source s; no phi.
  native  model86.ECRO.apply called exactly as train114c (reproduction checks only).

Schedule (train114c / train102.TR verbatim): Adam(eps 1e-8), peak lr by recipe (VDEN 1e-3), linear warm-up 500, cosine to 1e-5
with horizon = steps (train114c; --horizon 24000 reproduces the train118c probe rule), clip 10, 24,000 steps, one item (4 lights)
per step. Seeding / RNG call order: torch + numpy seed -> geometry -> items -> model init -> Adam -> item-order rng
default_rng(seed); the item order is rng.permutation(n_train) consumed with list.pop(). ECROH2 builds model86.ECRO first, so the
native part of the h2 / scalar arms has the same initial parameters as train114c for the same seed (head_phi is drawn after).

Loss (OWN family, plan section 5):
  L = own_whole + own_single + own_global + W_DEV * L_dev,  W_DEV = 1
  own_*  loss114c.own_losses(Bs, Bt, f2, fh|fhF, g) on the scalar tables (Bs, Bt) = core132.bin_mean_tables(...)
         den[l, n, c] = loss114c.own_den(f2 + fh, g) = patch-channel bin mean + g * light-table mean (VDEN g = 0.5)
  L_dev  mean over the ok sidecar samples j (all lights) and the 3 channels of ((D_jc - T_jc) / den[l_j, p_j, c])^2
         D_j = L_single(x_j, w_j) - Bs[l_j, p_j, d_j]   predicted within-bin deviation (the Q/P tail is broadcast: it cancels)
         T_j = val_j - f2[l_j, p_j, d_j]                target within-bin deviation (f2 = item table, halves averaged)

Identity (analytic). Let y_s = latent at spatial node s [3, R], ybar = sum_s m_s y_s (m = node masses), and
phi~_r(w) = sum_a g_a(w) phi[p, d, r, a]. Then L_single(x, w) = sum_r a_r phi~_r(w) sum_s h_s(x) y_s,r and
Bs = sum_r a_r ybar_r (core132.bin_mean_tables). Hence, exactly,
      D = sum_r a_r [ phi~_r(w) * sum_s (h_s(x) - m_s) y_s,r  +  (phi~_r(w) - 1) * ybar_r ]                          (*)
and (*) is the form computed here (deviation_chunk). With S = 1 the spatial hat is the constant 1 (core132.tent, n = 1) and the
node mass is 1, so h - m == 0 exactly in floating point; with A = 1 there is no phi head (phi~ == 1), so the second term is absent.
Therefore D == 0 bitwise and dD/dtheta == 0 for the scalar arm, L_dev = mean((T / den)^2) is a constant of the data (den depends on
the targets only), and
      L_scalar(theta) = OWN(Bs, Bt) + const = L_native(theta) + const   (up to the float rounding of core132 T1 parity),
i.e. the scalar control optimises the native objective with the native gradient. The selftest checks the offset and that the
dev-term gradient is identically zero. Consistency of the h2 term: for x area-uniform on the patch and w uniform in the bin,
E[h_s - m_s] = 0 and E[phi~_r] = sum_a mu_a phi_a = 1, so the bin mean of D is 0 for every parameter value; the conditional mean of
val given (x, w) minus f2 is therefore the minimiser, consistent with the bin-mean OWN term. Two finite-sample qualifications (not
hidden by the identity): the node masses are exact on LR3 and D01 since wave 3 (core132.exact_chart_masses / analytic rectangle
masses), so E[h~_s - m~_s] = 0 up to float rounding; the probe points of the sidecar are area-uniform samples (Monte Carlo); and when the item's f2 is an estimate independent of the sidecar samples,
E[T | bin] = E[val | bin] - f2 is that estimate's error, which the h2 deviation can partly fit only through the empirical
non-uniformity of the samples inside a bin (sidecar_check reports val cell means vs f2). The scalar arm evaluates the same term
(D == 0) so that the control runs the identical code path and cost.

Memory (LR3 N 8,051, K 512, 4 lights, S 9, A 9): everything that scales with rays or samples runs under activation checkpointing,
with unchanged operations: (i) the generator (ECROH2.factors; scalar / h2 arms) - only the factor outputs are held through the
transport forward, the head activations are recomputed after the downstream buffers are released; (ii) the flight per receiver
block (core132.flight unchanged, called on receiver-block sub-relations whose ray chunks coincide with core132.flight's own
chunks, so the per-ray arithmetic and the per-receiver accumulation are core132.flight's); (iii) the pointwise term per light and
2^18-sample chunk (closures hold the compact samples only). Sidecar samples stay on the device in their storage dtypes (26 B per
sample). Measured (train132_selftest 'memory', synthetic LR3-size geometry, 4 samples per (patch, bin) per light): h2 peak 7.9 GB
allocated / 9.6 GB reserved, scalar 4.6 / 5.9 GB.

Stop rules (predeclared, reused; no new rule): STOP_NONFINITE_LOSS / STOP_NONFINITE_GRADIENT (train114c / train118c);
STOP_DEAD_1000 = training-item prediction / target < 0.05 for 1,000 consecutive steps (experiments/ecro_mis127/protocol.json
"training.stop": "Historical prediction/target <.05 for 1000 consecutive steps, or nonfinite training"; applied unchanged in WL127A:
experiments/ecro_mis127a/protocol127a.json "training" -> experiment127.train --stop-dead 1000 and "stop": "dead stop (per run,
frozen)"; implementation train118c `dead = pt < 0.05`, dead_run reset on any live step, checked after the checkpoint). The WL114C
collapse label (final validation whole rel L1 >= 0.99) and the WL127 continuation-gate clauses (gate127_clauses) are reported, not
used as stops.

Per-item relation bundles (cfg relation 'per-item'; D01 mixed scene, Stage D arm D3). Every D01 item (d01_132.make_item) holds
one dielectric placement; its relation (domain-terminated rays change hit / dbin / hr / hs / ga) and its GeoState hit / dbin /
rw_ray (consumed by the model86 message rounds through ECROH2.factors / form_factors_rays) are the item's own, while the 576 room
patches, chart masses, active nodes and material rows are shared. The item's npz 'meta' json records relation {path (relative to
the dataset root, i.e. the parent of the split directory, or absolute), digest}. BundleSet:
  * startup scan (no RNG use): every referenced file is opened memory-mapped, its stored digest and its content digest (relation_digest
    over all tensors, recomputed) must equal the item's record, and the carrier invariants N, K, kappa, basis, mass, active, mat_rows,
    geo (cen / nrm / tan / area / mat) and the presence of rw_ray / functional records must agree bitwise across all bundles (refused
    otherwise, before training starts); tail-target key and K_star of every item are read (mixed K_star refused). Refusals raise
    AssertionError explicitly (kept under python -O);
  * load_relation (content digest re-verified) into a CPU LRU (default 64 bundles), copied to the device on use into a device LRU
    (default 8 bundles); the Loader warms the CPU cache with the next item's bundle in its background thread (no RNG use);
  * provenance: relation id 'per-item:<sha256 of the sorted digest list>' replaces the single digest in checkpoints / resume /
    model_meta / training.json; the digest -> file map is recorded in training.json, model_meta.json, the checkpoint provenance and
    data_manifest.json (whose file list also holds every bundle file's raw sha256).
The single-relation path (--relation REL.pt or the native geometry.npz relation) executes the same statements as before.
D01 targets: the item format is train114c's (s, f2, fh, fhF, optional halves f2b / fhb / fhFb, averaged) + the IFACE132 sidecar; D01
fh = probe events 3..5 (depth D6), fhF = events 3..K*-1 with K_star = 96 recorded per item (depth F) - the same full-depth convention
as the WL114A LR3 data (K_star 96). D01 training uses depth F (tail target fhF), the train114c VDEN recipe (lr 1e-3, g 0.5) and the
unchanged OWN loss (loss114c) + the pointwise deviation term; native arm not applicable (per-ray rw layout).

Determinism: default as train114c (cuDNN / CUDA defaults). --deterministic sets torch.use_deterministic_algorithms(True) (and
CUBLAS_WORKSPACE_CONFIG at import): resumed == continuous bit for bit (selftest 'resume'); about 15 % slower at N 1,500.

CLI:
  python train132.py train --data ROOT --out OUT --arm h2|scalar|native [--relation REL.pt|per-item] [--depth F] [--seed 10202]
                     [--recipe VDEN] [--steps 24000] [--horizon H] [--val-every 1000] [--ckpt-every 2000] [--stop-dead 1000]
                     [--deterministic] [--mem-gb 12] [--sidecar-root DIR] [--train-items SPEC] [--val-items SPEC]
                     [--rel-cache-dev 8] [--rel-cache-cpu 64]
  python train132.py eval --ckpt PATH --data ROOT [--split val] [--relation REL.pt|per-item] [--arm A] [--out JSON]
                     (a per-item checkpoint evaluates per-item when --relation is omitted)
  python train132.py compare --a EVAL_A.json --b EVAL_B.json [--out JSON]  (paired per-item h2 vs scalar-control comparison)
  python train132.py relation-from-native --data ROOT --out REL.pt          (scalar-only relation file from geometry.npz)
  python train132.py --selftest [--selftest-parts identity,relation,resume,real,memory|memory_small,peritem]
                     -> results/int132/dev/train132_selftest.json (train132_selftest.py)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
if '--deterministic' in sys.argv or os.environ.get('TRAIN132_DETERMINISTIC') == '1':
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.checkpoint import checkpoint as _checkpoint  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / 'experiments' / 'ecro_lr3_114c'))
import core132 as C  # noqa: E402
from loss114c import own_losses, own_den  # noqa: E402  (unchanged WL114C loss; sha recorded)

M86 = C.M86
NB = C.NB
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

RECIPES = {'ORIG': dict(gfloor=0.05, lr=1e-3), 'VDEN': dict(gfloor=0.5, lr=1e-3), 'VLR': dict(gfloor=0.05, lr=3e-4)}  # train114c:28
TR = dict(steps=24000, lr_final=1e-5, warmup=500, clip=10.0)                                                        # train102.TR
LOG_DENSE, LOG_EVERY = 1000, 25                                                                                     # train114c
DEAD_RATIO, DEAD_STEPS = 0.05, 1000                                                                                 # WL127 stop
W_DEV = 1.0
NATIVE_PARAMS = 735664
HEADS = ('c', 'a', 'Q', 'P')
MODULES = ('mat_mlp', 'inp', 'msg', 'glb', 'upd', 'bin_emb', 'head_c', 'head_a', 'head_Q', 'head_P', 'head_phi')
ARM_BASIS = {'h2': C.Basis(3, 3, 3, 3), 'scalar': C.SCALAR, 'native': None}
SIDE = '_pt132.npz'
REL_FORMAT = 'relation132/v1'
SIDECAR_KEYS = ('pid', 'bn', 'u', 'v', 'tz', 'tp', 'val', 'ok')
CODE_FILES = ('experiments/ecro_int132/train132.py', 'experiments/ecro_int132/core132.py', 'experiments/ecro_int132/IFACE132.md',
              'experiments/ecro86/model86.py', 'experiments/ecro86/scene86.py', 'experiments/ecro86/protocol/ecro86.json',
              'experiments/ecro_lr3_114c/loss114c.py', 'experiments/ecro_lr3_114c/train114c.py')


# ====================================================================================================================== hashing
def sha256_bytes_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def code_manifest():
    """LF-normalised sha256 of the code this trainer executes (core132.sha256_file)."""
    out = {}
    for rel in CODE_FILES:
        p = REPO / rel
        out[rel] = C.sha256_file(p) if p.exists() else None
    return out


def data_manifest(files, cache_path=None, extra=None):
    """Raw-byte sha256 of every data file (items, sidecars, relation, geometry). Cache keyed by (size, mtime_ns).
    extra: additional JSON fields stored in the manifest (per-item relation bundles); not part of the digest."""
    cache = {}
    if cache_path is not None and Path(cache_path).exists():
        cache = {e['path']: e for e in json.loads(Path(cache_path).read_text(encoding='utf-8'))['files']}
    rows = []
    for f in files:
        f = Path(f); st = f.stat(); key = str(f)
        e = cache.get(key)
        if e is None or e['size'] != st.st_size or e['mtime_ns'] != st.st_mtime_ns:
            e = {'path': key, 'size': st.st_size, 'mtime_ns': st.st_mtime_ns, 'sha256': sha256_bytes_file(f)}
        rows.append(e)
    digest = hashlib.sha256(json.dumps([(Path(e['path']).name, e['size'], e['sha256']) for e in rows]).encode()).hexdigest()
    man = {'digest': digest, 'files': rows}
    if extra:
        man.update(extra)
    if cache_path is not None:
        tmp = Path(str(cache_path) + '.tmp'); tmp.write_text(json.dumps(man, indent=1), encoding='utf-8', newline='\n'); os.replace(tmp, cache_path)
    return man


def sha_state_114c(state_dict):
    """train114c.sha_state (insertion order) for comparison with the recorded native init_sha256."""
    h = hashlib.sha256()
    for k, v in state_dict.items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def atomic_save(obj, path):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    torch.save(obj, tmp); os.replace(tmp, path)


def atomic_json(obj, path):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_jsonable), encoding='utf-8', newline='\n'); os.replace(tmp, path)


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if dataclasses.is_dataclass(x):
        return dataclasses.asdict(x)
    return str(x)


# ====================================================================================================================== relation file
class GeoT:
    """model86.GeoState-compatible tensors. rw_ray is set only for per-ray layouts (D01), so that ECROH2 uses model86 form factors
    on shared-jitter layouts (LR3 / WL86)."""

    def __init__(self, N, K, cen, nrm, tan, area, mat, hit, dbin, rw_ray=None):
        self.N = N
        self.cen, self.nrm, self.tan, self.area, self.mat = cen, nrm, tan, area, mat
        self.hit = hit.view(N, K)
        self.dbin = dbin.view(N, K)
        if rw_ray is not None:
            self.rw_ray = rw_ray.view(N, K)


@dataclasses.dataclass
class Bundle:
    rel: C.Relation
    gs: GeoT
    mass: torch.Tensor          # [N, S] float32 (ones [N, 1] for a scalar-only file)
    rows: torch.Tensor | None   # material rows [N, 69] or None (scene86 default)
    basis: tuple                # (su, sv, az, ap) of hr / hs / ga
    meta: dict
    digest: str
    path: str | None
    active: torch.Tensor | None = None   # [N, S] bool active spatial nodes (core132.Chart.active, M_MIN rule) or None (raw hats)


def _geo_tensor(a, dt=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dt)            # model86.GeoState conversion


def relation_digest(d):
    flat = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            flat[k] = v
        elif isinstance(v, dict):
            for k2, v2 in v.items():
                if torch.is_tensor(v2):
                    flat[k + '.' + k2] = v2
    return C.sha256_state_dict(flat)


def save_relation(path, *, scene, N, K, kappa, hit, dbin, rw, geo, mass=None, hr=None, hs=None, ga=None, domain=None, rw_ray=None,
                  mat_rows=None, basis=(1, 1, 1, 1), revision=None, prov=None, meta=None, active=None):
    """Write relation132_<scene>.pt (format relation132/v1). Saved once per geometry by the scene backend.
    Keys: format, scene, N, K, kappa, basis (su, sv, az, ap) of hr / hs / ga,
      hit [N*K] int32 (-1 none / back face / optical domain), dbin [N*K] uint8, rw [N*K] float32 (cos dOmega / kappa, absolute),
      domain [N*K] bool | None, hr [N*K, S] / hs [N*K, S] / ga [N*K, A] float32 | None (functional deposit / sender hats),
      mass [N, S] float64 (patch-area mean of each effective spatial hat, core132.Chart.set_mass; ones [N, 1] for scalar-only
      files), active [N, S] bool | None (core132.Chart.active: the effective hats h~ are the raw hats renormalised over the active
      nodes, core132.Chart.hats; the pointwise term evaluates h~ with the same rule),
      geo {cen, nrm, tan [N, 3] float32, area [N] float32, mat [N] int64}, rw_ray [N, K] float32 | None (per-ray layouts),
      mat_rows [N_mat, 69] float32 | None, revision / prov / meta: JSON strings, digest: sha256 over all tensors.
    Receiver-major ray order r = i * K + k, incident bin (r % K) // kappa (core132.Relation)."""
    su, sv, az, ap = basis
    S, A = su * sv, az * ap
    NK = N * K
    hit = torch.as_tensor(hit).reshape(-1); dbin = torch.as_tensor(dbin).reshape(-1); rw = torch.as_tensor(rw).reshape(-1)
    assert hit.numel() == NK and dbin.numel() == NK and rw.numel() == NK, 'relation size'
    assert int(hit.max()) < N and int(hit.min()) >= -1 and N < 2 ** 31
    d = {'format': REL_FORMAT, 'scene': str(scene), 'N': int(N), 'K': int(K), 'kappa': int(kappa), 'basis': [int(x) for x in basis],
         'hit': hit.to(torch.int32), 'dbin': dbin.to(torch.uint8), 'rw': rw.to(torch.float32)}
    for k, v, w in (('hr', hr, S), ('hs', hs, S), ('ga', ga, A)):
        if v is not None:
            v = torch.as_tensor(v).to(torch.float32)
            assert tuple(v.shape) == (NK, w), (k, tuple(v.shape))
        d[k] = v
    d['domain'] = None if domain is None else torch.as_tensor(domain).reshape(-1).to(torch.bool)
    d['active'] = None if active is None else torch.as_tensor(np.asarray(active)).to(torch.bool)
    assert d['active'] is None or tuple(d['active'].shape) == (N, S), 'active [N, S]'
    if mass is None:
        assert S == 1, 'mass required for S > 1'
        mass = torch.ones(N, 1, dtype=torch.float64)
    d['mass'] = torch.as_tensor(np.asarray(mass), dtype=torch.float64)
    assert tuple(d['mass'].shape) == (N, S)
    d['geo'] = {'cen': _geo_tensor(geo['cen']), 'nrm': _geo_tensor(geo['nrm']), 'tan': _geo_tensor(geo['tan']),
                'area': _geo_tensor(geo['area']), 'mat': _geo_tensor(geo['mat'], torch.long)}
    d['rw_ray'] = None if rw_ray is None else torch.as_tensor(rw_ray).to(torch.float32).reshape(N, K)
    d['mat_rows'] = None if mat_rows is None else _geo_tensor(mat_rows)
    d['revision'] = json.dumps(revision or {}, sort_keys=True, default=str)
    d['prov'] = json.dumps(prov.to_json() if isinstance(prov, C.Prov) else (prov or {}), sort_keys=True, default=str)
    d['meta'] = json.dumps(meta or {}, sort_keys=True, default=str)
    d['digest'] = relation_digest(d)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(d, path)
    return d['digest']


def save_bundle(path, *, scene, rel, gs, basis, mass=None, rows=None, revision=None, prov=None, meta=None, chart=None):
    """save_relation from backend objects: core132.Relation (hr / hs / ga / domain as built by be.relation), a model86-compatible
    GeoState (be.geostate; rw_ray kept when present), node masses [N, S] (be.chart(basis).mass) and material rows
    (be.mat_rows()). chart: core132.Chart (be.chart(basis)); its mass and active masks are stored (mass= overrides the mass)."""
    cpu = (lambda x: None if x is None else (x.detach().cpu() if torch.is_tensor(x) else x))
    if chart is not None and mass is None:
        mass = chart.mass
    active = None if chart is None else getattr(chart, 'active', None)
    geo = {k: cpu(getattr(gs, k)) for k in ('cen', 'nrm', 'tan', 'area', 'mat')}
    bt = dataclasses.astuple(basis) if isinstance(basis, C.Basis) else tuple(basis)
    return save_relation(path, scene=scene, N=rel.N, K=rel.K, kappa=rel.kappa, hit=cpu(rel.hit), dbin=cpu(rel.dbin), rw=cpu(rel.rw),
                         geo=geo, mass=cpu(mass), hr=cpu(rel.hr), hs=cpu(rel.hs), ga=cpu(rel.ga), domain=cpu(rel.domain),
                         rw_ray=cpu(getattr(gs, 'rw_ray', None)), mat_rows=cpu(rows), basis=bt, revision=revision, active=active,
                         prov=prov if prov is not None else rel.prov, meta=meta)


def _bundle_from_dict(d, dev, path=None):
    assert d['format'] == REL_FORMAT, d.get('format')
    dig = relation_digest(d)
    assert dig == d['digest'], 'relation digest mismatch'
    N, K, kap = d['N'], d['K'], d['kappa']
    f = lambda x, dt=None: None if x is None else (x.to(dev) if dt is None else x.to(dev, dt))
    rel = C.Relation(N, K, kap, f(d['hit'], torch.long), f(d['dbin'], torch.long), f(d['rw'], torch.float32), f(d['domain']),
                     f(d['hr'], torch.float32), f(d['hs'], torch.float32), f(d['ga'], torch.float32))
    rel.prov = C.Prov(producer='relation132', representation='relation', revisions={'relation_digest': dig}, note=str(path or ''))
    g = d['geo']
    gs = GeoT(N, K, f(g['cen']), f(g['nrm']), f(g['tan']), f(g['area']), f(g['mat']), rel.hit, rel.dbin, f(d['rw_ray']))
    rows = f(d['mat_rows'])
    act = d.get('active')
    return Bundle(rel, gs, d['mass'].to(dev, torch.float32), rows, tuple(d['basis']),
                  {'revision': json.loads(d['revision']), 'prov': json.loads(d['prov']), 'meta': json.loads(d['meta']),
                   'scene': d['scene']}, dig, None if path is None else str(path), None if act is None else act.to(dev))


def load_relation(path, dev='cpu'):
    """-> Bundle (Relation on dev with long hit / dbin; GeoT; mass [N, S] float32; rows; meta; digest verified)."""
    d = torch.load(path, map_location='cpu', weights_only=True)
    return _bundle_from_dict(d, dev, path)


def bundle_to(B, dev):
    """Copy of a Bundle on dev (Relation.to keeps the provenance; GeoT re-viewed on the moved hit / dbin; rw_ray kept when present).
    Values equal load_relation(path, dev) bitwise (the same dtype conversions, then a device copy)."""
    dev = torch.device(dev)
    rel = B.rel.to(dev)
    g = B.gs
    f = (lambda x: None if x is None else x.to(dev))
    gs = GeoT(g.N, rel.K, f(g.cen), f(g.nrm), f(g.tan), f(g.area), f(g.mat), rel.hit, rel.dbin,
              f(g.rw_ray) if hasattr(g, 'rw_ray') else None)
    return Bundle(rel, gs, f(B.mass), f(B.rows), B.basis, B.meta, B.digest, B.path, f(B.active))


PERITEM = 'per-item'
INVARIANT_GEO = ('cen', 'nrm', 'tan', 'area', 'mat')


def _req(cond, msg):
    """Refusal that survives python -O (raises AssertionError explicitly)."""
    if not cond:
        raise AssertionError(msg)


def _invariants(d):
    """Carrier invariants of a relation dict (shared by all per-item bundles): N, K, kappa, basis, mass, active, mat_rows, geo, rw_ray
    presence, functional-record presence."""
    c = lambda x: None if x is None else x.detach().clone()
    return {'N': int(d['N']), 'K': int(d['K']), 'kappa': int(d['kappa']), 'basis': [int(x) for x in d['basis']], 'mass': c(d['mass']),
            'active': c(d.get('active')), 'mat_rows': c(d.get('mat_rows')), 'geo': {k: c(d['geo'][k]) for k in INVARIANT_GEO},
            'rw_ray': d.get('rw_ray') is not None, 'functional': d.get('hr') is not None}


def _inv_diff(a, b):
    def same(x, y):
        if torch.is_tensor(x) or torch.is_tensor(y):
            return (torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype and bool(torch.equal(x, y)))
        return x == y
    out = [k for k in a if k != 'geo' and not same(a[k], b[k])]
    out += ['geo.' + k for k in INVARIANT_GEO if not same(a['geo'][k], b['geo'][k])]
    return out


class BundleSet:
    """Per-item relation bundles (cfg relation 'per-item'). See the module docstring. get(item) -> device Bundle; warm(item) loads
    the item's bundle into the CPU cache (Loader background thread); digest = 'per-item:<sha256 of the sorted digest list>'.
    No RNG is used anywhere (file reads and copies only)."""

    def __init__(self, items, dev, dev_cache=8, cpu_cache=64):
        self.dev = torch.device(dev)
        self.n_dev, self.n_cpu = max(1, int(dev_cache)), max(1, int(cpu_cache))
        self.key, self.path, self.aliases, self.count = {}, {}, {}, {}
        tails, kst = set(), set()
        for it in items:
            h = it.header()
            _req(h['tail_present'], f'{it.path}: tail target {h["tail_key"]} (or its second half) missing')
            _req(h['meta_kstar'] is None or h['K_star'] is None or int(h['meta_kstar']) == h['K_star'],
                 f'{it.path}: meta kstar {h["meta_kstar"]} != K_star {h["K_star"]}')
            tails.add(h['tail_key']); kst.add(h['K_star'])
            rp, dg = it.relation_ref(h)
            self.key[str(it.path)] = dg
            self.count[dg] = self.count.get(dg, 0) + 1
            if dg not in self.path:
                self.path[dg] = rp
            elif rp.resolve() != self.path[dg].resolve():
                self.aliases.setdefault(dg, set()).add(str(rp))
        _req(self.path, 'per-item relation: no items')
        _req(len(kst) == 1, f'per-item relation: mixed K_star across items {sorted(map(str, kst))} (one tail estimand per run)')
        self.targets = {'tail_key': sorted(tails), 'K_star': sorted(kst, key=str)}
        self.ref = None
        self.scan_s = 0.0
        for dg, rp in self.path.items():             # startup scan (memory-mapped): stored + content digest, carrier invariants
            t0 = time.perf_counter()
            h = torch.load(rp, map_location='cpu', weights_only=True, mmap=True)
            _req(h.get('format') == REL_FORMAT, f'{rp}: format {h.get("format")}')
            _req(h['digest'] == dg, f'per-item relation: {rp} stores digest {h["digest"]}, the item records {dg}')
            cd = relation_digest(h)                  # content verified before training starts (not only at the first get)
            _req(cd == dg, f'per-item relation: {rp} content digest {cd} != stored / item record {dg} (tensors changed)')
            inv = _invariants(h)
            if self.ref is None:
                self.ref, self.ref_digest = inv, dg
            else:
                diff = _inv_diff(self.ref, inv)
                _req(not diff, f'per-item relation bundles disagree in {diff}: {self.path[self.ref_digest]} vs {rp}')
            del h
            self.scan_s += time.perf_counter() - t0
        self.digests = list(self.path)               # first-appearance order
        self.digest = PERITEM + ':' + hashlib.sha256(json.dumps(sorted(self.digests)).encode()).hexdigest()
        self._cpu, self._dev = OrderedDict(), OrderedDict()
        self._lock = threading.Lock()
        self.stats = dict(cpu_loads=0, cpu_hits=0, cpu_evictions=0, dev_copies=0, dev_hits=0, dev_evictions=0, cpu_load_s=0.0, h2d_s=0.0)
        r = self.cpu(self.ref_digest)
        self.rows = None if r.rows is None else r.rows.to(self.dev)
        self.basis = r.basis
        self.N = r.gs.N

    def digest_of(self, item):
        return self.key[str(item.path)]

    def cpu(self, dg):
        """CPU Bundle (LRU); a miss runs load_relation (content digest verified) and re-checks the invariants."""
        with self._lock:
            if dg in self._cpu:
                self._cpu.move_to_end(dg); self.stats['cpu_hits'] += 1
                return self._cpu[dg]
            t0 = time.perf_counter()
            d = torch.load(self.path[dg], map_location='cpu', weights_only=True)
            B = _bundle_from_dict(d, 'cpu', self.path[dg])
            _req(B.digest == dg, f'per-item relation: {self.path[dg]} content digest {B.digest} != item record {dg}')
            diff = _inv_diff(self.ref, _invariants(d))
            _req(not diff, f'per-item relation bundle changed since the scan ({diff}): {self.path[dg]}')
            del d
            self._cpu[dg] = B
            self.stats['cpu_loads'] += 1; self.stats['cpu_load_s'] += time.perf_counter() - t0
            while len(self._cpu) > self.n_cpu:
                self._cpu.popitem(last=False); self.stats['cpu_evictions'] += 1
            return B

    def warm(self, item):
        self.cpu(self.digest_of(item))

    def get(self, item):
        """Device Bundle of the item (device LRU over CPU LRU over disk)."""
        dg = self.digest_of(item)
        if dg in self._dev:
            self._dev.move_to_end(dg); self.stats['dev_hits'] += 1
            return self._dev[dg]
        cb = self.cpu(dg)
        t0 = time.perf_counter()
        B = bundle_to(cb, self.dev)
        self.stats['dev_copies'] += 1; self.stats['h2d_s'] += time.perf_counter() - t0
        self._dev[dg] = B
        while len(self._dev) > self.n_dev:
            self._dev.popitem(last=False); self.stats['dev_evictions'] += 1
        return B

    def files(self):
        return [self.path[dg] for dg in self.digests]

    def manifest(self):
        return {'relation_mode': PERITEM, 'relation_set_digest': self.digest, 'n_bundles': len(self.digests),
                'bundles': {dg: {'path': str(self.path[dg]), 'items': self.count[dg],
                                 'aliases': sorted(self.aliases.get(dg, ()))} for dg in self.digests},
                'invariants_checked': ['N', 'K', 'kappa', 'basis', 'mass', 'active', 'mat_rows', 'geo.' + '/'.join(INVARIANT_GEO),
                                       'rw_ray presence', 'functional records presence'],
                'targets': self.targets, 'cache': {'dev': self.n_dev, 'cpu': self.n_cpu}}


def native_relation_dict(root, scene='lr3'):
    """Scalar-only relation dict from a native data root (geometry.npz: stored native relation, rows; train102.geostate inputs)
    with the shared model86 jitter weights. Basis (1, 1, 1, 1): no hr / hs / ga (the scalar flight does not read them)."""
    z = np.load(Path(root) / 'geometry.npz')
    N, K = len(z['pc']), M86.K
    rw = torch.tensor(M86.ray_weights()).view(1, K).expand(N, K).reshape(-1).contiguous()
    d = {'format': REL_FORMAT, 'scene': scene, 'N': N, 'K': K, 'kappa': M86.KAPPA, 'basis': [1, 1, 1, 1],
         'hit': torch.as_tensor(z['hit'].astype(np.int32)).reshape(-1), 'dbin': torch.as_tensor(z['dbin']).reshape(-1).to(torch.uint8),
         'rw': rw, 'hr': None, 'hs': None, 'ga': None, 'domain': None, 'mass': torch.ones(N, 1, dtype=torch.float64),
         'geo': {'cen': _geo_tensor(z['pc']), 'nrm': _geo_tensor(z['pn']), 'tan': _geo_tensor(z['pt']), 'area': _geo_tensor(z['parea']),
                 'mat': _geo_tensor(z['pmat'], torch.long)},
         'rw_ray': None, 'mat_rows': _geo_tensor(z['rows']), 'active': None,
         'revision': json.dumps({'geometry_npz': str(Path(root) / 'geometry.npz')}), 'prov': json.dumps({'producer': 'native geometry.npz'}),
         'meta': json.dumps({'source': 'train132.native_relation_dict'})}
    d['digest'] = relation_digest(d)
    return d


# ====================================================================================================================== items
def list_items(root, split):
    return sorted(p for p in (Path(root) / split).glob('g*.npz') if not p.name.endswith(SIDE))


class Item:
    """train114c.Item values (D6: fh, F: fhF; halves averaged in numpy when f2b exists) + the IFACE132 sidecar, read on use."""

    def __init__(self, path, depth, sidecar_root=None):
        self.path = Path(path); self.depth = depth
        sc = (self.path.with_name(self.path.stem + SIDE) if sidecar_root is None
              else Path(sidecar_root) / self.path.parent.name / (self.path.stem + SIDE))
        self.sidecar = sc if sc.exists() else None

    def load(self, need_sigma=True, need_points=True):
        gk = 'fh' if self.depth == 'D6' else 'fhF'
        with np.load(self.path) as z:
            s, f2, fh = z['s'], z['f2'], z[gk]
            if 'f2b' in z.files:
                f2 = .5 * (f2 + z['f2b']); fh = .5 * (fh + z[gk + 'b'])
        d = {'s': s, 'f2': f2, 'fh': fh, 'name': self.path.name}
        if self.sidecar is not None and (need_sigma or need_points):
            with np.load(self.sidecar) as w:
                if need_points:
                    for k in SIDECAR_KEYS:
                        d[k] = w[k]
                if need_sigma:
                    d['sigma'] = w['sigma']
                d['sidecar_meta'] = str(w['meta']) if 'meta' in w.files else ''
        return d

    def header(self):
        """Item metadata without the tables (npz members are read lazily): tail key of the depth, its presence (and of its second
        half when f2b exists), K_star and the relation record {path, digest} of the 'meta' json (d01_132.make_item) or None."""
        gk = 'fh' if self.depth == 'D6' else 'fhF'
        with np.load(self.path) as z:
            files = set(z.files)
            ks = int(z['K_star']) if 'K_star' in files else None
            meta = json.loads(str(z['meta'])) if 'meta' in files else {}
        halves = 'f2b' in files
        return {'tail_key': gk, 'tail_present': gk in files and (not halves or gk + 'b' in files), 'halves': halves, 'K_star': ks,
                'meta_kstar': meta.get('kstar'), 'relation': meta.get('relation')}

    def relation_ref(self, header=None):
        """(absolute path, digest) of the item's own relation bundle. A relative path is relative to the dataset root (parent of
        the split directory; d01_132.make_item writes 'relations/relation132_d01_<fx>_<gkey>.pt', possibly with '\\')."""
        r = (header or self.header())['relation']
        _req(r and r.get('path') and r.get('digest'), f'per-item relation: {self.path} has no meta relation record')
        rp = Path(str(r['path']).replace('\\', '/'))
        if not rp.is_absolute():
            rp = self.path.parent.parent / rp
        return rp, str(r['digest'])


def to_device(d, dev):
    """Item tables as float32. Sidecar samples stay in their compact storage dtypes on the device (pid int32, bn uint8, u / v / tz /
    tp float16, val float32, ok bool; 26 B per sample) and are widened per chunk in deviation_light. float16 -> float32 and
    int32 / uint8 -> int64 are exact, so the values equal a widening on the host."""
    t = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x)).to(dev, dt)
    out = {'s': t(d['s'], torch.float32), 'f2': t(d['f2'], torch.float32), 'fh': t(d['fh'], torch.float32), 'name': d.get('name')}
    if 'sigma' in d:
        out['sigma'] = t(d['sigma'], torch.float32)
    if 'pid' in d:
        out.update(pid=t(d['pid'], torch.int32), bn=t(d['bn'], torch.uint8), u=t(d['u'], torch.float16), v=t(d['v'], torch.float16),
                   tz=t(d['tz'], torch.float16), tp=t(d['tp'], torch.float16), val=t(d['val'], torch.float32), ok=t(d['ok'], torch.bool))
    return out


def needs_sigma(arm, basis):
    """The functional source sigma is read only when the spatial basis is resolved (S > 1); S = 1 uses s (sum_s m_s sigma_s = s)."""
    return arm != 'native' and basis is not None and basis.S > 1


def needs_points(arm):
    return arm != 'native'


@torch.no_grad()
def check_sidecar(batch, mass, N, S):
    """IFACE132 sidecar contract checks that need only the item: shapes, sum_s m_s sigma_s == s (float16 storage), sample ranges."""
    r = {}
    s = batch['s']; L = s.shape[0]
    if 'sigma' in batch:
        sg = batch['sigma']
        r['sigma_shape_ok'] = tuple(sg.shape) == (L, N, S, NB, 3)
        if r['sigma_shape_ok']:
            rec = torch.einsum('ns,lnsmc->lnmc', mass, sg)
            r['sigma_recon_rel_l1'] = float((rec - s).abs().sum() / s.abs().sum().clamp(min=1e-30))
            r['sigma_min'] = float(sg.min())
    if 'pid' in batch:
        ok = batch['ok']
        r['M'] = int(batch['pid'].shape[1])
        r['ok_frac'] = float(ok.float().mean())
        r['pid_range_ok'] = bool(int(batch['pid'][ok].min()) >= 0 and int(batch['pid'][ok].max()) < N) if bool(ok.any()) else None
        r['bn_range_ok'] = bool(int(batch['bn'][ok].max()) < NB) if bool(ok.any()) else None
        r['coord_range_ok'] = bool(all(float(batch[k][ok].float().min()) >= 0 and float(batch[k][ok].float().max()) <= 1
                                       for k in ('u', 'v', 'tz', 'tp'))) if bool(ok.any()) else None
        r['val_finite'] = bool(torch.isfinite(batch['val'][ok]).all())
        # contract (IFACE132): per-(patch, bin) mean of val over ok samples vs the item's f2 table (descriptive; the formal
        # standard-error check belongs to the sidecar producer). Weighted by sample count, relative L1 over observed cells.
        L = ok.shape[0]
        acc = torch.zeros(L, N * NB, 3, device=ok.device, dtype=torch.float64)
        cnt = torch.zeros(L, N * NB, device=ok.device, dtype=torch.float64)
        for l in range(L):
            o = ok[l]
            slot = batch['pid'][l][o].long() * NB + batch['bn'][l][o].long()
            acc[l].index_add_(0, slot, batch['val'][l][o].double())
            cnt[l].index_add_(0, slot, torch.ones_like(slot, dtype=torch.float64))
        seen = cnt > 0
        f2 = batch['f2'].reshape(L, N * NB, 3).double()
        mean = acc / cnt.clamp(min=1).unsqueeze(-1)
        r['cells_observed_frac'] = float(seen.double().mean())
        r['samples_per_observed_cell'] = float(cnt[seen].mean()) if bool(seen.any()) else 0.0
        r['val_cellmean_vs_f2_rel_l1'] = (float((mean - f2)[seen].abs().sum() / f2[seen].abs().sum().clamp(min=1e-30))
                                          if bool(seen.any()) else None)
    return r


class Loader:
    """Lazy item loader with a one-item background prefetch (no RNG use; identical values to synchronous loading). bundles: a
    BundleSet whose CPU cache is warmed with the item's relation bundle in the same background task (per-item mode)."""

    def __init__(self, items, need_sigma, need_points=True, cache=False, bundles=None):
        self.items, self.need_sigma, self.need_points = items, need_sigma, need_points
        self.pool = ThreadPoolExecutor(1)
        self.fut = {}
        self.cache = {} if cache else None
        self.bundles = bundles

    def _load(self, i):
        d = self.items[i].load(self.need_sigma, self.need_points)
        if self.bundles is not None:
            self.bundles.warm(self.items[i])
        return d

    def prefetch(self, i):
        if i is None or i in self.fut or (self.cache is not None and i in self.cache):
            return
        self.fut[i] = self.pool.submit(self._load, i)

    def get(self, i):
        if self.cache is not None and i in self.cache:
            return self.cache[i]
        fu = self.fut.pop(i, None)
        d = fu.result() if fu is not None else self._load(i)
        for k in list(self.fut):                 # drop stale prefetches
            if k != i:
                self.fut.pop(k).cancel()
        if self.cache is not None:
            self.cache[i] = d
        return d

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def peek_next(order, rng, n):
    """Index the next step will pop, without touching the training rng (a cloned generator draws the next permutation)."""
    if order:
        return order[-1]
    g = np.random.Generator(type(rng.bit_generator)())
    g.bit_generator.state = rng.bit_generator.state
    return g.permutation(n).tolist()[-1]


# ====================================================================================================================== model
def native_of(model):
    return model if isinstance(model, M86.ECRO) else model.native


def build_model(arm, basis=None):
    """Construct on CPU (train114c draws the initial parameters on the CPU generator, then moves the model)."""
    if arm == 'native':
        m = M86.ECRO()
    else:
        m = C.ECROH2(basis or ARM_BASIS[arm])
    assert sum(p.numel() for p in native_of(m).parameters()) == NATIVE_PARAMS
    return m


def set_rows(model, rows):
    if rows is not None:
        native_of(model).mat_states = rows


def module_key(name):
    p = name.split('.')
    return p[1] if p[0] == 'native' else p[0]


# ====================================================================================================================== application
def flight_blocks(f, rel, u, basis, ckpt=True):
    """core132.flight over receiver blocks, each under activation checkpointing. Each block is a sub-relation of complete
    receivers whose size equals core132.flight's own ray chunk (2^16 rays for S > 1, 2^19 for S = 1, divided by K), so the
    per-ray arithmetic and the chunk boundaries are core132.flight's."""
    N, K = rel.N, rel.K
    chunk = (1 << 16) if basis.S > 1 else (1 << 19)
    blk = max(1, chunk // K)
    a, phi = f['a'], f.get('phi')
    use = ckpt and torch.is_grad_enabled()
    outs = []
    for i0 in range(0, N, blk):
        i1 = min(N, i0 + blk); r0, r1 = i0 * K, i1 * K
        sl = (lambda x: None if x is None else x[r0:r1])
        sub = C.Relation(i1 - i0, K, rel.kappa, rel.hit[r0:r1], rel.dbin[r0:r1], rel.rw[r0:r1], sl(rel.domain),
                         sl(rel.hr), sl(rel.hs), sl(rel.ga))
        if phi is None:
            fn = (lambda a_, u_, sub=sub: C.flight({'a': a_}, sub, u_, basis))
            outs.append(_checkpoint(fn, a, u, use_reentrant=False) if use else fn(a, u))
        else:
            fn = (lambda a_, p_, u_, sub=sub: C.flight({'a': a_, 'phi': p_}, sub, u_, basis))
            outs.append(_checkpoint(fn, a, phi, u, use_reentrant=False) if use else fn(a, phi, u))
    return torch.cat(outs, 1)


def apply_functional(f, gs, rel, sigma, mass, basis, ckpt=True):
    """core132.apply_h2 (use_single = use_global = True, e_extra None), same operations, flight via flight_blocks."""
    u = C.node_activations(f, sigma)
    e = flight_blocks(f, rel, u, basis, ckpt)
    y = torch.zeros_like(u)
    y = y + C.node_activations(f, e)
    um = torch.einsum('ns,lnscr->lncr', mass.to(u.dtype), u)
    return {'u': u, 'e': e, 'y_single': y, 'y_tail': C.tail(f, gs, um)}


def effective_hats(basis, u, v, pid, active):
    """Spatial hats at chart coordinates: raw hats (active None) or core132's effective hats h~ (raw hats renormalised over the
    patch's active nodes; core132.Chart.hats arithmetic via Chart._renorm, so the pointwise term and the relation's sender hats
    use one rule). S = 1 with active [N, 1] True gives 1 / 1 = 1 exactly."""
    h = basis.spatial(u, v)
    if active is None:
        return h
    return C.Chart._renorm(h, active[pid].to(h.dtype))


def deviation_chunk(a, phi, y_l, ybar_l, mass, basis, pid, bn, u, v, tz, tp, active=None):
    """Predicted within-bin deviation D = L_single(x, w) - Bs[p, d] in the exact form (*) of the module docstring.
    a [N,NB,3,R], phi [N,NB,R,A] | None, y_l [N,S,3,R], ybar_l [N,3,R] | None -> D [m, 3]."""
    h = effective_hats(basis, u, v, pid, active) - mass[pid]                         # [m, S]   (S = 1: exactly 0)
    yx = torch.einsum('ms,mscr->mcr', h, y_l[pid])                                   # [m, 3, R]
    A_ = a[pid, bn]                                                                  # [m, 3, R]
    if phi is None:
        return (A_ * yx).sum(-1)
    pt = torch.einsum('ma,mra->mr', basis.angular(tz, tp), phi[pid, bn])            # [m, R]
    return (A_ * (yx * pt.unsqueeze(1) + ybar_l[pid] * (pt - 1.0).unsqueeze(1))).sum(-1)


def _widen(pid, bn, u, v, tz, tp):
    f32 = torch.float32
    return pid.long(), bn.long(), u.to(f32), v.to(f32), tz.to(f32), tp.to(f32)


DEV_CHUNK = 1 << 18


def deviation_light(f, y_l, ybar_l, mass, basis, pid, bn, u, v, tz, tp, ckpt=True, chunk=None, active=None):
    """deviation_chunk over sample chunks of one light, each under activation checkpointing (the closures hold only the compact
    sample slices; widening happens inside the recomputed function)."""
    chunk = chunk or DEV_CHUNK
    a, phi = f['a'], f.get('phi')
    use = ckpt and torch.is_grad_enabled()
    outs = []
    for j0 in range(0, pid.shape[0], chunk):
        s_ = slice(j0, min(pid.shape[0], j0 + chunk))
        cpts = (pid[s_], bn[s_], u[s_], v[s_], tz[s_], tp[s_])
        if phi is None:
            fn = (lambda a_, y_, c=cpts: deviation_chunk(a_, None, y_, None, mass, basis, *_widen(*c), active=active))
            outs.append(_checkpoint(fn, a, y_l, use_reentrant=False) if use else fn(a, y_l))
        else:
            fn = (lambda a_, p_, y_, yb_, c=cpts: deviation_chunk(a_, p_, y_, yb_, mass, basis, *_widen(*c), active=active))
            outs.append(_checkpoint(fn, a, phi, y_l, ybar_l, use_reentrant=False) if use else fn(a, phi, y_l, ybar_l))
    return torch.cat(outs, 0) if outs else a.new_zeros(0, 3)


def deviation_loss(f, y, mass, basis, batch, t2, den, ckpt=True, keep=False, active=None):
    """L_dev and its statistics. y [L,N,S,3,R]; den [L,N,1,3]. Weighted (by 1 / den) and raw sums for variance explained."""
    Ls = y.shape[0]
    ybar = torch.einsum('ns,lnscr->lncr', mass.to(y.dtype), y) if 'phi' in f else None
    tot = y.new_zeros(()); n = 0
    st = dict(sse_w=0.0, sst_w=0.0, sse_raw=0.0, sst_raw=0.0, spp_w=0.0, n=0)
    kept = []
    for l in range(Ls):
        ok = batch['ok'][l]
        pid, bn = batch['pid'][l][ok], batch['bn'][l][ok]
        if pid.numel() == 0:
            continue
        D = deviation_light(f, y[l], None if ybar is None else ybar[l], mass, basis, pid, bn, batch['u'][l][ok], batch['v'][l][ok],
                            batch['tz'][l][ok], batch['tp'][l][ok], ckpt, active=active)
        pl, bl = pid.long(), bn.long()                       # never index with uint8 (boolean-mask semantics)
        T = batch['val'][l][ok] - t2[l, pl, bl]
        dn = den[l, pl, 0]
        r = (D - T) / dn
        tot = tot + (r * r).sum()
        n += 3 * pid.numel()
        with torch.no_grad():
            st['sse_w'] += float((r * r).double().sum()); st['sst_w'] += float(((T / dn) ** 2).double().sum())
            st['spp_w'] += float(((D / dn) ** 2).double().sum())
            st['sse_raw'] += float(((D - T) ** 2).double().sum()); st['sst_raw'] += float((T * T).double().sum())
            if keep:
                kept.append({'l': l, 'pid': pl.cpu(), 'bn': bl.cpu(), 'D': D.detach().cpu(), 'T': T.cpu(), 'den': dn.cpu()})
    st['n'] = n
    st['explained_w'] = 1.0 - st['sse_w'] / st['sst_w'] if st['sst_w'] > 0 else float('nan')
    st['explained_raw'] = 1.0 - st['sse_raw'] / st['sst_raw'] if st['sst_raw'] > 0 else float('nan')
    st['const_zero_pred'] = st['sst_w'] / max(n, 1)                # L_dev of a zero deviation prediction (= scalar arm)
    return tot / max(n, 1), st, kept


def forward(model, arm, B, batch, gfloor, ckpt=True, keep_samples=False, f=None):
    """One item through the arm. Returns losses (native: 3 OWN terms; scalar / h2: 3 OWN terms + L_dev when a sidecar is
    present), the tables a = Bs, b = Bt, den, factors f and dev statistics. f: precomputed factors (evaluation only)."""
    s, t2, th = batch['s'], batch['f2'], batch['fh']
    gs = B.gs
    if arm == 'native':
        f = model.factors(gs) if f is None else f
        a = model.apply(f, gs, s, use_global=False); b = model.apply(f, gs, s, use_single=False)
        losses, den = own_losses(a, b, t2, th, gfloor)
        return {'losses': losses, 'a': a, 'b': b, 'den': den, 'f': f, 'dev': None}
    basis = model.basis
    if f is None:
        # generator under activation checkpointing (scalar / h2 arms): only the factor outputs are held through the transport
        # forward; the head activations are recomputed when the gradient reaches the factors, i.e. after every downstream
        # buffer has been released. Same operations, same values (the native arm keeps the train114c call unchanged).
        f = (_checkpoint(model.factors, gs, use_reentrant=False) if ckpt and torch.is_grad_enabled() else model.factors(gs))
    if basis.S == 1:
        sigma, mass = s.unsqueeze(2), torch.ones(gs.N, 1, device=s.device, dtype=s.dtype)
    else:
        assert 'sigma' in batch, 'h2 arm needs the sidecar sigma'
        assert tuple(B.basis[:2]) == (basis.su, basis.sv) and (basis.A == 1 or tuple(B.basis[2:]) == (basis.az, basis.ap)), \
            ('relation basis', B.basis, basis)
        sigma, mass = batch['sigma'], B.mass
    out = apply_functional(f, gs, B.rel, sigma, mass, basis, ckpt)
    a, b = C.bin_mean_tables(f, out['y_single'], out['y_tail'], mass)
    losses, den = own_losses(a, b, t2, th, gfloor)
    dv = None
    if 'pid' in batch:
        ld, st, kept = deviation_loss(f, out['y_single'], mass, basis, batch, t2, den, ckpt, keep_samples,
                                      active=B.active if basis.S > 1 else None)
        losses = list(losses) + [W_DEV * ld]
        dv = dict(st, samples=kept if keep_samples else None)
    return {'losses': losses, 'a': a, 'b': b, 'den': den, 'f': f, 'dev': dv, 'mass': mass}


# ====================================================================================================================== instrumentation
def cell_classes(ts):
    """train114c.cell_classes verbatim: zero, low-positive (<= per-light 25th pct of positive), bright (>= 90th pct), positive."""
    zero = ts <= 0; pos = ~zero
    lo = torch.zeros_like(pos); hi = torch.zeros_like(pos)
    for l in range(ts.shape[0]):
        v = ts[l][pos[l]]
        if v.numel():
            sv = v.sort().values
            q25, q90 = sv[int(.25 * (len(sv) - 1))], sv[int(.9 * (len(sv) - 1))]
            lo[l] = pos[l] & (ts[l] <= q25); hi[l] = pos[l] & (ts[l] >= q90)
    return zero, pos, lo, hi


@torch.no_grad()
def phi_stats(f, mu):
    """phi[n, bin, r, a] >= 0, sum_a mu_a phi = 1: p = mu * phi is a distribution over the within-bin nodes.
    KL(p || mu) = sum p log phi (0 for the uniform phi == 1); entropy ratio H(p) / H(mu); phi range."""
    if 'phi' not in f:
        return None
    ph = f['phi']
    kl = torch.zeros((), dtype=torch.float64, device=ph.device); hp = torch.zeros_like(kl)
    n = 0
    for i0 in range(0, ph.shape[0], 1024):
        x = ph[i0:i0 + 1024].double(); p = x * mu.double()
        kl += (p * torch.log(x.clamp(min=1e-30))).sum(); hp += -(p * torch.log(p.clamp(min=1e-30))).sum()
        n += x[..., 0].numel()
    hmu = float(-(mu.double() * torch.log(mu.double())).sum())
    return {'kl_mean': float(kl) / n, 'entropy_ratio': float(hp) / n / hmu, 'phi_min': float(ph.min()), 'phi_max': float(ph.max())}


def step_record(step, lr, ii, fw, batch, norm, post, before, after, gm, pre, mu):
    a, b, den, f = fw['a'], fw['b'], fw['den'], fw['f']
    t2, th = batch['f2'], batch['fh']
    t = t2 + th
    full = ((a + b - t) / den) ** 2; ts = t.sum(-1)
    zero, pos, lo, hi = cell_classes(ts)
    fl = full.sum(-1); tot = fl.sum().clamp(min=1e-30)
    p = a + b
    tl = t.mean(dim=(1, 2, 3), keepdim=True)
    row = {'step': step + 1, 'lr': lr, 'item': ii, 'losses': [float(x) for x in fw['losses']],
           'gnorm_pre': float(norm), 'gnorm_post': post,
           'update_norm': float((after - before).norm()), 'update_rel': float((after - before).norm() / before.norm().clamp(min=1e-30)),
           'pred_over_target': float(p.sum() / t.sum()), 'single_over_t2': float(a.sum() / t2.sum()), 'global_over_th': float(b.sum() / th.sum()),
           'loss_share': {'zero': float(fl[zero].sum() / tot), 'low_positive': float(fl[lo].sum() / tot), 'other_positive': float(fl[pos & ~lo].sum() / tot)},
           'zero_output_frac': float((p < 1e-6 * tl).float().mean()),
           'zero_output_frac_on_positive_target': float((p.sum(-1) < 1e-6 * tl[..., 0])[pos].float().mean()) if bool(pos.any()) else None,
           'gmod': gm}
    for k in HEADS:
        v = f[k]
        row[k] = [float(v.mean()), float(v.max()), float((v < 1e-6).float().mean())]
        if k in pre:
            hp = pre[k]
            row[k] += [float(hp.mean()), float(hp.min()), float(hp.max()), float((hp < -10).float().mean())]
    if 'phi' in pre:
        hp = pre['phi']
        row['phi_pre'] = [float(hp.mean()), float(hp.min()), float(hp.max()), float((hp < -10).float().mean())]
    ps = phi_stats(f, mu) if mu is not None else None
    if ps is not None:
        row['phi'] = ps
    if fw.get('dev') is not None:
        dv = fw['dev']
        row['dev'] = {k: dv[k] for k in ('n', 'explained_w', 'explained_raw', 'const_zero_pred')}
        row['dev']['pred_over_target_energy_w'] = dv['spp_w'] / dv['sst_w'] if dv['sst_w'] > 0 else None
    return row


def module_grad_norms(model):
    acc = {}
    for n_, p in model.named_parameters():
        if p.grad is None:
            continue
        k = module_key(n_)
        acc[k] = acc.get(k, 0.0) + float((p.grad.double() ** 2).sum())
    return {k: math.sqrt(acc.get(k, 0.0)) for k in MODULES if k in acc or k != 'head_phi'}


# ====================================================================================================================== evaluation
@torch.no_grad()
def eval_items(model, arm, B, items, gfloor, dev, keep_samples=False, loader=None):
    """Held-out metrics (train102.evaluate definitions + rel L2, prediction / target, OWN terms, zero-output baselines and the
    pointwise deviation error). Per-item rows are kept for paired comparisons (compare_arms). B: one Bundle (factors computed once)
    or a BundleSet (per-item mode: each item's own bundle; factors recomputed whenever the bundle changes; rows carry
    relation_digest)."""
    need_sigma = needs_sigma(arm, getattr(model, 'basis', None))
    per = isinstance(B, BundleSet)
    E = np.zeros(3); T1 = np.zeros(3); SQ = np.zeros(3); T2 = np.zeros(3); P = np.zeros(3)
    own, own0 = [], []
    dacc = dict(sse_w=0.0, sst_w=0.0, sse_raw=0.0, sst_raw=0.0, spp_w=0.0, n=0)
    per_item, samples = [], []
    if per:
        BS, f, cur = B, None, None
    else:
        f = model.factors(B.gs)                             # geometry-only: once per evaluation
    for i, it in enumerate(items):
        d = loader.get(i) if loader is not None else it.load(need_sigma, needs_points(arm))
        if loader is not None and i + 1 < len(items):
            loader.prefetch(i + 1)
        batch = to_device(d, dev)
        if per:
            B = BS.get(it)
            if B.digest != cur:                             # the item's own geometry state (hit / dbin / rw_ray)
                f, cur = model.factors(B.gs), B.digest
        fw = forward(model, arm, B, batch, gfloor, ckpt=False, keep_samples=keep_samples, f=f)
        a, b, t2, th = fw['a'], fw['b'], batch['f2'], batch['fh']
        row = {'item': d.get('name')}
        if per:
            row['relation_digest'] = B.digest
        for k, (p, t) in enumerate([(a + b, t2 + th), (a, t2), (b, th)]):
            e1 = float((p - t).abs().double().sum()); tt = float(t.double().sum())
            e2 = float(((p - t) ** 2).double().sum()); t2s = float((t ** 2).double().sum()); ps = float(p.double().sum())
            E[k] += e1; T1[k] += tt; SQ[k] += e2; T2[k] += t2s; P[k] += ps
            nm = ('whole', 'single', 'global')[k]
            row[nm] = {'rel_l1': e1 / max(tt, 1e-30), 'rel_l2': math.sqrt(e2 / max(t2s, 1e-30)), 'pred_over_target': ps / max(tt, 1e-30)}
        z = torch.zeros_like(a)
        o0 = [float(x) for x in own_losses(z, z, t2, th, gfloor)[0]]
        row['own'] = [float(x) for x in fw['losses'][:3]]; row['own_zero'] = o0
        own.append(row['own']); own0.append(o0)
        if fw['dev'] is not None:
            dv = fw['dev']
            row['dev'] = {k: dv[k] for k in ('n', 'sse_w', 'sst_w', 'sse_raw', 'sst_raw', 'spp_w', 'explained_w', 'explained_raw')}
            for k in dacc:
                dacc[k] += dv[k]
            if keep_samples:
                samples.append({'item': d.get('name'), 'samples': dv['samples']})
        per_item.append(row)
        del fw, batch
    names = ('whole', 'single', 'global')
    res = {'n_items': len(items),
           'rel_l1': {names[k]: E[k] / max(T1[k], 1e-30) for k in range(3)},
           'rel_l2': {names[k]: math.sqrt(SQ[k] / max(T2[k], 1e-30)) for k in range(3)},
           'pred_over_target': {names[k]: P[k] / max(T1[k], 1e-30) for k in range(3)},
           'own_mean': np.mean(own, 0).tolist() if own else None,
           'zero_baseline': {'rel_l1': 1.0, 'rel_l2': 1.0, 'own_mean': np.mean(own0, 0).tolist() if own0 else None,
                             'dev_explained': 0.0},
           'per_item': per_item}
    if dacc['n']:
        res['dev'] = dict(dacc, explained_w=1 - dacc['sse_w'] / dacc['sst_w'] if dacc['sst_w'] > 0 else float('nan'),
                          explained_raw=1 - dacc['sse_raw'] / dacc['sst_raw'] if dacc['sst_raw'] > 0 else float('nan'),
                          rmse_w=math.sqrt(dacc['sse_w'] / dacc['n']), zero_pred_rmse_w=math.sqrt(dacc['sst_w'] / dacc['n']))
    if keep_samples:
        res['_samples'] = samples
    return res


def compare_arms(ev_a, ev_b, n_boot=2000, seed=13201):
    """Paired per-item comparison hook (e.g. h2 vs scalar control on the same held-out items): differences a - b of rel L1 /
    rel L2 per component and of the weighted deviation explained, with a percentile bootstrap over items (fixed seed)."""
    ia = {r['item']: r for r in ev_a['per_item']}; ib = {r['item']: r for r in ev_b['per_item']}
    common = sorted(set(ia) & set(ib))
    out = {'items': len(common)}
    # run-level relation ids (descriptive, not a refusal: e.g. native vs functional evaluations use different relations by design)
    out['relation_digest_a'], out['relation_digest_b'] = ev_a.get('relation_digest'), ev_b.get('relation_digest')
    out['relation_digest_equal'] = out['relation_digest_a'] == out['relation_digest_b']
    if any('relation_digest' in ia[k] or 'relation_digest' in ib[k] for k in common):
        bad = [k for k in common if ia[k].get('relation_digest') != ib[k].get('relation_digest')]
        assert not bad, f'compare: paired items evaluated with different relation bundles: {bad[:5]}'
        out['relation_digest_pairs_equal'] = True
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(common), (n_boot, len(common))) if common else None
    keys = [(c, m) for c in ('whole', 'single', 'global') for m in ('rel_l1', 'rel_l2')]
    for c, m in keys:
        d = np.array([ia[k][c][m] - ib[k][c][m] for k in common])
        out[f'{c}_{m}_diff'] = _boot(d, idx)
    if all('dev' in ia[k] and 'dev' in ib[k] for k in common) and common:
        d = np.array([ia[k]['dev']['explained_w'] - ib[k]['dev']['explained_w'] for k in common])
        out['dev_explained_w_diff'] = _boot(d, idx)
    return out


def _boot(d, idx):
    if d.size == 0:
        return None
    bs = d[idx].mean(1)
    return {'mean': float(d.mean()), 'ci95': [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], 'n_neg': int((d < 0).sum())}


def load_model_for_eval(state, arm, basis=None):
    """Model for evaluation from a train132 state_dict, or a raw native model86 state_dict (historical checkpoint) loaded into
    the native arm or into ECROH2(SCALAR).native (scalar functional path; exact up to T1 parity). A train132 functional-family
    state ('native.*' keys) evaluated by the native arm loads its native part (head_phi / mu dropped and flagged). For 'h2' a native
    state leaves head_phi at its initialisation and is flagged."""
    m = build_model(arm, basis)
    rows = state.get('mat_states', state.get('native.mat_states'))
    set_rows(m, rows)
    flags = {}
    functional_state = any(k.startswith('native.') for k in state)
    if arm == 'native' and functional_state:
        sub = {k[len('native.'):]: v for k, v in state.items() if k.startswith('native.')}
        m.load_state_dict(sub, strict=True)
        flags['loaded_functional_native_part_into_native'] = True
        flags['dropped'] = sorted(k for k in state if not k.startswith('native.'))
    elif arm != 'native' and not functional_state:
        native_of(m).load_state_dict(state, strict=True)
        flags['loaded_native_into_functional'] = True
        flags['phi_untrained'] = getattr(m, 'head_phi', None) is not None
    else:
        m.load_state_dict(state, strict=True)
    return m, flags


def evaluate_checkpoint(ckpt, data, split='val', relation=None, arm=None, depth=None, gfloor=None, sidecar_root=None, out=None,
                        dev=None, keep_samples=False, max_items=None, rel_cache_dev=8, rel_cache_cpu=64):
    """Held-out metrics of a checkpoint (train132 ckpt_*.pt / model.pt + model_meta.json, or a historical native model.pt with
    arm / depth given). relation 'per-item' (or None for a checkpoint trained per-item): each item's own bundle (BundleSet)."""
    dev = torch.device(dev or ('cuda' if torch.cuda.is_available() else 'cpu'))
    obj = torch.load(ckpt, map_location='cpu', weights_only=False)
    cfg = {}
    if isinstance(obj, dict) and 'model' in obj and 'cfg' in obj:
        cfg, state = obj['cfg'], obj['model']
    else:
        state = obj
        mp = Path(ckpt).with_name('model_meta.json')
        if mp.exists():
            cfg = json.loads(mp.read_text(encoding='utf-8'))['cfg']
    arm = arm or cfg.get('arm'); depth = depth or cfg.get('depth', 'F')
    gfloor = gfloor if gfloor is not None else RECIPES[cfg.get('recipe', 'VDEN')]['gfloor']
    basis = C.Basis(*cfg['basis']) if cfg.get('basis') else None
    per = relation == PERITEM or (relation is None and cfg.get('relation') == PERITEM)
    flags = {}
    mp = Path(ckpt).with_name('model_meta.json')
    mmeta = json.loads(mp.read_text(encoding='utf-8')) if mp.exists() else {}
    trained_rel = (obj.get('relation_digest') if isinstance(obj, dict) and 'cfg' in obj else None) or mmeta.get('relation_digest')
    if per:
        _req(arm != 'native', 'per-item relations: native arm not applicable (per-ray layouts; model86 shared jitter only)')
    elif cfg.get('relation') == PERITEM:
        # a per-item-trained checkpoint evaluated with one relation for every item: allowed, flagged (rows carry no per-item digest)
        flags['single_relation_for_peritem_checkpoint'] = True
        print('WARNING: checkpoint was trained with per-item relations; evaluating with one relation for every item', flush=True)
    if not per and relation is None and cfg.get('relation'):
        # pre-existing behaviour kept (no auto-load): the native geometry.npz relation replaces the training relation file
        flags['relation_fallback_native_geometry'] = True
        print(f'WARNING: no --relation given; using the native geometry.npz relation, not the training relation {cfg["relation"]}', flush=True)
    if per:
        items = [Item(p, depth, sidecar_root) for p in list_items(data, split)][:max_items]
        B = BundleSet(items, dev, rel_cache_dev, rel_cache_cpu)
    else:
        B = load_relation(relation, dev) if relation else _bundle_from_dict(native_relation_dict(data), dev)
    model, mflags = load_model_for_eval(state, arm, basis)
    flags.update(mflags)
    if trained_rel is not None:
        flags['training_relation_digest'] = trained_rel
        if per:
            tb = set(mmeta.get('relation_bundles', {}).get('bundles', {}))
            if tb:
                flags['per_item_bundles_not_in_training'] = sorted(set(B.digests) - tb)
        else:
            flags['relation_differs_from_training'] = B.digest != trained_rel
    model = model.to(dev).eval()
    if B.rows is not None:
        flags['rows_equal_checkpoint'] = bool(torch.equal(native_of(model).mat_states.cpu(), B.rows.cpu()))
        set_rows(model, B.rows)
    if not per:
        items = [Item(p, depth, sidecar_root) for p in list_items(data, split)][:max_items]
    loader = Loader(items, needs_sigma(arm, getattr(model, 'basis', None)), needs_points(arm), bundles=B if per else None)
    try:
        res = eval_items(model, arm, B, items, gfloor, dev, keep_samples, loader)
    finally:
        loader.close()
    res.update(ckpt=str(ckpt), ckpt_sha256=sha256_bytes_file(ckpt), param_sha256=C.sha256_state_dict(model.state_dict()),
               arm=arm, depth=depth, gfloor=gfloor, split=split, relation_digest=B.digest, flags=flags,
               items=[it.path.name for it in items], sidecars=[str(it.sidecar) if it.sidecar else None for it in items])
    if per:
        res.update(relation_bundles=B.manifest(), relation_cache_stats=dict(B.stats))
    if out:
        samples = res.pop('_samples', None)
        atomic_json(res, out)
        if samples is not None:
            torch.save(samples, Path(out).with_suffix('.samples.pt'))
    return res


def gate127_clauses(result, probe_steps=3000, average_field_l1=None):
    """WL127 frozen continuation-rule clauses (experiments/ecro_mis127/experiment127.py gate(); protocol.json training.continue)
    evaluated on a train132 result. Reporting helper only: the WL127 'independent' evaluator (eval118d) is replaced by the
    train132 validation history (bin-mean whole rel L1, prediction / target), and the objective-progress clause uses the 500-step
    mean of all steps (train114c log500) instead of WL127's every-25th-step records."""
    hist = {v['step']: v for v in result.get('val_history', [])}
    last = hist.get(max(hist)) if hist else None
    blocks = [sum(x['losses']) for x in result.get('log500', [])]
    w = (lambda s: hist[s]['rel_l1']['whole'] if s in hist else None)
    chk = {'completed': result.get('last_step') == probe_steps and result.get('status') == 'completed',
           'independent_error': bool(last and last['rel_l1']['whole'] < .95 and
                                     (average_field_l1 is None or last['rel_l1']['whole'] < average_field_l1)),
           'scale': bool(last and .1 <= last['pred_over_target']['whole'] <= 2),
           'progress': bool(w(2000) is not None and w(3000) is not None and w(2000) - w(3000) >= .02),
           'objective_progress': bool(blocks and blocks[-1] <= 1.25 * min(blocks))}
    return {'passed': all(chk.values()), 'checks': chk, 'average_field_l1': average_field_l1,
            'note': 'WL127 gate clauses on train132 validation records (labelled proxy, not eval118d)'}


# ====================================================================================================================== training
def lr_at(step, lr0, steps, horizon=None):
    """train114c schedule (horizon = steps); horizon = 24000 for shorter probes reproduces train118c."""
    H = horizon or steps
    if step < TR['warmup']:
        return lr0 * (step + 1) / TR['warmup']
    return TR['lr_final'] + .5 * (lr0 - TR['lr_final']) * (1 + math.cos(math.pi * (step - TR['warmup']) / max(H - TR['warmup'], 1)))


def default_cfg(**kw):
    cfg = dict(data=None, out=None, arm='h2', relation=None, depth='F', seed=10202, recipe='VDEN', steps=TR['steps'], horizon=None,
               val_every=1000, ckpt_every=2000, stop_dead=DEAD_STEPS, val_items=None, train_items=None, sidecar_root=None,
               dev='cuda' if torch.cuda.is_available() else 'cpu', ckpt=True, deterministic=False, stop_at=0, cache_items=False,
               basis=None, manifest=True, log_dense=LOG_DENSE, log_every=LOG_EVERY, mem_gb=None, rel_cache_dev=8, rel_cache_cpu=64)
    cfg.update(kw)
    return cfg


def _slice(lst, spec):
    if not spec:
        return lst
    if isinstance(spec, int):
        return lst[:spec]
    lo, hi = (int(x) if x else None for x in str(spec).split(':'))
    return lst[lo:hi]


def _revisions(rel_id, man, BS):
    r = {'relation': rel_id, 'data_manifest': man['digest']}
    if BS is not None:
        r['relation_bundles'] = sorted(BS.digests)
    return r


def train(cfg):
    """Integrated training run. Returns the result dict (also written to OUT/training.json); 'TEST_STOP' when cfg['stop_at']
    hits a checkpoint step (tests)."""
    cfg = default_cfg(**cfg)
    arm = cfg['arm']; assert arm in ARM_BASIS and cfg['depth'] in ('D6', 'F') and cfg['recipe'] in RECIPES
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(cfg['dev'])
    if cfg['mem_gb'] and dev.type == 'cuda':
        di = dev.index if dev.index is not None else torch.cuda.current_device()
        tot = torch.cuda.get_device_properties(di).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg['mem_gb'] * 2 ** 30 / tot), di)
    if cfg['deterministic']:
        torch.use_deterministic_algorithms(True)
    R = RECIPES[cfg['recipe']]; lr0, gfloor = R['lr'], R['gfloor']
    steps, horizon = int(cfg['steps']), cfg['horizon']
    basis = None if arm == 'native' else (C.Basis(*cfg['basis']) if cfg['basis'] else ARM_BASIS[arm])
    # --- train114c order: seeds, geometry, items, model, Adam, item-order rng ---
    torch.manual_seed(int(cfg['seed'])); np.random.seed(int(cfg['seed']))
    root = Path(cfg['data'])
    per_item = cfg['relation'] == PERITEM
    if per_item:
        _req(arm != 'native', 'per-item relations: native arm not applicable (per-ray layouts; model86 shared jitter only)')
    else:
        B = load_relation(cfg['relation'], dev) if cfg['relation'] else _bundle_from_dict(native_relation_dict(root), dev)
        if arm == 'native':
            assert B.rel.K == M86.K and not hasattr(B.gs, 'rw_ray'), 'native arm needs a shared-jitter model86 relation'
    tfiles = _slice(list_items(root, 'train'), cfg['train_items']); vfiles = _slice(list_items(root, 'val'), cfg['val_items'])
    train_items = [Item(p, cfg['depth'], cfg['sidecar_root']) for p in tfiles]
    val_items = [Item(p, cfg['depth'], cfg['sidecar_root']) for p in vfiles]
    BS = BundleSet(train_items + val_items, dev, cfg['rel_cache_dev'], cfg['rel_cache_cpu']) if per_item else None   # no RNG use
    rel_id = BS.digest if per_item else B.digest
    if needs_sigma(arm, basis):
        miss = [it.path.name for it in train_items + val_items if it.sidecar is None]
        assert not miss, f'{arm} arm (S > 1): missing sidecars {miss[:5]}'
    elif arm == 'scalar':
        # matched control: the same pointwise samples are read when present (constant L_dev); all-or-none so that the logged
        # objective is one consistent form over the run
        has = [it.sidecar is not None for it in train_items + val_items]
        assert all(has) or not any(has), 'scalar arm: sidecars present for some items only'
    model = build_model(arm, basis).to(dev)
    set_rows(model, BS.rows if per_item else B.rows)
    count = sum(p.numel() for p in model.parameters())
    init_sha = C.sha256_state_dict(model.state_dict())
    native_init_sha_114c = sha_state_114c(native_of(model).state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=lr0)
    rng = np.random.default_rng(int(cfg['seed'])); order = []
    params = list(model.parameters())
    mu = model.mu if getattr(model, 'head_phi', None) is not None else None
    # --- provenance (no RNG use) ---
    code = code_manifest()
    dfiles = [it.path for it in train_items + val_items] + [it.sidecar for it in train_items + val_items if it.sidecar is not None]
    if per_item:
        dfiles += BS.files()
    else:
        dfiles += [Path(cfg['relation'])] if cfg['relation'] else [root / 'geometry.npz']
    man = (data_manifest(dfiles, out / 'data_manifest.json', BS.manifest() if per_item else None) if cfg['manifest']
           else {'digest': None, 'files': []})
    rkey = ('arm', 'depth', 'seed', 'recipe', 'steps', 'horizon', 'basis', 'train_items', 'val_items', 'stop_dead', 'val_every', 'ckpt_every')
    pre = {}
    nat = native_of(model)
    hooks = [getattr(nat, 'head_' + h)[-1].register_forward_hook(lambda m_, i_, o_, h=h: pre.__setitem__(h, o_.detach())) for h in HEADS]
    if getattr(model, 'head_phi', None) is not None:
        hooks.append(model.head_phi[-1].register_forward_hook(lambda m_, i_, o_: pre.__setitem__('phi', o_.detach())))
    slog = out / 'steps.jsonl'
    start, n_lines, vhist, t_prev, log500, running, dead_run = 0, 0, [], 0.0, [], [], 0
    ckpts = sorted(out.glob('ckpt_[0-9][0-9][0-9][0-9][0-9].pt'))
    resumed = None
    if ckpts:
        st = torch.load(ckpts[-1], map_location=dev, weights_only=False)
        assert st['init_sha'] == init_sha, 'resume: initial parameters differ'
        assert {k: st['cfg'][k] for k in rkey} == {k: cfg[k] for k in rkey}, 'resume: run configuration differs'
        assert st['relation_digest'] == rel_id, 'resume: relation differs'
        assert st['data_digest'] == man['digest'], 'resume: data manifest differs'
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); rng.bit_generator.state = st['rng']; order = list(st['order'])
        start, n_lines, vhist, t_prev, log500 = st['step'], st['n_lines'], st['vhist'], st['elapsed'], st['log500']
        running, dead_run = st['running'], st['dead_run']
        resumed = {'from': ckpts[-1].name, 'step': start, 'code_changed': {k: (st['code'].get(k), v) for k, v in code.items()
                                                                           if st['code'].get(k) != v}}
        lines = slog.read_text(encoding='utf-8').splitlines() if slog.exists() else []
        keep = []
        for i_, ln in enumerate(lines):
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                assert i_ == len(lines) - 1, 'unparsable steps.jsonl line before the end'
                continue
            if rec['step'] <= start:
                keep.append(ln)
        assert len(keep) == n_lines, ('steps.jsonl lines', len(keep), n_lines)
        tmp = out / 'steps.jsonl.tmp'; tmp.write_text(''.join(l_ + '\n' for l_ in keep), encoding='utf-8', newline='\n'); os.replace(tmp, slog)
        print('RESUME', json.dumps(resumed), flush=True)
    # a fresh start (no checkpoint) discards the step log of an earlier attempt that died before its first checkpoint
    fo = open(slog, 'a' if resumed else 'w', encoding='utf-8', newline='\n')
    NS, NPT = needs_sigma(arm, basis), needs_points(arm)
    loader = Loader(train_items, NS, NPT, cfg['cache_items'], bundles=BS)
    vloader_items = val_items
    BE = BS if per_item else B                      # evaluation: per-item BundleSet or the single Bundle
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0 = time.perf_counter() - t_prev
    meta = {'arm': arm, 'basis': None if basis is None else dataclasses.astuple(basis), 'seed': int(cfg['seed']), 'recipe': cfg['recipe'],
            'gfloor': gfloor, 'lr': lr0, 'steps': steps, 'horizon': horizon or steps, 'params': count, 'init_sha256': init_sha,
            'native_init_sha256_train114c_form': native_init_sha_114c, 'train': len(train_items), 'val': len(val_items),
            'relation_digest': rel_id, 'data_digest': man['digest'], 'device': str(dev)}
    if per_item:
        meta['relation_bundles'] = BS.manifest()
    print('TRAIN_START', json.dumps(meta), flush=True)
    sidecheck = None
    failure, status, step = None, 'completed', start - 1
    for step in range(start, steps):
        if not order:
            order = rng.permutation(len(train_items)).tolist()
        ii = order.pop()
        loader.prefetch(peek_next(order, rng, len(train_items)) if step + 1 < steps else None)
        batch = to_device(loader.get(ii), dev)
        if per_item:
            B = BS.get(train_items[ii])                 # the item's own relation + GeoState (shared carrier, checked)
        if sidecheck is None and arm != 'native':
            sidecheck = check_sidecar(batch, B.mass if (basis.S > 1) else torch.ones(B.gs.N, 1, device=dev), B.gs.N, basis.S)
            if resumed is not None:
                resumed['sidecar_check'] = sidecheck
        lr = lr_at(step, lr0, steps, horizon)
        for gr in opt.param_groups:
            gr['lr'] = lr
        fw = forward(model, arm, B, batch, gfloor, ckpt=cfg['ckpt'])
        losses = fw['losses']
        loss = sum(losses)
        if not torch.isfinite(loss):
            failure = {'step': step + 1, 'kind': 'STOP_NONFINITE_LOSS'}; status = failure['kind']; break
        opt.zero_grad(set_to_none=True); loss.backward()
        log = step < cfg['log_dense'] or (step + 1) % cfg['log_every'] == 0
        gm = module_grad_norms(model) if log else None
        norm = torch.nn.utils.clip_grad_norm_(params, TR['clip'])
        if not torch.isfinite(norm):
            failure = {'step': step + 1, 'kind': 'STOP_NONFINITE_GRADIENT'}; status = failure['kind']; break
        if log:
            post = float(torch.sqrt(sum((p.grad.double() ** 2).sum() for p in params if p.grad is not None)))
            before = torch.cat([p.detach().reshape(-1) for p in params]).clone()
        opt.step(); running.append([float(x.detach()) for x in losses])
        with torch.no_grad():
            pt = float((fw['a'] + fw['b']).sum() / (batch['f2'] + batch['fh']).sum())
        dead_run = dead_run + 1 if pt < DEAD_RATIO else 0
        if log:
            with torch.no_grad():
                after = torch.cat([p.detach().reshape(-1) for p in params])
                row = step_record(step, lr, ii, fw, batch, norm, post, before, after, gm, pre, mu)
                row['dead_run'] = dead_run
                row['t'] = time.perf_counter() - t0            # wall seconds since the run start (excluded from resume identity)
                if dev.type == 'cuda':
                    row['mem_peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
                if step == 0 and sidecheck is not None:          # first step of the run (a resumed process reports it in 'resumed')
                    row['sidecar_check'] = sidecheck
            fo.write(json.dumps(row, default=_jsonable) + '\n'); n_lines += 1
        del fw, batch, loss, losses
        if (step + 1) % 500 == 0 or step + 1 == steps:
            log500.append({'step': step + 1, 'losses': np.mean(running, axis=0).tolist(), 'seconds': time.perf_counter() - t0}); running = []
        if cfg['val_every'] and ((step + 1) % cfg['val_every'] == 0 or step + 1 == steps) and vloader_items:
            vl = Loader(vloader_items, NS, NPT, bundles=BS)
            try:
                v = eval_items(model, arm, BE, vloader_items, gfloor, dev, loader=vl)
            finally:
                vl.close()
            v['step'] = step + 1; v['seconds'] = time.perf_counter() - t0
            vhist.append(v); fo.flush()
            print('VAL', json.dumps({'step': step + 1, 'whole_rel_l1': round(v['rel_l1']['whole'], 4),
                                     'pred_over_target': round(v['pred_over_target']['whole'], 4),
                                     'dev_explained_w': round(v['dev']['explained_w'], 4) if 'dev' in v else None,
                                     's': round(v['seconds'])}), flush=True)
        if cfg['ckpt_every'] and (step + 1) % cfg['ckpt_every'] == 0 and step + 1 < steps:
            fo.flush()
            psha = C.sha256_state_dict(model.state_dict())
            cp = out / f'ckpt_{step + 1:05d}.pt'
            atomic_save({'model': model.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'order': list(order),
                         'step': step + 1, 'n_lines': n_lines, 'vhist': vhist, 'elapsed': time.perf_counter() - t0, 'log500': log500,
                         'running': running, 'dead_run': dead_run, 'init_sha': init_sha, 'param_sha256': psha, 'cfg': cfg,
                         'relation_digest': rel_id, 'data_digest': man['digest'], 'code': code,
                         'torch_rng': torch.random.get_rng_state(),
                         'cuda_rng': torch.cuda.get_rng_state_all() if dev.type == 'cuda' else None}, cp)
            prov = C.Prov(producer='train132', representation='scalar' if basis is None or basis == C.SCALAR else 'functional', checkpoint=psha,
                          revisions=_revisions(rel_id, man, BS),
                          note=f'arm {arm} step {step + 1} seed {cfg["seed"]}')
            atomic_json({'prov': prov.to_json(), 'code': code, 'file_sha256': sha256_bytes_file(cp)}, cp.with_suffix('.prov.json'))
            if cfg['stop_at'] and step + 1 == cfg['stop_at']:
                fo.close(); loader.close()
                for h in hooks:
                    h.remove()
                print('TEST_STOP', step + 1, flush=True)
                return 'TEST_STOP'
        if cfg['stop_dead'] and dead_run >= cfg['stop_dead']:
            failure = {'step': step + 1, 'kind': f'STOP_DEAD_{cfg["stop_dead"]}'}; status = failure['kind']; break
    for h in hooks:
        h.remove()
    fo.close(); loader.close()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    psha = C.sha256_state_dict(model.state_dict())
    atomic_save(model.state_dict(), out / 'model.pt')
    mm = {'cfg': cfg, 'param_sha256': psha, 'relation_digest': rel_id, 'data_digest': man['digest'], 'code': code}
    if per_item:
        mm['relation_bundles'] = BS.manifest()
    atomic_json(mm, out / 'model_meta.json')
    final = None
    if val_items:
        vl = Loader(val_items, NS, NPT, bundles=BS)
        try:
            final = eval_items(model, arm, BE, val_items, gfloor, dev, loader=vl)
        finally:
            vl.close()
    res = dict(meta, status=status, failure=failure, last_step=step + 1, train_s=train_s, log500=log500, val_history=vhist,
               validation=final, collapsed_wl114c=bool(final and final['rel_l1']['whole'] >= 0.99),
               objective=f'OWN (1,1,1) on bin-mean tables, den = patch-channel bin mean + {gfloor} x light table mean (loss114c), '
                         f'+ {W_DEV} x pointwise within-bin deviation term' if arm != 'native' else
                         f'WL92A OWN (1,1,1), den g = {gfloor} (loss114c.own_losses, train114c native)',
               stop_rules={'nonfinite': 'train114c / train118c', 'dead': f'pred/target < {DEAD_RATIO} for {cfg["stop_dead"]} consecutive steps '
                           '(WL127 protocol.json stop; WL127A unchanged)'},
               param_sha256=psha, checkpoint_sha256=sha256_bytes_file(out / 'model.pt'), code=code, data_manifest_digest=man['digest'],
               sidecar_check=sidecheck, resumed=resumed, torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu',
               peak_mib=torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else None,
               prov=C.Prov(producer='train132', representation='scalar' if basis is None or basis == C.SCALAR else 'functional', checkpoint=psha,
                           revisions=_revisions(rel_id, man, BS)).to_json())
    if per_item:
        res['relation_cache_stats'] = dict(BS.stats)
    atomic_json(res, out / 'training.json')
    print('TRAIN_COMPLETE', json.dumps({'status': status, 'last_step': step + 1, 'train_s': round(train_s),
                                        'whole_rel_l1': final['rel_l1']['whole'] if final else None}), flush=True)
    return res


# ====================================================================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--selftest-parts', default='identity,relation,resume,real,memory',
                    help='comma list of identity, relation, resume, real, memory (full LR3 size, <= 12 GB), memory_small, peritem')
    sub = ap.add_subparsers(dest='cmd')
    t = sub.add_parser('train')
    t.add_argument('--data', required=True); t.add_argument('--out', required=True); t.add_argument('--arm', required=True, choices=list(ARM_BASIS))
    t.add_argument('--relation'); t.add_argument('--depth', default='F'); t.add_argument('--seed', type=int, default=10202)
    t.add_argument('--recipe', default='VDEN'); t.add_argument('--steps', type=int, default=TR['steps']); t.add_argument('--horizon', type=int)
    t.add_argument('--val-every', type=int, default=1000); t.add_argument('--ckpt-every', type=int, default=2000)
    t.add_argument('--stop-dead', type=int, default=DEAD_STEPS); t.add_argument('--val-items'); t.add_argument('--train-items')
    t.add_argument('--sidecar-root'); t.add_argument('--dev'); t.add_argument('--no-ckpt', action='store_true')
    t.add_argument('--deterministic', action='store_true'); t.add_argument('--stop-at', type=int, default=0)
    t.add_argument('--cache-items', action='store_true'); t.add_argument('--basis', type=int, nargs=4)
    t.add_argument('--mem-gb', type=float, help='per-process CUDA memory cap (torch memory fraction)')
    t.add_argument('--rel-cache-dev', type=int, default=8, help='per-item relations: device LRU size (bundles)')
    t.add_argument('--rel-cache-cpu', type=int, default=64, help='per-item relations: CPU LRU size (bundles)')
    e = sub.add_parser('eval')
    e.add_argument('--ckpt', required=True); e.add_argument('--data', required=True); e.add_argument('--split', default='val')
    e.add_argument('--relation'); e.add_argument('--arm'); e.add_argument('--depth'); e.add_argument('--sidecar-root')
    e.add_argument('--out'); e.add_argument('--dev'); e.add_argument('--keep-samples', action='store_true'); e.add_argument('--max-items', type=int)
    e.add_argument('--rel-cache-dev', type=int, default=8); e.add_argument('--rel-cache-cpu', type=int, default=64)
    c = sub.add_parser('compare', help='paired per-item comparison of two eval JSONs (e.g. h2 vs scalar control)')
    c.add_argument('--a', required=True); c.add_argument('--b', required=True); c.add_argument('--out')
    r = sub.add_parser('relation-from-native')
    r.add_argument('--data', required=True); r.add_argument('--out', required=True); r.add_argument('--scene', default='lr3')
    A = ap.parse_args(argv)
    if A.selftest:
        import train132_selftest
        return train132_selftest.run(sys.modules[__name__], A.selftest_parts)
    if A.cmd == 'train':
        cfg = default_cfg(data=A.data, out=A.out, arm=A.arm, relation=A.relation, depth=A.depth, seed=A.seed, recipe=A.recipe,
                          steps=A.steps, horizon=A.horizon, val_every=A.val_every, ckpt_every=A.ckpt_every, stop_dead=A.stop_dead,
                          val_items=A.val_items, train_items=A.train_items, sidecar_root=A.sidecar_root, ckpt=not A.no_ckpt,
                          deterministic=A.deterministic, stop_at=A.stop_at, cache_items=A.cache_items, basis=A.basis, mem_gb=A.mem_gb,
                          rel_cache_dev=A.rel_cache_dev, rel_cache_cpu=A.rel_cache_cpu)
        if A.dev:
            cfg['dev'] = A.dev
        r_ = train(cfg)
        return 3 if r_ == 'TEST_STOP' else 0
    if A.cmd == 'eval':
        evaluate_checkpoint(A.ckpt, A.data, A.split, A.relation, A.arm, A.depth, None, A.sidecar_root, A.out, A.dev, A.keep_samples, A.max_items,
                            A.rel_cache_dev, A.rel_cache_cpu)
        return 0
    if A.cmd == 'compare':
        rd = lambda p_: json.loads(Path(p_).read_text(encoding='utf-8'))
        ea, eb = rd(A.a), rd(A.b)
        cmp_ = dict(compare_arms(ea, eb), a=A.a, b=A.b, a_arm=ea.get('arm'), b_arm=eb.get('arm'),
                    zero_baseline_own_mean=ea.get('zero_baseline', {}).get('own_mean'))
        if A.out:
            atomic_json(cmp_, A.out)
        print(json.dumps(cmp_, indent=1, default=_jsonable))
        return 0
    if A.cmd == 'relation-from-native':
        d = native_relation_dict(A.data, A.scene)
        atomic_save(d, Path(A.out)); print(json.dumps({'digest': d['digest'], 'out': A.out}))
        return 0
    ap.print_help()
    return 2


if __name__ == '__main__':
    sys.exit(main())
