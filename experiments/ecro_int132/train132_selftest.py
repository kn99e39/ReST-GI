"""WL132 train132 selftest. Run: python train132.py --selftest [--selftest-parts identity,relation,resume,real,memory]
Writes results/int132/dev/train132_selftest.json (one entry per stack under 'stacks'; the file is merged, not overwritten).

Parts
  identity   (GPU, small synthetic geometry, <= 1 GB)
             scalar arm: predicted within-bin deviation D == 0 bitwise, dL_dev/dtheta == 0 exactly, L_dev == the data constant
             mean(((val - f2[bin]) / den)^2), OWN terms and gradient == native model86 + loss114c (same weights) up to the
             core132 T1 float rounding; h2 arm: D == core132.evaluate(...) - Bs (form (*) of the train132 docstring), bin mean of
             D == 0 under an exact quadrature of the hats, flight_blocks (checkpointed) == core132.flight in value and gradient,
             apply_functional == core132.apply_h2, dL_dev/dphi != 0.
  relation   save_relation / load_relation / save_bundle round trip (tensors equal, digest verified, tamper detected).
  resume     synthetic on-disk dataset (items + IFACE132 sidecars + relation file); arms h2 / scalar / native: continuous run vs
             stop at a checkpoint + resume (with a torn and a stale step-log line appended), deterministic algorithms; parameter,
             Adam state, step-log and validation identity; matched initialisation across arms.
  real       (only if the WL114A LR3 data and the WL114C VDEN F_10202 checkpoint exist locally) native init sha256 for seed 10202 ==
             train114c's recorded init_sha256; historical model.pt evaluated through the native and the scalar arm vs the
             recorded validation.
  memory     full LR3 size (N 8,051, K 512, 4 lights, S 9, A 9) synthetic on-disk dataset, train132.train for a short run under a
             12 GB cap (h2 and scalar), deviation-term cost vs samples per (patch, bin), projection to 24,000 steps.
  memory_small  the same at N 2,000 (<= 4 GB; code path check in a second stack).
  peritem    per-item relation bundles (train132.BundleSet, cfg relation 'per-item'; D01 mixed scene):
             (a) synthetic dataset whose items all record the same bundle: per-item training == single-relation training bitwise
                 (--deterministic; h2 and scalar arms: parameters, step log, validation history, final validation);
             (b) real D01 items on different placements (d01_132.make_item, legacy stack subprocess, low spp, written once into
                 results/int132/dev/d01_peritem/): bundle digests distinct and equal to the item records, carrier invariants equal,
                 per-item forward (OWN tables) == a direct core132 computation (load_relation + ECROH2.factors + apply_h2 +
                 bin_mean_tables) with that item's bundle, swapping bundles changes the result; refusals at BundleSet
                 construction (before any training step): mass / geo.cen / mat_rows tampered (digest recomputed), active removed,
                 tensors changed under a stale stored digest, wrong digest record, mixed K_star, no meta relation record (copied
                 D01 item and a real LR3 item), the native arm in per-item training and evaluation; a valid copy is accepted;
             (c) LRU eviction / reload (device and CPU caches of size 1) gives bitwise identical bundles and forward outputs;
             (d) resume with per-item bundles exact under --deterministic (h2, scalar; a cache-size-1 continuous run is the
                 determinism control and the eviction-invariance check of training); per-item evaluate_checkpoint / compare;
             (f) pairing: every training / validation forward of a per-item run uses the processed item's own bundle; per-item
                 evaluate_checkpoint rows == single-bundle eval_items of each item; one-item D01 per-item training == single;
             (e) memory / time per step at D01 size (N 576, K 512, 4 lights, S 9, A 9) for the h2 arm (scalar once; h2 per-item and
                 h2 single-bundle as 3 interleaved repeats each; shared GPU: contention samples), bundle load / host-to-device costs.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')     # before the first cuBLAS call (deterministic resume test)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTDIR = REPO / 'results' / 'int132' / 'dev'
TMP = OUTDIR / 'train132_selftest_tmp'
HIST_DATA = REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data'
HIST_RUN = REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202'
LEGACY_PY = REPO / 'external' / '8dna26' / '.venv-cu128' / 'Scripts' / 'python.exe'
D01_PI = OUTDIR / 'd01_peritem'
# (split, index, spp, halves): sample_config(split, index) -> kinds SPH / RSPH / SLAB for train 0 / 1 / 2, val 0 = SPH (other placement)
D01_PI_SPEC = (('train', 0, 16, 1), ('train', 1, 16, 1), ('train', 2, 16, 1), ('val', 0, 16, 2))
D01_PI_SIDE_SPP = 16                 # production sidecar density (d01_132.make_item default) for the timing part (e)

T = None      # train132 module (passed by train132.main)
C = None
M86 = None


def stack_name():
    e = sys.executable.replace('\\', '/').lower()
    return 'new' if 'rest_rt117_venv' in e else ('legacy' if '8dna26' in e else 'other')


def gpu_snapshot():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f'unavailable: {e}'


# ====================================================================================================================== synthetic data
def uniform_mass(basis, N):
    """Node masses of the uniform chart (area-uniform u, v on [0, 1]^2): product tent masses, identical for every patch."""
    m = (C.tent_mass(basis.su, torch.float64).view(-1, 1) * C.tent_mass(basis.sv, torch.float64).view(1, -1)).flatten()
    return m.view(1, -1).expand(N, -1).contiguous()


def synth_geometry(N, K, basis, seed, domain_frac=0.02):
    """CPU tensors of a random geometry: GeoT fields, rows, a functional relation (hr / hs / ga on the uniform chart), masses."""
    g = torch.Generator().manual_seed(seed)
    cen = torch.rand(N, 3, generator=g) * 4 - 2
    n = torch.randn(N, 3, generator=g); n = n / n.norm(dim=1, keepdim=True)
    t = torch.randn(N, 3, generator=g); t = t - (t * n).sum(1, keepdim=True) * n; t = t / t.norm(dim=1, keepdim=True)
    area = torch.rand(N, generator=g) * 0.05 + 0.01
    mat = torch.arange(N)
    rows = torch.rand(N, 69, generator=g)
    NK = N * K
    hit = torch.randint(-1, N, (NK,), generator=g)
    dom = torch.rand(NK, generator=g) < domain_frac
    hit[dom] = -1                                                     # ray ended at an optical domain: owned by optics
    dbin = torch.randint(0, C.NB, (NK,), generator=g)
    rw = torch.as_tensor(M86.ray_weights()).view(1, K).expand(N, K).reshape(-1).contiguous()
    mass = uniform_mass(basis, N)
    recv = torch.arange(NK) // K
    uo, vo, uh, vh, tz, tp = (torch.rand(NK, generator=g) for _ in range(6))
    hr = (basis.spatial(uo.double(), vo.double()) / mass[recv]).float()
    hs = basis.spatial(uh, vh)
    ga = basis.angular(tz, tp)
    return dict(N=N, K=K, kappa=K // C.NB, cen=cen, nrm=n, tan=t, area=area, mat=mat, rows=rows, hit=hit, dbin=dbin, rw=rw,
                domain=dom, mass=mass, hr=hr, hs=hs, ga=ga, basis=basis)


def bundle_from_synth(G, dev):
    rel = C.Relation(G['N'], G['K'], G['kappa'], G['hit'].to(dev), G['dbin'].to(dev), G['rw'].to(dev), G['domain'].to(dev),
                     G['hr'].to(dev), G['hs'].to(dev), G['ga'].to(dev))
    gs = T.GeoT(G['N'], G['K'], G['cen'].to(dev), G['nrm'].to(dev), G['tan'].to(dev), G['area'].to(dev), G['mat'].to(dev),
                rel.hit, rel.dbin)
    return T.Bundle(rel, gs, G['mass'].to(dev, torch.float32), G['rows'].to(dev), dataclasses.astuple(G['basis']), {}, 'synthetic', None)


def synth_item(N, L, M, basis, mass, seed, halves=False, dev='cpu'):
    """numpy item dict + IFACE132 sidecar arrays. sigma float16 with s = sum_s m_s sigma_s recomputed from the stored sigma."""
    g = torch.Generator(device=dev).manual_seed(seed)
    S = basis.S
    r = lambda *sh: torch.rand(*sh, generator=g, device=dev)
    base = r(L, N, C.NB, 3) * (r(L, N, C.NB, 1) > 0.25)
    w = r(L, N, S, C.NB, 3) + 0.05
    m = mass.to(dev, torch.float32)
    sigma = (base.unsqueeze(2) * w / torch.einsum('ns,lnsmc->lnmc', m, w).unsqueeze(2)).half()
    s = torch.einsum('ns,lnsmc->lnmc', m, sigma.float())
    keep = (r(L, N, 1, 1) > 0.1).float()
    f2 = (0.3 * r(L, N, C.NB, 3) + 0.05) * keep
    fh = (0.2 * r(L, N, C.NB, 3) + 0.02) * keep
    fhF = fh * 1.1
    pid = torch.randint(0, N, (L, M), generator=g, device=dev)
    bn = torch.randint(0, C.NB, (L, M), generator=g, device=dev)
    u, v, tz, tp = (r(L, M).half() for _ in range(4))
    li = torch.arange(L, device=dev).view(L, 1).expand(L, M)
    mean = f2[li, pid, bn]                                                     # [L, M, 3]
    shape = 1.0 + 0.6 * (u.float() - 0.5).unsqueeze(-1) + 0.4 * (tz.float() - 0.5).unsqueeze(-1)   # learnable within-bin structure
    val = (mean * shape * (1.0 + 0.3 * torch.randn(L, M, 3, generator=g, device=dev))).clamp(min=0)
    ok = r(L, M) > 0.05
    npy = lambda x: x.cpu().numpy()
    item = {'s': npy(s), 'f2': npy(f2), 'fh': npy(fh), 'fhF': npy(fhF), 'K_star': np.int64(7)}
    if halves:
        item.update(f2b=npy(f2 * 1.02), fhb=npy(fh * 0.98), fhFb=npy(fhF * 0.99))
    side = {'sigma': npy(sigma), 'pid': npy(pid.int()), 'bn': npy(bn.to(torch.uint8)), 'u': npy(u), 'v': npy(v), 'tz': npy(tz),
            'tp': npy(tp), 'val': npy(val.float()), 'ok': npy(ok),
            'meta': np.array(json.dumps({'estimator': 'synthetic (train132_selftest)', 'seed': seed, 'samples_per_light': M}))}
    return item, side


def write_dataset(root, G, L, M, n_train, n_val, seed, rel_path, sidecars=True):
    root = Path(root)
    for sp in ('train', 'val'):
        (root / sp).mkdir(parents=True, exist_ok=True)
    for sp, n, off, halves in (('train', n_train, 0, False), ('val', n_val, 1000, True)):
        for i in range(n):
            it, side = synth_item(G['N'], L, M, G['basis'], G['mass'], seed + off + i, halves)
            np.savez(root / sp / f'g{i:03d}.npz', **it)
            if sidecars:
                np.savez(root / sp / f'g{i:03d}{T.SIDE}', **side)
    gs = type('G', (), {k: G[k] for k in ('cen', 'nrm', 'tan', 'area', 'mat')})()
    rel = C.Relation(G['N'], G['K'], G['kappa'], G['hit'], G['dbin'], G['rw'], G['domain'], G['hr'], G['hs'], G['ga'])
    return T.save_bundle(rel_path, scene='synthetic', rel=rel, gs=gs, basis=G['basis'], mass=G['mass'], rows=G['rows'],
                         revision={'geometry': f'synthetic seed {seed}'}, meta={'selftest': True})


def batch_from(item, side, dev):
    d = dict(item); d.update({k: side[k] for k in T.SIDECAR_KEYS}); d['sigma'] = side['sigma']
    return T.to_device(d, dev)


def perturb(model, scale, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g).to(p.device))


def rel_max(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def rel_l2(a, b):
    return float((a - b).double().norm() / b.double().norm().clamp(min=1e-300))


# ====================================================================================================================== identity
def part_identity(dev):
    res = {}
    N, K, L, M = 300, 512, 4, 300 * 64 * 2
    basis = C.Basis(3, 3, 3, 3)
    G = synth_geometry(N, K, basis, seed=13201)
    B = bundle_from_synth(G, dev)
    item, side = synth_item(N, L, M, basis, G['mass'], seed=13202)
    batch = batch_from(item, side, dev)
    gfloor = T.RECIPES['VDEN']['gfloor']
    torch.manual_seed(10202)
    nat = M86.ECRO()
    perturb(nat, 0.05, 1)
    nat.mat_states = B.rows.cpu()
    nat = nat.to(dev)
    ms = C.ECROH2(C.SCALAR, native=nat).to(dev)
    gs = B.gs
    params = list(nat.parameters())

    # ---------------- native reference (train114c arithmetic)
    f0 = nat.factors(gs)
    a0 = nat.apply(f0, gs, batch['s'], use_global=False); b0 = nat.apply(f0, gs, batch['s'], use_single=False)
    ln, den0 = T.own_losses(a0, b0, batch['f2'], batch['fh'], gfloor)
    gn = torch.autograd.grad(sum(ln), params)
    # ---------------- scalar arm (same parameter objects)
    fw = T.forward(ms, 'scalar', B, batch, gfloor, ckpt=True)
    lo = fw['losses']
    res['scalar_n_terms'] = len(lo)
    res['scalar_own_vs_native_max_rel'] = max(abs(float(x.detach()) - float(y.detach())) / abs(float(y.detach())) for x, y in zip(lo[:3], ln))
    res['scalar_tables_vs_native_max_rel'] = max(rel_max(fw['a'], a0), rel_max(fw['b'], b0))
    # constant: independent float64 computation from the data only
    t = (batch['f2'] + batch['fh']).double()
    den = t.mean(2, keepdim=True) + gfloor * t.mean(dim=(1, 2, 3), keepdim=True)
    num, cnt = 0.0, 0
    for l in range(L):
        o = batch['ok'][l]
        p_, b_ = batch['pid'][l][o].long(), batch['bn'][l][o].long()
        Tt = batch['val'][l][o].double() - batch['f2'][l, p_, b_].double()
        num += float(((Tt / den[l, p_, 0]) ** 2).sum()); cnt += 3 * int(o.sum())
    const = num / cnt
    res['scalar_Ldev'] = float(lo[3].detach()); res['scalar_Ldev_data_constant_f64'] = const
    res['scalar_Ldev_vs_constant_rel'] = abs(res['scalar_Ldev'] - const) / const
    # D bitwise zero and zero gradient
    out = T.apply_functional(fw['f'], gs, B.rel, batch['s'].unsqueeze(2), torch.ones(N, 1, device=dev), C.SCALAR)
    nz = 0
    for l in range(L):
        o = batch['ok'][l]
        D = T.deviation_light(fw['f'], out['y_single'][l], None, torch.ones(N, 1, device=dev), C.SCALAR, batch['pid'][l][o],
                              batch['bn'][l][o], batch['u'][l][o], batch['v'][l][o], batch['tz'][l][o], batch['tp'][l][o], ckpt=False)
        nz += int(torch.count_nonzero(D))
    res['scalar_D_nonzero_count'] = nz
    gd = torch.autograd.grad(lo[3], params, retain_graph=True, allow_unused=True)
    res['scalar_dLdev_dtheta_max_abs'] = max((float(g.abs().max()) for g in gd if g is not None), default=0.0)
    res['scalar_dLdev_dtheta_none_count'] = sum(g is None for g in gd)
    gs_ = torch.autograd.grad(sum(lo), params)
    gcat = lambda gg: torch.cat([g.reshape(-1) for g in gg])
    res['scalar_grad_vs_native_rel_l2'] = rel_l2(gcat(gs_), gcat(gn))
    res['scalar_loss_minus_native_loss'] = sum(float(x.detach()) for x in lo) - sum(float(x.detach()) for x in ln)   # float64 sums
    res['scalar_loss_offset_vs_constant_rel'] = abs(res['scalar_loss_minus_native_loss'] - const) / const
    res['native_total_loss'] = sum(float(x.detach()) for x in ln)
    # the offset residual is the OWN-term rounding (core132 T1 parity, nondeterministic index_add order) on the total loss scale
    res['scalar_loss_offset_residual_over_native_loss'] = abs(res['scalar_loss_minus_native_loss'] - const) / res['native_total_loss']
    del fw, out, gd, gs_

    # ---------------- h2 arm
    mh = C.ECROH2(basis, native=nat).to(dev)
    perturb(mh.head_phi, 0.3, 2)
    fwh = T.forward(mh, 'h2', B, batch, gfloor, ckpt=True)
    f = fwh['f']
    res['h2_n_terms'] = len(fwh['losses'])
    with torch.no_grad():
        out = T.apply_functional(f, gs, B.rel, batch['sigma'], B.mass, basis, ckpt=False)
        ref = C.apply_h2(f, gs, B.rel, batch['sigma'], B.mass, basis)
        res['h2_apply_functional_vs_core_apply_h2_max_rel'] = max(rel_max(out[k], ref[k]) for k in ('e', 'y_single', 'y_tail'))
        Bs, Bt = C.bin_mean_tables(f, out['y_single'], out['y_tail'], B.mass)
        ybar = torch.einsum('ns,lnscr->lncr', B.mass, out['y_single'])
        err, scl = 0.0, 0.0
        for l in range(L):
            o = batch['ok'][l]
            p_, b_ = batch['pid'][l][o].long(), batch['bn'][l][o].long()
            u_, v_, tz_, tp_ = (batch[k][l][o].float() for k in ('u', 'v', 'tz', 'tp'))
            D = T.deviation_light(f, out['y_single'][l], ybar[l], B.mass, basis, batch['pid'][l][o], batch['bn'][l][o],
                                  batch['u'][l][o], batch['v'][l][o], batch['tz'][l][o], batch['tp'][l][o], ckpt=False)
            Ls_, _ = C.evaluate(f, out['y_single'][l:l + 1], out['y_tail'][l:l + 1], p_, b_, basis.spatial(u_, v_), basis.angular(tz_, tp_))
            Dref = Ls_[0] - Bs[l, p_, b_]
            err = max(err, float((D - Dref).abs().max())); scl = max(scl, float(Ls_.abs().max()))
        res['h2_D_vs_core_evaluate_minus_Bs_max_abs_over_max_L'] = err / scl
        # exact quadrature: midpoint grid aligned with the tent kinks (bilinear pieces) in u, v, tz, tp
        q = 8
        gq = (torch.arange(q, device=dev, dtype=torch.float32) + 0.5) / q
        U, V, TZ, TP = torch.meshgrid(gq, gq, gq, gq, indexing='ij')
        U, V, TZ, TP = (x.reshape(-1) for x in (U, V, TZ, TP))
        g2 = torch.Generator().manual_seed(7)
        cells = torch.randint(0, N * C.NB, (64,), generator=g2)
        worst = 0.0
        for c in cells.tolist():
            p_ = torch.full_like(U, c // C.NB, dtype=torch.long); b_ = torch.full_like(p_, c % C.NB)
            D = T.deviation_chunk(f['a'], f['phi'], out['y_single'][0], ybar[0], B.mass, basis, p_, b_, U, V, TZ, TP)
            worst = max(worst, float(D.double().mean(0).abs().max() / Bs[0, c // C.NB, c % C.NB].abs().max().clamp(min=1e-30)))
        res['h2_bin_mean_of_D_exact_quadrature_max_rel'] = worst
        # active-node rule (core132.Chart.active / hats, M_MIN): random inactive nodes; masses m~ = exact grid means of h~ on the
        # uniform chart (so the grid mean of h~ - m~ is 0 by construction); D must equal core132.evaluate with h~ minus Bs(m~)
        g3 = torch.Generator().manual_seed(11)
        act = torch.rand(N, basis.S, generator=g3) > 0.35
        act[torch.arange(N), torch.randint(0, basis.S, (N,), generator=g3)] = True
        act[: N // 4] = True
        act = act.to(dev)
        q2 = (torch.arange(16, device=dev, dtype=torch.float32) + 0.5) / 16
        UU, VV = (x.reshape(-1) for x in torch.meshgrid(q2, q2, indexing='ij'))
        hraw = basis.spatial(UU, VV)                                                     # [G, S]
        mt = torch.stack([C.Chart._renorm(hraw, act[p].to(hraw.dtype).expand_as(hraw)).mean(0) for p in range(N)])
        res['active_inactive_node_frac'] = float((~act).float().mean())
        out2 = T.apply_functional(f, gs, B.rel, batch['sigma'], mt, basis, ckpt=False)
        Bs2, _ = C.bin_mean_tables(f, out2['y_single'], out2['y_tail'], mt)
        yb2 = torch.einsum('ns,lnscr->lncr', mt, out2['y_single'])
        err2, scl2 = 0.0, 0.0
        for l in range(L):
            o = batch['ok'][l]
            p_, b_ = batch['pid'][l][o].long(), batch['bn'][l][o].long()
            u_, v_, tz_, tp_ = (batch[k][l][o].float() for k in ('u', 'v', 'tz', 'tp'))
            D = T.deviation_light(f, out2['y_single'][l], yb2[l], mt, basis, batch['pid'][l][o], batch['bn'][l][o], batch['u'][l][o],
                                  batch['v'][l][o], batch['tz'][l][o], batch['tp'][l][o], ckpt=False, active=act)
            hsp = C.Chart._renorm(basis.spatial(u_, v_), act[p_].to(torch.float32))
            Ls_, _ = C.evaluate(f, out2['y_single'][l:l + 1], out2['y_tail'][l:l + 1], p_, b_, hsp, basis.angular(tz_, tp_))
            err2 = max(err2, float((D - (Ls_[0] - Bs2[l, p_, b_])).abs().max())); scl2 = max(scl2, float(Ls_.abs().max()))
        res['active_D_vs_core_evaluate_minus_Bs_max_abs_over_max_L'] = err2 / scl2
        U4, V4, T4, P4 = (x.reshape(-1) for x in torch.meshgrid(q2, q2, gq, gq, indexing='ij'))
        worst2 = 0.0
        for c in cells.tolist()[:16]:
            p_ = torch.full_like(U4, c // C.NB, dtype=torch.long); b_ = torch.full_like(p_, c % C.NB)
            D = T.deviation_chunk(f['a'], f['phi'], out2['y_single'][0], yb2[0], mt, basis, p_, b_, U4, V4, T4, P4, active=act)
            worst2 = max(worst2, float(D.double().mean(0).abs().max() / Bs2[0, c // C.NB, c % C.NB].abs().max().clamp(min=1e-30)))
        res['active_bin_mean_of_D_grid_max_rel'] = worst2
        # S = 1 with an active mask [N, 1] (all True): h~ = 1 / 1 = 1 exactly, D still bitwise 0
        one = torch.ones(N, 1, device=dev)
        outS = T.apply_functional(f0, gs, B.rel, batch['s'].unsqueeze(2), one, C.SCALAR, ckpt=False)
        o = batch['ok'][0]
        DS = T.deviation_light(f0, outS['y_single'][0], None, one, C.SCALAR, batch['pid'][0][o], batch['bn'][0][o], batch['u'][0][o],
                               batch['v'][0][o], batch['tz'][0][o], batch['tp'][0][o], ckpt=False,
                               active=torch.ones(N, 1, dtype=torch.bool, device=dev))
        res['scalar_D_nonzero_count_with_active_mask'] = int(torch.count_nonzero(DS))
    # dL_dev / dphi non-zero (the head receives the within-bin signal)
    gphi = torch.autograd.grad(fwh['losses'][3], list(mh.head_phi.parameters()), retain_graph=True)
    res['h2_dLdev_dhead_phi_norm'] = float(torch.sqrt(sum((g.double() ** 2).sum() for g in gphi)))
    del fwh, gphi
    # whole h2 objective with activation checkpointing (generator, flight blocks, deviation chunks) vs without: loss and gradient
    hp = list(mh.parameters())
    fa = T.forward(mh, 'h2', B, batch, gfloor, ckpt=True); ga_ = torch.autograd.grad(sum(fa['losses']), hp)
    fb = T.forward(mh, 'h2', B, batch, gfloor, ckpt=False); gb_ = torch.autograd.grad(sum(fb['losses']), hp)
    res['h2_ckpt_vs_plain_loss_max_rel'] = max(abs(float(x.detach()) - float(y_.detach())) / abs(float(y_.detach()))
                                              for x, y_ in zip(fa['losses'], fb['losses']))
    res['h2_ckpt_vs_plain_grad_rel_l2'] = rel_l2(torch.cat([g.reshape(-1) for g in ga_]), torch.cat([g.reshape(-1) for g in gb_]))
    del fa, fb, ga_, gb_
    # flight_blocks (checkpointed) vs core132.flight in value and gradient
    f = mh.factors(gs)
    u = C.node_activations(f, batch['sigma'])
    leaves = [f['a'], f['phi'], u]
    e1 = T.flight_blocks(f, B.rel, u, basis, ckpt=True)
    w = torch.rand(e1.shape, generator=torch.Generator().manual_seed(3)).to(dev)
    g1 = torch.autograd.grad((e1 * w).sum(), leaves, retain_graph=True)
    e2 = C.flight(f, B.rel, u, basis)
    g2_ = torch.autograd.grad((e2 * w).sum(), leaves)
    res['flight_blocks_vs_core_flight_value_max_rel'] = rel_max(e1.detach(), e2.detach())
    res['flight_blocks_vs_core_flight_grad_rel_l2'] = max(rel_l2(x, y) for x, y in zip(g1, g2_))
    res['pass'] = bool(res['scalar_n_terms'] == 4 and res['scalar_D_nonzero_count'] == 0 and res['scalar_dLdev_dtheta_max_abs'] == 0.0
                       and res['scalar_Ldev_vs_constant_rel'] < 1e-5 and res['scalar_own_vs_native_max_rel'] < 1e-5
                       and res['scalar_tables_vs_native_max_rel'] < 1e-5 and res['scalar_grad_vs_native_rel_l2'] < 1e-4
                       and res['scalar_loss_offset_residual_over_native_loss'] < 1e-6
                       and res['h2_n_terms'] == 4 and res['h2_apply_functional_vs_core_apply_h2_max_rel'] < 1e-6
                       and res['h2_D_vs_core_evaluate_minus_Bs_max_abs_over_max_L'] < 1e-5
                       and res['h2_bin_mean_of_D_exact_quadrature_max_rel'] < 1e-5 and res['h2_dLdev_dhead_phi_norm'] > 0
                       and res['active_D_vs_core_evaluate_minus_Bs_max_abs_over_max_L'] < 1e-5
                       and res['active_bin_mean_of_D_grid_max_rel'] < 1e-5 and res['scalar_D_nonzero_count_with_active_mask'] == 0
                       and res['h2_ckpt_vs_plain_loss_max_rel'] < 1e-6 and res['h2_ckpt_vs_plain_grad_rel_l2'] < 1e-6
                       and res['flight_blocks_vs_core_flight_value_max_rel'] < 1e-6 and res['flight_blocks_vs_core_flight_grad_rel_l2'] < 1e-6)
    return res


# ====================================================================================================================== relation
def part_relation(dev):
    res = {}
    basis = C.Basis(3, 3, 3, 3)
    G = synth_geometry(64, 512, basis, seed=5)
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / 'rel_roundtrip.pt'
    gs = type('G', (), {k: G[k] for k in ('cen', 'nrm', 'tan', 'area', 'mat')})()
    gs.rw_ray = G['rw'].view(64, 512) * 1.0
    rel = C.Relation(G['N'], G['K'], G['kappa'], G['hit'], G['dbin'], G['rw'], G['domain'], G['hr'], G['hs'], G['ga'])
    act = torch.rand(64, basis.S, generator=torch.Generator().manual_seed(4)) > 0.3
    chart = type('Ch', (), {'mass': G['mass'].numpy(), 'active': act.numpy()})()
    dig = T.save_bundle(p, scene='syn', rel=rel, gs=gs, basis=basis, rows=G['rows'], revision={'g': 1}, chart=chart)
    Bd = T.load_relation(p, 'cpu')
    eq = {'hit': torch.equal(Bd.rel.hit, G['hit']), 'dbin': torch.equal(Bd.rel.dbin, G['dbin']), 'rw': torch.equal(Bd.rel.rw, G['rw']),
          'domain': torch.equal(Bd.rel.domain, G['domain']), 'hr': torch.equal(Bd.rel.hr, G['hr']), 'hs': torch.equal(Bd.rel.hs, G['hs']),
          'ga': torch.equal(Bd.rel.ga, G['ga']), 'mass': torch.equal(Bd.mass, G['mass'].float()), 'rows': torch.equal(Bd.rows, G['rows']),
          'cen': torch.equal(Bd.gs.cen, G['cen']), 'mat': torch.equal(Bd.gs.mat, G['mat']), 'rw_ray': torch.equal(Bd.gs.rw_ray, gs.rw_ray),
          'basis': Bd.basis == (3, 3, 3, 3), 'digest': Bd.digest == dig, 'active': torch.equal(Bd.active, act)}
    res['roundtrip_equal'] = eq
    d = torch.load(p, weights_only=True)
    d['hr'][0, 0] += 1.0
    torch.save(d, TMP / 'rel_tampered.pt')
    try:
        T.load_relation(TMP / 'rel_tampered.pt')
        res['tamper_detected'] = False
    except AssertionError:
        res['tamper_detected'] = True
    res['file_mib'] = p.stat().st_size / 2 ** 20
    res['pass'] = bool(all(eq.values()) and res['tamper_detected'])
    return res


# ====================================================================================================================== resume
def _rows(path):
    out = []
    for ln in Path(path).read_text(encoding='utf-8').splitlines():
        r = json.loads(ln); r.pop('t', None); r.pop('mem_peak_mib', None); out.append(r)
    return out


def _strip_val(vh):
    def s(x):
        if isinstance(x, dict):
            return {k: s(v) for k, v in x.items() if k != 'seconds'}
        if isinstance(x, list):
            return [s(v) for v in x]
        return x
    return s(vh)


def _opt_sha(opt_sd):
    flat = {}
    for k, st in opt_sd['state'].items():
        for kk, v in st.items():
            if torch.is_tensor(v):
                flat[f'{k}.{kk}'] = v
    return C.sha256_state_dict(flat)


def part_resume(dev):
    res = {}
    basis = C.Basis(3, 3, 3, 3)
    N, K, L, M = 300, 512, 4, 300 * 64
    root = TMP / 'resume_data'
    if root.exists():
        shutil.rmtree(root)
    G = synth_geometry(N, K, basis, seed=21)
    relp = root / 'relation132_syn.pt'
    write_dataset(root, G, L, M, n_train=5, n_val=2, seed=400, rel_path=relp)
    steps, ck, stop = 16, 4, 8         # Adam / rng state compared at checkpoint 12, written after the resume at 8
    base = dict(data=str(root), relation=str(relp), steps=steps, horizon=24000, ckpt_every=ck, val_every=6, deterministic=True,
                dev=str(dev), seed=10202)
    for arm in ('h2', 'scalar', 'native'):
        r = {}
        oa, ob, oc = (TMP / f'resume_{arm}_{x}' for x in 'abc')
        for o in (oa, ob, oc):
            if o.exists():
                shutil.rmtree(o)
        ra = T.train(dict(base, out=str(oa), arm=arm))
        rc = T.train(dict(base, out=str(oc), arm=arm))                        # determinism control: second continuous run
        stop_ret = T.train(dict(base, out=str(ob), arm=arm, stop_at=stop))
        r['stop_returned'] = stop_ret
        rows_before = len(_rows(ob / 'steps.jsonl'))
        with open(ob / 'steps.jsonl', 'a', encoding='utf-8', newline='\n') as fh:   # a stale complete row and a torn row
            fh.write(json.dumps({'step': stop + 1, 'stale': True}) + '\n'); fh.write('{"step": 10, "tor')
        rb = T.train(dict(base, out=str(ob), arm=arm))
        r['rows_at_stop'] = rows_before
        r['resumed_from'] = rb['resumed']['step'] if rb['resumed'] else None
        r['param_sha_equal'] = ra['param_sha256'] == rb['param_sha256']
        r['determinism_control_equal'] = ra['param_sha256'] == rc['param_sha256']
        r['adam_equal'] = None
        r['steps_jsonl_equal'] = _rows(oa / 'steps.jsonl') == _rows(ob / 'steps.jsonl')
        r['n_rows'] = len(_rows(ob / 'steps.jsonl'))
        r['val_history_equal'] = _strip_val(ra['val_history']) == _strip_val(rb['val_history'])
        r['final_validation_equal'] = _strip_val(ra['validation']) == _strip_val(rb['validation'])
        r['log500_equal'] = [x['losses'] for x in ra['log500']] == [x['losses'] for x in rb['log500']]
        r['init_sha_native_form'] = ra['native_init_sha256_train114c_form']
        r['status'] = [ra['status'], rb['status']]
        r['final_whole_rel_l1'] = ra['validation']['rel_l1']['whole']
        r['dev_explained_w_final'] = ra['validation'].get('dev', {}).get('explained_w')
        r['sidecar_check'] = ra['sidecar_check']
        r['param_sha256'] = ra['param_sha256']
        # Adam state at the last checkpoint: continuous vs resumed (ckpt written after resuming at stop)
        ca = torch.load(oa / f'ckpt_{steps - ck:05d}.pt', map_location='cpu', weights_only=False)
        cb = torch.load(ob / f'ckpt_{steps - ck:05d}.pt', map_location='cpu', weights_only=False)
        r['adam_equal'] = _opt_sha(ca['opt']) == _opt_sha(cb['opt'])
        r['ckpt_rng_order_equal'] = ca['rng'] == cb['rng'] and ca['order'] == cb['order']
        r['pass'] = bool(stop_ret == 'TEST_STOP' and r['resumed_from'] == stop and r['param_sha_equal'] and r['determinism_control_equal']
                         and r['adam_equal'] and r['steps_jsonl_equal'] and r['val_history_equal'] and r['final_validation_equal']
                         and r['log500_equal'] and r['n_rows'] == steps and r['ckpt_rng_order_equal'])
        res[arm] = r
    res['matched_init_native_part_equal_across_arms'] = len({res[a]['init_sha_native_form'] for a in ('h2', 'scalar', 'native')}) == 1
    torch.use_deterministic_algorithms(False)
    # evaluation helpers: evaluate_checkpoint (model.pt + model_meta.json) reproduces the run's final validation; the native arm
    # reading the scalar checkpoint's native part; paired comparison h2 vs scalar control (CLI 'compare' uses compare_arms)
    ev = {}
    for arm in ('h2', 'scalar'):
        e = T.evaluate_checkpoint(TMP / f'resume_{arm}_a' / 'model.pt', root, 'val', relp, out=TMP / f'eval_{arm}.json', dev=str(dev))
        tr = json.loads((TMP / f'resume_{arm}_a' / 'training.json').read_text(encoding='utf-8'))['validation']
        ev[arm] = {'whole_rel_l1': e['rel_l1']['whole'], 'equals_training_final': abs(e['rel_l1']['whole'] - tr['rel_l1']['whole']) <= 1e-6 * abs(tr['rel_l1']['whole']),
                   'dev_explained_w': e.get('dev', {}).get('explained_w'), 'zero_baseline_own_mean': e['zero_baseline']['own_mean'],
                   'flags': e['flags']}
    en = T.evaluate_checkpoint(TMP / 'resume_scalar_a' / 'model.pt', root, 'val', relp, arm='native', dev=str(dev))
    ev['native_reads_scalar_ckpt'] = {'whole_rel_l1': en['rel_l1']['whole'], 'flags': en['flags'],
                                      'abs_diff_vs_scalar': abs(en['rel_l1']['whole'] - ev['scalar']['whole_rel_l1'])}
    cmpr = T.compare_arms(json.loads((TMP / 'eval_h2.json').read_text(encoding='utf-8')),
                          json.loads((TMP / 'eval_scalar.json').read_text(encoding='utf-8')))
    ev['compare_h2_minus_scalar'] = {k: cmpr[k] for k in ('items', 'whole_rel_l1_diff', 'dev_explained_w_diff')}
    res['eval_helpers'] = ev
    res['pass'] = bool(all(res[a]['pass'] for a in ('h2', 'scalar', 'native')) and res['matched_init_native_part_equal_across_arms']
                       and ev['h2']['equals_training_final'] and ev['scalar']['equals_training_final']
                       and ev['native_reads_scalar_ckpt']['abs_diff_vs_scalar'] < 1e-5 and cmpr['items'] == 2)
    for arm in ('h2', 'scalar', 'native'):
        for x in 'abc':
            shutil.rmtree(TMP / f'resume_{arm}_{x}', ignore_errors=True)
    return res


# ====================================================================================================================== real data
def part_real(dev):
    res = {}
    if not (HIST_DATA / 'geometry.npz').exists() or not (HIST_RUN / 'model.pt').exists():
        return {'skipped': 'historical LR3 data / checkpoint not present', 'pass': True}
    hist = json.loads((HIST_RUN / 'training.json').read_text(encoding='utf-8'))
    torch.manual_seed(10202); np.random.seed(10202)
    B = T._bundle_from_dict(T.native_relation_dict(HIST_DATA), dev)
    for arm in ('native', 'scalar', 'h2'):
        torch.manual_seed(10202); np.random.seed(10202)
        m = T.build_model(arm)
        T.set_rows(m, B.rows)
        res[f'init_sha_{arm}_native_part'] = T.sha_state_114c(T.native_of(m).state_dict())
    res['historical_init_sha256'] = hist['init_sha256']
    res['init_sha_matches_historical_server'] = all(res[f'init_sha_{a}_native_part'] == hist['init_sha256'] for a in ('native', 'scalar', 'h2'))
    # train114c construction in this process (M.ECRO().to(DEV); model.mat_states = rows; sha_state) vs train132.build_model
    torch.manual_seed(10202); np.random.seed(10202)
    m114 = M86.ECRO().to(dev); m114.mat_states = B.rows
    res['init_sha_train114c_construction_this_process'] = T.sha_state_114c(m114.state_dict())
    res['init_sha_matches_train114c_construction'] = all(res[f'init_sha_{a}_native_part'] == res['init_sha_train114c_construction_this_process']
                                                         for a in ('native', 'scalar', 'h2'))
    # CPU-kernel dependence of the initialisation (torch.randn vectorised normal path): re-draw under ATEN_CPU_CAPABILITY=default
    code = ("import sys, torch; sys.path.insert(0, r'%s'); import train132 as T; torch.manual_seed(10202); m = T.build_model('native'); "
            "print(torch.backends.cpu.get_cpu_capability()); torch.save(m.state_dict(), r'%s')") % (HERE, TMP / 'init_default_cap.pt')
    env = dict(os.environ, ATEN_CPU_CAPABILITY='default', PYTHONDONTWRITEBYTECODE='1')
    pr = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=300)
    if pr.returncode == 0:
        sd_def = torch.load(TMP / 'init_default_cap.pt', weights_only=True)
        torch.manual_seed(10202)
        sd_here = T.build_model('native').state_dict()
        res['init_cpu_capability_here'] = torch.backends.cpu.get_cpu_capability()
        res['init_tensors_differing_under_default_cpu_capability'] = {k: float((sd_def[k] - sd_here[k]).abs().max())
                                                                      for k in sd_here if not torch.equal(sd_def[k], sd_here[k])}
    else:
        res['init_cpu_capability_probe_error'] = pr.stderr[-2000:]
    # step-1 record of the historical run (computed from the initial parameters): losses, pre-clip gradient norm, head statistics
    row = json.loads((HIST_RUN / 'steps.jsonl').read_text(encoding='utf-8').splitlines()[0])
    files = sorted((HIST_DATA / 'train').glob('g*.npz'))
    rng = np.random.default_rng(10202); order = rng.permutation(len(files)).tolist(); ii = order.pop()
    batch = T.to_device(T.Item(files[ii], 'F').load(False, False), dev)
    step1 = {'item_index': ii, 'historical_item_index': row['item']}
    for arm in ('native', 'scalar'):
        torch.manual_seed(10202); np.random.seed(10202)
        m = T.build_model(arm).to(dev); T.set_rows(m, B.rows)
        fw = T.forward(m, arm, B, batch, T.RECIPES['VDEN']['gfloor'])
        ls = fw['losses'][:3]
        sum(ls).backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(m.parameters()), 10.0))
        hs = {k: [float(fw['f'][k].detach().mean()), float(fw['f'][k].detach().max())] for k in T.HEADS}
        step1[arm] = {'losses_max_rel': max(abs(float(x.detach()) - y) / abs(y) for x, y in zip(ls, row['losses'])),
                      'gnorm_pre_rel': abs(gn - row['gnorm_pre']) / row['gnorm_pre'],
                      'head_mean_max_max_rel': max(abs(hs[k][i] - row[k][i]) / abs(row[k][i]) for k in T.HEADS for i in (0, 1))}
        del fw, m
    res['step1_vs_historical'] = step1
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ev = {}
    for arm in ('native', 'scalar'):
        e = T.evaluate_checkpoint(HIST_RUN / 'model.pt', HIST_DATA, 'val', None, arm, 'F', T.RECIPES['VDEN']['gfloor'], dev=str(dev))
        ev[arm] = {'rel_l1': e['rel_l1'], 'flags': e['flags'], 'n_items': e['n_items']}
    res['eval'] = ev
    res['historical_validation'] = hist['validation']
    res['native_whole_vs_historical_abs'] = abs(ev['native']['rel_l1']['whole'] - hist['validation']['whole_rel_l1'])
    res['scalar_vs_native_whole_abs'] = abs(ev['scalar']['rel_l1']['whole'] - ev['native']['rel_l1']['whole'])
    res['eval_seconds'] = time.perf_counter() - t0
    res['peak_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == 'cuda' else None
    s1 = res['step1_vs_historical']
    res['pass'] = bool(res['init_sha_matches_train114c_construction'] and step1['item_index'] == step1['historical_item_index']
                       and all(s1[a]['losses_max_rel'] < 1e-5 and s1[a]['gnorm_pre_rel'] < 1e-4 and s1[a]['head_mean_max_max_rel'] < 1e-5
                               for a in ('native', 'scalar'))
                       and res['native_whole_vs_historical_abs'] < 1e-4 and res['scalar_vs_native_whole_abs'] < 1e-5)
    res['note'] = ('The historical init_sha256 (torch 2.3.1, LabServer CPU) is not reproduced bit for bit: the only CPU-kernel dependent '
                   'tensor is bin_emb (torch.randn vectorised normal path, ULP level; see init_tensors_differing_under_default_cpu_capability). '
                   'The step-1 record (computed from the initial parameters) is reproduced instead.')
    return res


# ====================================================================================================================== memory / time
def _dev_bench(dev, N, basis, reps=3):
    """Deviation-term cost alone (forward + backward under checkpointing) vs samples per (patch, bin) per light."""
    out = []
    mass = uniform_mass(basis, N).to(dev, torch.float32)
    torch.manual_seed(0)
    a = torch.rand(N, C.NB, 3, 16, device=dev, requires_grad=True)
    phi = torch.rand(N, C.NB, 16, basis.A, device=dev, requires_grad=True)
    y = torch.rand(4, N, basis.S, 3, 16, device=dev, requires_grad=True)
    f = {'a': a, 'phi': phi}
    t2 = torch.rand(4, N, C.NB, 3, device=dev); den = torch.rand(4, N, 1, 3, device=dev) + 0.5
    for per in (1, 4, 16):
        M = N * C.NB * per
        g = torch.Generator(device=dev).manual_seed(per)
        batch = {'pid': torch.randint(0, N, (4, M), generator=g, device=dev, dtype=torch.int32),
                 'bn': torch.randint(0, C.NB, (4, M), generator=g, device=dev).to(torch.uint8),
                 'val': torch.rand(4, M, 3, generator=g, device=dev), 'ok': torch.ones(4, M, dtype=torch.bool, device=dev)}
        for k in ('u', 'v', 'tz', 'tp'):
            batch[k] = torch.rand(4, M, generator=g, device=dev).half()
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ld, _, _ = T.deviation_loss(f, y, mass, basis, batch, t2, den, ckpt=True)
            ld.backward()
            torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
            a.grad = phi.grad = y.grad = None
        out.append({'samples_per_cell': per, 'samples_per_light': M, 'seconds_fwd_bwd': min(ts)})
        del batch
    return out


def part_memory(dev, full=True):
    res = {}
    if dev.type != 'cuda':
        return {'skipped': 'no CUDA', 'pass': True}
    N = 8051 if full else 2000
    cap_gb = 12.0 if full else 4.0
    K, L, basis = 512, 4, C.Basis(3, 3, 3, 3)
    per_cell = 4
    M = N * C.NB * per_cell
    res.update(N=N, K=K, lights=L, S=basis.S, A=basis.A, samples_per_light=M, samples_per_cell=per_cell, cap_gb=cap_gb,
               gpu_before=gpu_snapshot())
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    tot = torch.cuda.get_device_properties(di).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 2 ** 30 / tot), di)
    root = TMP / f'mem_data_{N}'
    t0 = time.perf_counter()
    if root.exists():
        shutil.rmtree(root)
    G = synth_geometry(N, K, basis, seed=31)
    relp = root / 'relation132_syn.pt'
    write_dataset(root, G, L, M, n_train=2, n_val=1, seed=700, rel_path=relp)
    res['dataset_write_s'] = time.perf_counter() - t0
    res['item_file_mib'] = (root / 'train' / 'g000.npz').stat().st_size / 2 ** 20
    res['sidecar_file_mib'] = (root / 'train' / f'g000{T.SIDE}').stat().st_size / 2 ** 20
    res['relation_file_mib'] = relp.stat().st_size / 2 ** 20
    it = T.Item(root / 'train' / 'g000.npz', 'F')
    tl = time.perf_counter(); d = it.load(True, True); res['item_load_s'] = time.perf_counter() - tl
    tl = time.perf_counter(); bt = T.to_device(d, dev); torch.cuda.synchronize(); res['to_device_s'] = time.perf_counter() - tl
    del d, bt
    runs = {}
    plan = (('h2', 40, 20), ('scalar', 40, 20)) if full else (('h2', 12, 6), ('scalar', 12, 6))
    for arm, steps, mid in plan:
        o = TMP / f'mem_run_{arm}_{N}'
        if o.exists():
            shutil.rmtree(o)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        tr = time.perf_counter()
        r = T.train(dict(data=str(root), relation=str(relp), out=str(o), arm=arm, steps=steps, horizon=24000, val_every=steps,
                         ckpt_every=mid, log_dense=0, log_every=mid // 2, dev=str(dev), manifest=False))
        rows = _rows_t(o / 'steps.jsonl')
        tmid = [x for x in rows if x['step'] == mid][0]['t']; tend = [x for x in rows if x['step'] == steps][0]['t']
        v = r['val_history'][-1]
        step_s = (tend - tmid) / (steps - mid)
        val_item_s = (v['seconds'] - tend) / max(r['val'], 1)          # validation right after the last step (1 item)
        runs[arm] = {'steps': steps, 'step_s': step_s, 'val_item_s_upper': val_item_s, 'peak_mib': r['peak_mib'],
                     'reserved_peak_mib': torch.cuda.max_memory_reserved() / 2 ** 20, 'wall_s': time.perf_counter() - tr,
                     'status': r['status'], 'final_whole_rel_l1': r['validation']['rel_l1']['whole'],
                     'sidecar_check': r['sidecar_check']}
        # projection to the 24,000-step schedule: 24,000 steps + 24 validations of 16 items (LR3 val split) + 11 checkpoints;
        # logging overhead (dense first 1,000 steps) is included through the measured logged rows at mid / end
        runs[arm]['projection_24000_h'] = (24000 * step_s + 24 * 16 * val_item_s) / 3600
    res['runs'] = runs
    torch.cuda.empty_cache()
    res['deviation_term_cost'] = _dev_bench(dev, N, basis)
    dv = res['deviation_term_cost']
    slope = (dv[-1]['seconds_fwd_bwd'] - dv[0]['seconds_fwd_bwd']) / (dv[-1]['samples_per_cell'] - dv[0]['samples_per_cell'])
    res['deviation_seconds_per_sample_per_cell'] = slope
    h2 = runs['h2']
    base_wo_dev = h2['step_s'] - (dv[1]['seconds_fwd_bwd'] if per_cell == 4 else 0.0)
    res['projection_h2_24000_h_by_samples_per_cell'] = {
        str(k): (24000 * (base_wo_dev + dv[0]['seconds_fwd_bwd'] + slope * (k - 1)) + 24 * 16 * h2['val_item_s_upper']) / 3600
        for k in (1, 4, 16, 64)}
    res['gpu_after'] = gpu_snapshot()
    res['total_wall_s'] = time.perf_counter() - t0
    res['pass'] = bool(all(runs[a]['status'] == 'completed' and runs[a]['reserved_peak_mib'] <= cap_gb * 1024 for a in runs))
    torch.cuda.set_per_process_memory_fraction(1.0, di)
    shutil.rmtree(root, ignore_errors=True)
    for a in runs:
        shutil.rmtree(TMP / f'mem_run_{a}_{N}', ignore_errors=True)
    return res


def _rows_t(path):
    return [json.loads(ln) for ln in Path(path).read_text(encoding='utf-8').splitlines()]


# ====================================================================================================================== per-item bundles
def _with_meta(root, rel_rel, digest):
    """Add a d01_132.make_item style meta json (relation path relative to the dataset root, digest) to every item of a dataset."""
    for f in sorted(Path(root).glob('*/g*.npz')):
        if f.name.endswith(T.SIDE):
            continue
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        d['meta'] = np.array(json.dumps({'relation': {'path': rel_rel, 'digest': digest}, 'kstar': int(d['K_star'])}))
        np.savez(f, **d)


def gen_d01_peritem():
    """Write the D01 per-item test items once (legacy stack subprocess; d01_132.make_item skips existing items)."""
    want = [D01_PI / sp / f'g{i:04d}.npz' for sp, i, _, _ in D01_PI_SPEC]
    if all(w.exists() for w in want):
        return {'generated': False, 'log': None}
    code = ("import sys, json; sys.path.insert(0, r'%s'); import d01_132 as D\n"
            "for sp, i, spp, hv in %r:\n"
            "    cfg = D.sample_config(sp, i)\n"
            "    info = D.make_item(cfg, r'%s', sp, i, spp, halves=hv, side_spp=%d)\n"
            "    print('GEN', sp, i, cfg['name'], None if info is None else round(info['seconds'], 2), flush=True)\n"
            "import os; sys.stdout.flush(); os._exit(0)\n") % (HERE, D01_PI_SPEC, D01_PI, D01_PI_SIDE_SPP)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', D01_LOOP_RECORD='0')
    t0 = time.perf_counter()
    pr = subprocess.run([str(LEGACY_PY), '-c', code], env=env, capture_output=True, text=True, timeout=900, cwd=str(REPO))
    log = {'returncode': pr.returncode, 'stdout': pr.stdout[-3000:], 'stderr': pr.stderr[-3000:], 'seconds': time.perf_counter() - t0}
    assert pr.returncode == 0 and all(w.exists() for w in want), f'D01 item generation failed: {log}'
    return {'generated': True, 'log': log}


def _meta_ref(item_path):
    """Independent reading of the item's relation record (not train132.Item.relation_ref)."""
    with np.load(item_path) as z:
        r = json.loads(str(z['meta']))['relation']
    return Path(item_path).parent.parent / r['path'].replace('\\', '/'), r['digest']


def _bundle_tensors(B):
    out = {k: getattr(B.rel, k) for k in ('hit', 'dbin', 'rw', 'domain', 'hr', 'hs', 'ga')}
    out.update({'g_' + k: getattr(B.gs, k) for k in ('cen', 'nrm', 'tan', 'area', 'mat', 'hit', 'dbin', 'rw_ray') if hasattr(B.gs, k)})
    out.update(mass=B.mass, rows=B.rows, active=B.active)
    return out


def _same_bundle(A, B):
    ta, tb = _bundle_tensors(A), _bundle_tensors(B)
    if set(ta) != set(tb):
        return False
    return all((ta[k] is None and tb[k] is None) or (ta[k] is not None and tb[k] is not None and ta[k].dtype == tb[k].dtype
                                                      and bool(torch.equal(ta[k], tb[k]))) for k in ta)


def _strip_rows(rows):
    return [{k: v for k, v in r.items() if k not in ('t', 'mem_peak_mib')} for r in rows]


def _strip_digest(v):
    """_strip_val and drop the per-item rows' relation_digest (per-item mode only) for comparisons with the single path."""
    v = _strip_val(v)
    for x in (v if isinstance(v, list) else [v]):
        for row in x['per_item']:
            row.pop('relation_digest', None)
    return v


def _pi_a(dev):
    """(a) all items record one bundle: per-item == single relation, bitwise."""
    res = {}
    basis = C.Basis(3, 3, 3, 3)
    N, K, L, M = 300, 512, 4, 300 * 64
    root = TMP / 'pi_a_data'
    if root.exists():
        shutil.rmtree(root)
    G = synth_geometry(N, K, basis, seed=23)
    relp = root / 'relations' / 'relation132_syn.pt'
    dig = write_dataset(root, G, L, M, n_train=4, n_val=2, seed=900, rel_path=relp)
    _with_meta(root, 'relations\\relation132_syn.pt', dig)          # Windows separator as written by d01_132.make_item
    base = dict(data=str(root), steps=8, horizon=24000, ckpt_every=4, val_every=4, deterministic=True, dev=str(dev), seed=10202)
    for arm in ('h2', 'scalar'):
        o1, o2 = TMP / f'pi_a_{arm}_single', TMP / f'pi_a_{arm}_peritem'
        for o in (o1, o2):
            shutil.rmtree(o, ignore_errors=True)
        r1 = T.train(dict(base, out=str(o1), arm=arm, relation=str(relp)))
        r2 = T.train(dict(base, out=str(o2), arm=arm, relation=T.PERITEM))
        r = {'param_sha_equal': r1['param_sha256'] == r2['param_sha256'],
             'steps_jsonl_equal': _strip_rows(_rows_t(o1 / 'steps.jsonl')) == _strip_rows(_rows_t(o2 / 'steps.jsonl')),
             'val_history_equal': _strip_val(r1['val_history']) == _strip_digest(r2['val_history']),
             'final_validation_equal': _strip_val(r1['validation']) == _strip_digest(r2['validation']),
             'peritem_rows_digest_equal_single': all(row.get('relation_digest') == r1['relation_digest']
                                                     for row in r2['validation']['per_item']),
             'n_rows': len(_rows_t(o2 / 'steps.jsonl')), 'single_relation_digest': r1['relation_digest'],
             'peritem_relation_id': r2['relation_digest'], 'peritem_n_bundles': r2['relation_bundles']['n_bundles'],
             'peritem_cache_stats': r2.get('relation_cache_stats'), 'param_sha256': r1['param_sha256'],
             'final_whole_rel_l1': r1['validation']['rel_l1']['whole']}
        r['pass'] = bool(r['param_sha_equal'] and r['steps_jsonl_equal'] and r['val_history_equal'] and r['final_validation_equal']
                         and r['n_rows'] == 8 and r['peritem_n_bundles'] == 1 and r['peritem_rows_digest_equal_single']
                         and r['peritem_relation_id'].startswith(T.PERITEM + ':'))
        res[arm] = r
        shutil.rmtree(o1, ignore_errors=True); shutil.rmtree(o2, ignore_errors=True)
    torch.use_deterministic_algorithms(False)
    shutil.rmtree(root, ignore_errors=True)
    res['pass'] = all(res[a]['pass'] for a in ('h2', 'scalar'))
    return res


def _direct_tables(model, Bd, batch):
    """core132 path, no train132 application code: factors, apply_h2 (core132.flight), bin_mean_tables."""
    basis = model.basis
    f = model.factors(Bd.gs)
    if basis.S == 1:
        sig, mass = batch['s'].unsqueeze(2), torch.ones(Bd.gs.N, 1, device=batch['s'].device)
    else:
        sig, mass = batch['sigma'], Bd.mass
    out = C.apply_h2(f, Bd.gs, Bd.rel, sig, mass, basis)
    return C.bin_mean_tables(f, out['y_single'], out['y_tail'], mass)


def _item_copy(src, dst, rel_path, digest, kstar=None):
    """Copy of a D01 item with its relation record replaced (rel_path None: the 'meta' member is dropped, i.e. no record)."""
    with np.load(src) as z:
        dd = {k: z[k] for k in z.files}
    if rel_path is None:
        dd.pop('meta')
    else:
        mt = json.loads(str(dd['meta'])); mt['relation'] = {'path': str(rel_path), 'digest': digest}
        if kstar is not None:
            dd['K_star'] = np.int32(kstar); mt['kstar'] = kstar
        dd['meta'] = np.array(json.dumps(mt))
    np.savez(dst, **dd)


def _tampered_bundle(src, dst, fn, recompute_digest=True):
    """Copy of a relation file with fn(d) applied; the stored digest is recomputed (file self-consistent) or kept (stale)."""
    d = torch.load(src, map_location='cpu', weights_only=True)
    fn(d)
    if recompute_digest:
        d['digest'] = T.relation_digest(d)
    torch.save(d, dst)
    return d['digest']


def _flip_hit(d):
    d['hit'] = d['hit'].clone(); d['hit'][0] = 0 if int(d['hit'][0]) != 0 else 1


def _bump(key, sub=None, eps=1e-6):
    def fn(d):
        t = (d[key][sub] if sub else d[key]).clone(); t.view(-1)[0] += eps * max(1.0, abs(float(t.view(-1)[0])))
        if sub:
            d[key][sub] = t
        else:
            d[key] = t
    return fn


def _pi_b(dev, items):
    """(b) real D01 placements: per-item forward == direct core132 with the item's bundle; swapping changes the result; refusals."""
    res = {}
    gfloor = T.RECIPES['VDEN']['gfloor']
    BS = T.BundleSet(items, dev, 8, 8)
    refs = [_meta_ref(it.path) for it in items]
    digs = [BS.digest_of(it) for it in items]
    res['items'] = [it.path.parent.name + '/' + it.path.name for it in items]
    res['configs'] = []
    for it in items:
        with np.load(it.path) as z:
            res['configs'].append(json.loads(str(z['cfg']))['name'])
    res['digests'] = digs
    res['digests_equal_item_records'] = digs == [r[1] for r in refs]
    res['digests_distinct'] = len(set(digs)) == len(digs)
    res['manifest'] = BS.manifest()
    Bd = [T.load_relation(r[0], dev) for r in refs]                     # independent loads
    b0 = Bd[0]
    res['invariants_equal_independent'] = all(
        torch.equal(b.mass, b0.mass) and torch.equal(b.rows, b0.rows) and torch.equal(b.active, b0.active) and b.basis == b0.basis
        and b.gs.N == b0.gs.N and all(torch.equal(getattr(b.gs, k), getattr(b0.gs, k)) for k in ('cen', 'nrm', 'tan', 'area', 'mat'))
        for b in Bd)
    res['rays_hit_differs_vs_item0'] = [int((b.rel.hit != b0.rel.hit).sum()) for b in Bd]
    res['rays_dbin_differs_vs_item0'] = [int((b.rel.dbin != b0.rel.dbin).sum()) for b in Bd]
    res['domain_rays'] = [int(b.rel.domain.sum()) for b in Bd]
    res['n_rays'] = int(b0.rel.hit.numel())
    res['N'] = b0.gs.N
    torch.manual_seed(10202)
    mh = C.ECROH2(C.Basis(3, 3, 3, 3)).to(dev)
    perturb(mh.head_phi, 0.3, 2)
    T.set_rows(mh, BS.rows)
    ms = C.ECROH2(C.SCALAR, native=mh.native).to(dev)
    batches = [T.to_device(it.load(True, True), dev) for it in items]
    per = {}
    with torch.no_grad():
        for arm, m in (('h2', mh), ('scalar', ms)):
            rr = {'vs_direct_max_rel': [], 'swap_rel_l1': [], 'peritem_bundle_is_items_own': []}
            for i, it in enumerate(items):
                Bi = BS.get(it)
                rr['peritem_bundle_is_items_own'].append(_same_bundle(Bi, Bd[i]))
                fw = T.forward(m, arm, Bi, batches[i], gfloor, ckpt=False)
                Bs, Bt = _direct_tables(m, Bd[i], batches[i])
                rr['vs_direct_max_rel'].append(max(rel_max(fw['a'], Bs), rel_max(fw['b'], Bt)))
                j = (i + 1) % len(items)
                fs = T.forward(m, arm, Bd[j], batches[i], gfloor, ckpt=False)
                p, q = fw['a'] + fw['b'], fs['a'] + fs['b']
                rr['swap_rel_l1'].append(float((p - q).abs().double().sum() / p.abs().double().sum()))
            rr['pass'] = bool(all(rr['peritem_bundle_is_items_own']) and max(rr['vs_direct_max_rel']) < 1e-5
                              and min(rr['swap_rel_l1']) > 1e-3)
            per[arm] = rr
    res['forward'] = per
    del batches
    # refusals (BundleSet construction, i.e. before any training step / get): every file referenced by a case is a copy of item 1's
    # bundle with one change; 'control_valid' (same structure, unchanged copy, absolute path records) must construct
    rdir = TMP / 'pi_refuse'
    shutil.rmtree(rdir, ignore_errors=True)
    (rdir / 'train').mkdir(parents=True)
    src1 = refs[1][0]
    dmass = _tampered_bundle(src1, rdir / 'tampered_mass.pt', _bump('mass'))
    dstale = _tampered_bundle(src1, rdir / 'tampered_hit_stale_digest.pt', _flip_hit, recompute_digest=False)
    dcen = _tampered_bundle(src1, rdir / 'tampered_geo_cen.pt', _bump('geo', 'cen'))
    dact = _tampered_bundle(src1, rdir / 'active_none.pt', lambda d: d.__setitem__('active', None))
    drows = _tampered_bundle(src1, rdir / 'tampered_mat_rows.pt', _bump('mat_rows'))
    shutil.copyfile(src1, rdir / 'copy_valid.pt')
    a0 = (items[0].path, refs[0][0].resolve(), refs[0][1], None)
    cases = {'control_valid': [a0, (items[1].path, (rdir / 'copy_valid.pt').resolve(), refs[1][1], None)],
             'mass_tampered': [a0, (items[1].path, 'tampered_mass.pt', dmass, None)],
             'content_tampered_stale_digest': [a0, (items[1].path, 'tampered_hit_stale_digest.pt', dstale, None)],
             'geo_cen_disagree': [a0, (items[1].path, 'tampered_geo_cen.pt', dcen, None)],
             'active_disagree': [a0, (items[1].path, 'active_none.pt', dact, None)],
             'mat_rows_disagree': [a0, (items[1].path, 'tampered_mat_rows.pt', drows, None)],
             'digest_record_wrong': [a0, (items[1].path, refs[1][0].resolve(), '0' * 64, None)],
             'mixed_K_star': [a0, (items[1].path, refs[1][0].resolve(), refs[1][1], 48)],
             'no_meta_record': [a0, (items[1].path, None, None, None)]}
    expect = {'mass_tampered': 'disagree in [\'mass\']', 'content_tampered_stale_digest': 'content digest',
              'geo_cen_disagree': 'disagree in [\'geo.cen\']', 'active_disagree': 'disagree in [\'active\']',
              'mat_rows_disagree': 'disagree in [\'mat_rows\']', 'digest_record_wrong': 'stores digest',
              'mixed_K_star': 'mixed K_star', 'no_meta_record': 'no meta relation record'}
    ref = {}
    for name, spec in cases.items():
        for f in (rdir / 'train').glob('*.npz'):
            f.unlink()
        for k, (src, rp, dg, ks) in enumerate(spec):
            _item_copy(src, rdir / 'train' / f'g{k:04d}.npz', rp, dg, ks)
        its = [T.Item(p, 'F') for p in T.list_items(rdir, 'train')]
        try:
            bs = T.BundleSet(its, dev)
            ref[name] = {'refused': False, 'cpu_loads_at_construction': bs.stats['cpu_loads']}
            del bs
        except AssertionError as e:
            ref[name] = {'refused': True, 'message': str(e)[:400]}
        if name in expect:
            ref[name]['expected_reason_in_message'] = ref[name]['refused'] and expect[name] in ref[name]['message']
    if HIST_DATA.exists() and (HIST_DATA / 'val' / 'g000.npz').exists():     # a real LR3 item (no meta relation record)
        try:
            T.BundleSet([T.Item(HIST_DATA / 'val' / 'g000.npz', 'F')], dev)
            ref['lr3_item_no_record'] = {'refused': False}
        except AssertionError as e:
            ref['lr3_item_no_record'] = {'refused': True, 'message': str(e)[:400],
                                         'expected_reason_in_message': 'no meta relation record' in str(e)}
    # the native arm in per-item mode: training and evaluation refuse
    on = TMP / 'pi_native_refuse'
    shutil.rmtree(on, ignore_errors=True)
    try:
        T.train(dict(data=str(D01_PI), out=str(on / 'run'), arm='native', relation=T.PERITEM, steps=1, dev=str(dev), manifest=False))
        ref['train_native_peritem'] = {'refused': False}
    except AssertionError as e:
        ref['train_native_peritem'] = {'refused': True, 'message': str(e)[:400], 'expected_reason_in_message': 'native arm' in str(e)}
    (on / 'ck').mkdir(parents=True, exist_ok=True)
    torch.save(T.build_model('native').state_dict(), on / 'ck' / 'native_state.pt')
    try:
        T.evaluate_checkpoint(on / 'ck' / 'native_state.pt', D01_PI, 'val', T.PERITEM, arm='native', depth='F', dev=str(dev))
        ref['eval_native_peritem'] = {'refused': False}
    except AssertionError as e:
        ref['eval_native_peritem'] = {'refused': True, 'message': str(e)[:400], 'expected_reason_in_message': 'native arm' in str(e)}
    shutil.rmtree(on, ignore_errors=True)
    res['refusals'] = ref
    shutil.rmtree(rdir, ignore_errors=True)
    res['refusals_pass'] = bool(not ref['control_valid']['refused'] and ref['control_valid']['cpu_loads_at_construction'] == 1
                                and all(v['refused'] and v.get('expected_reason_in_message', False)
                                        for k, v in ref.items() if k != 'control_valid'))
    res['pass'] = bool(res['digests_equal_item_records'] and res['digests_distinct'] and res['invariants_equal_independent']
                       and all(per[a]['pass'] for a in per) and res['refusals_pass']
                       and min(res['rays_hit_differs_vs_item0'][1:]) > 0)
    return res


def _pi_c(dev, items):
    """(c) LRU eviction / reload: device and CPU caches of size 1 (deterministic algorithms)."""
    res = {}
    gfloor = T.RECIPES['VDEN']['gfloor']
    torch.use_deterministic_algorithms(True)
    try:
        BS = T.BundleSet(items, dev, dev_cache=1, cpu_cache=1)
        torch.manual_seed(10202)
        mh = C.ECROH2(C.Basis(3, 3, 3, 3)).to(dev)
        perturb(mh.head_phi, 0.3, 2)
        T.set_rows(mh, BS.rows)
        b0 = T.to_device(items[0].load(True, True), dev)
        with torch.no_grad():
            A0 = BS.get(items[0])
            snap = {k: (None if v is None else v.clone()) for k, v in _bundle_tensors(A0).items()}
            f0 = T.forward(mh, 'h2', A0, b0, gfloor, ckpt=False)
            out0 = (f0['a'].clone(), f0['b'].clone(), [float(x) for x in f0['losses']])
            del f0
            for it in items[1:]:
                BS.get(it)
            st_mid = dict(BS.stats)
            A1 = BS.get(items[0])                                     # reloaded from disk (both caches evicted)
            t1 = _bundle_tensors(A1)
            res['reloaded_object_is_new'] = A1 is not A0
            res['reloaded_tensors_equal'] = all((snap[k] is None and t1[k] is None) or bool(torch.equal(snap[k], t1[k])) for k in snap)
            f1 = T.forward(mh, 'h2', A1, b0, gfloor, ckpt=False)
            res['forward_tables_bitwise_equal'] = bool(torch.equal(f1['a'], out0[0]) and torch.equal(f1['b'], out0[1]))
            res['forward_losses_equal'] = [float(x) for x in f1['losses']] == out0[2]
        res['stats_after_evictions'] = st_mid
        res['stats_final'] = dict(BS.stats)
        res['cpu_loads_expected'] = 1 + len(items)          # construction loads items[0]'s bundle; each later get misses once
        res['pass'] = bool(res['reloaded_object_is_new'] and res['reloaded_tensors_equal'] and res['forward_tables_bitwise_equal']
                           and res['forward_losses_equal'] and BS.stats['cpu_loads'] == res['cpu_loads_expected']
                           and BS.stats['dev_evictions'] == len(items) and BS.stats['cpu_evictions'] == len(items))
    finally:
        torch.use_deterministic_algorithms(False)
    return res


def _pi_d(dev):
    """(d) resume with per-item bundles (D01 data), deterministic; cache-size-1 continuous run = determinism / eviction control."""
    res = {}
    steps, ck, stop = 12, 4, 8
    base = dict(data=str(D01_PI), relation=T.PERITEM, steps=steps, horizon=24000, ckpt_every=ck, val_every=6, deterministic=True,
                dev=str(dev), seed=10202, mem_gb=4.0)
    for arm in ('h2', 'scalar'):
        r = {}
        oa, ob, oc = (TMP / f'pi_d_{arm}_{x}' for x in 'abc')
        for o in (oa, ob, oc):
            shutil.rmtree(o, ignore_errors=True)
        ra = T.train(dict(base, out=str(oa), arm=arm))
        rc = T.train(dict(base, out=str(oc), arm=arm, rel_cache_dev=1, rel_cache_cpu=1))
        stop_ret = T.train(dict(base, out=str(ob), arm=arm, stop_at=stop))
        with open(ob / 'steps.jsonl', 'a', encoding='utf-8', newline='\n') as fh:
            fh.write(json.dumps({'step': stop + 1, 'stale': True}) + '\n'); fh.write('{"step": 10, "tor')
        rb = T.train(dict(base, out=str(ob), arm=arm))
        r['stop_returned'] = stop_ret
        r['resumed_from'] = rb['resumed']['step'] if rb['resumed'] else None
        r['param_sha_equal'] = ra['param_sha256'] == rb['param_sha256']
        r['cache1_control_param_sha_equal'] = ra['param_sha256'] == rc['param_sha256']
        r['cache1_control_steps_equal'] = _strip_rows(_rows_t(oa / 'steps.jsonl')) == _strip_rows(_rows_t(oc / 'steps.jsonl'))
        r['steps_jsonl_equal'] = _strip_rows(_rows_t(oa / 'steps.jsonl')) == _strip_rows(_rows_t(ob / 'steps.jsonl'))
        r['n_rows'] = len(_rows_t(ob / 'steps.jsonl'))
        r['val_history_equal'] = _strip_val(ra['val_history']) == _strip_val(rb['val_history'])
        r['final_validation_equal'] = _strip_val(ra['validation']) == _strip_val(rb['validation'])
        ca = torch.load(oa / f'ckpt_{steps - ck:05d}.pt', map_location='cpu', weights_only=False)
        cb = torch.load(ob / f'ckpt_{steps - ck:05d}.pt', map_location='cpu', weights_only=False)
        r['adam_equal'] = _opt_sha(ca['opt']) == _opt_sha(cb['opt'])
        r['ckpt_rng_order_equal'] = ca['rng'] == cb['rng'] and ca['order'] == cb['order']
        r['ckpt_relation_id'] = ca['relation_digest']
        r['ckpt_relation_id_equal'] = ca['relation_digest'] == cb['relation_digest'] == ra['relation_digest']
        r['train_item_sequence'] = [row['item'] for row in _rows_t(oa / 'steps.jsonl')]
        r['cache_stats'] = {'default': ra.get('relation_cache_stats'), 'cache1': rc.get('relation_cache_stats'),
                            'resumed_process': rb.get('relation_cache_stats')}
        man = json.loads((oa / 'data_manifest.json').read_text(encoding='utf-8'))
        r['data_manifest_relation_mode'] = man.get('relation_mode')
        r['data_manifest_n_bundles'] = len(man.get('bundles', {}))
        r['data_manifest_bundle_files_hashed'] = sum(1 for e in man['files'] if '/relations/' in e['path'].replace('\\', '/'))
        r['status'] = [ra['status'], rb['status'], rc['status']]
        r['final_whole_rel_l1'] = ra['validation']['rel_l1']['whole']
        r['param_sha256'] = ra['param_sha256']
        r['pass'] = bool(stop_ret == 'TEST_STOP' and r['resumed_from'] == stop and r['param_sha_equal'] and r['steps_jsonl_equal']
                         and r['val_history_equal'] and r['final_validation_equal'] and r['adam_equal'] and r['ckpt_rng_order_equal']
                         and r['n_rows'] == steps and r['cache1_control_param_sha_equal'] and r['cache1_control_steps_equal']
                         and r['ckpt_relation_id_equal'] and r['data_manifest_relation_mode'] == T.PERITEM
                         and r['data_manifest_n_bundles'] == 4 and r['data_manifest_bundle_files_hashed'] == 4)
        res[arm] = r
    torch.use_deterministic_algorithms(False)
    # per-item evaluate_checkpoint (relation omitted -> per-item from the checkpoint cfg) and the paired comparison
    e_h = T.evaluate_checkpoint(TMP / 'pi_d_h2_a' / 'model.pt', D01_PI, 'val', None, dev=str(dev), out=TMP / 'pi_eval_h2.json')
    e_s = T.evaluate_checkpoint(TMP / 'pi_d_scalar_a' / 'model.pt', D01_PI, 'val', T.PERITEM, dev=str(dev), out=TMP / 'pi_eval_scalar.json')
    tr = json.loads((TMP / 'pi_d_h2_a' / 'training.json').read_text(encoding='utf-8'))['validation']
    cm = T.compare_arms(e_h, e_s)
    ev = {'h2_whole_rel_l1': e_h['rel_l1']['whole'], 'training_final_whole_rel_l1': tr['rel_l1']['whole'],
          'equals_training_final': bool(abs(e_h['rel_l1']['whole'] - tr['rel_l1']['whole']) <= 1e-6 * abs(tr['rel_l1']['whole'])),
          'relation_id': e_h['relation_digest'], 'rows_have_relation_digest': all('relation_digest' in r_ for r_ in e_h['per_item']),
          'compare_items': cm['items'], 'compare_relation_pairs_equal': cm.get('relation_digest_pairs_equal')}
    bad = json.loads(json.dumps(e_s, default=T._jsonable)); bad['per_item'][0]['relation_digest'] = '0' * 64
    try:
        T.compare_arms(e_h, bad); ev['compare_refuses_mismatched_bundles'] = False
    except AssertionError:
        ev['compare_refuses_mismatched_bundles'] = True
    # a per-item checkpoint evaluated with one explicit relation file: allowed but flagged; per-item eval: bundles all from training
    rp0, _ = _meta_ref(D01_PI / 'val' / 'g0000.npz')
    e_1 = T.evaluate_checkpoint(TMP / 'pi_d_h2_a' / 'model.pt', D01_PI, 'val', str(rp0), dev=str(dev))
    ev['single_relation_on_peritem_ckpt_flags'] = {k: e_1['flags'].get(k) for k in ('single_relation_for_peritem_checkpoint',
                                                                                    'relation_differs_from_training')}
    ev['single_relation_rows_have_relation_digest'] = any('relation_digest' in r_ for r_ in e_1['per_item'])
    ev['peritem_eval_bundles_not_in_training'] = e_h['flags'].get('per_item_bundles_not_in_training')
    ev['compare_run_level_relation_digest_equal'] = cm.get('relation_digest_equal')
    res['eval'] = ev
    res['pass'] = bool(all(res[a]['pass'] for a in ('h2', 'scalar')) and ev['equals_training_final'] and ev['rows_have_relation_digest']
                       and ev['compare_relation_pairs_equal'] and ev['compare_refuses_mismatched_bundles']
                       and ev['single_relation_on_peritem_ckpt_flags'] == {'single_relation_for_peritem_checkpoint': True,
                                                                           'relation_differs_from_training': True}
                       and ev['peritem_eval_bundles_not_in_training'] == [] and ev['compare_run_level_relation_digest_equal'] is True)
    for arm in ('h2', 'scalar'):
        for x in 'abc':
            shutil.rmtree(TMP / f'pi_d_{arm}_{x}', ignore_errors=True)
    return res


def _pi_f(dev):
    """(f) item <-> bundle pairing in the training loop and in evaluation (D01 data, deterministic):
    (1) a wrapper around train132.forward during a per-item h2 run records the bundle digest used for every training / validation
        forward; each must equal the relation record of the item being processed (caller 'train' -> train split, 'eval_items' ->
        val split; the batch name identifies the item);
    (2) per-item evaluate_checkpoint on the train split (3 distinct bundles) == eval_items of each item alone with its own bundle
        loaded independently (single-relation path), per row bitwise;
    (3) per-item training on a one-item D01 dataset (absolute-path relation record) == single-relation training on that item's
        bundle (parameters, step log)."""
    res = {}
    gfloor = T.RECIPES['VDEN']['gfloor']
    rec = {(sp, p.name): _meta_ref(p)[1] for sp in ('train', 'val') for p in T.list_items(D01_PI, sp)}
    torch.use_deterministic_algorithms(True)
    orig = T.forward
    seen = []

    def fwd(model, arm, B, batch, *a, **k):
        caller = sys._getframe(1).f_code.co_name
        seen.append({'caller': caller, 'item': batch.get('name'), 'digest': B.digest})
        return orig(model, arm, B, batch, *a, **k)
    o1 = TMP / 'pi_f_run'
    shutil.rmtree(o1, ignore_errors=True)
    try:
        T.forward = fwd
        r1 = T.train(dict(data=str(D01_PI), out=str(o1), arm='h2', relation=T.PERITEM, steps=8, horizon=24000, ckpt_every=0, val_every=4,
                          deterministic=True, dev=str(dev), seed=10202, mem_gb=4.0))
    finally:
        T.forward = orig
    split = {'train': 'train', 'eval_items': 'val'}
    mism = [x for x in seen if x['caller'] not in split or rec.get((split[x['caller']], x['item'])) != x['digest']]
    steps_items = [row['item'] for row in _rows_t(o1 / 'steps.jsonl')]
    trn = T.list_items(D01_PI, 'train')
    train_seen = [x['item'] for x in seen if x['caller'] == 'train']
    p1 = {'forwards': len(seen), 'train_forwards': len(train_seen), 'eval_forwards': sum(x['caller'] == 'eval_items' for x in seen),
          'distinct_digests': len({x['digest'] for x in seen}), 'mismatches': len(mism), 'mismatch_examples': mism[:3],
          'train_forward_items_equal_step_log': train_seen == [trn[i].name for i in steps_items]}
    p1['pass'] = bool(p1['mismatches'] == 0 and p1['train_forwards'] == 8 and p1['eval_forwards'] == 3 and p1['distinct_digests'] >= 3
                      and p1['train_forward_items_equal_step_log'])
    res['forward_pairing'] = p1
    # (2) per-row per-item evaluation vs single-bundle evaluation of each item
    ep = T.evaluate_checkpoint(o1 / 'model.pt', D01_PI, 'train', T.PERITEM, dev=str(dev))
    cfg = json.loads((o1 / 'model_meta.json').read_text(encoding='utf-8'))['cfg']
    basis = C.Basis(*cfg['basis']) if cfg.get('basis') else None
    state = torch.load(o1 / 'model.pt', map_location='cpu', weights_only=False)
    rows = []
    for k, p in enumerate(trn):
        it = T.Item(p, 'F')
        Bi = T.load_relation(_meta_ref(p)[0], dev)
        m, _ = T.load_model_for_eval(state, 'h2', basis)
        m = m.to(dev).eval(); T.set_rows(m, Bi.rows)
        e1 = T.eval_items(m, 'h2', Bi, [it], gfloor, dev)
        rp = dict(ep['per_item'][k]); dgp = rp.pop('relation_digest')
        rows.append({'item': p.name, 'row_equal': rp == e1['per_item'][0], 'row_digest_is_items_record': dgp == rec[('train', p.name)],
                     'whole_rel_l1_peritem': ep['per_item'][k]['whole']['rel_l1'], 'whole_rel_l1_single': e1['per_item'][0]['whole']['rel_l1']})
    p2 = {'rows': rows, 'distinct_bundles': len({r_['relation_digest'] for r_ in ep['per_item']})}
    p2['pass'] = bool(len(rows) == 3 and all(r_['row_equal'] and r_['row_digest_is_items_record'] for r_ in rows) and p2['distinct_bundles'] == 3)
    res['eval_rows_vs_single'] = p2
    shutil.rmtree(o1, ignore_errors=True)
    # (3) one real D01 item: per-item == single relation (sidecar read through sidecar_root = the original dataset)
    root = TMP / 'pi_f_one'
    shutil.rmtree(root, ignore_errors=True)
    (root / 'train').mkdir(parents=True)
    rp1, dg1 = _meta_ref(trn[0])
    _item_copy(trn[0], root / 'train' / trn[0].name, rp1.resolve(), dg1)
    base = dict(data=str(root), arm='h2', steps=6, horizon=24000, ckpt_every=0, val_every=0, deterministic=True, dev=str(dev), seed=10202,
                sidecar_root=str(D01_PI), mem_gb=4.0)
    oa, ob = TMP / 'pi_f_one_single', TMP / 'pi_f_one_peritem'
    for o in (oa, ob):
        shutil.rmtree(o, ignore_errors=True)
    ra = T.train(dict(base, out=str(oa), relation=str(rp1)))
    rb = T.train(dict(base, out=str(ob), relation=T.PERITEM))
    p3 = {'param_sha_single': ra['param_sha256'], 'param_sha_peritem': rb['param_sha256'],
          'param_sha_equal': ra['param_sha256'] == rb['param_sha256'],
          'steps_jsonl_equal': _strip_rows(_rows_t(oa / 'steps.jsonl')) == _strip_rows(_rows_t(ob / 'steps.jsonl')),
          'n_rows': len(_rows_t(ob / 'steps.jsonl')), 'peritem_n_bundles': rb['relation_bundles']['n_bundles'],
          'bundle_has_rw_ray_and_functional': bool(T.load_relation(rp1).gs.rw_ray is not None and T.load_relation(rp1).rel.hr is not None)}
    p3['pass'] = bool(p3['param_sha_equal'] and p3['steps_jsonl_equal'] and p3['n_rows'] == 6 and p3['peritem_n_bundles'] == 1)
    res['one_item_peritem_equals_single'] = p3
    for o in (oa, ob, root):
        shutil.rmtree(o, ignore_errors=True)
    torch.use_deterministic_algorithms(False)
    res['pass'] = bool(p1['pass'] and p2['pass'] and p3['pass'])
    return res


def _pi_e(dev, items):
    """(e) memory / time per step at D01 size (N 576), h2 arm; scalar arm and a single-bundle h2 run for comparison."""
    if dev.type != 'cuda':
        return {'skipped': 'no CUDA', 'pass': True}
    res = {'gpu_before': gpu_snapshot()}
    with np.load(items[0].sidecar) as w:
        res['sidecar_samples_per_light'] = int(w['pid'].shape[1]); res['lights'] = int(w['pid'].shape[0])
    res['item_file_mib'] = items[0].path.stat().st_size / 2 ** 20
    res['sidecar_file_mib'] = items[0].sidecar.stat().st_size / 2 ** 20
    rp, _ = _meta_ref(items[0].path)
    res['relation_file_mib'] = rp.stat().st_size / 2 ** 20
    steps, mid = 40, 10
    # interleaved repeats (h2 per-item / h2 single-bundle alternate; the GPU is shared, so single runs are contention samples)
    plans = (('h2_peritem', 'h2', T.PERITEM), ('h2_single_bundle', 'h2', str(rp)), ('scalar_peritem', 'scalar', T.PERITEM),
             ('h2_peritem', 'h2', T.PERITEM), ('h2_single_bundle', 'h2', str(rp)), ('h2_peritem', 'h2', T.PERITEM),
             ('h2_single_bundle', 'h2', str(rp)))
    reps = {}
    for k, (name, arm, rel) in enumerate(plans):
        o = TMP / f'pi_e_{name}_{k}'
        shutil.rmtree(o, ignore_errors=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        g0 = gpu_snapshot()
        tr = time.perf_counter()
        r = T.train(dict(data=str(D01_PI), relation=rel, out=str(o), arm=arm, steps=steps, horizon=24000, val_every=steps, ckpt_every=0,
                         log_dense=0, log_every=5, dev=str(dev), manifest=False, mem_gb=4.0))
        rows = _rows_t(o / 'steps.jsonl')
        tm = [x for x in rows if x['step'] == mid][0]['t']; te = [x for x in rows if x['step'] == steps][0]['t']
        v = r['val_history'][-1]
        reps.setdefault(name, []).append({'order': k, 'step_s': (te - tm) / (steps - mid), 'val_item_s_upper': (v['seconds'] - te) / max(r['val'], 1),
                                          'peak_alloc_mib': r['peak_mib'], 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20,
                                          'wall_s': time.perf_counter() - tr, 'status': r['status'], 'gpu_before': g0,
                                          'cache_stats': r.get('relation_cache_stats')})
        shutil.rmtree(o, ignore_errors=True)
    runs = {n: {'step_s_reps': [x['step_s'] for x in v], 'step_s_median': float(np.median([x['step_s'] for x in v])),
                'step_s_min': min(x['step_s'] for x in v), 'peak_alloc_mib_max': max(x['peak_alloc_mib'] for x in v),
                'peak_reserved_mib_max': max(x['peak_reserved_mib'] for x in v), 'reps': v} for n, v in reps.items()}
    res['runs'] = runs
    hp, hs = runs['h2_peritem'], runs['h2_single_bundle']
    res['h2_peritem_minus_single_step_s_paired'] = [a - b for a, b in zip(hp['step_s_reps'], hs['step_s_reps'])]
    res['h2_peritem_minus_single_step_s_median'] = hp['step_s_median'] - hs['step_s_median']
    res['h2_peritem_minus_single_step_s_min'] = hp['step_s_min'] - hs['step_s_min']
    res['h2_single_step_s_spread'] = max(hs['step_s_reps']) - min(hs['step_s_reps'])
    res['h2_peritem_minus_single_peak_alloc_mib'] = hp['peak_alloc_mib_max'] - hs['peak_alloc_mib_max']
    h = dict(hp, step_s=hp['step_s_median'], cache_stats=hp['reps'][0]['cache_stats'])
    cs = h['cache_stats']
    res['bundle_cpu_load_s_mean'] = cs['cpu_load_s'] / max(cs['cpu_loads'], 1)
    res['bundle_h2d_s_mean'] = cs['h2d_s'] / max(cs['dev_copies'], 1)
    ts_load, ts_h2d = [], []
    for _ in range(3):                    # isolated: disk -> CPU (load_relation incl. digest verification), host -> device copy
        t0 = time.perf_counter(); Bc = T.load_relation(rp, 'cpu'); ts_load.append(time.perf_counter() - t0)
        torch.cuda.synchronize(); t0 = time.perf_counter(); Bg = T.bundle_to(Bc, dev); torch.cuda.synchronize()
        ts_h2d.append(time.perf_counter() - t0)
    res['isolated_load_relation_s_min'] = min(ts_load); res['isolated_h2d_s_min'] = min(ts_h2d)
    allit = items + [T.Item(p, 'F') for p in T.list_items(D01_PI, 'val')]
    t0 = time.perf_counter(); bs = T.BundleSet(allit, 'cpu')
    res['bundleset_construction_s'] = time.perf_counter() - t0
    res['bundleset_startup_scan_s'] = bs.scan_s; res['bundleset_n_bundles'] = len(bs.digests)
    del bs
    tb = _bundle_tensors(Bg)
    res['device_bundle_mib'] = sum(v.numel() * v.element_size() for k, v in tb.items() if v is not None and k not in ('g_hit', 'g_dbin')) / 2 ** 20
    del Bg
    res['projection_24000_steps_h_h2_peritem'] = 24000 * h['step_s'] / 3600      # median step time; shared GPU (contended)
    res['projection_24000_steps_h_h2_peritem_min'] = 24000 * hp['step_s_min'] / 3600
    res['gpu_after'] = gpu_snapshot()
    res['pass'] = bool(all(x['status'] == 'completed' and x['peak_reserved_mib'] <= 4096 for v in reps.values() for x in v))
    return res


def part_peritem(dev):
    res = {'generation': gen_d01_peritem()}
    tr = [T.Item(p, 'F') for p in T.list_items(D01_PI, 'train')]
    va = [T.Item(p, 'F') for p in T.list_items(D01_PI, 'val')]
    res['dataset'] = {'root': str(D01_PI.relative_to(REPO)), 'headers': {it.path.parent.name + '/' + it.path.name: it.header() for it in tr + va},
                      'sidecars': [it.sidecar is not None for it in tr + va]}
    sub = {}
    for name, fn in (('a_same_bundle_equals_single', lambda: _pi_a(dev)), ('b_d01_placements', lambda: _pi_b(dev, tr + va)),
                     ('c_lru_eviction', lambda: _pi_c(dev, tr + va)), ('d_resume', lambda: _pi_d(dev)),
                     ('f_pairing', lambda: _pi_f(dev)), ('e_memory_time', lambda: _pi_e(dev, tr))):
        t0 = time.perf_counter()
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            r = {'pass': False, 'error': repr(e), 'traceback': traceback.format_exc()}
        finally:
            torch.use_deterministic_algorithms(False)
        r['seconds'] = time.perf_counter() - t0
        sub[name] = r
        print('  peritem', name, 'PASS' if r.get('pass') else 'FAIL', f"{r['seconds']:.1f}s", flush=True)
    res.update(sub)
    res['pass'] = all(r.get('pass') for r in sub.values())
    return res


# ====================================================================================================================== driver
def run(module, parts='identity,relation,resume,real,memory'):
    global T, C, M86
    T = module; C = module.C; M86 = module.M86
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parts = [p.strip() for p in parts.split(',') if p.strip()]
    stack = stack_name()
    res = {'stack': stack, 'python': sys.executable, 'torch': torch.__version__, 'device': str(dev),
           'gpu': torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu', 'tf32': [torch.backends.cuda.matmul.allow_tf32,
                                                                                         torch.backends.cudnn.allow_tf32],
           'code': T.code_manifest(), 'selftest_sha256': C.sha256_file(Path(__file__)), 'date': time.strftime('%Y-%m-%d %H:%M:%S'),
           'parts': {}}
    fns = {'identity': part_identity, 'relation': part_relation, 'resume': part_resume, 'real': part_real,
           'memory': lambda d: part_memory(d, True), 'memory_small': lambda d: part_memory(d, False), 'peritem': part_peritem}
    OUTDIR.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    for p in parts:
        t0 = time.perf_counter()
        try:
            r = fns[p](dev)
        except Exception as e:  # noqa: BLE001
            r = {'pass': False, 'error': repr(e), 'traceback': traceback.format_exc()}
        finally:
            torch.use_deterministic_algorithms(False)
        r['seconds'] = time.perf_counter() - t0
        r['train132_sha256'] = C.sha256_file(HERE / 'train132.py'); r['selftest_sha256'] = C.sha256_file(Path(__file__))
        r['measured_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        res['parts'][p] = r
        print(p, 'PASS' if r.get('pass') else 'FAIL', f"{r['seconds']:.1f}s", flush=True)
    res['all_pass'] = all(r.get('pass') for r in res['parts'].values())
    out = OUTDIR / 'train132_selftest.json'
    allr = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {'stacks': {}}
    prev = allr['stacks'].get(stack, {'parts': {}})
    prev_parts = dict(prev.get('parts', {})); prev_parts.update(res['parts'])
    res['parts'] = prev_parts
    res['all_pass'] = all(r.get('pass') for r in prev_parts.values())
    allr['stacks'][stack] = res
    allr['all_pass'] = all(s.get('all_pass') for s in allr['stacks'].values())
    tmp = out.with_name(out.name + '.tmp')
    tmp.write_text(json.dumps(allr, indent=1, default=T._jsonable), encoding='utf-8', newline='\n'); os.replace(tmp, out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'traceback'} for k, v in res['parts'].items()}, indent=1,
                     default=T._jsonable)[:20000])
    shutil.rmtree(TMP / 'resume_data', ignore_errors=True)
    return 0 if res['all_pass'] else 1
