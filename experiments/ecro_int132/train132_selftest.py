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
           'memory': lambda d: part_memory(d, True), 'memory_small': lambda d: part_memory(d, False)}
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
