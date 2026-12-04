"""WL118 common helpers: exact capture of the ECRO generator's intermediate state (gen117 arithmetic, uncompiled, eager), patch classes
and relation-graph hop distances for an edit, per-class change statistics, and diagnostic counterfactual factor mixes.

Nothing here changes a model, a weight or the gen117 / model86 code. The capture follows gen117.Gen117.tokens / factors statement by
statement (same weights, same order) and returns the intermediate tensors; `check_capture` verifies it against gen117 itself.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for d_ in (EXP / 'ecro_rt117',):
    if str(d_) not in sys.path:
        sys.path.insert(0, str(d_))
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
import gen117 as G  # noqa: E402

TAUS = (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)       # token-change grid (descriptive, Stage A)
HOPS = (0, 1, 2, 3)


# ---------------------------------------------------------------------------------------------------------------- capture
@torch.no_grad()
def capture(gen, gs, gm_override=None):
    """Exact gen117 token pass with every intermediate kept. gm_override: list of per-round global means to use instead of the
    computed ones (diagnostic counterfactual only)."""
    m, N = gen.m, gs.N
    c = gen.prepare(gs)
    opn = 1.0 - c['rowsum']
    x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, m.mat_mlp(m.mat_states[gs.mat]), opn], 1)
    t = m.inp(x)
    rec = {'x': x, 't': [t], 'mm': [], 'gm': [], 'c': c}
    for l in range(m.rounds):
        ms = G._lin(t, m.msg[l])
        mm = c['Ft'] @ ms
        gm = G._lin(t, m.glb[l]).mean(0, keepdim=True)
        if gm_override is not None:
            gm = gm_override[l]
        t = t + m.upd[l](torch.cat([t, mm, gm.expand(N, -1)], 1))
        rec['mm'].append(mm); rec['gm'].append(gm); rec['t'].append(t)
    return rec


@torch.no_grad()
def heads(gen, t, gs):
    f = {}
    f['c'], f['a'] = gen.heads_ca(t)
    f['Q'], f['P'] = gen.heads_QP(t)
    if gen.kind in ('dense', 'car') and gs.sup.numel():
        f['a_sub'] = gen.heads_sub(t, gs)
    if gen.kind == 'car' and getattr(gs, 'act_pid', None) is not None and gs.act_pid.numel():
        f['a_ch'] = gen.heads_child(t, gs)
    return f


@torch.no_grad()
def outputs(gen, f, gs, s, c):
    return gen.outputs(f, gs, s, c)


@torch.no_grad()
def check_capture(gen, gs, s):
    """max rel L1 of (captured tokens -> heads -> outputs) vs gen117.factors / outputs on the same state."""
    rec = capture(gen, gs)
    f1 = heads(gen, rec['t'][-1], gs)
    o1 = outputs(gen, f1, gs, s, rec['c'])
    f0 = gen.factors(gs)
    o0 = gen.outputs(f0, gs, s)
    r = {k: rel_l1(f1[k], f0[k]) for k in f0}
    r.update({f'out{i}': rel_l1(a, b) for i, (a, b) in enumerate(zip(o1, o0)) if a is not None})
    return r


# ---------------------------------------------------------------------------------------------------------------- metrics
def rel_l1(a, b):
    a, b = a.double(), b.double()
    return float((a - b).abs().sum() / b.abs().sum().clamp(min=1e-300))


def per_row_rel_l2(new, old):
    d = (new.double() - old.double()).flatten(1).norm(dim=1)
    return d / old.double().flatten(1).norm(dim=1).clamp(min=1e-300)


def per_row_rel_l1(new, old):
    return (new.double() - old.double()).abs().flatten(1).sum(1) / old.double().abs().flatten(1).sum(1).clamp(min=1e-300)


def qstats(v):
    v = v.double().flatten()
    if v.numel() == 0:
        return None
    q = torch.quantile(v, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64, device=v.device)) if v.numel() > 1 else v.repeat(3)
    return {'n': int(v.numel()), 'median': float(q[0]), 'p90': float(q[1]), 'p99': float(q[2]), 'max': float(v.max()), 'mean': float(v.mean())}


@torch.no_grad()
def patch_classes(gs_old, gs_new, Ft_old, Ft_new, max_hops=max(HOPS)):
    """moved: patch geometry changed; rel: relation row (hit or dbin) changed; seed = moved | rel; hop[i] = directed relation-graph
    distance to the seed (i reads j if a ray of i hits j at T0 or T1); far = beyond max_hops (or unreachable)."""
    N = gs_new.N
    dev = gs_new.cen.device
    moved = ((gs_new.cen - gs_old.cen).abs().amax(1) > 0) | ((gs_new.nrm - gs_old.nrm).abs().amax(1) > 0) | ((gs_new.tan - gs_old.tan).abs().amax(1) > 0)
    rel = ((gs_new.hit != gs_old.hit).any(1)) | ((gs_new.dbin != gs_old.dbin).any(1))
    seed = moved | rel
    A = ((Ft_old > 0) | (Ft_new > 0)).float()                    # [N, N]: A[i, j] = 1 if i reads j
    hop = torch.full((N,), 10 ** 6, dtype=torch.long, device=dev)
    hop[seed] = 0
    reach = seed.clone()
    for h in range(1, max_hops + 1):
        nxt = (A @ reach.float()) > 0
        new = nxt & ~reach
        hop[new] = h
        reach |= nxt
    del A
    return {'moved': moved, 'rel': rel, 'seed': seed, 'hop': hop}


def class_masks(pc):
    hop = pc['hop']
    out = {'moved': pc['moved'], 'rel_only': pc['rel'] & ~pc['moved']}
    for h in HOPS[1:]:
        out[f'hop{h}'] = hop == h
    out['far'] = hop > max(HOPS)
    out['all'] = torch.ones_like(pc['moved'])
    return out


def by_class(v, masks):
    return {k: qstats(v[m_]) for k, m_ in masks.items() if int(m_.sum())}


# ---------------------------------------------------------------------------------------------------------------- counterfactual mixes
@torch.no_grad()
def mix_factors(f_new, f_old, sel, gs_new, gs_old):
    """Diagnostic: per-patch head reuse. Rows of patches in `sel` (bool [N]) take the new factors, the others keep the old ones.
    Heads are row-independent functions of the patch token (and, for a_sub / a_ch, of geometry descriptors), so this equals
    evaluating the heads only on `sel`. a_sub rows whose descriptor changed and a_ch cells that are new or whose descriptors changed
    are always taken from f_new (structural dependence). Returns (mixed factors, fraction of head rows recomputed per head)."""
    f, frac = {}, {}
    for k in ('c', 'a', 'Q', 'P'):
        s_ = sel.view(-1, *([1] * (f_new[k].dim() - 1)))
        f[k] = torch.where(s_, f_new[k], f_old[k]); frac[k] = float(sel.float().mean())
    if 'a_sub' in f_new:
        dsel = sel[gs_new.sup] | (gs_new.desc[gs_new.sup] != gs_old.desc[gs_old.sup]).flatten(1).any(1) if gs_new.sup.numel() == gs_old.sup.numel() else torch.ones_like(gs_new.sup, dtype=torch.bool)
        f['a_sub'] = torch.where(dsel.view(-1, 1, 1, 1, 1), f_new['a_sub'], f_old['a_sub']); frac['a_sub'] = float(dsel.float().mean())
    if 'a_ch' in f_new:
        N = gs_new.N
        key_new = gs_new.act_pid * 16 + gs_new.act_sub
        key_old = gs_old.act_pid * 16 + gs_old.act_sub
        pos = torch.full((N * 16,), -1, dtype=torch.long, device=key_new.device)
        pos[key_old] = torch.arange(key_old.numel(), device=key_new.device)
        po = pos[key_new]
        same = po >= 0
        if same.any():
            cd_same = torch.zeros_like(same)
            cd_same[same] = (gs_new.cdesc[same] == gs_old.cdesc[po[same]]).flatten(1).all(1) & \
                            (gs_new.desc[gs_new.act_pid[same], gs_new.act_sub[same]] == gs_old.desc[gs_old.act_pid[po[same]], gs_old.act_sub[po[same]]]).all(1)
        else:
            cd_same = same
        csel = sel[gs_new.act_pid] | ~same | ~cd_same
        old_rows = torch.zeros_like(f_new['a_ch'])
        old_rows[same] = f_old['a_ch'][po[same]]
        f['a_ch'] = torch.where(csel.view(-1, 1, 1, 1, 1), f_new['a_ch'], old_rows); frac['a_ch'] = float(csel.float().mean())
    return f, frac


def out_errors(o_cf, o_F):
    """rel L1 and per-patch max rel L1 of every read output (B, B_sub, B_ch) vs full recompute."""
    names = ('B', 'B_sub', 'B_ch')
    r = {}
    for n, a, b in zip(names, o_cf, o_F):
        if a is None or b is None:
            continue
        r[n] = {'rel_l1': rel_l1(a, b), 'row_rel_l1_max': float(per_row_rel_l1(a[0], b[0]).max()),
                'row_rel_l1_p99': float(torch.quantile(per_row_rel_l1(a[0], b[0]), 0.99)) if a[0].shape[0] > 1 else None,
                'min': float(a.min())}
    return r
