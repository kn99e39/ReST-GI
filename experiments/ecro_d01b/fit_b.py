"""WL119B (D01B) Stage E: the existing ECRO factorization fitted at fixed geometry (free per-patch factors, no generator) on the
WL119A C2 oracle tables (matched outputs), with one glass input / response contract changed at a time.

  python fit_b.py ROOT fit SET ARM SEED STEPS   -> ROOT/E/fit_<SET>_<ARM>_s<SEED>_k<STEPS/1000>.json (+ held-out tables, final factors)
  python fit_b.py ROOT equiv                    -> ROOT/E/equiv.json: sparse operator vs WL119A model_d01.apply_factors (frozen gate)

SET: S, O (C2_S / C2_O, ECRO layout), Ss, Os (C2s_S / C2s_O, SPR layout); data read-only from ROOT/wl119a.
State: 'pl' = per-light state (E/state_<kind>_<layout>.npz: rays traced without light spheres, each light's own sphere masked); 'g0' =
the WL119A group-0 state (lt_0000_r0; reproduction only). The ARM name ends in @g0 for the group-0 state.
ARMS (B = HIGH table; g = glass rows; Bq = once-scattered sender; E1 = state-ray gather; u = c.s; yg = P.(sum area Q.u)):
  full    S0   WL119A operator: B = a.(c.E1 + yg)
  exc1a   S1a  Bq[g] = EXC(s16) (WL119A C/exc.npz, OMEGA_COS); B unchanged (= a.(c.E1 + yg))
  fine1a  S2e  Bq[g] = X(s_dep) at the Stage C selected encoding (true measure W_s); B unchanged
  x1a     E1a_X Bq[g] = X(s16) with the chain-set coarse operator at (coarse, 1) and the true measure W_s (conditional)
  orc1a   S3e  Bq[g] = F1_exact (Stage C converged chain-set oracle); B unchanged
  orcF    E3x  S3e + the glass rows' single flight replaced by the exact NEE-scope single flight (E/f2o): B[g] = F2o + a[g].yg[g]
               with F2o = the mean of the two independent replicas f2o r0, r1 (its variance is estimated by ((r0 - r1) / 2)^2)
               (only the room factors and the global term remain learned for the glass rows; conditional)
  orcFG   E3xG E3x + the global pool input u + c.E1 (sum area Q.(c.s + c.E1)); parameter count unchanged (conditional control)
  orcXs   E3g' S3e + the glass single flight through the chain-set operator: B[g] = X(E1[g] / W_E1) + a[g].yg[g] (conditional)
  exc     S1   WL119A EXC variant: Bq[g] = T(s/Om), B[g] = T(E1[g]/Om) + a[g].yg[g]
  excg    S1g  Bq[g] = T(s/Om), B[g] = T((E1[g] + a[g].yg[g]) / Om)  (EXC-family diagnostic: a[g] gets incident semantics on glass)
  orcg    S3g  Bq[g] = F1_exact, B[g] = X((E1[g] + a[g].yg[g]) / W_E1) with the chain-set coarse operator X; W_E1 is the measure of
               the state-ray gather E1 (as orcXs; x1a keeps W_s for its source input) (EXC-family diagnostic)
  fullG   OG   (O control) full with the u + c.E1 global pool
The exact glass-sender incident at room patches (E/r2o) is an unfitted gather floor (analysis), not an arm.
Recipe (WL119A C2, unchanged): FreeFactors (c, a R 16; Q, P rank 24; softplus), Adam lr 1e-2 warmup 200 cosine to 1e-4 over STEPS, batch
32 of training lights 0-127, model86 loss on the replica mean; metrics on training lights and held-out lights 128-159 (debiased relative
RMS per region all / room / glass / floor_caustic; per-light values saved). Checkpoints every 5000 steps (resume; the checkpoint keeps
the cumulative elapsed seconds, so fit_s = the prior processes' time + this process's); final factors saved."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(HERE.parent / 'ecro_d01'))
import common_d01 as C  # noqa: E402
import model_d01 as M  # noqa: E402

dev = torch.device('cuda')
ROOM_MATS = (C.MAT['floor'], C.MAT['back'], C.MAT['left'], C.MAT['right'], C.MAT['ceiling'])
NTRAIN, NLIGHT, GROUP, BATCH = 128, 160, 8, 32
SAVE_HELDOUT = [128, 129, 130, 131]
NB, K, KAPPA = C.NB, C.K, C.KAPPA
SETS = {'S': ('C2_S', 'coarse', 'diel'), 'O': ('C2_O', 'coarse', 'opaque'), 'Ss': ('C2s_S', 'spr', 'diel'), 'Os': ('C2s_O', 'spr', 'opaque')}
CKPT_EVERY = 5000


def load(root, sset):
    d = root / 'wl119a' / SETS[sset][0]
    ng = NLIGHT // GROUP
    z0 = [np.load(d / f'lt_{i:04d}_r0.npz') for i in range(ng)]
    z1 = [np.load(d / f'lt_{i:04d}_r1.npz') for i in range(ng)]
    s = np.concatenate([z['s'] for z in z0]); fa = np.concatenate([z['f'] for z in z0]); fb = np.concatenate([z['f'] for z in z1])
    cfgs = []
    for z in z0:
        cf = json.loads(str(z['cfg']))
        for l in cf['lights']:
            c1 = dict(cf); c1['lights'] = [l]; cfgs.append(c1)
    g0 = {k: z0[0][k] for k in ('hit', 'dbin', 'cz', 'pc', 'pn', 'pt', 'parea', 'pmat')}
    return g0, s, fa, fb, cfgs


def sparse(rows, cols, vals, shape):
    i = torch.as_tensor(np.stack([np.asarray(rows, np.int64), np.asarray(cols, np.int64)]))
    return torch.sparse_coo_tensor(i, torch.as_tensor(np.asarray(vals), dtype=torch.float32), tuple(int(x) for x in shape)).coalesce().to(dev)


class Gather:
    """E1 = G @ Bq per light, with optional per-light masked rays (subtracted) and optional excluded rays (replaced by an oracle)."""

    def __init__(self, st, blocked=None, exclude=None):
        hit = np.asarray(st['hit']).astype(np.int64); dbin = np.asarray(st['dbin']).astype(np.int64); cz = np.asarray(st['cz'], np.float64)
        N = hit.shape[0]; self.N = N
        ray = np.arange(N * K)
        rows = (ray // K) * NB + (ray % K) // KAPPA; cols = hit.ravel() * NB + dbin.ravel(); vals = cz.ravel() * (2 * math.pi / NB) / KAPPA
        ok = hit.ravel() >= 0
        if exclude is not None:
            ok &= ~np.isin(ray, exclude)
        self.G = sparse(rows[ok], cols[ok], vals[ok], (N * NB, N * NB))
        self.blk = None
        if blocked is not None:
            bl, br = blocked
            keep = ok[br]
            bl, br = bl[keep], br[keep]
            self.blk = {'light': torch.as_tensor(bl, device=dev).long(), 'row': torch.as_tensor(rows[br], device=dev).long(),
                        'col': torch.as_tensor(cols[br], device=dev).long(), 'val': torch.as_tensor(vals[br], dtype=torch.float32, device=dev)}

    def __call__(self, Bq, lights):
        """Bq [L, N, NB, 3] for the light indices `lights` (tensor [L]) -> E1 [L, N, NB, 3]."""
        L = Bq.shape[0]
        Bf = Bq.permute(1, 2, 0, 3).reshape(self.N * NB, L * 3)
        E1 = torch.sparse.mm(self.G, Bf).reshape(self.N * NB, L, 3).permute(1, 0, 2)          # [L, N*NB, 3]
        if self.blk is not None:
            pos = torch.full((NLIGHT,), -1, dtype=torch.long, device=dev); pos[lights] = torch.arange(L, device=dev)
            li = pos[self.blk['light']]; m = li >= 0
            if m.any():
                li, r, c, v = li[m], self.blk['row'][m], self.blk['col'][m], self.blk['val'][m]
                Bflat = Bq.reshape(L, self.N * NB, 3)
                sub = Bflat[li, c] * v[:, None]
                E1 = E1.index_put((li, r), -sub, accumulate=True)
        return E1.reshape(L, self.N, NB, 3)


class Op:
    """An excursion operator X [n_out, n_in] with the per-input normalisation (radiance = input / w)."""

    def __init__(self, X, w_in):
        self.X = X; self.w = torch.as_tensor(np.asarray(w_in), dtype=torch.float32, device=dev).view(1, -1, 1)

    def __call__(self, x):                       # x [L, n_in, 3] -> [L, n_out, 3]
        y = x / self.w
        L = y.shape[0]
        y2 = y.permute(1, 0, 2).reshape(y.shape[1], L * 3)
        o = torch.sparse.mm(self.X, y2) if self.X.is_sparse else self.X @ y2
        return o.reshape(-1, L, 3).permute(1, 0, 2)


def arm_parts(arm):
    base = arm.split('@')[0]
    return base, ('g0' if arm.endswith('@g0') else 'pl')


def setup(root, sset, arm):
    """Everything an arm needs: data, state / gather, operators, oracle inputs."""
    base, stname = arm_parts(arm)
    g0, s, fa, fb, cfgs = load(root, sset)
    lay, kind = SETS[sset][1], SETS[sset][2]
    if stname == 'g0':
        st = g0; blocked = None
    else:
        z = np.load(root / 'E' / f'state_{kind}_{lay}.npz')
        st = {k: z[k] for k in ('hit', 'dbin', 'cz', 'pc', 'pn', 'pt', 'parea', 'pmat')}
        blocked = (z['blk_light'].astype(np.int64), z['blk_ray'].astype(np.int64))
        for k in ('pc', 'pn', 'pt', 'parea', 'pmat'):
            assert np.allclose(np.asarray(st[k], np.float64), np.asarray(g0[k], np.float64)), f'layout mismatch {k}'
    pm = np.asarray(st['pmat']); glass = np.nonzero(pm == C.MAT['diel'])[0]
    D = {'st': st, 'glass': torch.as_tensor(glass, device=dev), 'area': torch.as_tensor(np.asarray(st['parea']), dtype=torch.float32, device=dev),
         'S': torch.as_tensor(s, device=dev), 'FA': torch.as_tensor(fa, device=dev), 'FB': torch.as_tensor(fb, device=dev), 'cfgs': cfgs, 'base': base}
    D['gather'] = Gather(st, blocked)
    ng = len(glass)
    if base in ('exc1a', 'exc', 'excg'):
        T = torch.as_tensor(np.load(root / 'wl119a' / 'C' / 'exc.npz')['T'], dtype=torch.float32, device=dev)
        assert lay == 'coarse' and T.shape[0] == ng * NB
        D['op'] = Op(T, np.tile(M.OMEGA_COS, ng))
    if base in ('orc1a', 'orcF', 'orcFG', 'orcXs', 'orcg'):
        zf = np.load(root / 'C' / f'f1exact_sph_L{1 if lay == "coarse" else 4}.npz')
        D['F1'] = torch.as_tensor(zf['F1'], device=dev)[..., None].expand(-1, -1, -1, 3).contiguous()
    if base == 'x1a':                            # source input s: the true measure W_s
        zo = np.load(root / 'C' / 'op_sph_coarse_in_coarse_m1.npz')
        D['opX'] = Op(sparse(zo['rows'], zo['cols'], zo['vals'], zo['shape']), zo['w_s'])
    if base in ('orcXs', 'orcg'):                # E1-type (state-ray gather) input: W_E1
        zo = np.load(root / 'C' / 'op_sph_coarse_in_coarse_m1.npz')
        D['opXe'] = Op(sparse(zo['rows'], zo['cols'], zo['vals'], zo['shape']), zo['w_e1'])
    if base == 'fine1a':
        sel = json.loads((root / 'C' / f'srcan_sph_L1.json').read_text())['S2_selection']
        zo = np.load(root / 'C' / f'op_sph_coarse_in_{sel["level_name"]}_m{sel["m"]}.npz')
        D['opF'] = Op(sparse(zo['rows'], zo['cols'], zo['vals'], zo['shape']), zo['w_s'])
        D['SF'] = torch.as_tensor(np.load(root / 'C' / f'srcfine_sph_coarse_{sel["level_name"]}_m{sel["m"]}.npz')['s'], device=dev)
        D['encoding'] = sel
    if base in ('orcF', 'orcFG'):
        zr = [np.load(root / 'E' / f'f2o_{lay}_r{r}.npz')['f2o'].astype(np.float32) for r in (0, 1)]                  # [L, ng, NB, 3] (RGB)
        D['F2O'] = torch.as_tensor(0.5 * (zr[0] + zr[1]), device=dev).contiguous()                                   # replica mean
        D['F2O_halfdiff'] = 0.5 * (zr[0] - zr[1])           # (r0 - r1) / 2: its square estimates the variance of the replica mean
    return D


def apply(f, D, lights):
    """B [L, N, NB, 3] for the light indices `lights` (tensor)."""
    base = D['base']; glass = D['glass']; ng = glass.numel()
    s = D['S'][lights]; L, N = s.shape[0], s.shape[1]
    u = torch.einsum('nmcr,lnmc->lncr', f['c'], s)
    Bq = torch.einsum('ndcr,lncr->lndc', f['a'], u)
    if base in ('exc1a', 'exc', 'excg'):
        Bq = Bq.index_copy(1, glass, D['op'](s[:, glass].reshape(L, ng * NB, 3)).reshape(L, ng, NB, 3))
    elif base == 'x1a':
        Bq = Bq.index_copy(1, glass, D['opX'](s[:, glass].reshape(L, ng * NB, 3)).reshape(L, ng, NB, 3))
    elif base == 'fine1a':
        Bq = Bq.index_copy(1, glass, D['opF'](D['SF'][lights]).reshape(L, ng, NB, 3))
    elif base in ('orc1a', 'orcF', 'orcFG', 'orcXs', 'orcg'):
        Bq = Bq.index_copy(1, glass, D['F1'][lights])
    E1 = D['gather'](Bq, lights)
    y = torch.einsum('nmcr,lnmc->lncr', f['c'], E1)
    pool = u + y if base in ('orcFG', 'fullG') else u
    wq = torch.einsum('ncpr,lncr,n->lcp', f['Q'], pool, D['area'])
    yg = torch.einsum('ncrp,lcp->lncr', f['P'], wq)
    if base in ('full', 'fullG', 'exc1a', 'x1a', 'fine1a', 'orc1a'):
        return torch.einsum('ndcr,lncr->lndc', f['a'], y + yg)
    yl = y.clone(); yl[:, glass] = 0.0
    B = torch.einsum('ndcr,lncr->lndc', f['a'], yl + yg)          # glass rows: a[g].yg[g] (single flight removed)
    gyg = B[:, glass]
    if base in ('orcF', 'orcFG'):
        bg = D['F2O'][lights] + gyg
    elif base == 'orcXs':
        bg = D['opXe'](E1[:, glass].reshape(L, ng * NB, 3)).reshape(L, ng, NB, 3) + gyg
    elif base == 'exc':
        bg = D['op'](E1[:, glass].reshape(L, ng * NB, 3)).reshape(L, ng, NB, 3) + gyg
    elif base == 'excg':
        bg = D['op']((E1[:, glass] + gyg).reshape(L, ng * NB, 3)).reshape(L, ng, NB, 3)
    elif base == 'orcg':
        bg = D['opXe']((E1[:, glass] + gyg).reshape(L, ng * NB, 3)).reshape(L, ng, NB, 3)
    else:
        raise ValueError(base)
    return B.index_copy(1, glass, bg)


def caustic_masks(st, cfgs):
    pc = np.asarray(st['pc']); floor = np.asarray(st['pmat']) == C.MAT['floor']
    out = []
    for cfg in cfgs:
        k = C.caustic_centre(cfg['object']['c'], cfg['lights'][0]['pos'])
        out.append(floor & (np.hypot(pc[:, 0] - k[0], pc[:, 2] - k[2]) <= 0.3))
    return out


def per_light(p, fa, fb, mask=None):
    """Per-light debiased numerator / denominator (sum over patches, bins, RGB) for a patch mask [N] or a (patch, bin) mask [N, NB]."""
    if mask is not None:
        p, fa, fb = p[:, mask], fa[:, mask], fb[:, mask]
    dims = tuple(range(1, p.dim()))
    num = ((p - fa) * (p - fb)).sum(dim=dims); den = (fa * fb).sum(dim=dims)
    return num.cpu().numpy().astype(np.float64), den.cpu().numpy().astype(np.float64)


def floor_facing_bins(st):
    """[N, NB] bool: bins whose centre direction (patch frame t, b = n x t, n) points below the horizontal (world y < 0)."""
    t = np.asarray(st['pt'], np.float64); n = np.asarray(st['pn'], np.float64); b = np.cross(n, t)
    zb = np.arange(NB) // C.NPHI; pb = np.arange(NB) % C.NPHI
    z = (zb + 0.5) / C.NZ; ph = (pb + 0.5) * (2 * math.pi / C.NPHI) - math.pi; r = np.sqrt(1 - z * z)
    wy = t[:, None, 1] * (r * np.cos(ph))[None] + b[:, None, 1] * (r * np.sin(ph))[None] + n[:, None, 1] * z[None]
    return wy < 0


def metrics(p, FA, FB, st, cms, idx):
    """Debiased relative RMS per region (WL119A regions all / glass / room, plus WL119B: room without the light's caustic rows,
    the caustic rows, glass floor-facing bins); pooled over the lights idx with per-light numerators / denominators kept."""
    pm = np.asarray(st['pmat'])
    glass = pm == C.MAT['diel']
    regions = {'all': None, 'glass': glass, 'room': np.isin(pm, ROOM_MATS)}
    if glass.any():
        regions['glass_floorbins'] = glass[:, None] & floor_facing_bins(st)
    out = {}
    ix = torch.as_tensor(idx, device=dev)
    for name, m in regions.items():
        if m is not None and not m.any():
            continue
        mm = None if m is None else torch.as_tensor(m, device=dev)
        num, den = per_light(p[ix], FA[ix], FB[ix], mm)
        out[name] = {'rel_rms_debiased': math.sqrt(max(num.sum(), 0) / den.sum()), 'num': num.tolist(), 'den': den.tolist()}
    room = np.isin(pm, ROOM_MATS)
    for name, maskf in (('floor_caustic', lambda li: cms[li]), ('room_nocaustic', lambda li: room & ~cms[li])):
        nums = []; dens = []
        for li in idx:
            m = torch.as_tensor(maskf(li), device=dev)
            if not m.any():
                nums.append(0.0); dens.append(0.0); continue
            a, b = per_light(p[li:li + 1], FA[li:li + 1], FB[li:li + 1], m)
            nums.append(float(a[0])); dens.append(float(b[0]))
        out[name] = {'rel_rms_debiased': math.sqrt(max(sum(nums), 0) / max(sum(dens), 1e-300)), 'num': nums, 'den': dens}
    return out


def fit(root, sset, arm, seed, steps):
    out = root / 'E'; out.mkdir(parents=True, exist_ok=True)
    tag = f'{sset}_{arm.replace("@", "-")}_s{seed}_k{steps // 1000}'
    fn = out / f'fit_{tag}.json'
    if fn.exists():
        return
    D = setup(root, sset, arm)
    N = D['S'].shape[1]
    TGT = 0.5 * (D['FA'] + D['FB'])
    torch.manual_seed(seed)
    ff = M.FreeFactors(N, seed).to(dev)
    opt = torch.optim.Adam(ff.parameters(), lr=1e-2)
    rng = np.random.default_rng(seed)
    log = []; run = []; t0 = time.time(); start = 0; prior = 0.0          # prior: elapsed seconds of earlier processes (resume)
    ck = out / f'ckpt_{tag}.pt'
    if ck.exists():
        z = torch.load(ck, map_location=dev)
        ff.load_state_dict(z['ff']); opt.load_state_dict(z['opt']); rng.bit_generator.state = z['rng']; start = z['step']; log = z['log']
        prior = float(z.get('elapsed', 0.0))
    for i in range(start, steps):
        lr = 1e-2 * (i + 1) / 200 if i < 200 else 1e-4 + 0.5 * (1e-2 - 1e-4) * (1 + math.cos(math.pi * (i - 200) / (steps - 200)))
        for g in opt.param_groups:
            g['lr'] = lr
        mb = torch.as_tensor(rng.choice(NTRAIN, BATCH, replace=False), device=dev)
        pred = apply(ff.factors(), D, mb)
        loss = M.loss_fn(pred, TGT[mb])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        run.append(float(loss))
        if (i + 1) % 1000 == 0:
            log.append({'step': i + 1, 'loss': float(np.mean(run)), 's': round(prior + time.time() - t0, 1)}); run = []
        if (i + 1) % CKPT_EVERY == 0 and i + 1 < steps:
            tmp = Path(str(ck) + '.tmp')
            torch.save({'ff': ff.state_dict(), 'opt': opt.state_dict(), 'rng': rng.bit_generator.state, 'step': i + 1, 'log': log,
                        'elapsed': prior + time.time() - t0}, tmp)
            os.replace(tmp, ck)
    with torch.no_grad():
        f = ff.factors()
        p = torch.cat([apply(f, D, torch.arange(i, min(i + 32, NLIGHT), device=dev)) for i in range(0, NLIGHT, 32)])
    cms = caustic_masks(D['st'], D['cfgs'])
    R = {'set': sset, 'arm': arm, 'seed': seed, 'steps': steps, 'fit_s': prior + time.time() - t0, 'resumed_from_step': start, 'log': log,
         'train': metrics(p, D['FA'], D['FB'], D['st'], cms, list(range(NTRAIN))), 'heldout': metrics(p, D['FA'], D['FB'], D['st'], cms, list(range(NTRAIN, NLIGHT))),
         'gpu_mem_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'encoding': D.get('encoding'), 'n_params': int(sum(x.numel() for x in ff.parameters()))}
    if 'F2O' in D:          # oracle input-noise term: the fitted operator is linear in F2o = (r0 + r1) / 2; ((r0 - r1) / 2)^2 has its variance
        dF = torch.as_tensor(D['F2O_halfdiff'], device=dev)
        gl = D['glass']
        R['f2o_input'] = 'mean of the replicas E/f2o r0, r1'
        R['f2o_input_noise_rel_sq_glass'] = float((dF[NTRAIN:] ** 2).sum() / (D['FA'][NTRAIN:][:, gl] * D['FB'][NTRAIN:][:, gl]).sum())
    for li in SAVE_HELDOUT:
        tmp = out / f'tab_{tag}_l{li}.tmp.npz'
        np.savez(tmp, T=p[li].cpu().numpy().astype(np.float32), sub=1); os.replace(tmp, out / f'tab_{tag}_l{li}.npz')
    torch.save({k: v.detach().cpu() for k, v in f.items()}, out / f'factors_{tag}.pt')
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(R)); os.replace(tmp, fn)
    if ck.exists():
        ck.unlink()
    print(json.dumps({'tag': tag, 'heldout_all': R['heldout']['all']['rel_rms_debiased'], 'train_all': R['train']['all']['rel_rms_debiased']}), flush=True)


def equiv(root):
    """Frozen gate: the sparse gather / operator implementation equals WL119A's dense model_d01.apply_factors (full and exc variants) on
    random factors and the C2 sources of 8 lights with the group-0 state: max |dB| <= 1e-5 max |B|."""
    fn = root / 'E' / 'equiv.json'
    if fn.exists():
        return
    out = {}
    for arm, var in (('full@g0', None), ('exc@g0', 'exc')):
        D = setup(root, 'S', arm)
        N = D['S'].shape[1]
        ff = M.FreeFactors(N, 7).to(dev)
        with torch.no_grad():
            f = ff.factors()
            for k in ('c', 'a', 'Q', 'P'):
                f[k] = f[k] * torch.exp(torch.randn_like(f[k]) * 0.5)
            lights = torch.arange(8, device=dev)
            Bn = apply(f, D, lights)
            gs = M.GeoState(D['st'], dev)
            exc = D['op'].X if var == 'exc' else None
            Bo = M.apply_factors(f, gs, D['S'][:8], exc=exc)
        d = float((Bn - Bo).abs().max() / Bo.abs().max())
        out[arm] = {'max_rel_diff': d, 'pass': d <= 1e-5}
    out['pass'] = all(v['pass'] for v in out.values() if isinstance(v, dict))
    (root / 'E').mkdir(parents=True, exist_ok=True)
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(out, indent=1)); os.replace(tmp, fn)
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    if sys.argv[2] == 'fit':
        fit(root, sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif sys.argv[2] == 'equiv':
        equiv(root)
    sys.stdout.flush()
    os._exit(0)
