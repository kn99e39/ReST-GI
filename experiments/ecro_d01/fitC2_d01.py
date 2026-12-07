"""WL119A (D01) Stage C2: existing-operator factor fit at fixed geometry (free per-patch ECRO factors, no generator), and the
source-encoding diagnostic of the glass first event.

  python fitC2_d01.py ROOT fit FIX VARIANT SEED [half]   half: step-doubling convergence control (STEPS / 2 steps, JSON only)
                                                      FIX: S / O on the existing ECRO layout (data C2_S / C2_O), Ss / Os on the SPR
                                                      layout (data C2s_S / C2s_O, only when Stage C1 selected SPR)
                                                      VARIANT: full (single + global), local (single only), global (global only),
                                                      exc (full with the EXC operator on the glass patches; S on the ECRO layout only)
  python fitC2_d01.py ROOT srcenc                     EXC(s) vs the probed first-event glass radiance F1, per light

Data: ROOT/C2_<FIX>/ or ROOT/C2s_<FIX>/lt_<group>_r<rep>.npz (stageC_d01 lighttab; 8 lights per configuration; c2_lights(160): 0-127 train,
128-159 held out). Fit: minibatches of 32 training lights, Adam, lr 1e-2 -> 1e-4 cosine (warmup 200), STEPS steps, model86 loss on
the replica mean. (A development fit with 24 lights memorised the training lights to their noise and left incident bins that no
training light reached untrained: held-out error 0.23 for the opaque control; 128 lights constrain the per-bin factors.)
Outputs ROOT/C2F/fit_<FIX>_<VARIANT>_s<SEED>.json and fitted held-out tables C2F/tab_<FIX>_<VARIANT>_s<SEED>_l<idx>.npz; the
convergence control writes ROOT/C2F/fit_<FIX>_<VARIANT>_s<SEED>_half.json."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import model_d01 as M  # noqa: E402

dev = torch.device('cuda')
STEPS = int(os.environ.get('D01_DEV_STEPS', 20000))     # D01_DEV_STEPS: development only, never set by the chain
ROOM_MATS = (C.MAT['floor'], C.MAT['back'], C.MAT['left'], C.MAT['right'], C.MAT['ceiling'])
NTRAIN, NLIGHT, GROUP, BATCH = 128, 160, 8, 32
SAVE_HELDOUT = [128, 129, 130, 131]


def data_dir(fix):
    return f'C2s_{fix[0]}' if fix in ('Ss', 'Os') else f'C2_{fix}'


def load(root, fix):
    d = root / data_dir(fix)
    ng = NLIGHT // GROUP
    z0 = [np.load(d / f'lt_{i:04d}_r0.npz') for i in range(ng)]
    z1 = [np.load(d / f'lt_{i:04d}_r1.npz') for i in range(ng)]
    s = np.concatenate([z['s'] for z in z0]); fa = np.concatenate([z['f'] for z in z0]); fb = np.concatenate([z['f'] for z in z1])
    f1a = np.concatenate([z['f1'] for z in z0]); f1b = np.concatenate([z['f1'] for z in z1])
    cfgs = []
    for z in z0:
        cf = json.loads(str(z['cfg']))
        for l in cf['lights']:
            c1 = dict(cf); c1['lights'] = [l]; cfgs.append(c1)
    assert len(cfgs) == NLIGHT
    return z0[0], s, fa, fb, f1a, f1b, cfgs


def caustic_masks(st, cfgs):
    """Per light: floor patches whose centre lies within 0.3 m of the paraxial caustic centre (sphere fixtures)."""
    pc = np.asarray(st['pc']); floor = np.asarray(st['pmat']) == C.MAT['floor']
    out = []
    for cfg in cfgs:
        k = C.caustic_centre(cfg['object']['c'], cfg['lights'][0]['pos'])
        out.append(floor & (np.hypot(pc[:, 0] - k[0], pc[:, 2] - k[2]) <= 0.3))
    return out


def metrics(p, fa, fb, st, cms, idx):
    pm = np.asarray(st['pmat'])
    regions = {'all': None, 'glass': pm == C.MAT['diel'], 'room': np.isin(pm, ROOM_MATS)}
    R = {}
    for name, m in regions.items():
        if m is not None and not m.any():
            continue
        mm = None if m is None else torch.as_tensor(m, device=p.device)
        R[name] = M.field_metrics(p[idx], fa[idx], fb[idx], mm)
    # floor-caustic patches: per light, pooled
    num = den = sq = sqd = 0.0
    for j, li in enumerate(idx):
        m = torch.as_tensor(cms[li], device=p.device)
        if not m.any():
            continue
        pp, a, b = p[li][m], fa[li][m], fb[li][m]
        t = 0.5 * (a + b)
        num += float((pp - t).abs().sum()); den += float(t.sum()); sq += float(((pp - a) * (pp - b)).sum()); sqd += float((a * b).sum())
    R['floor_caustic'] = {'rel_l1': num / den if den else None, 'rel_rms_debiased': math.sqrt(max(sq, 0) / sqd) if sqd else None}
    return R


def fit(root, fix, variant, seed, half=False):
    """half: the step-doubling convergence control (same seed, same recipe, STEPS / 2 steps; JSON only, no tables)."""
    out = root / 'C2F'; out.mkdir(parents=True, exist_ok=True)
    steps = STEPS // 2 if half else STEPS
    fn = out / f'fit_{fix}_{variant}_s{seed}{"_half" if half else ""}.json'
    if fn.exists():
        return
    st, s, fa, fb, _, _, cfgs = load(root, fix)
    gs = M.GeoState(st, dev)
    S = torch.as_tensor(s, device=dev); FA = torch.as_tensor(fa, device=dev); FB = torch.as_tensor(fb, device=dev)
    TGT = 0.5 * (FA + FB)
    exc = None
    if variant == 'exc':
        assert fix == 'S', 'EXC is defined on the ECRO layout of the dielectric fixture only'
        exc = torch.as_tensor(np.load(root / 'C' / 'exc.npz')['T'], device=dev)
    kw = {'use_single': variant != 'global', 'use_global': variant != 'local'}
    torch.manual_seed(seed)
    ff = M.FreeFactors(gs.N, seed).to(dev)
    opt = torch.optim.Adam(ff.parameters(), lr=1e-2)
    tr = list(range(NTRAIN)); ho = list(range(NTRAIN, NLIGHT))
    log = []; t0 = time.time(); run = []
    rng = np.random.default_rng(seed)
    for i in range(steps):
        lr = 1e-2 * (i + 1) / 200 if i < 200 else 1e-4 + 0.5 * (1e-2 - 1e-4) * (1 + math.cos(math.pi * (i - 200) / (steps - 200)))
        for g in opt.param_groups:
            g['lr'] = lr
        mb = torch.as_tensor(rng.choice(NTRAIN, BATCH, replace=False), device=dev)
        pred = M.apply_factors(ff.factors(), gs, S[mb], exc=exc, **kw)
        loss = M.loss_fn(pred, TGT[mb])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        run.append(float(loss))
        if (i + 1) % 1000 == 0:
            log.append({'step': i + 1, 'loss': float(np.mean(run)), 's': round(time.time() - t0, 1)}); run = []
    with torch.no_grad():
        p = torch.cat([M.apply_factors(ff.factors(), gs, S[i:i + 32], exc=exc, **kw) for i in range(0, NLIGHT, 32)])
    cms = caustic_masks(st, cfgs)
    R = {'fix': fix, 'variant': variant, 'seed': seed, 'steps': steps, 'half_control': half, 'fit_s': time.time() - t0, 'log': log,
         'train': metrics(p, FA, FB, st, cms, tr), 'heldout': metrics(p, FA, FB, st, cms, ho),
         'gpu_mem_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
         'loss_last_vs_prev_1000': log[-1]['loss'] / log[-2]['loss'] if len(log) > 1 else None, 'n_train_lights': NTRAIN, 'batch': BATCH}
    for li in ([] if half else SAVE_HELDOUT):
        tmp = out / f'tab_{fix}_{variant}_s{seed}_l{li}.tmp.npz'
        np.savez(tmp, T=p[li].cpu().numpy().astype(np.float32), sub=1); os.replace(tmp, out / f'tab_{fix}_{variant}_s{seed}_l{li}.npz')
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(R, indent=1)); os.replace(tmp, fn)
    print(json.dumps({'heldout': R['heldout']['all'], 'train': R['train']['all']}), flush=True)


def srcenc(root):
    out = root / 'C2F'; out.mkdir(parents=True, exist_ok=True)
    fn = out / 'srcenc_S.json'
    if fn.exists():
        return
    st, s, fa, fb, f1a, f1b, cfgs = load(root, 'S')
    T = np.load(root / 'C' / 'exc.npz')['T'].astype(np.float64)
    pm = np.asarray(st['pmat']); g = np.nonzero(pm == C.MAT['diel'])[0]
    ng = len(g); nc = C.SPH_NPHI * C.SPH_NZ
    # the EXC operator and this diagnostic are defined on the ECRO 8 x 4 sphere; C2_S always holds the ECRO layout
    assert ng == nc, f'srcenc needs the ECRO sphere layout ({nc} glass patches), got {ng}'
    s_g = s[:, g]
    per = []
    for li in range(NLIGHT):
        lin = (s_g[li] / M.OMEGA_COS[None, :, None]).reshape(-1, 3).astype(np.float64)
        bq = (T @ lin).reshape(nc, C.NB, 3)
        a, b = f1a[li].astype(np.float64), f1b[li].astype(np.float64)
        t = 0.5 * (a + b)
        sq = float(((bq - a) * (bq - b)).sum()); sqd = float((a * b).sum())
        # patch-level (bins summed): what the spatial distribution of the excursion output looks like regardless of direction bins
        bp, ap, bpb = bq.sum(1), a.sum(1), b.sum(1)
        sqp = float(((bp - ap) * (bp - bpb)).sum()); sqdp = float((ap * bpb).sum())
        per.append({'light': li, 'rel_l1': float(np.abs(bq - t).sum() / t.sum()), 'noise_rel_l1': float(0.5 * np.abs(a - b).sum() / t.sum()),
                    'rel_rms_debiased': math.sqrt(max(sq, 0) / sqd), 'patch_rel_rms_debiased': math.sqrt(max(sqp, 0) / sqdp),
                    'flux_ratio_exc_over_probe': float((bq * M.OMEGA_COS[None, :, None] / (2 * math.pi / C.NB)).sum() / (t * M.OMEGA_COS[None, :, None] / (2 * math.pi / C.NB)).sum())})
    keys = ['rel_l1', 'noise_rel_l1', 'rel_rms_debiased', 'patch_rel_rms_debiased', 'flux_ratio_exc_over_probe']
    R = {'per_light': per, 'median': {k: float(np.median([p[k] for p in per])) for k in keys}}
    tmp = Path(str(fn) + '.tmp'); tmp.write_text(json.dumps(R, indent=1)); os.replace(tmp, fn)
    print(json.dumps(R['median']), flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    if sys.argv[2] == 'fit':
        fit(root, sys.argv[3], sys.argv[4], int(sys.argv[5]), half=len(sys.argv) > 6 and sys.argv[6] == 'half')
    else:
        srcenc(root)
    sys.stdout.flush()
    os._exit(0)
