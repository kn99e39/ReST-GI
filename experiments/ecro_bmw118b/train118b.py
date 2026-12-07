"""WL118B training wrapper around the unchanged WL114C trainer (train114c.main, F depth, VDEN recipe).

Two execution-level changes, nothing in the model, loss or recipe:

1. Target unit calibration k (fixed before training).  ECRO's output is linear in the source table s (model86.apply) and the
   OWN loss is relative, so a constant target scale changes nothing in the transport the model can represent; it only moves
   the initial operator gain.  On BMW27 the seeded initial model predicts ~157x the target (LR3: 0.70x), the zero-target
   cells carry 86 % of the loss and the trainer drives every output to zero within ~100 steps (dead model, gradients 1e-7).
   k = sum(initial prediction) / sum(target) over the training items, computed with the seeded initial model only (no
   training signal, no validation / test data).  Training targets (t2, th) are multiplied by k; at inference the model
   output is divided by k.
2. Lazy item loading.  train114c.Item keeps every item in host RAM (~28 GB here); this wrapper reads each item from disk when
   it is used, so the run does not depend on how much host RAM other jobs on the PC are holding.  Values are identical.

    python train118b.py <data_root> <aux.npz> <out_dir> [steps]
Writes <out_dir>/calibration118b.json (k and how it was computed) before calling train114c.main(..., 'F', 10202, RECIPE, steps)
(RECIPE = env WL118B_RECIPE, default VDEN).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_lr3_114c'))
import train114c as TC  # noqa: E402

T, M, DEV = TC.T, TC.M, TC.DEV
SEED, DEPTH = 10202, 'F'
RECIPE = os.environ.get('WL118B_RECIPE', 'VDEN')         # a train114c.RECIPES name; VDEN unless stated
K = [1.0]
MASK = os.environ.get('WL118B_MASK', '')                  # 'structural': drop known-zero patches from the loss (diagnostic arm)
COORD = os.environ.get('WL118B_COORD', '')               # 'lr3': affine map of the generator's position input (diagnostic arm)
LR3_GEOMETRY = HERE.parent.parent / 'results' / 'ecro_lr3_114a' / 'primary' / 'data' / 'geometry.npz'
CALIB = os.environ.get('WL118B_CALIB', 'total')         # 'total': k only (sum rule); 'paths': k and global-area scale c_g
GAREA = os.environ.get('WL118B_GAREA', '')               # 'lr3': global-term area weights x (LR3 total area / BMW total area)
TERMS = os.environ.get('WL118B_TERMS', '')
SINGLE_FIRST = os.environ.get('WL118B_SINGLE_FIRST', '')   # integer S: optimise only the single OWN term for steps <= S (arm S-b)
GDETACH = os.environ.get('WL118B_GDETACH', '')             # '1': the global term's gradient does not reach the shared trunk (arm S-a)               # 'single' | 'global': optimise only that OWN term (diagnostic arm)
WARMUP = os.environ.get('WL118B_WARMUP', '')              # integer: override train102 TR['warmup'] (diagnostic arm)
STRUCTURAL_MATERIAL = ('Emit',)                            # the scene light quad: black one-sided diffuse (reflectance 0)


def structural_zero(root):
    """Patches whose physical target is identically zero by material (a priori): the black emitter quad (its BSDF reflects
    nothing). Glass is not included: thin-dielectric reflection gives it nonzero targets. Returns a bool [N] numpy array."""
    spec = json.loads((Path(root) / 'geometry.json').read_text())['objects_spec']
    bad = np.array([o['object'].split('__')[-1] in STRUCTURAL_MATERIAL for o in spec])
    pobj = np.load(Path(root) / 'geometry.npz')['pobj']
    return bad[pobj]


def coord_map(root):
    """Uniform scale + shift of patch centres so that their mean and RMS radius equal LR3's (WL114A geometry). Only the
    generator input (model86.factors: gs.cen * 0.5) sees it; form factors, areas and apply() keep the true geometry."""
    def stats(c):
        m = c.mean(0)
        return m, float(np.sqrt(((c - m) ** 2).sum(1).mean()))
    mb, rb = stats(np.load(Path(root) / 'geometry.npz')['pc'].astype(np.float64))
    ml, rl = stats(np.load(LR3_GEOMETRY)['pc'].astype(np.float64))
    return {'scale': rl / rb, 'bmw_mean': mb.tolist(), 'bmw_rms': rb, 'lr3_mean': ml.tolist(), 'lr3_rms': rl}


def install_coord(cm):
    orig = T.input_state
    sc = cm['scale']; mb = torch.tensor(cm['bmw_mean'], device=DEV, dtype=torch.float32); ml = torch.tensor(cm['lr3_mean'], device=DEV, dtype=torch.float32)

    def input_state(gs):
        g0 = orig(gs)
        gi = type('GI', (), {})()
        gi.__dict__.update(g0.__dict__)
        gi.cen = (gs.cen - mb) * sc + ml
        return gi
    T.input_state = input_state


def garea_factor(root):
    return float(np.load(LR3_GEOMETRY)['parea'].astype(np.float64).sum() / np.load(Path(root) / 'geometry.npz')['parea'].astype(np.float64).sum())


def install_garea(c):
    """model86.ECRO.apply with the area weights of the global term (its only use of gs.area) multiplied by c: an exact
    reparametrisation of the global encoder Q (Q -> c Q); the generator input log(area) is not affected."""
    orig = M.ECRO.apply
    if getattr(orig, '_wl118b', False):
        return

    def apply(self, f, gs, s, **kw):
        a0 = gs.area
        gs.area = a0 * c
        try:
            return orig(self, f, gs, s, **kw)
        finally:
            gs.area = a0
    apply._wl118b = True
    M.ECRO.apply = apply


def masked_own_losses(keep):
    from loss114c import own_den

    def f(a, b, t2, th, gfloor):
        t = t2 + th
        den = own_den(t, gfloor)
        w = keep.view(1, -1, 1, 1).to(a.dtype)
        n = w.sum() * a.shape[0] * a.shape[2] * a.shape[3]
        m = lambda x: (x * w).sum() / n
        return [m(((a + b - t) / den) ** 2), m(((a - t2) / den) ** 2), m(((b - th) / den) ** 2)], den
    return f


class LazyItem:
    def __init__(self, path, depth):
        self.path, self.gk = str(path), ('fh' if depth == 'D6' else 'fhF')

    def tensors(self):
        z = np.load(self.path)
        s, f2, fh = z['s'], z['f2'], z[self.gk]
        if 'f2b' in z.files:
            f2 = .5 * (f2 + z['f2b']); fh = .5 * (fh + z[self.gk + 'b'])
        return [torch.as_tensor(s, device=DEV), torch.as_tensor(f2, device=DEV) * K[0], torch.as_tensor(fh, device=DEV) * K[0]]


def calibrate_paths(root):
    """Per-path initial-gain calibration with the seeded initial model (no training signal): k = A / T2 makes the single
    path's summed initial prediction equal its summed target, c_g = k * TH / B (global-term area weights x c_g, an exact
    reparametrisation of the global encoder) does the same for the global path. A, B: summed single / global predictions;
    T2, TH: summed single / global targets over the training items."""
    torch.manual_seed(SEED); np.random.seed(SEED)
    gs, rows = T.geostate(root); gin = T.input_state(gs)
    model = M.ECRO().to(DEV); model.mat_states = rows
    files = sorted((root / 'train').glob('g*.npz'))
    A = B = T2 = TH = 0.0
    K[0] = 1.0
    with torch.no_grad():
        f = model.factors(gin)
        for p in files:
            s, t2, th = LazyItem(p, DEPTH).tensors()
            A += float(model.apply(f, gs, s, use_global=False).double().sum()); B += float(model.apply(f, gs, s, use_single=False).double().sum())
            T2 += float(t2.double().sum()); TH += float(th.double().sum())
    del model, f
    torch.cuda.empty_cache()
    k = A / T2
    return {'k': k, 'c_g': k * TH / B, 'A': A, 'B': B, 'T2': T2, 'TH': TH, 'train_items': len(files)}


def calibrate(root):
    torch.manual_seed(SEED); np.random.seed(SEED)
    gs, rows = T.geostate(root); gin = T.input_state(gs)
    model = M.ECRO().to(DEV); model.mat_states = rows
    files = sorted((root / 'train').glob('g*.npz'))
    num = den = 0.0
    with torch.no_grad():
        f = model.factors(gin)
        for p in files:
            s, t2, th = LazyItem(p, DEPTH).tensors()
            num += float((model.apply(f, gs, s)).double().sum()); den += float((t2 + th).double().sum())
    del model, f
    torch.cuda.empty_cache()
    return num / den, len(files)


def main(root, auxp, out, steps=None):
    root, out = Path(root), Path(out); out.mkdir(parents=True, exist_ok=True)
    cp = out / 'calibration118b.json'
    if CALIB == 'paths':
        if not cp.exists():
            t0 = time.perf_counter(); rec = calibrate_paths(root)
            rec.update(rule='per-path initial gain: k = A/T2, c_g = k TH/B (calibrate_paths)', seed=SEED, seconds=time.perf_counter() - t0)
            cp.write_text(json.dumps(rec, indent=1))
        rec = json.loads(cp.read_text())
        assert 'c_g' in rec, 'calibration file is not a per-path calibration'
        K[0] = rec['k']
        install_garea(rec['c_g'])
    elif cp.exists():
        K[0] = json.loads(cp.read_text())['k']
    else:
        t0 = time.perf_counter(); k, n = calibrate(root); K[0] = k
        cp.write_text(json.dumps({'k': k, 'rule': 'sum(seeded initial prediction) / sum(target) over the training items',
                                  'train_items': n, 'seed': SEED, 'seconds': time.perf_counter() - t0}, indent=1))
    print('CALIBRATION_K', K[0], flush=True)
    TC.Item = LazyItem
    arm = {'recipe': RECIPE, 'calib': CALIB, 'mask': MASK or None, 'warmup': int(WARMUP) if WARMUP else T.TR['warmup']}
    if MASK == 'structural':
        z = structural_zero(root)
        TC.own_losses = masked_own_losses(torch.as_tensor(~z, device=DEV))
        arm['masked_patches'] = int(z.sum())
    elif MASK:
        raise SystemExit('unknown WL118B_MASK ' + MASK)
    if SINGLE_FIRST:
        assert not TERMS and not MASK
        S_ = int(SINGLE_FIRST)
        base = TC.own_losses
        cnt = [0]

        def own_single_first(a, b, t2, th, gfloor):
            ls, den = base(a, b, t2, th, gfloor)
            if a.requires_grad:
                cnt[0] += 1
            if cnt[0] <= S_:
                ls = [ls[0].detach() * 0.0, ls[1], ls[2].detach() * 0.0]
            return ls, den
        TC.own_losses = own_single_first
        arm['single_first_steps'] = S_
    if GDETACH == '1':
        Fn = torch.nn.functional

        def factors(self, gs):
            """model86.ECRO.factors, with head_Q / head_P fed by a detached trunk: identical values; the global term's
            gradient reaches only its own heads."""
            N = gs.N
            Ft = self.form_factors(gs)
            opn = 1.0 - Ft.sum(1, keepdim=True)
            x = torch.cat([gs.cen * 0.5, gs.nrm, gs.tan, torch.log(gs.area).view(N, 1) + 3.0, self.mat_mlp(self.mat_states[gs.mat]), opn], 1)
            t = self.inp(x)
            for l in range(self.rounds):
                m = Ft @ self.msg[l](t)
                gm = self.glb[l](t).mean(0, keepdim=True).expand(N, -1)
                t = t + self.upd[l](torch.cat([t, m, gm], 1))
            NB = M.NB
            be = torch.cat([self.bin_dirs, self.bin_emb], 1)
            tb = torch.cat([t.view(N, 1, -1).expand(N, NB, -1), be.view(1, NB, 16).expand(N, NB, 16)], 2)
            c = Fn.softplus(self.head_c(tb)).view(N, NB, 3, self.R)
            a = Fn.softplus(self.head_a(tb)).view(N, NB, 3, self.R)
            td = t.detach()
            Q = Fn.softplus(self.head_Q(td)).view(N, 3, self.RHO, self.R)
            Pm = Fn.softplus(self.head_P(td)).view(N, 3, self.R, self.RHO)
            return {'c': c, 'a': a, 'Q': Q, 'P': Pm}
        M.ECRO.factors = factors
        arm['global_detach'] = True
    if GAREA == 'lr3':
        arm['garea'] = garea_factor(root)
        install_garea(arm['garea'])
    elif GAREA:
        raise SystemExit('unknown WL118B_GAREA ' + GAREA)
    if TERMS:
        assert TERMS in ('single', 'global') and not MASK
        keep_i = 1 if TERMS == 'single' else 2
        base = TC.own_losses

        def own_terms(a, b, t2, th, gfloor):
            ls, den = base(a, b, t2, th, gfloor)
            return [l if i == keep_i else l.detach() * 0.0 for i, l in enumerate(ls)], den
        TC.own_losses = own_terms
        arm['terms'] = TERMS
    if COORD == 'lr3':
        arm['coord'] = coord_map(root)
        install_coord(arm['coord'])
    elif COORD:
        raise SystemExit('unknown WL118B_COORD ' + COORD)
    if WARMUP:
        T.TR['warmup'] = int(WARMUP)
    (out / 'arm118b.json').write_text(json.dumps(arm, indent=1))
    print('ARM', arm, flush=True)
    TC.main(root, auxp, out, DEPTH, SEED, RECIPE, steps)


if __name__ == '__main__':
    main(*sys.argv[1:])
