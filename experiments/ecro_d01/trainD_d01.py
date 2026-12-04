"""WL119A (D01) Stage D: learned feasibility with the ECRO86 operator family and recipe (model_d01.ECRO; 24k steps, Adam 1e-3 -> 1e-5
cosine, warmup 500, clip 10, one geometry with its 4 single-light targets per step, model86 loss), and Stage E table export.

  python trainD_d01.py ROOT train SEED [exc]     -> D/model_s<SEED>.pt, D/train_s<SEED>.json (field metrics on val / trainhq / src)
  python trainD_d01.py ROOT exportD SEED [exc]   -> learned tables of the Stage D image-evaluation configurations (+ the material-blind
                                                   substitute: the same frozen model with the sphere's material id set to opaque)
  python trainD_d01.py ROOT exportE SEED [exc]   -> learned tables of the Stage E frames (frozen checkpoint, state recomputed per frame)
                                                   + zero-input / superposition / scaling / non-negativity / determinism / revisit checks
                                                   and descriptive generator / application timings and memory
D01_DEV_STEPS (development only, never set by the chain) overrides the step count.
Data: ROOT/D_<split>/lt_<idx>_r<rep>.npz (stageC_d01 lighttab), splits train (512, r0), val (64, r0 r1), trainhq (32: train r0 + r1),
src (32 training geometries under held-out lights, r0 r1); E frames ROOT/E/lt_<frame>_r<rep>.npz."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import model_d01 as M  # noqa: E402
import plan_d01 as PL  # noqa: E402

dev = torch.device('cuda')
ROOM_MATS = (C.MAT['floor'], C.MAT['back'], C.MAT['left'], C.MAT['right'], C.MAT['ceiling'])   # the stationary receivers


class Item:
    def __init__(self, fa, fb=None, stfile=None):
        z = np.load(fa)
        st = np.load(stfile) if stfile is not None else z
        self.st = {k: st[k] for k in ('hit', 'dbin', 'cz', 'pc', 'pn', 'pt', 'parea', 'pmat')}
        self.s = z['s']; self.f = z['f']; self.cfg = json.loads(str(z['cfg']))
        self.fb = np.load(fb)['f'] if fb is not None else None

    def gs(self):
        return M.GeoState(self.st, dev)


def load_split(root, split):
    d = root / f'D_{split}'
    cfgs = json.loads((root / f'cfg_D_{split}.json').read_text())
    items = []
    for i in range(len(cfgs)):
        if split == 'train':
            items.append(Item(d / f'lt_{i:04d}_r0.npz'))
        elif split == 'trainhq':
            items.append(Item(root / 'D_train' / f'lt_{i:04d}_r0.npz', d / f'lt_{i:04d}_r1.npz'))
        else:
            items.append(Item(d / f'lt_{i:04d}_r0.npz', d / f'lt_{i:04d}_r1.npz'))
    return items


def caustic_mask(it):
    pc = np.asarray(it.st['pc']); floor = np.asarray(it.st['pmat']) == C.MAT['floor']
    if it.cfg['object']['kind'] != 'diel':
        return None
    m = np.zeros(len(pc), bool)
    for l in it.cfg['lights']:
        k = C.caustic_centre(it.cfg['object']['c'], l['pos'])
        m |= floor & (np.hypot(pc[:, 0] - k[0], pc[:, 2] - k[2]) <= 0.3)
    return m


@torch.no_grad()
def evaluate(model, items, exc):
    acc = {}
    for it in items:
        gs = it.gs()
        p = model(gs, torch.as_tensor(it.s, device=dev), exc=exc if it.cfg['object']['kind'] == 'diel' else None)
        fa = torch.as_tensor(it.f, device=dev); fb = torch.as_tensor(it.fb, device=dev) if it.fb is not None else None
        kind = it.cfg['object']['kind']
        pm = np.asarray(it.st['pmat'])
        regs = {'all': None, 'glass': pm == C.MAT['diel'], 'room': np.isin(pm, ROOM_MATS),
                'floor_caustic': caustic_mask(it)}
        for rn, m in regs.items():
            if m is not None and not m.any():
                continue
            mm = None if m is None else torch.as_tensor(m, device=dev)
            P_, A_ = (p, fa) if mm is None else (p[:, mm], fa[:, mm])
            B_ = (fb if mm is None else fb[:, mm]) if fb is not None else None
            for key in (f'{kind}/{rn}', f'any/{rn}'):
                a = acc.setdefault(key, {'num': 0.0, 'den': 0.0, 'sq': 0.0, 'sqd': 0.0, 'n': 0, 'nz': 0.0})
                t = A_ if B_ is None else 0.5 * (A_ + B_)
                a['num'] += float((P_ - t).abs().sum()); a['den'] += float(t.sum()); a['n'] += 1
                if B_ is not None:
                    a['sq'] += float(((P_ - A_) * (P_ - B_)).sum()); a['sqd'] += float((A_ * B_).sum()); a['nz'] += float(0.5 * (A_ - B_).abs().sum())
    out = {}
    for k, a in acc.items():
        out[k] = {'rel_l1': a['num'] / a['den'] if a['den'] else None, 'n': a['n'],
                  'rel_rms_debiased': math.sqrt(max(a['sq'], 0) / a['sqd']) if a['sqd'] else None,
                  'target_noise_rel_l1': a['nz'] / a['den'] if a['sqd'] else None}
    return out


def load_exc(root, use):
    return torch.as_tensor(np.load(root / 'C' / 'exc.npz')['T'], device=dev) if use else None


def train(root, seed, use_exc):
    out = root / 'D'; out.mkdir(parents=True, exist_ok=True)
    tag = f's{seed}' + ('_exc' if use_exc else '')
    if (out / f'train_{tag}.json').exists():
        return
    TR = M.TRAIN
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    items = load_split(root, 'train')
    data = [(it.gs(), torch.as_tensor(it.s, device=dev), torch.as_tensor(it.f, device=dev), it.cfg['object']['kind'] == 'diel') for it in items]
    print('loaded', len(items), round(time.time() - t0, 1), flush=True)
    exc = load_exc(root, use_exc)
    model = M.ECRO(dev).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=TR['lr'])
    steps, wu = int(os.environ.get('D01_DEV_STEPS', TR['steps'])), TR['warmup_steps']
    lr = lambda i: TR['lr'] * (i + 1) / wu if i < wu else TR['lr_final'] + 0.5 * (TR['lr'] - TR['lr_final']) * (1 + math.cos(math.pi * (i - wu) / max(steps - wu, 1)))
    rng = np.random.default_rng(seed); order = []; log = []; run = []; t0 = time.time()
    for i in range(steps):
        if not order:
            order = rng.permutation(len(data)).tolist()
        gs, s, f, isd = data[order.pop()]
        for g in opt.param_groups:
            g['lr'] = lr(i)
        loss = M.loss_fn(model(gs, s, exc=exc if isd else None), f)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), TR['clip']); opt.step()
        run.append(float(loss))
        if (i + 1) % 500 == 0:
            log.append({'step': i + 1, 'loss': float(np.mean(run)), 's': round(time.time() - t0, 1)}); run = []
            print(json.dumps(log[-1]), flush=True)
    train_s = time.time() - t0
    torch.save(model.state_dict(), out / f'model_{tag}.pt')
    model.eval()
    R = {'seed': seed, 'exc': use_exc, 'steps': steps, 'train_s': train_s, 'params': sum(p.numel() for p in model.parameters()), 'log': log,
         'gpu_mem_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20}
    for split in ('val', 'trainhq', 'src'):
        R[split] = evaluate(model, load_split(root, split), exc)
    tmp = out / f'train_{tag}.json.tmp'; tmp.write_text(json.dumps(R, indent=1)); os.replace(tmp, out / f'train_{tag}.json')
    print('FINAL', json.dumps({k: R[k] for k in ('val', 'trainhq', 'src')})[:2000], flush=True)


def load_model(root, tag):
    model = M.ECRO(dev).to(dev)
    model.load_state_dict(torch.load(root / 'D' / f'model_{tag}.pt', map_location=dev)); model.eval()
    return model


def substitute(gs):
    """Material-blind control: the same geometry state with the sphere's material id set to opaque (no glass, no EXC)."""
    g2 = M.GeoState.__new__(M.GeoState); g2.__dict__.update(gs.__dict__)
    g2.mat = gs.mat.clone(); g2.mat[gs.glass] = C.MAT['opaque']; g2.glass = gs.glass[:0]
    return g2


def savez(fn, **kw):
    tmp = Path(str(fn) + '.tmp.npz'); np.savez(tmp, **kw); os.replace(tmp, fn)


@torch.no_grad()
def exportD(root, seed, use_exc):
    tag = f's{seed}' + ('_exc' if use_exc else '')
    out = root / 'D'
    fn = out / f'exportD_{tag}.json'
    if fn.exists():
        return
    model = load_model(root, tag); exc = load_exc(root, use_exc)
    cfgs = json.loads((root / 'cfg_D_val.json').read_text())
    for v in PL.d_eval_configs(cfgs):
        it = Item(root / 'D_val' / f'lt_{v:04d}_r0.npz')
        gs = it.gs(); s = torch.as_tensor(it.s, device=dev); isd = it.cfg['object']['kind'] == 'diel'
        B = model(gs, s, exc=exc if isd else None)
        savez(out / f'tabL_{tag}_v{v}.npz', T=B.sum(0).cpu().numpy().astype(np.float32), sub=1)
        if isd:
            Bs = model(substitute(gs), s, exc=None)
            savez(out / f'tabLsub_{tag}_v{v}.npz', T=Bs.sum(0).cpu().numpy().astype(np.float32), sub=1)
    fn.write_text(json.dumps({'tag': tag, 'configs': PL.d_eval_configs(cfgs)}))


@torch.no_grad()
def exportE(root, seed, use_exc):
    tag = f's{seed}' + ('_exc' if use_exc else '')
    outE = root / 'E'
    fn = root / 'D' / f'exportE_{tag}.json'
    if fn.exists():
        return
    model = load_model(root, tag); exc = load_exc(root, use_exc)
    R = {'seed': seed, 'exc': use_exc}
    nf = len(json.loads((root / 'cfg_E.json').read_text()))
    timing = []; T0 = None
    for fi in range(nf):
        it = Item(outE / f'lt_{fi:04d}_r0.npz')
        gs = it.gs(); s = torch.as_tensor(it.s, device=dev); e = exc if it.cfg['object']['kind'] == 'diel' else None
        torch.cuda.synchronize(); t = time.perf_counter()
        f = model.factors(gs); torch.cuda.synchronize(); tg = time.perf_counter() - t
        t = time.perf_counter(); B = M.apply_factors(f, gs, s, exc=e); torch.cuda.synchronize(); ta = time.perf_counter() - t
        timing.append({'frame': fi, 'generator_s': tg, 'apply_s': ta})
        T = B.sum(0).cpu().numpy().astype(np.float32)
        savez(outE / f'tabL_{tag}_f{fi}.npz', T=T, sub=1)
        if fi == 0:
            T0 = T
            z = M.apply_factors(f, gs, torch.zeros_like(s), exc=e)
            sup = M.apply_factors(f, gs, s.sum(0, keepdim=True), exc=e)[0]
            sc = M.apply_factors(f, gs, 3.0 * s, exc=e)
            ref = B.sum(0).abs().max()
            R['contracts'] = {'zero_input_max': float(z.abs().max()), 'nonneg_min': float(B.min()),
                              'superposition_rel': float((sup - B.sum(0)).abs().max() / ref),
                              'scaling_rel': float((sc - 3 * B).abs().max() / (3 * B).abs().max()),
                              'n_lights': int(s.shape[0])}
    # revisit: frame 0 recomputed from its own geometry state after the whole sequence (frozen weights, no cached state)
    it = Item(outE / 'lt_0000_r0.npz'); gs = it.gs(); s = torch.as_tensor(it.s, device=dev)
    B0 = model(gs, s, exc=exc if it.cfg['object']['kind'] == 'diel' else None).sum(0).cpu().numpy()
    R['revisit_max_abs_rel'] = float(np.abs(B0 - T0).max() / max(np.abs(T0).max(), 1e-30))
    R['timing'] = timing
    R['timing_median'] = {k: float(np.median([t[k] for t in timing[1:]] or [timing[0][k]])) for k in ('generator_s', 'apply_s')}
    R['params'] = sum(p.numel() for p in model.parameters())
    R['state_bytes_per_frame'] = int(sum(v.nbytes for v in it.st.values()))
    R['peak_mem_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
    fn.write_text(json.dumps(R, indent=1))
    print(json.dumps(R)[:1500], flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1]); job = sys.argv[2]; seed = int(sys.argv[3]); use_exc = len(sys.argv) > 4 and sys.argv[4] == 'exc'
    {'train': train, 'exportD': exportD, 'exportE': exportE}[job](root, seed, use_exc)
    sys.stdout.flush()
    os._exit(0)
