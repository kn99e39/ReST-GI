"""WL116 Stage D training of ECRO-CARM (protocol stage_D, frozen).

  python train116.py ROOT ARM [STEPS]     ARM in CAM1 (seed 11330001), CAM2 (seed 11330002)
The WL115 CAR recipe unchanged (train113 OWN losses on D114 dense / coarse and D115 children, Adam 1e-3 -> 1e-5 cosine, warm-up 500,
clip 10, 24,000 steps, final step) + one OWN-form loss (squared relative error normalised by the per-patch target mean + 0.05 x global
mean, as train113.own) on the predicted child basis moments T16 x E_U[M h_j] against the D116 moments. Initialisation of every ECRO-CAR
parameter must equal CAR1 / CAR2's (constructed first with the same seed): STOP_INIT_MISMATCH otherwise. Final checkpoint, no selection.
"""
import hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / 'ecro_sr115', HERE.parent / 'ecro_fd114', HERE.parent / 'ecro_sss113', HERE.parent / 'ecro86', HERE.parent / 'ecro_material100'):
    sys.path.insert(0, str(d))
import common116 as C  # noqa: E402
import train115 as T5  # noqa: E402
import train113 as TR  # noqa: E402
import model115 as MC  # noqa: E402
import model116 as MM  # noqa: E402
import stageC116 as SC  # noqa: E402
import common100 as C100  # noqa: E402

DEV = TR.DEV
CHILD = T5.CHILD
D114, D115 = T5.D114, C.WL115_ROOT / 'stageC' / 'd115'


class Item(T5.Item):
    def __init__(self, p114, p115, p116, val=False):
        super().__init__(p114, p115, val)
        self.p116 = p116; self.val = val
        with np.load(p116) as y:
            pids = y['pids']
        z = np.load(p115)
        assert np.array_equal(pids, z['pids']), 'D116 support differs from D115'

    def moments(self):
        with np.load(self.p116) as y:
            pids = y['pids']; m = y['m']; mb = y['mb'] if self.val else None
        loc = -np.ones(1270, np.int64); loc[pids] = np.arange(len(pids))
        ip = loc[self.act_pid]; fi = CHILD[self.act_sub]
        g = lambda a: a[:, ip[:, None], fi].astype(np.float32)                     # [L, A, 16, NB, 3, J]
        mm = g(m) if mb is None else 0.5 * (g(m) + g(mb))
        return torch.as_tensor(mm, device=DEV)


def own_m(p, t, mask):
    """train113.own form for one target (squared relative error; den = per-patch mean + 0.05 global mean over the child moments)."""
    mm = mask[..., None, None].float()
    red = tuple(range(2, t.dim()))
    tm = t.sum(-1, keepdim=True)                                                    # sum_j m_j = the child mean (partition of unity)
    pm = (tm * mm).sum(red, keepdim=True) / mm.sum(red, keepdim=True).clamp(min=1)
    gm = (tm * mm).sum(tuple(range(1, t.dim())), keepdim=True) / mm.sum(tuple(range(1, t.dim())), keepdim=True).clamp(min=1)
    den = pm + 0.05 * gm
    nrm = (mm.expand_as(t)).sum().clamp(min=1)
    return ((((p - t) / den) ** 2) * mm).sum() / nrm


def forward(model, gs, s):
    f = model.factors(gs)
    Ba, Bsa, Bca = model.outputs_car(f, gs, s, use_global=False)
    Bb, Bsb, Bcb = model.outputs_car(f, gs, s, use_single=False)
    return f, Ba, Bb, Bsa, Bsb, Bca, Bcb


@torch.no_grad()
def evaluate(model, items):
    e = np.zeros(2); t = np.zeros(2)
    for it in items:
        gs, s, c, sb, ch = it.tensors()
        f, a, b, sa, sbb, ca, cb = forward(model, gs, s)
        m = it.moments(); mk = ch[2][..., None, None].float()
        p = model.moments(ca + cb, f['g_ch'])
        e[0] += float(((p - m).abs() * mk).sum()); t[0] += float((m.abs() * mk).sum())
        # profile part only: moments relative to the child mean (removes the T16 error)
        pr = p / (ca + cb).unsqueeze(-1).clamp(min=1e-12); tr = m / m.sum(-1, keepdim=True).clamp(min=1e-12)
        e[1] += float(((pr - tr).abs() * mk).sum()); t[1] += float((tr.abs() * mk).sum())
    base = T5.evaluate(model, items)
    base.update({'moment_rel_l1': float(e[0] / max(t[0], 1e-20)), 'profile_rel_l1': float(e[1] / max(t[1], 1e-20))})
    return base


def noise_floor_m(items):
    e = 0.; t = 0.
    for it in items:
        with np.load(it.p116) as y:
            pids = y['pids']; a = y['m'].astype(np.float32); b = y['mb'].astype(np.float32)
        loc = -np.ones(1270, np.int64); loc[pids] = np.arange(len(pids))
        ip = loc[it.act_pid]; fi = CHILD[it.act_sub]
        a = a[:, ip[:, None], fi]; b = b[:, ip[:, None], fi]
        e += float(np.abs(a - b).sum()) / 2; t += float((0.5 * np.abs(a + b)).sum())
    return {'moment_half_noise_rel_l1': e / max(t, 1e-20)}


def param_sha(params):
    return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in params)).hexdigest()


def main(root, arm, steps=None):
    root = Path(root); seed = C.ARM_SEEDS[arm]
    rung = SC.selection()
    P = dict(TR.P, seed=seed)
    steps = int(steps or C.dv(P['steps'], 200))
    # reference initialisation of ECRO-CAR with the same seed
    torch.manual_seed(seed); np.random.seed(seed)
    ref = MC.ECROCAR()
    ref_sha = param_sha(ref.parameters()); del ref
    torch.manual_seed(P['seed']); np.random.seed(P['seed'])
    model = MM.ECROCARM(rung)
    init_file = root / 'stageD' / 'init' / f'init_{arm}_{rung}.pt'          # execution fix: initialisation written by the controls' torch
    if init_file.exists():
        man = json.loads((root / 'stageD' / 'init' / 'init_manifest.json').read_text())[f'{arm}_{rung}']
        assert C.sha(init_file) == man['sha256'], 'STOP_INIT_FILE_HASH'
        model.load_state_dict(torch.load(init_file, map_location='cpu'))
        ref_sha = man['car_ref_sha256']
        print('INIT_FROM_FILE', init_file.name, man['sha256'][:12], flush=True)
    model = model.to(DEV)
    car_params = [p for n_, p in model.named_parameters() if not n_.startswith('head_m')]
    init_match = param_sha(car_params) == ref_sha
    shared = [p for n_, p in model.named_parameters() if not (n_.startswith('head_r') or n_ == 'child_emb' or n_.startswith('head_m'))]
    bref = json.loads((C.WL114_ROOT / 'stageC' / ('B1' if arm == 'CAM1' else 'B2') / 'training.json').read_text())
    shared_match = param_sha(shared) == bref['init_param_sha256']
    print('INIT_CAR_MATCH', init_match, 'INIT_SHARED_MATCH_B', shared_match, flush=True)
    assert (init_match and shared_match) or C.DEV, 'STOP_INIT_MISMATCH'
    model.mat_states = torch.as_tensor(C100.materials('sss'), device=DEV)
    dd = root / 'stageD' / 'd116'
    trn = [f'g{i:05d}.npz' for i in range(C.dv(192, 6))]; van = [f'g{i:05d}.npz' for i in range(C.dv(16, 2))]
    train = [Item(D114 / 'train' / n, D115 / 'train' / n, dd / 'train' / n) for n in trn]
    val = [Item(D114 / 'val' / n, D115 / 'val' / n, dd / 'val' / n, val=True) for n in van]
    count = sum(x.numel() for x in model.parameters())
    out = root / 'stageD' / arm; out.mkdir(parents=True, exist_ok=True)
    opt = torch.optim.Adam(model.parameters(), lr=P['lr']); rng = np.random.default_rng(P['seed']); order = []; log = []; run = []
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    print('TRAIN_START', arm, seed, rung, count, len(train), flush=True)
    for step in range(steps):
        if not order:
            order = rng.permutation(len(train)).tolist()
        it = train[order.pop()]
        lr = P['lr'] * (step + 1) / P['warmup'] if step < P['warmup'] else \
            P['lr_final'] + .5 * (P['lr'] - P['lr_final']) * (1 + math.cos(math.pi * (step - P['warmup']) / max(steps - P['warmup'], 1)))
        for g in opt.param_groups:
            g['lr'] = lr
        gs, s, c, sb, ch = it.tensors()
        mt = it.moments()
        f, a, b, sa, sbb, ca, cb = forward(model, gs, s)
        losses = TR.own(a, b, *c) + TR.own(sa, sbb, *sb) + TR.own(ca, cb, *ch) + [own_m(model.moments(ca + cb, f['g_ch']), mt, ch[2])]
        loss = sum(losses); assert torch.isfinite(loss), 'STOP_NONFINITE_LOSS'
        opt.zero_grad(set_to_none=True); loss.backward()
        nrm = torch.nn.utils.clip_grad_norm_(model.parameters(), P['clip']); assert torch.isfinite(nrm), 'STOP_NONFINITE_GRADIENT'
        opt.step(); run.append([float(x.detach()) for x in losses])
        if (step + 1) % 500 == 0 or step + 1 == steps:
            row = {'step': step + 1, 'losses': np.mean(run, 0).tolist(), 'seconds': time.perf_counter() - t0}; run = []
            if (step + 1) % 4000 == 0 or step + 1 == steps:
                row['val'] = evaluate(model, val)
            log.append(row); print(json.dumps(row), flush=True)
    torch.cuda.synchronize(); train_s = time.perf_counter() - t0
    ck = out / 'model.pt'; torch.save(model.state_dict(), ck)
    C.jd({'arm': arm, 'seed': seed, 'rung': rung, 'steps': steps, 'params': count, 'init_car_matches_CAR': init_match, 'init_shared_matches_B': shared_match,
          'train_s': train_s, 'peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'log': log, 'validation': evaluate(model, val),
          'target_noise': dict(T5.noise_floor(val), **noise_floor_m(val)), 'checkpoint_sha256': C.sha(ck), 'recipe': P, 'torch': torch.__version__,
          'gpu': torch.cuda.get_device_name(0)}, out / 'training.json')
    print('TRAIN_COMPLETE', arm, train_s, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
    sys.stdout.flush(); os._exit(0)
