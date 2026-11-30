"""WL114C focused tests (run on the training machine before any primary run).
  python test114c.py DATA_ROOT AUX_NPZ MANIFEST_JSON WORK_DIR [WL114B_V0_STEPS_JSONL]
T1 exact loss: loss114c.own_losses(g = 0.05) == train102's inline expression (bitwise) on real items and random positive predictions
T2 zero-target denominator: den of an all-zero (light, patch, channel) == g x light table mean, for g in {0.05, 0.5}
T3 positive weighting: for patches with bin mean >= 10 x the light mean, VDEN / ORIG weight ratio in [0.83, 1]; zero-target ratio 1/100
T4 numerical validity: min light table mean > 0 on every train / val item, both depths; losses finite for both floors on all items
T5 dataset identity: sha256 of every dataset file == the WL114A manifest
T6 matched initialisation: init state hash identical for D6 / F of the same seed, different across seeds
T7 deterministic item order: train114c's order == train102's (rng = default_rng(seed), permutation per epoch, pop from the end)
T8 ORIG reproduces the WL114B V0 per-step losses (same machine / torch) for the first 40 steps (if the jsonl is given)
T9 checkpoint / resume: 40 steps straight == 20 steps + resume + 20 steps (final state max |diff|, step-log losses)
T10 inference semantics: the saved model.pt loads into an unchanged model86.ECRO, 735,664 parameters, apply() output finite and >= 0
"""
import hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_lr3_102'))
os.environ.pop('WL102_AREA_FLOOR', None)
import train102 as T  # noqa: E402
import train114c as C  # noqa: E402
from loss114c import own_losses, own_den  # noqa: E402

data, auxp, manp, work = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]); work.mkdir(parents=True, exist_ok=True)
v0 = Path(sys.argv[5]) if len(sys.argv) > 5 else None
R = {}
dev = C.DEV
items = sorted((data / 'train').glob('g*.npz'))[:6] + sorted((data / 'val').glob('g*.npz'))[:2]
g = torch.Generator(device='cpu').manual_seed(0)
ok1 = True
for p in items:
    it = C.Item(p, 'F'); s, t2, th = it.tensors()
    a = (torch.rand(t2.shape, generator=g) * t2.mean().cpu() * 2).to(dev); b = (torch.rand(th.shape, generator=g) * th.mean().cpu() * 2).to(dev)
    t = t2 + th; den = t.mean(2, keepdim=True) + .05 * t.mean(dim=(1, 2, 3), keepdim=True)
    ref = [(((a + b - t) / den) ** 2).mean(), (((a - t2) / den) ** 2).mean(), (((b - th) / den) ** 2).mean()]
    mine, _ = own_losses(a, b, t2, th, 0.05)
    ok1 &= all(torch.equal(x, y) for x, y in zip(ref, mine))
R['T1_exact_loss'] = ok1
it = C.Item(items[0], 'F'); s, t2, th = it.tensors(); t = t2 + th
zm = (t.sum(2) <= 0)                                                     # (L, N, C) all-zero over bins
ok2 = True
for gf in (0.05, 0.5):
    d = own_den(t, gf)[:, :, 0, :]; lm = t.mean(dim=(1, 2, 3))
    ok2 &= bool(torch.allclose(d[zm], (gf * lm[:, None, None].expand_as(d))[zm], rtol=0, atol=0))
R['T2_zero_den'] = ok2
bm = t.mean(2); lm = t.mean(dim=(1, 2, 3))[:, None, None]
bright = bm >= 10 * lm
w = lambda gf: 1 / own_den(t, gf)[:, :, 0, :] ** 2
ratio = (w(0.5) / w(0.05))
R['T3_bright_ratio_range'] = [float(ratio[bright].min()), float(ratio[bright].max())]
R['T3_zero_ratio'] = float(ratio[zm].mean()) if zm.any() else None
R['T3_ok'] = bool(ratio[bright].min() >= 0.83 and ratio[bright].max() <= 1.0 and abs(R['T3_zero_ratio'] - 0.01) < 1e-6)
mins = []; fin = True
for split in ('train', 'val'):
    for p in sorted((data / split).glob('g*.npz')):
        for dep in ('D6', 'F'):
            it = C.Item(p, dep); s, t2, th = it.tensors(); t = t2 + th
            mins.append(float(t.mean(dim=(1, 2, 3)).min()))
            for gf in (0.05, 0.5):
                l, _ = own_losses(torch.zeros_like(t2), torch.zeros_like(th), t2, th, gf); fin &= all(bool(torch.isfinite(x)) for x in l)
R['T4_min_light_mean'] = min(mins); R['T4_ok'] = bool(min(mins) > 0 and fin)
man = json.loads(manp.read_text())['dataset']; bad = []
inputs = [r for r in man if r.startswith(('train/', 'val/')) or r in ('geometry.npz', 'geometry.json')]   # every file training reads
for rel in inputs:
    p = data / rel
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != man[rel]:
        bad.append(rel)
R['T5_training_input_files_checked'] = len(inputs); R['T5_mismatch'] = bad; R['T5_ok'] = not bad
R['T5_non_input_files_absent'] = [r for r in man if r not in inputs and not (data / r).exists()]   # e.g. generation timing json, test split


def init_hash(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    gs, rows = T.geostate(data); m = C.M.ECRO().to(dev); m.mat_states = rows
    return C.sha_state(m)


h = {(dep, sd): init_hash(sd) for sd in (10202, 10203) for dep in ('D6', 'F')}   # depth does not enter construction
R['T6_ok'] = h[('D6', 10202)] == h[('F', 10202)] and h[('D6', 10203)] == h[('F', 10203)] and h[('D6', 10202)] != h[('D6', 10203)]
R['T6_init_sha'] = {f'{k[0]}_{k[1]}': v[:16] for k, v in h.items()}
rng = np.random.default_rng(10202); order = []; seq = []
for _ in range(300):
    if not order:
        order = rng.permutation(128).tolist()
    seq.append(order.pop())
rng2 = np.random.default_rng(10202); ref = []
while len(ref) < 300:
    ref += rng2.permutation(128).tolist()[::-1]
R['T7_ok'] = seq == ref[:300]
py = sys.executable


def run(out, steps, env=None, recipe='ORIG', depth='D6', seed=10202):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run([py, '-B', str(HERE / 'train114c.py'), str(data), auxp, str(out), depth, str(seed), recipe, str(steps)],
                          env=e, capture_output=True, text=True)


if v0 is not None and v0.exists():
    o = work / 't8_orig'
    if not (o / 'training.json').exists():
        r = run(o, 40); assert r.returncode == 0, r.stderr[-2000:]
    mine = [json.loads(l)['losses'] for l in open(o / 'steps.jsonl')][:40]
    ref = [json.loads(l)['losses'] for l in open(v0)][:40]
    md = max(abs(x - y) / max(abs(y), 1e-30) for a, b in zip(mine, ref) for x, y in zip(a, b))
    R['T8_max_rel_loss_diff_40_steps'] = md; R['T8_ok'] = md <= 1e-5
else:
    R['T8_ok'] = None
oa, ob = work / 't9_straight', work / 't9_resume'
for o in (oa, ob):
    for f in ('training.json', 'resume.pt', 'steps.jsonl', 'model.pt'):
        if (o / f).exists():
            (o / f).unlink()
ra = run(oa, 40, recipe='VDEN', depth='F'); assert ra.returncode == 0, ra.stderr[-2000:]
rb1 = run(ob, 40, {'WL114C_CKPT_EVERY': '20', 'WL114C_STOP_AT': '20'}, recipe='VDEN', depth='F'); assert rb1.returncode == 3, (rb1.returncode, rb1.stderr[-2000:])
rb2 = run(ob, 40, {'WL114C_CKPT_EVERY': '20'}, recipe='VDEN', depth='F'); assert rb2.returncode == 0, rb2.stderr[-2000:]
sa = torch.load(oa / 'model.pt', map_location='cpu'); sb = torch.load(ob / 'model.pt', map_location='cpu')
R['T9_max_abs_param_diff'] = max(float((sa[k] - sb[k]).abs().max()) for k in sa)
la = [json.loads(l)['losses'] for l in open(oa / 'steps.jsonl')]; lb = [json.loads(l)['losses'] for l in open(ob / 'steps.jsonl')]
R['T9_steplog_lines'] = [len(la), len(lb)]
R['T9_max_rel_loss_diff'] = max(abs(x - y) / max(abs(x), 1e-30) for a, b in zip(la, lb) for x, y in zip(a, b))
R['T9_ok'] = len(la) == len(lb) == 40 and R['T9_max_rel_loss_diff'] <= 1e-3 and R['T9_max_abs_param_diff'] <= 1e-4
gs, rows = T.geostate(data); m = C.M.ECRO().to(dev); m.mat_states = rows; m.load_state_dict(sb); m.eval()
with torch.no_grad():
    it = C.Item(items[0], 'F'); s, _, _ = it.tensors(); B = m.apply(m.factors(gs), gs, s)
R['T10_ok'] = bool(sum(x.numel() for x in m.parameters()) == 735664 and torch.isfinite(B).all() and (B >= 0).all())
R['all_ok'] = all(v for k, v in R.items() if k.endswith('_ok') and v is not None)
json.dump(R, open(work / 'tests114c.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
