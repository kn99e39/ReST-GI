"""WL132 Amendment 4, B6 numerical-reproducibility probe (legacy stack: external/8dna26/.venv-cu128, Mitsuba 3.5.1, torch 2.8).

Qualification instrumentation only: imports the frozen WL126D code (render126d) and the frozen B6 helper (regress132_auth126d)
unchanged and records what they compute. Nothing frozen is written; every output goes under --out.

Modes (one process = one launch):
  I  the B6 replay path: regress132_auth126d's per-view sequence (render126d.build -> Chain.inputs -> view_tables twice), all
     tables of both evaluations saved, plus content hashes of every intermediate state (banks, couplings, sender inputs, physical
     halves, deliveries).
  H  the historical WL126D driver: render126d.run_view (the exact function that wrote results/dft126d/stageD/tables) into a
     scratch root (refs / masks copied from the primary Stage D folder so that no reference is re-rendered), under a Throttle
     control file {"duty": 1.0, "torch_memory_fraction": FRACTION}; WL126D's primary run used duty 0.5 and fraction 0.4 (stored
     view records). Its own tables npz are the H output; the cached build state is hashed after each view.

Options: --views (default all 7, protocol order), --fraction (H: control-file memory fraction, default 0.4; I: INT132_TORCH_MEM_
FRACTION is read by the helper itself), --det (diagnostic control: torch.use_deterministic_algorithms(True, warn_only=True) and
CUBLAS_WORKSPACE_CONFIG=:4096:8 set before any CUDA work; not the B6 execution mechanism).

  python a4_b6_probe.py --mode I --out DIR [--views ...] [--det]
  python a4_b6_probe.py --mode H --out DIR [--views ...] [--fraction 0.4]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=('I', 'H'))
ap.add_argument('--out', required=True)
ap.add_argument('--views', nargs='*')
ap.add_argument('--fraction', type=float, default=0.4)
ap.add_argument('--det', action='store_true')
A_ = ap.parse_args()
if A_.det:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import regress132_auth126d as A  # noqa: E402  (imports render126d as A.R; frozen, unchanged)

R = A.R
OUT = Path(A_.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)


def h_arr(x):
    """sha256 of an array / tensor (sparse CSR: crow, col, values) with dtype and shape."""
    if isinstance(x, torch.Tensor):
        if x.layout == torch.sparse_csr:
            return h_arr([x.crow_indices(), x.col_indices(), x.values()])
        x = x.detach().cpu().numpy()
    if isinstance(x, (list, tuple)):
        hh = hashlib.sha256()
        for e in x:
            hh.update(h_arr(e).encode())
        return hh.hexdigest()
    if isinstance(x, dict):
        hh = hashlib.sha256()
        for k in sorted(x, key=str):
            hh.update(str(k).encode()); hh.update(h_arr(x[k]).encode())
        return hh.hexdigest()
    a = np.ascontiguousarray(np.asarray(x))
    hh = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    if a.dtype == object:
        hh.update(repr(a.tolist()).encode())
    else:
        hh.update(a.tobytes())
    return hh.hexdigest()


def obj_hashes(o, prefix):
    out = {}
    for k, v in vars(o).items():
        if isinstance(v, (torch.Tensor, np.ndarray)) or (isinstance(v, dict) and v and all(isinstance(e, (torch.Tensor, np.ndarray)) for e in v.values())):
            out[f'{prefix}.{k}'] = h_arr(v)
    return out


def state_hashes(E):
    co, g, ch = E['co'], E['g'], E['ch']
    hs = {}
    for h in (0, 1):
        for i, bk in enumerate(co.halves[h]['banks']):
            hs[f'banks{h}[{i}]'] = h_arr({k: v for k, v in bk.items() if isinstance(v, np.ndarray)})
        tg = co.halves[h]['targets']
        hs.update(obj_hashes(tg, f'targets{h}'))
    for name, cp in ch.cpl.items():
        hs.update(obj_hashes(cp, f'coupling_{name}'))
    hs['group.node_mass'] = h_arr(g.node_mass)
    hs['recv'] = h_arr(co.recv); hs['patches'] = h_arr(co.patches)
    hs['senders'] = h_arr({str(k): torch.cat([p.detach().flatten() for p in s.parameters()]) for k, s in ch.snd.items()})
    hs['receivers'] = h_arr({str(k): torch.cat([p.detach().flatten() for p in r.parameters()]) for k, r in ch.rcv.items()})
    return hs


def env_record():
    return {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'mitsuba': R.mi.__version__,
            'drjit': R.dr.__version__, 'python': sys.version.split()[0], 'pid': os.getpid(), 'det': A_.det,
            'det_enabled': torch.are_deterministic_algorithms_enabled(), 'cublas_workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'int132_mem_fraction': os.environ.get('INT132_TORCH_MEM_FRACTION'), 'argv': sys.argv,
            'matmul_precision': torch.get_float32_matmul_precision(), 'tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_det': torch.backends.cudnn.deterministic}


def npz(T):
    return {k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)) for k, v in T.items()}


def run_I(specs, proto, c0p, c0_root, order):
    cache, rec = {}, {'mode': 'I', 'views': {}}
    for s in specs:
        view = s['view']; t0 = time.time()
        ix = order.index(view)
        E = R.build(s, c0p, c0_root, cache, None)
        co, g, ch = E['co'], E['g'], E['ch']
        er = s['family'] == 'er'
        v = None if er else dict(R.registry()[s['registry']])
        cfg = R.view_light(s, g, v)
        kind = 'light' if er else 'sss'
        cfgd = {'lights': cfg}
        x, atoms = ch.inputs(kind, cfgd)
        seed = proto['physical_seed_base'] + ix * 104729
        evals, hs = [], state_hashes(E)
        hs['x'] = h_arr(x); hs['atoms'] = h_arr(list(atoms))
        x2, _ = ch.inputs(kind, cfgd)                        # in-process repeat of the input encoding (diagnostic only; unused)
        hs['x_inprocess_repeat_equal'] = h_arr(x2) == hs['x']
        hs['x_inprocess_repeat_maxabs'] = max(float((x2[k] - x[k]).abs().max()) for k in x)
        del x2
        for e in range(2):                                   # = view_tables twice (the B6 same-path rerun)
            halves, TP, subP = ch.physical(kind, cfgd, seed, c0p['sss_draws'])
            Tarm, deliver = ch.run(x)
            orc = ch.oracles(halves[0], deliver)
            tabs = {'TP': torch.stack(TP), 'subP': torch.stack(subP), **{f'T|{k}': v_ for k, v_ in {**Tarm, **orc}.items()}}
            evals.append(tabs)
            hs[f'eval{e}.halves'] = h_arr(list(halves))
            for k, y in deliver.items():
                hs[f'eval{e}.deliver.{k}'] = h_arr(y)
            if e == 0:
                np.savez_compressed(OUT / f'deliver_{view}.npz', **npz({k: y for k, y in deliver.items()}))
        np.savez_compressed(OUT / f'tables_{view}.npz', **npz(evals[0]))
        np.savez_compressed(OUT / f'tables_rerun_{view}.npz', **npz(evals[1]))
        rec['views'][view] = {'seed': seed, 'hashes': hs, 'seconds': time.time() - t0}
        print('I', view, f'{time.time() - t0:.0f}s', flush=True)
    return rec


def run_H(specs, proto, c0p, c0_root, order):
    root = OUT / 'root'
    for sub in ('refs', 'masks'):
        src = REPO / 'results' / 'dft126d' / 'stageD' / sub
        dst = root / sub
        if not dst.exists():
            shutil.copytree(src, dst)
    ctl = OUT / 'throttle_control.json'
    ctl.write_text(json.dumps({'duty': 1.0, 'torch_memory_fraction': A_.fraction}))
    R.TH = R.Throttle(ctl)
    cache, rec = {}, {'mode': 'H', 'views': {}, 'control': json.loads(ctl.read_text()),
                      'note': 'render126d.run_view unchanged; WL126D primary used duty 0.5 / fraction 0.4 (duty only adds sleeps)'}
    for s in specs:
        view = s['view']; t0 = time.time()
        r = R.run_view(s, order.index(view), proto, c0p, c0_root, cache, root, False)
        geo = s['geometry']
        hs = state_hashes(cache[geo]) if geo in cache else {}
        rec['views'][view] = {'hashes': hs, 'seconds': time.time() - t0, 'tables_npz': str(root / 'tables' / f'{view}.npz'),
                              'throttle': dict(busy=R.TH.busy, duty=R.TH.duty, memory_fraction=R.TH.fraction)}
        (OUT / f'view_{view}.json').write_text(json.dumps(r, indent=1, default=str), encoding='utf-8')
        print('H', view, f'{time.time() - t0:.0f}s', flush=True)
    return rec


def main():
    os.chdir(REPO)
    R.configure()
    if A_.det:
        torch.use_deterministic_algorithms(True, warn_only=True)
    full = json.loads((A.D126 / 'protocol126D.json').read_text())
    proto = full['stageD']
    c0p = dict(full['stageC0'], dev_banks=0)
    c0_root = Path(full['stageC1']['c0_root'])
    order = [s['view'] for s in proto['views']]
    specs = [s for s in proto['views'] if not A_.views or s['view'] in A_.views]
    t0 = time.time()
    rec = (run_I if A_.mode == 'I' else run_H)(specs, proto, c0p, c0_root, order)
    rec.update(env=env_record(), seconds=time.time() - t0, peak_torch_bytes=torch.cuda.max_memory_allocated(),
               code={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                     (__file__, A.__file__, R.__file__)})
    (OUT / 'probe.json').write_text(json.dumps(rec, indent=1, default=str), encoding='utf-8')
    print('DONE', A_.mode, f'{rec["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
