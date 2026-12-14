"""WL132 Stage C LR3 evaluation (protocol int132_v1, stages.C; new stack: rest_rt117_venv, Mitsuba 3.9.1 / Dr.Jit 1.5, torch 2.8).

Implements the frozen Stage C metrics without discretion (experiments/ecro_int132/protocol/protocol132.json, stages.C.metrics and the
V4 / V5 / V10 / V11-LR3 / V12 / V3 inputs of "verdicts"). Arms:
  C0   same-stack physical reference (lr3_edit132.py ref --pose T0 --light scene --spp 65536 --seeds 11 12; GI = FULL - DI): input file
  C1   historical native VDEN_F_10202 (results/ecro_lr3_114c/server/VDEN/F_10202/model.pt): M_bin through train132 eval (arm 'native',
       the historical geometry.npz relation); frames from the HISTORICAL renderer rt117_lr3.LR3 'B1' (pt114a ctx.render readout with
       b = 4, i.e. the WL114C eval114a.readout path) in a SEPARATE process (worker c1frames; IFACE132 process discipline)
  C2   integrated native mode with the C1 weights (train132 arm 'scalar' = core132.ECROH2(SCALAR) with the C1 state loaded; frozen
       relation132_lr3.pt; lr3_132.LR3Backend frames)
  C3   integrated learned H2: results/int132/primary/train/lr3_h2_s13201 / _s13202 (final model.pt)
  C3s  scalar-matched control:  results/int132/primary/train/lr3_scalar_s13201 / _s13202 (final model.pt)
  Z    zero-output baseline (M_bin = 1 by definition; frames GI_est = E2 + 0 from the C2 frame's own E2, same launches)

Processes (each a separate python process of THIS file, run sequentially by the orchestrator; outputs saved and hashed):
  --worker metrics     train132.evaluate_checkpoint (M_bin, scale) for C1 / C2 / C3 / C3s + a per-item pass over the same items with
                       train132.forward (cell classes, object regions, zero-output fractions, held-out pointwise SSE for VE, phi stats)
  --worker c1frames    historical renderer alone (rt117_lr3 B1): 2 x 512 spp halves, launch seeds 5001 / 5002, b = 4
  --worker intframes   lr3_132.LR3Backend alone: C2 / C3s / C3 frames (scene emitter SceneLights(64), 640 x 360, 2 x 512 spp halves,
                       seeds 5001 / 5002, b = 4), V4 relation-consumption fractions, V5 outgoing-state spread, V10 / V11 closures
  (orchestrator)       CPU only: frame metrics vs C0 / Ref65 / Ref7 (analyze114a.metrics / ldr = WL114C), VE paired bootstrap, phi
                       statistics from steps.jsonl, V12 clause inputs; writes <out>/lr3_result.json (exit 0 ok / 1 internal check failed
                       / 2 error)

  python eval132_lr3.py --out DIR --c0 C0.npz [--dev] [--parts metrics,c1frames,intframes] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

PROTOCOL = HERE / 'protocol' / 'protocol132.json'
SOURCES = HERE / 'protocol' / 'sources132.json'
DATA = REPO / 'results' / 'ecro_lr3_114a' / 'primary' / 'data'
REL = REPO / 'results' / 'int132' / 'relation132_lr3.pt'
SIDE = REPO / 'results' / 'int132' / 'primary' / 'lr3_sidecar'
TRAIN = REPO / 'results' / 'int132' / 'primary' / 'train'
C1_CKPT = REPO / 'results' / 'ecro_lr3_114c' / 'server' / 'VDEN' / 'F_10202' / 'model.pt'
C1_SHA = '3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4'
REFD = Path(r'C:\Users\dna10\TransGI-Reproduction-data\runs\living_room_3\reference')
REF65 = REFD / 'static_V0.npz'
REF7 = REFD / 'static_V0_d7.npz'
MASKS = REPO / 'results' / 'ecro_fd114' / 'primary' / 'stageA' / 'lr3' / 'lr3_masks.npz'
NEWPY = Path(r'C:\Users\dna10\rest_rt117_venv\Scripts\python.exe')

# ---- frozen protocol values (stages.C.metrics / arms / training; asserted against the protocol text at start) ----
SEEDS = (13201, 13202)                 # C3 / C3s seeds
VE_BOOT, VE_SEED = 2000, 13261         # paired bootstrap over the val items
FRAME_SPP, FRAME_SEEDS, FRAME_B = 512, (5001, 5002), 4   # 2 x 512 spp halves, WL114C launch seeds, eval114a.readout b = 4
RES = (640, 360)
MASK_MIN_PX = 500
PHI_STEPS = (1, 12000, 24000)
DEPTH, GFLOOR = 'F', 0.5               # VDEN recipe (train114c: gfloor 0.5)
V5_DEGENERATE, V5_THRESHOLD = 1e-6, 1e-3
V4_FRACTION = 0.5
UNIFORM_TOL = 1e-6                     # hs / ga row counted uniform iff max - min <= 1e-6 (hats in [0, 1])
CLOSURE_TOL = 1e-6
DEV_FRAME_SPP, DEV_ITEMS = 16, 2


# ====================================================================================================================== helpers
def now():
    return time.perf_counter()


def sha256_file(p, lf=False):
    h = hashlib.sha256()
    if lf:
        h.update(Path(p).read_bytes().replace(b'\r\n', b'\n'))
        return h.hexdigest()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def code_sha():
    return sha256_file(__file__, lf=True)


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(REPO), capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty_self():
    try:
        r = subprocess.run(['git', 'status', '--porcelain', '--', str(Path(__file__).relative_to(REPO)).replace('\\', '/')],
                           cwd=str(REPO), capture_output=True, text=True, timeout=30).stdout.strip()
        return r or None
    except Exception:  # noqa: BLE001
        return None


def jdefault(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return str(x)


def jdump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=jdefault), encoding='utf-8')
    os.replace(tmp, path)


def rel_l1(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).sum() / max(np.abs(b).sum(), 1e-300))


def nvsmi():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        u, t, g = (float(x) for x in r.split(',')[:3])
        return {'used_mib': u, 'total_mib': t, 'util_pct': g}
    except Exception:  # noqa: BLE001
        return None


def protocol_assertions():
    """The constants above must be the frozen protocol's (literal text checks; the protocol / sources digests are recorded)."""
    p = json.loads(PROTOCOL.read_text(encoding='utf-8'))
    m = p['stages']['C']['metrics']
    tr = p['stages']['C']['training']
    chk = {
        'VE_bootstrap': '2,000 resamples, seed 13261' in m['VE'] and 'over the 16 val items' in m['VE'],
        'frames_spp_seeds': '2 x 512 spp halves' in m['frames'] and '5001 / 5002' in m['frames'] and '640x360' in m['frames'],
        'masks_500px': '>= 500 px' in m['frames'],
        'seeds_C3': 'seeds 13201 and 13202' in p['stages']['C']['arms']['C3'],
        'steps_24000': tr['steps'] == 24000,
        'depth_F': tr['depth'] == 'F',
        'V5_thresholds': '> 1e-3' in p['verdicts']['V5'] and '<= 1e-6' in p['verdicts']['V5'],
        'V4_fraction': '> 0.5' in p['verdicts']['V4'],
        'V10_closure': '<= 1e-6' in p['verdicts']['V10'],
        'V12_clauses': '1.10 x M_bin(C3s)' in p['verdicts']['V12'] and '1.25 x M_bin(C1)' in p['verdicts']['V12'],
    }
    src = json.loads(SOURCES.read_text(encoding='utf-8'))
    info = {'protocol': p['protocol'], 'protocol_lf_sha256': sha256_file(PROTOCOL, lf=True),
            'protocol_sha_in_sources132': src['files'].get('experiments/ecro_int132/protocol/protocol132.json'),
            'relation_lr3_sources132': src['relation_lr3']}
    info['protocol_sha_matches_sources132'] = info['protocol_lf_sha256'] == info['protocol_sha_in_sources132']
    return chk, info


def run_paths(a):
    """Checkpoint files of the C3 / C3s runs: explicit --c3 / --c3s SEED=PATH, else <train-root>/lr3_<arm>_s<seed>/<ckpt-file>."""
    def parse(lst):
        d = {}
        for x in lst or []:
            k, v = x.split('=', 1)
            d[int(k)] = Path(v)
        return d
    ex = {'h2': parse(a.c3), 'scalar': parse(a.c3s)}
    out = {}
    for arm, tag in (('h2', 'C3'), ('scalar', 'C3s')):
        for s in SEEDS:
            p = ex[arm].get(s, Path(a.train_root) / f'lr3_{arm}_s{s}' / a.ckpt_file)
            out[f'{tag}_s{s}'] = {'arm': arm, 'seed': s, 'ckpt': p, 'run_dir': p.parent, 'exists': p.exists()}
    return out


# ====================================================================================================================== worker: metrics
def load_ckpt_model(TR, C, path, arm=None):
    """Model as train132.evaluate_checkpoint builds it (same statements): cfg from the checkpoint dict or model_meta.json."""
    import torch
    obj = torch.load(path, map_location='cpu', weights_only=False)
    cfg = {}
    if isinstance(obj, dict) and 'model' in obj and 'cfg' in obj:
        cfg, state = obj['cfg'], obj['model']
    else:
        state = obj
        mp = Path(path).with_name('model_meta.json')
        if mp.exists():
            cfg = json.loads(mp.read_text(encoding='utf-8'))['cfg']
    arm = arm or cfg.get('arm')
    basis = C.Basis(*cfg['basis']) if cfg.get('basis') else None
    model, flags = TR.load_model_for_eval(state, arm, basis)
    return model, arm, cfg, flags


def worker_metrics(a, out):
    import torch
    import train132 as TR
    C = TR.C
    dev = torch.device(a.device)
    cuda = dev.type == 'cuda'
    if cuda:
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot))
    runs = run_paths(a)
    max_items = DEV_ITEMS if a.dev else None
    rec = {'worker': 'metrics', 'nvidia_smi_start': nvsmi(), 'arms': {}}
    (out / 'metrics').mkdir(parents=True, exist_ok=True)
    geo = np.load(Path(a.data) / 'geometry.npz')
    pobj = torch.as_tensor(geo['pobj'].astype(np.int64), device=dev)
    try:
        import ast
        g = json.loads(Path(a.data, 'geometry.json').read_text())
        lay = g['layout'] if isinstance(g['layout'], dict) else ast.literal_eval(g['layout'])
        obj_names = [o['id'] for o in lay['objects']]
    except Exception:  # noqa: BLE001
        obj_names = None
    nobj = int(geo['pobj'].max()) + 1
    arms = [('C1', C1_CKPT, 'native', None), ('C2', C1_CKPT, 'scalar', Path(a.relation))]
    for k, r in runs.items():
        arms.append((k, r['ckpt'], None, Path(a.relation)))
    for tag, ck, arm, relp in arms:
        t0 = now()
        if not Path(ck).exists():
            rec['arms'][tag] = {'available': False, 'ckpt': str(ck)}
            continue
        try:
            if cuda:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            ev = TR.evaluate_checkpoint(str(ck), str(a.data), split='val', relation=None if relp is None else str(relp), arm=arm,
                                        depth=DEPTH, gfloor=GFLOOR, sidecar_root=str(a.sidecar_root),
                                        out=str(out / 'metrics' / f'eval_{tag}.json'), max_items=max_items, dev=str(dev))
            t_ev = now() - t0
            # ---- per-item pass (same items, same relation, same model statements) ----
            model, arm_, cfg, flags = load_ckpt_model(TR, C, ck, arm)
            B = TR.load_relation(str(relp), dev) if relp is not None else TR._bundle_from_dict(TR.native_relation_dict(a.data), dev)
            model = model.to(dev).eval()
            if B.rows is not None:
                TR.set_rows(model, B.rows)
            psha = C.sha256_state_dict(model.state_dict())
            basis = getattr(model, 'basis', None)
            items = [TR.Item(p, DEPTH, str(a.sidecar_root)) for p in TR.list_items(a.data, 'val')][:max_items]
            loader = TR.Loader(items, TR.needs_sigma(arm_, basis), TR.needs_points(arm_))
            acc = dict(E=0.0, T=0.0, P=0.0)
            cls = {c: np.zeros(3) for c in ('ZERO', 'LP', 'MID', 'BR')}     # [target, prediction, abs error] channel-summed
            reg = np.zeros((nobj, 3))
            zf = {'cells': 0, 'zero_out': 0, 'pos_cells': 0, 'zero_out_pos': 0}
            per_item = []
            phi = None
            with torch.no_grad():
                f = model.factors(B.gs)
                if 'phi' in f:
                    phi = TR.phi_stats(f, model.mu)
                for i, it in enumerate(items):
                    d = loader.get(i)
                    if i + 1 < len(items):
                        loader.prefetch(i + 1)
                    batch = TR.to_device(d, dev)
                    fw = TR.forward(model, arm_, B, batch, GFLOOR, ckpt=False, keep_samples=True, f=f)
                    pa, pb, t2, th = fw['a'], fw['b'], batch['f2'], batch['fh']
                    p = pa + pb; t = t2 + th
                    acc['E'] += float((p - t).abs().double().sum()); acc['T'] += float(t.double().sum()); acc['P'] += float(p.double().sum())
                    ts, ps, es = t.sum(-1), p.sum(-1), (p - t).abs().sum(-1)
                    zero, pos, lo, hi = TR.cell_classes(ts)
                    for c, m in (('ZERO', zero), ('LP', lo), ('BR', hi), ('MID', pos & ~lo & ~hi)):
                        cls[c] += [float(ts[m].double().sum()), float(ps[m].double().sum()), float(es[m].double().sum())]
                    gi = pobj[None].expand(ts.shape[0], -1).reshape(-1)
                    for kk, src in enumerate((ts.sum(-1), ps.sum(-1), es.sum(-1))):
                        reg[:, kk] += torch.zeros(nobj, device=dev, dtype=torch.float64).index_add_(0, gi, src.reshape(-1).double()).cpu().numpy()
                    tl = t.mean(dim=(1, 2, 3), keepdim=True)                       # train132.step_record zero-output definitions
                    zo = p < 1e-6 * tl
                    zf['cells'] += zo.numel(); zf['zero_out'] += int(zo.sum())
                    zpos = (p.sum(-1) < 1e-6 * tl[..., 0])[pos]
                    zf['pos_cells'] += zpos.numel(); zf['zero_out_pos'] += int(zpos.sum())
                    row = {'item': d.get('name'), 'whole_rel_l1': float((p - t).abs().double().sum() / t.double().sum().clamp(min=1e-30))}
                    dv = fw['dev']
                    if dv is not None and dv.get('samples') is not None:
                        sse = 0.0; sst_dev = 0.0; n = 0
                        for s_ in dv['samples']:
                            l = s_['l']
                            ok = batch['ok'][l]
                            val = batch['val'][l][ok].double()
                            pid, bn = s_['pid'].to(dev), s_['bn'].to(dev)
                            pred = pa[l][pid, bn].double() + s_['D'].to(dev).double()
                            assert val.shape == pred.shape, (val.shape, pred.shape)
                            sse += float(((val - pred) ** 2).sum())
                            sst_dev += float(((s_['D'].double() - s_['T'].double()) ** 2).sum())
                            n += int(val.numel())
                        row['pointwise'] = {'sse_val_minus_pred': sse, 'n_values': n, 'sse_dev_minus_T': sst_dev,
                                            'sidecar': str(it.sidecar) if it.sidecar else None,
                                            'sidecar_sha256': sha256_file(it.sidecar) if it.sidecar else None}
                    per_item.append(row)
                    del fw, batch
            loader.close()
            tw = max(acc['T'], 1e-30)
            classes = {}
            for c, (tt, pp, ee) in cls.items():
                classes[c] = {'target_frac_of_total': tt / tw, 'pred_frac_of_total': pp / tw, 'abs_err_frac_of_total': ee / tw}
                if tt > 0:
                    classes[c].update(rel_l1=ee / tt, bias_rel=(pp - tt) / tt)
            regions = {}
            for o in range(nobj):
                nm = obj_names[o] if obj_names and o < len(obj_names) else str(o)
                regions[nm] = {'target_frac_of_total': reg[o, 0] / tw, 'rel_l1': reg[o, 2] / max(reg[o, 0], 1e-30),
                               'bias_rel': (reg[o, 1] - reg[o, 0]) / max(reg[o, 0], 1e-30)}
            whole_loop = acc['E'] / tw
            ar = {'available': True, 'ckpt': str(ck), 'ckpt_sha256': ev['ckpt_sha256'], 'param_sha256': ev['param_sha256'],
                  'param_sha256_loop': psha, 'arm': ev['arm'], 'depth': ev['depth'], 'gfloor': ev['gfloor'], 'split': ev['split'],
                  'relation_digest': ev['relation_digest'], 'relation_file': None if relp is None else str(relp),
                  'flags': ev['flags'], 'n_items': ev['n_items'], 'items': ev['items'],
                  'M_bin': ev['rel_l1']['whole'], 'rel_l1': ev['rel_l1'], 'rel_l2': ev['rel_l2'],
                  'scale': ev['pred_over_target']['whole'], 'pred_over_target': ev['pred_over_target'],
                  'own_mean': ev['own_mean'], 'zero_baseline': ev['zero_baseline'], 'dev': ev.get('dev'),
                  'per_item_eval': ev['per_item'], 'classes': classes, 'regions_by_object': regions,
                  'zero_output_frac': zf['zero_out'] / max(zf['cells'], 1),
                  'zero_output_frac_on_positive_target': zf['zero_out_pos'] / max(zf['pos_cells'], 1),
                  'per_item': per_item, 'phi_stats_final_model_geometry': phi, 'cfg': {k: cfg.get(k) for k in ('arm', 'seed', 'basis', 'recipe', 'depth', 'steps', 'relation')},
                  'loop_whole_rel_l1': whole_loop, 'loop_scale': acc['P'] / tw,
                  'check_loop_reproduces_eval': abs(whole_loop - ev['rel_l1']['whole']) <= 1e-5 * max(ev['rel_l1']['whole'], 1e-12),
                  'check_param_sha_equal': psha == ev['param_sha256'],
                  'seconds': {'evaluate_checkpoint': t_ev, 'total': now() - t0},
                  'torch_peak_alloc_mib': torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
                  'torch_peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20 if cuda else None, 'device': str(dev)}
            rec['arms'][tag] = ar
            print('METRICS', tag, json.dumps({'M_bin': ar['M_bin'], 'scale': ar['scale'], 's': round(now() - t0, 1)}), flush=True)
            del model, B, f
        except Exception:  # noqa: BLE001
            rec['arms'][tag] = {'available': True, 'error': traceback.format_exc()}
            print('METRICS ERROR', tag, rec['arms'][tag]['error'], flush=True)
        if cuda:
            torch.cuda.empty_cache()
    rec['nvidia_smi_end'] = nvsmi()
    rec['relation_file_sha256'] = sha256_file(a.relation)
    rec['geometry_npz_sha256'] = sha256_file(Path(a.data) / 'geometry.npz')
    rec['val_items_sha256'] = {p.name: sha256_file(p) for p in TR.list_items(a.data, 'val')[:max_items]}
    rec['train132_code'] = TR.code_manifest()
    return rec


# ====================================================================================================================== worker: C1 frames
def worker_c1frames(a, out):
    """Historical renderer ALONE in this process (no LR3Backend): rt117_lr3.LR3(VDEN_F_10202, 'B1') with the stored relation, table B
    from its own init_state, readout = pt114a ctx.render(SceneLights(64), spp, seed, 'ecro', B, b = 4) (eval114a.readout statements)."""
    import torch
    import lr3_132 as L                     # module import only (paths / env117 Mitsuba selection); no LR3Backend is constructed
    import rt117_lr3 as R
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot))
    spp = DEV_FRAME_SPP if a.dev else FRAME_SPP
    assert sha256_file(C1_CKPT) == C1_SHA, 'C1 checkpoint sha256'
    t0 = now()
    rt = R.LR3(str(C1_CKPT), 'B1', res=RES, xml=L.XML, data=str(a.data))
    B = rt.init_state(use_npz_relation=True).detach().float().contiguous().cpu().numpy()
    t_init = now() - t0
    arrs = {'B': B}
    tim = []
    for h, sd in enumerate(FRAME_SEEDS):
        t1 = now()
        o = rt.readout(rt.Bd, spp, sd, b=FRAME_B)
        tim.append(now() - t1)
        for k, v in o.items():
            arrs[f'{k}_h{h}'] = v
    p = out / 'frames' / 'C1_frames.npz'
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrs)
    return {'worker': 'c1frames', 'renderer': 'rt117_lr3.LR3 mode B1 (pt114a ctx.render, eval114a.readout launch decomposition)',
            'ckpt': str(C1_CKPT), 'ckpt_sha256': C1_SHA, 'spp_per_half': spp, 'seeds': list(FRAME_SEEDS), 'b': FRAME_B, 'res': list(RES),
            'keys': sorted(arrs), 'table_B_sha256': hashlib.sha256(np.ascontiguousarray(B).tobytes()).hexdigest(),
            'table_B_sum': float(B.sum()), 'geo_identity': rt.geo_identity, 'rt_T_ms': rt.T, 'init_s': t_init, 'half_s': tim,
            'npz': str(p), 'npz_sha256': sha256_file(p), 'mitsuba': R.mi.__version__,
            'torch_peak_alloc_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'nvidia_smi_end': nvsmi()}


# ====================================================================================================================== worker: integrated frames
def _spread_v5(b, e, active, block=512):
    """V5: per receiver patch n with nonzero incident (sum of the single-flight incident functional e[n] > 0): relative spread of the
    functional outgoing state b[n] across its ACTIVE spatial nodes:
       spread_n = sum_{bin, a, c} (max_s b - min_s b) / sum_{bin, a, c} mean_s b     (s over active nodes; 0 if < 2 active nodes)
    plus diagnostics (node-total spread, std / mean)."""
    import torch
    N, S = b.shape[0], b.shape[1]
    sp = torch.zeros(N, dtype=torch.float64, device=b.device); sp_tot = torch.zeros_like(sp); sp_std = torch.zeros_like(sp)
    for i0 in range(0, N, block):
        i1 = min(N, i0 + block)
        x = b[i0:i1].reshape(i1 - i0, S, -1).double()                  # [n, S, X]
        act = active[i0:i1].to(torch.bool)                             # [n, S]
        na = act.sum(1)
        am = act[..., None]
        mx = torch.where(am, x, torch.full_like(x, -math.inf)).max(1).values
        mn = torch.where(am, x, torch.full_like(x, math.inf)).min(1).values
        mean = (x * am).sum(1) / na.clamp(min=1)[:, None]
        num = (mx - mn).sum(-1); den = mean.sum(-1)
        ok = (na >= 2) & (den > 0)
        sp[i0:i1] = torch.where(ok, num / den.clamp(min=1e-300), torch.zeros_like(num))
        tn = (x * am).sum(-1)                                           # node totals [n, S]
        tmx = torch.where(act, tn, torch.full_like(tn, -math.inf)).max(1).values
        tmn = torch.where(act, tn, torch.full_like(tn, math.inf)).min(1).values
        tme = tn.sum(1) / na.clamp(min=1)
        sp_tot[i0:i1] = torch.where(ok, (tmx - tmn) / tme.clamp(min=1e-300), torch.zeros_like(tme))
        var = (((x - mean[:, None]) ** 2) * am).sum(1) / na.clamp(min=1)[:, None]
        sp_std[i0:i1] = torch.where(ok, var.sqrt().sum(-1) / den.clamp(min=1e-300), torch.zeros_like(num))
    inc = e.reshape(N, -1).double().sum(1) > 0
    nact = active.sum(1)
    q = lambda v: {'median': float(v.median()) if v.numel() else None,
                   'quantiles_0_10_50_90_100': [float(x) for x in torch.quantile(v.float(), torch.tensor([0, .1, .5, .9, 1.0], device=v.device))] if v.numel() else None,
                   'n': int(v.numel())}
    out = {'definition': 'spread_n = sum_{bin,a,c}(max_s b - min_s b) / sum_{bin,a,c} mean_s b over the active nodes of patch n '
                         '(b = functional single-flight outgoing coefficients b[n,s,bin,a,c] of the scene-emitter frame state; tail is '
                         'broadcast and excluded); receivers = patches with sum of the incident functional e[n] > 0; patches with < 2 '
                         'active nodes have spread 0 and are included',
           'receivers_nonzero_incident': int(inc.sum()), 'patches': int(N),
           'receivers_nonzero_incident_lt2_active': int((inc & (nact < 2)).sum()),
           'primary': q(sp[inc]), 'primary_ge2_active_only': q(sp[inc & (nact >= 2)]),
           'node_total_spread': q(sp_tot[inc]), 'std_over_mean': q(sp_std[inc])}
    out['median'] = out['primary']['median']
    out['degenerate'] = bool(out['median'] is None or out['median'] <= V5_DEGENERATE)
    out['above_threshold'] = bool(out['median'] is not None and out['median'] > V5_THRESHOLD)
    return out


def _v4_relation(rel):
    """V4: fraction of the flight rays (relation records with hit >= 0, i.e. the rays the C3 flight consumes; hit < 0 rays contribute
    nothing) whose sender spatial hats hs OR sender within-bin angular hats ga are non-uniform (max - min > UNIFORM_TOL)."""
    import torch
    hit = rel.hit
    ok = hit >= 0
    nh = 0; ng = 0; nor = 0; nv = 0
    ch = 1 << 20
    for r0 in range(0, hit.numel(), ch):
        r1 = min(hit.numel(), r0 + ch)
        o = ok[r0:r1]
        hs, ga = rel.hs[r0:r1][o], rel.ga[r0:r1][o]
        uh = (hs.max(1).values - hs.min(1).values) > UNIFORM_TOL
        ug = (ga.max(1).values - ga.min(1).values) > UNIFORM_TOL
        nh += int(uh.sum()); ng += int(ug.sum()); nor += int((uh | ug).sum()); nv += int(o.sum())
    return {'rays_total': int(hit.numel()), 'rays_hit': nv, 'hs_nonuniform_frac': nh / max(nv, 1), 'ga_nonuniform_frac': ng / max(nv, 1),
            'hs_or_ga_nonuniform_frac': nor / max(nv, 1), 'hs_or_ga_nonuniform_frac_of_all_rays': nor / max(int(hit.numel()), 1),
            'uniform_tol': UNIFORM_TOL,
            'definition': 'over relation rays with hit >= 0 (consumed by the flight); a row is non-uniform iff max - min > 1e-6'}


def _v4_effective(f, rel, u, u_mean, basis, chunk=1 << 16):
    """Diagnostic (not the V4 rule): per consumed ray k (hit >= 0), does the sender coefficient actually vary with the record?
    phi~_k = sum_a ga_k,a phi[j, d, :, a]          non-uniform iff max_r |phi~_k - 1| > 1e-3
    u_k = sum_s hs_k,s u[j, s]  vs u_mean[j] = sum_s m~_s u[j, s] (the scalar-equivalent sender): differs iff rel L1 over (c, r) > 1e-3."""
    import torch
    phi = f.get('phi')
    hit = rel.hit; ok = hit >= 0
    n_phi = 0; n_sp = 0; nv = 0
    for r0 in range(0, hit.numel(), chunk):
        r1 = min(hit.numel(), r0 + chunk)
        o = ok[r0:r1]
        if not bool(o.any()):
            continue
        j = hit[r0:r1][o]; d = rel.dbin[r0:r1][o]
        nv += int(o.sum())
        if phi is not None:
            pt = torch.einsum('ka,kra->kr', rel.ga[r0:r1][o], phi[j, d])
            n_phi += int(((pt - 1).abs().max(1).values > 1e-3).sum())
        if basis.S > 1:
            uk = torch.einsum('ks,kscr->kcr', rel.hs[r0:r1][o], u[0, j])
            um = u_mean[j]
            n_sp += int(((uk - um).abs().sum((1, 2)) > 1e-3 * um.abs().sum((1, 2)).clamp(min=1e-30)).sum())
    return {'rays_hit': nv, 'phi_tilde_nonuniform_frac': n_phi / max(nv, 1) if phi is not None else None,
            'spatial_sender_differs_from_mass_mean_frac': n_sp / max(nv, 1) if basis.S > 1 else None,
            'note': 'diagnostic only (the V4 rule is the hs / ga record fraction)'}


def _closures(fr):
    """V10 / V11 closures of one integrated frame record."""
    comp, fx, ev = fr['components'], fr['frame_xri'], fr['events']
    tags = [k for k in comp]
    total = comp['EMIT'].astype(np.float64) + fx[0:3].transpose(1, 2, 0) + fx[3:6].transpose(1, 2, 0) + fx[6:9].transpose(1, 2, 0)
    sum_tags = sum(comp[k].astype(np.float64) for k in tags if k != 'HIGH_native')
    hs_ = comp.get('HIGH_single'); ht_ = comp.get('HIGH_tail')
    hi_tags = [k for k, v in ev.items() if (isinstance(v, int) and v >= 3) or (isinstance(v, str) and v.startswith('>=') and int(v[2:]) >= 3)]
    if 'HIGH_single' in comp:
        hi_tags = [k for k in hi_tags if k != 'HIGH_native']
    hsum = sum(comp[k].astype(np.float64) for k in hi_tags) if hi_tags else np.zeros_like(total)
    r = {'tags': tags, 'events': ev, 'high_tags': hi_tags,
         'sum_tags_vs_total_rel_l1': rel_l1(sum_tags, total),
         'high_eq_single_plus_tail_rel_l1': rel_l1(fx[6:9].transpose(1, 2, 0), (hs_.astype(np.float64) + (0 if ht_ is None else ht_)))
         if hs_ is not None else None,
         'frame_xri_E1_rel_l1': rel_l1(fx[0:3].transpose(1, 2, 0), comp['E1']), 'frame_xri_E2_rel_l1': rel_l1(fx[3:6].transpose(1, 2, 0), comp['E2']),
         'frame_xri_HIGH_vs_high_tags_rel_l1': rel_l1(fx[6:9].transpose(1, 2, 0), hsum),
         'has_EMIT_LOW_HIGH': bool('EMIT' in comp and 'E1' in comp and 'E2' in comp and len(hi_tags) > 0),
         'finite': bool(all(np.isfinite(v).all() for v in comp.values())), 'EMIT_sum': float(comp['EMIT'].sum()),
         'optical_CAM_tags': 'not applicable (LR3 has no optical domains)'}
    r['frame_xri_closure_rel_l1_max'] = max(r['frame_xri_E1_rel_l1'], r['frame_xri_E2_rel_l1'], r['frame_xri_HIGH_vs_high_tags_rel_l1'])
    r['pass_v10_tags'] = bool(r['sum_tags_vs_total_rel_l1'] <= CLOSURE_TOL and (r['high_eq_single_plus_tail_rel_l1'] or 0.0) <= CLOSURE_TOL
                              and hs_ is not None and ht_ is not None)
    r['pass_v11_frame'] = bool(r['has_EMIT_LOW_HIGH'] and r['finite'] and r['frame_xri_closure_rel_l1_max'] <= CLOSURE_TOL)
    return r


def worker_intframes(a, out):
    import torch
    import lr3_132 as L
    import train132 as TR
    C, P = L.C, L.P
    DEV = L.DEV
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot))
    spp = DEV_FRAME_SPP if a.dev else FRAME_SPP
    rec = {'worker': 'intframes', 'nvidia_smi_start': nvsmi(), 'spp_per_half': spp, 'seeds': list(FRAME_SEEDS), 'b': FRAME_B, 'res': list(RES),
           'arms': {}, 'mitsuba': L.mi.__version__}
    t0 = now()
    be = L.LR3Backend()
    rec['backend_init_s'] = now() - t0
    rec['geo_identity'] = be.geo_identity
    t0 = now()
    Bn = TR.load_relation(str(a.relation), DEV)
    rec['relation'] = {'path': str(a.relation), 'file_sha256': sha256_file(a.relation), 'digest': Bn.digest, 'basis': list(Bn.basis),
                       'load_s': now() - t0}
    ch = be.chart(L.H2_BASIS)
    mb = Bn.mass.double().cpu().numpy()
    rec['chart_vs_relation'] = {'mass_max_abs_diff_float32': float(np.abs(mb - ch.mass.astype(np.float32).astype(np.float64)).max()),
                                'active_equal': bool(Bn.active is not None and np.array_equal(Bn.active.cpu().numpy(), np.asarray(ch.active))),
                                'chart_digest': ch.digest(), 'relation_revision_chart_digest': (Bn.meta.get('revision') or {}).get('chart')}
    cv = rec['chart_vs_relation']
    cv['chart_digest_equal'] = cv['chart_digest'] == cv['relation_revision_chart_digest']
    cv['pass'] = bool(cv['mass_max_abs_diff_float32'] == 0.0 and cv['active_equal'] and cv['chart_digest_equal'])
    t0 = now()
    s, sg = be.source(P.SceneLights(64), L.H2_BASIS)
    rec['source'] = {'seconds': now() - t0, 's_sha256': hashlib.sha256(s.tobytes()).hexdigest(), 'sigma_sha256': hashlib.sha256(sg.tobytes()).hexdigest(),
                     'sigma_identity_rel_l1': rel_l1(np.einsum('ns,nsmc->nmc', ch.mass, sg.astype(np.float64)), s), 'lights': 'SceneLights(64) (scene emitter)'}
    rec['V4_relation'] = _v4_relation(Bn.rel)
    gs = Bn.gs
    runs = run_paths(a)
    arms = [('C2', C1_CKPT, 'scalar')] + [(k, r['ckpt'], None) for k, r in runs.items()]
    st = torch.as_tensor(s, device=DEV).float()
    sgt = torch.as_tensor(sg, device=DEV).float()
    E_ref = None
    for tag, ck, arm in arms:
        if not Path(ck).exists():
            rec['arms'][tag] = {'available': False, 'ckpt': str(ck)}
            continue
        ar = {'available': True, 'ckpt': str(ck), 'ckpt_sha256': sha256_file(ck)}
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            t0 = now()
            model, arm_, cfg, flags = load_ckpt_model(TR, C, ck, arm)
            model = model.to(DEV).eval()
            if Bn.rows is not None:
                TR.set_rows(model, Bn.rows)
            ar.update(arm=arm_, flags=flags, param_sha256=C.sha256_state_dict(model.state_dict()), basis=[model.basis.su, model.basis.sv, model.basis.az, model.basis.ap])
            basis = model.basis
            with torch.no_grad():
                f = model.factors(gs)
                if basis.S == 1:
                    sigma, mass = st[None, :, None], torch.ones(gs.N, 1, device=DEV)
                else:
                    sigma, mass = sgt[None], Bn.mass
                o = TR.apply_functional(f, gs, Bn.rel, sigma, mass, basis, ckpt=False)
                Bs, Bt = C.bin_mean_tables(f, o['y_single'], o['y_tail'], mass)
                ar['tables'] = {'Bs_sum': float(Bs.double().sum()), 'Bt_sum': float(Bt.double().sum()),
                                'B_sha256': hashlib.sha256((Bs[0] + Bt[0]).float().contiguous().cpu().numpy().tobytes()).hexdigest()}
                np.save(out / 'frames' / f'{tag}_table_B.npy', (Bs[0] + Bt[0]).float().cpu().numpy())
                functional = basis.S > 1 or basis.A > 1
                if functional:
                    bf = L.outgoing_coeffs_blocked(f, o['y_single'])[0].contiguous()
                    tabs = {'b_single': bf, 'tail': Bt[0].contiguous(), 'chart': ch}
                    act = torch.as_tensor(np.asarray(ch.active), device=DEV)
                    ar['V5'] = _spread_v5(bf, o['e'][0], act)
                    um = torch.einsum('ns,nscr->ncr', mass.float(), o['u'][0])
                    ar['V4_effective'] = _v4_effective(f, Bn.rel, o['u'], um, basis)
                    del um
                    ar['V4_consumption'] = {'phi_head_present': 'phi' in f, 'basis_S': basis.S, 'basis_A': basis.A,
                                            'relation_hs_ga_present': Bn.rel.hs is not None and Bn.rel.ga is not None,
                                            'flight': 'train132.apply_functional -> core132.flight with rel.hs / rel.ga (S > 1, phi)'}
                else:
                    tabs = {'Bs': Bs[0].contiguous(), 'Bt': Bt[0].contiguous()}
                del o
            ar['state_s'] = now() - t0
            halves = []
            for h, sd in enumerate(FRAME_SEEDS):
                t1 = now()
                fr = be.frame(None, tabs, spp=spp, seed=sd, b=FRAME_B)
                th = now() - t1
                comp = fr['components']
                np.savez_compressed(out / 'frames' / f'{tag}_h{h}.npz', **comp, frame_xri=fr['frame_xri'])
                cl = _closures(fr)
                halves.append({'seconds': th, 'timing': fr['timing'], 'closures': cl, 'npz_sha256': sha256_file(out / 'frames' / f'{tag}_h{h}.npz'),
                               'provenance': fr['provenance'], 'means': {k: float(v.mean()) for k, v in comp.items()}})
                if E_ref is None:
                    E_ref = {}
                key = f'h{h}'
                if key not in E_ref:
                    E_ref[key] = (comp['E1'].copy(), comp['E2'].copy(), comp['EMIT'].copy(), tag)
                else:
                    e1, e2, em, t_ = E_ref[key]
                    halves[-1]['E_bitwise_vs_' + t_] = bool(np.array_equal(e1, comp['E1']) and np.array_equal(e2, comp['E2']) and np.array_equal(em, comp['EMIT']))
            ar['halves'] = halves
            ar['torch_peak_alloc_mib'] = torch.cuda.max_memory_allocated() / 2 ** 20
            ar['torch_peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2 ** 20
            ar['seconds'] = now() - t0
            rec['arms'][tag] = ar
            print('FRAMES', tag, json.dumps({'s': round(ar['seconds'], 1), 'peak_mib': round(ar['torch_peak_alloc_mib'])}), flush=True)
            del model, f, tabs, Bs, Bt
        except Exception:  # noqa: BLE001
            ar['error'] = traceback.format_exc()
            rec['arms'][tag] = ar
            print('FRAMES ERROR', tag, ar['error'], flush=True)
        torch.cuda.empty_cache()
    rec['nvidia_smi_end'] = nvsmi()
    rec['lr3_132_code_sha256'] = L.code_sha()
    return rec


# ====================================================================================================================== orchestrator / aggregation
def score_all(A, est, ref, masks):
    o = {'full_frame': A.metrics(est, ref)}
    for k, m in masks.items():
        o[k] = A.metrics(est, ref, m)
    return o


def half_noise(g0, g1, masks):
    d = (np.asarray(g0, np.float64) - g1)
    o = {'full_frame': {'hdr_rmse_half_diff_over_2': float(np.sqrt((d ** 2).mean()) / 2)}}
    for k, m in masks.items():
        o[k] = {'hdr_rmse_half_diff_over_2': float(np.sqrt((d[m] ** 2).mean()) / 2)}
    return o


def aggregate(a, out, recs, interpretations):
    sys.path.insert(0, str(EXP / 'ecro_lr3_114a'))
    import analyze114a as A                                      # WL114C ldr() / metrics102 metrics (analyze114c uses A.ldr / A.metrics)
    res = {'frames': {}, 'metrics': {}, 'VE': {}, 'phi_stats': {}, 'V_inputs': {}}
    checks = {}
    met = recs.get('metrics') or {}
    c1f = recs.get('c1frames') or {}
    itf = recs.get('intframes') or {}
    runs = run_paths(a)
    # ---------------- M_bin / scale / classes ----------------
    for tag, ar in (met.get('arms') or {}).items():
        if not ar.get('available') or 'error' in ar:
            res['metrics'][tag] = ar
            if 'error' in ar:
                checks[f'metrics_{tag}_ran'] = False
            continue
        res['metrics'][tag] = {k: ar[k] for k in ('M_bin', 'scale', 'rel_l1', 'rel_l2', 'pred_over_target', 'classes', 'regions_by_object',
                                                 'zero_output_frac', 'zero_output_frac_on_positive_target', 'dev', 'own_mean', 'n_items',
                                                 'ckpt', 'ckpt_sha256', 'param_sha256', 'relation_digest', 'relation_file', 'flags', 'cfg',
                                                 'phi_stats_final_model_geometry', 'seconds', 'torch_peak_alloc_mib', 'torch_peak_reserved_mib')}
        checks[f'metrics_{tag}_loop_reproduces_eval'] = bool(ar['check_loop_reproduces_eval'])
        checks[f'metrics_{tag}_param_sha_equal'] = bool(ar['check_param_sha_equal'])
    res['metrics']['Z'] = {'M_bin': 1.0, 'scale': 0.0, 'note': 'zero output: rel L1 = 1 and prediction / target = 0 by definition '
                                                             '(train132 eval zero_baseline)'}
    if 'C1' in res['metrics'] and 'C2' in res['metrics'] and 'M_bin' in res['metrics'].get('C2', {}) and 'M_bin' in res['metrics'].get('C1', {}):
        res['metrics']['C2_minus_C1_M_bin'] = res['metrics']['C2']['M_bin'] - res['metrics']['C1']['M_bin']
    # ---------------- VE (paired bootstrap per seed) ----------------
    for s in SEEDS:
        h, c = (met.get('arms') or {}).get(f'C3_s{s}'), (met.get('arms') or {}).get(f'C3s_s{s}')
        if not (h and c and h.get('available') and c.get('available') and 'error' not in h and 'error' not in c):
            res['VE'][f's{s}'] = {'available': False}
            continue
        ih = {r['item']: r for r in h['per_item']}; ic = {r['item']: r for r in c['per_item']}
        items = sorted(set(ih) & set(ic))
        sh = np.array([ih[k]['pointwise']['sse_val_minus_pred'] for k in items], np.float64)
        sc = np.array([ic[k]['pointwise']['sse_val_minus_pred'] for k in items], np.float64)
        nh = [ih[k]['pointwise']['n_values'] for k in items]; nc = [ic[k]['pointwise']['n_values'] for k in items]
        same_side = all(ih[k]['pointwise']['sidecar_sha256'] == ic[k]['pointwise']['sidecar_sha256'] for k in items)
        ve = 1.0 - sh.sum() / sc.sum()
        rng = np.random.default_rng(VE_SEED)
        idx = rng.integers(0, len(items), (VE_BOOT, len(items)))
        bs = 1.0 - sh[idx].sum(1) / sc[idx].sum(1)
        lo, hi = float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
        res['VE'][f's{s}'] = {'available': True, 'pair': [f'C3_s{s}', f'C3s_s{s}'], 'VE': float(ve), 'ci95': [lo, hi], 'ci95_lower_gt_0': bool(lo > 0),
                             'n_items': len(items), 'items': items, 'n_resamples': VE_BOOT, 'bootstrap_seed': VE_SEED,
                             'per_item_sse_C3': sh.tolist(), 'per_item_sse_C3s': sc.tolist(),
                             'per_item_VE': (1.0 - sh / np.maximum(sc, 1e-300)).tolist(), 'n_values_C3': nh, 'n_values_C3s': nc,
                             'same_samples': bool(same_side and nh == nc), 'bootstrap_mean': float(bs.mean()),
                             'diagnostic_dev_explained_raw': {'C3': (h.get('dev') or {}).get('explained_raw'), 'C3s': (c.get('dev') or {}).get('explained_raw')},
                             'rule': 'VE = 1 - sum (val - pred_C3)^2 / sum (val - pred_C3s)^2 over the held-out val sidecar samples (ok only, all '
                                     'lights, 3 channels; pred = L_single(x, w) = Bs[l, p, bin] + D); percentile CI of the item-resampled ratio'}
        checks[f'VE_s{s}_same_samples'] = res['VE'][f's{s}']['same_samples']
    # ---------------- frames ----------------
    mk = np.load(a.masks)
    masks = {k[5:]: mk[k] for k in mk.files if k.startswith('mask_') and mk[k].sum() >= MASK_MIN_PX}
    refs = {}
    c0 = np.load(a.c0)
    refs['C0'] = {k: c0[k] for k in ('gi', 'gi_A', 'gi_B', 'full', 'di')}
    for nm, p in (('Ref65', a.ref65), ('Ref7', a.ref7)):
        if p and Path(p).exists():
            z = np.load(p)
            refs[nm] = {k: z[k] for k in ('gi', 'gi_A', 'gi_B', 'full', 'di') if k in z.files}
    res['references'] = {nm: {'gi_mean_rgb': r['gi'].mean((0, 1)).tolist(),
                              'gi_half_noise_hdr_rmse': float(np.sqrt(((r['gi_A'].astype(np.float64) - r['gi_B']) ** 2).mean()) / 2),
                              'gi_half_noise_ldr_rmse': float(np.sqrt(((A.ldr(r['gi_A']) - A.ldr(r['gi_B'])) ** 2).mean()) / 2)}
                         for nm, r in refs.items()}
    res['references']['C0']['file'] = str(a.c0); res['references']['C0']['sha256'] = sha256_file(a.c0)
    c0j = Path(a.c0).with_suffix('.json')
    if c0j.exists():
        j = json.loads(c0j.read_text(encoding='utf-8'))
        res['references']['C0']['settings'] = j.get('settings'); res['references']['C0']['json_sha256'] = sha256_file(c0j)
        st_ = j.get('settings') or {}
        if not a.dev:
            checks['C0_settings_protocol'] = bool(st_.get('spp_total') == 65536 and list(st_.get('seeds') or []) == [11, 12]
                                                  and st_.get('max_depth') == 65 and list(st_.get('res') or []) == [640, 360]
                                                  and (j.get('scene') or {}).get('pose') == 'T0' and (j.get('scene') or {}).get('light') == 'scene')
    elif not a.dev:
        checks['C0_settings_protocol'] = False
    for nm, p in (('Ref65', a.ref65), ('Ref7', a.ref7)):
        if nm in res['references']:
            res['references'][nm]['file'] = str(p); res['references'][nm]['sha256'] = sha256_file(p)
    res['masks'] = {'file': str(a.masks), 'sha256': sha256_file(a.masks), 'used': {k: int(m.sum()) for k, m in masks.items()},
                    'excluded_lt_500px': [k[5:] for k in mk.files if k.startswith('mask_') and mk[k].sum() < MASK_MIN_PX]}
    gi = {}; comps = {}
    if c1f.get('npz') and Path(c1f['npz']).exists():
        z = np.load(c1f['npz'])
        gi['C1'] = [z[f'e2_h{h}'] + z[f'hl_h{h}'] for h in (0, 1)]
        comps['C1'] = {h: {'E1': z[f'e1_h{h}'], 'E2': z[f'e2_h{h}'], 'HIGH': z[f'hl_h{h}']} for h in (0, 1)}
    for tag, ar in (itf.get('arms') or {}).items():
        if not ar.get('available') or 'error' in ar:
            continue
        zs = [np.load(out / 'frames' / f'{tag}_h{h}.npz') for h in (0, 1)]
        gi[tag] = [z['E2'] + z['HIGH_single'] + z['HIGH_tail'] for z in zs]
        comps[tag] = {h: {'EMIT': zs[h]['EMIT'], 'E1': zs[h]['E1'], 'E2': zs[h]['E2'], 'HIGH': zs[h]['HIGH_single'] + zs[h]['HIGH_tail']} for h in (0, 1)}
        if tag == 'C2':
            gi['Z'] = [z['E2'] + 0.0 for z in zs]
            comps['Z'] = {h: {'EMIT': zs[h]['EMIT'], 'E1': zs[h]['E1'], 'E2': zs[h]['E2'], 'HIGH': np.zeros_like(zs[h]['E2'])} for h in (0, 1)}
    for tag, g in gi.items():
        est = 0.5 * (g[0].astype(np.float64) + g[1])
        fr = {'GI_est': 'E2 + HIGH (integrated: HIGH_single + HIGH_tail; C1: pt114a hl; Z: 0) averaged over the 2 halves',
              'mean_rgb': est.mean((0, 1)).tolist(), 'half_noise': half_noise(g[0], g[1], masks),
              'half_noise_ldr_rmse_full_frame': float(np.sqrt(((A.ldr(g[0]) - A.ldr(g[1])) ** 2).mean()) / 2)}
        for nm, r in refs.items():
            fr[f'vs_{nm}'] = score_all(A, est, r['gi'], masks)
        cp = comps[tag]
        full_est = 0.5 * sum((cp[h].get('EMIT', 0.0) + cp[h]['E1'] + cp[h]['E2'] + cp[h]['HIGH']).astype(np.float64) for h in (0, 1))
        fr['FULL_vs_C0_full_frame'] = A.metrics(full_est, refs['C0']['full'])
        res['frames'][tag] = fr
    if 'C1' in comps and 'C2' in comps:
        res['frames']['C2_vs_C1'] = {f'h{h}': {'E1_bitwise': bool(np.array_equal(comps['C1'][h]['E1'], comps['C2'][h]['E1'])),
                                               'E2_bitwise': bool(np.array_equal(comps['C1'][h]['E2'], comps['C2'][h]['E2'])),
                                               'HIGH_rel_l1': rel_l1(comps['C2'][h]['HIGH'], comps['C1'][h]['HIGH']),
                                               'GI_rel_l1': rel_l1(gi['C2'][h], gi['C1'][h])} for h in (0, 1)}
        res['frames']['C2_vs_C1']['note'] = ('separate processes; C1 table from rt117_lr3 B1 (model86.apply), C2 table from ECROH2(SCALAR) '
                                             'on relation132_lr3.pt, HIGH read by the Dr.Jit gather (C1) vs the backend torch readout of Bs / Bt '
                                             '(C2): descriptive, not the B1 parity gate')
        if c1f.get('npz'):
            Bc1 = np.load(c1f['npz'])['B']
            p2 = out / 'frames' / 'C2_table_B.npy'
            if p2.exists():
                res['frames']['C2_vs_C1']['table_B_rel_l1'] = rel_l1(np.load(p2), Bc1)
    # ---------------- V4 / V5 / V10 / V11 ----------------
    v4 = itf.get('V4_relation')
    res['V_inputs']['V4'] = {'relation': v4, 'per_seed': {}}
    for s in SEEDS:
        ar = (itf.get('arms') or {}).get(f'C3_s{s}', {})
        if ar.get('available') and 'error' not in ar:
            res['V_inputs']['V4']['per_seed'][f's{s}'] = {'consumption': ar.get('V4_consumption'), 'effective_diagnostic': ar.get('V4_effective'),
                                                          'fraction_hs_or_ga_nonuniform': (v4 or {}).get('hs_or_ga_nonuniform_frac'),
                                                          'fraction_gt_0p5': bool((v4 or {}).get('hs_or_ga_nonuniform_frac', 0) > V4_FRACTION)
                                                          and bool((ar.get('V4_consumption') or {}).get('phi_head_present'))}
    res['V_inputs']['V5'] = {f's{s}': (itf.get('arms') or {}).get(f'C3_s{s}', {}).get('V5') for s in SEEDS}
    res['V_inputs']['V5']['VE_ci_lower_gt_0'] = {f's{s}': res['VE'].get(f's{s}', {}).get('ci95_lower_gt_0') for s in SEEDS}
    v10 = {}; v11 = {}
    for tag, ar in (itf.get('arms') or {}).items():
        if not ar.get('available') or 'error' in ar:
            continue
        cl = [hh['closures'] for hh in ar['halves']]
        v10[tag] = {'sum_tags_vs_total_rel_l1_max': max(c['sum_tags_vs_total_rel_l1'] for c in cl),
                    'high_eq_single_plus_tail_rel_l1_max': max((c['high_eq_single_plus_tail_rel_l1'] or 0.0) for c in cl),
                    'pass': all(c['pass_v10_tags'] for c in cl)}
        v11[tag] = {'frame_xri_closure_rel_l1_max': max(c['frame_xri_closure_rel_l1_max'] for c in cl),
                    'complete_EMIT_LOW_HIGH': all(c['has_EMIT_LOW_HIGH'] for c in cl), 'finite': all(c['finite'] for c in cl),
                    'pass': all(c['pass_v11_frame'] for c in cl), 'files': [f'frames/{tag}_h{h}.npz' for h in (0, 1)]}
        checks[f'closure_{tag}'] = v10[tag]['pass'] and v11[tag]['pass']
    if 'Z' in comps:
        v11['Z'] = {'complete_EMIT_LOW_HIGH': True, 'note': 'derived from the C2 frame record: EMIT / E1 / E2 of C2, HIGH = 0'}
    if 'C1' in comps:
        v11['C1'] = {'complete_EMIT_LOW_HIGH': False, 'note': 'historical renderer frame (e1 / e2 / hl; no EMIT component): not a framework frame'}
    res['V_inputs']['V10_LR3'] = v10
    res['V_inputs']['V11_LR3'] = v11
    # ---------------- phi stats / V3 inputs from steps.jsonl ----------------
    for tag, r in runs.items():
        sj = r['run_dir'] / 'steps.jsonl'
        ent = {'run_dir': str(r['run_dir']), 'steps_jsonl': str(sj), 'exists': sj.exists()}
        if sj.exists():
            rows = {}
            with open(sj, encoding='utf-8') as fh:
                for ln in fh:
                    try:
                        q = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if q.get('step') in PHI_STEPS:
                        rows[q['step']] = q
            ent['rows'] = {}
            for stp in PHI_STEPS:
                q = rows.get(stp)
                if q is None:
                    ent['rows'][str(stp)] = None
                    continue
                ent['rows'][str(stp)] = {'phi': q.get('phi'), 'head_phi_grad_norm': (q.get('gmod') or {}).get('head_phi'),
                                         'phi_pre': q.get('phi_pre'), 'zero_output_frac': q.get('zero_output_frac'),
                                         'zero_output_frac_on_positive_target': q.get('zero_output_frac_on_positive_target'),
                                         'heads_mean_max_fraclt1e-6': {k: q.get(k)[:3] if q.get(k) else None for k in ('c', 'a', 'Q', 'P')},
                                         'pred_over_target': q.get('pred_over_target'), 'dev': q.get('dev'), 'gnorm_pre': q.get('gnorm_pre')}
            ent['step_index_note'] = 'steps.jsonl step field is 1-based (row step s = update s)'
            if r['arm'] == 'h2':
                g = [(ent['rows'].get(str(x)) or {}).get('head_phi_grad_norm') for x in PHI_STEPS]
                ent['head_phi_grad_nonzero_at_1_12000_24000'] = bool(all(v is not None and v > 0 for v in g))
        tj = r['run_dir'] / 'training.json'
        if tj.exists():
            t = json.loads(tj.read_text(encoding='utf-8'))
            ent['training'] = {'status': t.get('status'), 'last_step': t.get('last_step'), 'failure': t.get('failure'),
                               'collapsed_wl114c': t.get('collapsed_wl114c'), 'train_s': t.get('train_s'), 'peak_mib': t.get('peak_mib'),
                               'checkpoint_sha256': t.get('checkpoint_sha256'), 'param_sha256': t.get('param_sha256'),
                               'final_val_whole_rel_l1': ((t.get('validation') or {}).get('rel_l1') or {}).get('whole')}
            ent['training']['completed_24000_no_nonfinite'] = bool(t.get('status') == 'completed' and t.get('last_step') == 24000)
        mm = (met.get('arms') or {}).get(tag, {})
        ent['phi_stats_final_model_geometry'] = mm.get('phi_stats_final_model_geometry')
        ent['val_zero_output_frac'] = mm.get('zero_output_frac')
        res['phi_stats'][tag] = ent
    # ---------------- V12 clause inputs (raw numbers; the verdict script decides) ----------------
    v12 = {}
    m = res['metrics']; fr = res['frames']
    ldr = lambda t: (fr.get(t, {}).get('vs_C0') or {}).get('full_frame', {}).get('ldr_rmse')
    for s in SEEDS:
        h, c = m.get(f'C3_s{s}', {}), m.get(f'C3s_s{s}', {})
        x = {'M_bin_C3': h.get('M_bin'), 'M_bin_C3s': c.get('M_bin'), 'M_bin_C1': m.get('C1', {}).get('M_bin'),
             'val_whole_rel_l1_C3': h.get('M_bin'), 'scale_C3': h.get('scale'),
             'GI_ldr_rmse_vs_C0_C3': ldr(f'C3_s{s}'), 'GI_ldr_rmse_vs_C0_C3s': ldr(f'C3s_s{s}'), 'GI_ldr_rmse_vs_C0_C1': ldr('C1'),
             'VE_ci95': res['VE'].get(f's{s}', {}).get('ci95')}
        try:
            x['i_not_collapsed'] = bool(x['val_whole_rel_l1_C3'] < 0.99 and 0.5 <= x['scale_C3'] <= 2.0)
            x['ii_Mbin_le_1p10_C3s'] = bool(x['M_bin_C3'] <= 1.10 * x['M_bin_C3s'])
            x['iii_GI_ldr_le_1p10_C3s'] = bool(x['GI_ldr_rmse_vs_C0_C3'] <= 1.10 * x['GI_ldr_rmse_vs_C0_C3s'])
            x['iv_VE_lower_gt_0'] = bool(x['VE_ci95'][0] > 0)
            x['v_Mbin_and_GI_le_1p25_C1'] = bool(x['M_bin_C3'] <= 1.25 * x['M_bin_C1'] and x['GI_ldr_rmse_vs_C0_C3'] <= 1.25 * x['GI_ldr_rmse_vs_C0_C1'])
        except (TypeError, KeyError):
            x['incomplete'] = True
        v12[f's{s}'] = x
    res['V_inputs']['V12'] = v12
    res['V_inputs']['V3'] = {tag: {'training': res['phi_stats'][tag].get('training'),
                                   'head_phi_grad_nonzero_at_1_12000_24000': res['phi_stats'][tag].get('head_phi_grad_nonzero_at_1_12000_24000')}
                             for tag in res['phi_stats'] if tag.startswith('C3_')}
    return res, checks


def orchestrate(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / 'logs').mkdir(exist_ok=True); (out / 'frames').mkdir(exist_ok=True)
    t_all = now()
    interp = [
        'M_bin = train132.evaluate_checkpoint val whole rel L1 (bin-mean single + tail vs f2 + fhF, depth F, VDEN gfloor 0.5); C1 through '
        'the native arm with the historical geometry.npz relation; C2 / C3 / C3s through the scalar / h2 arms on the frozen training '
        'relation results/int132/relation132_lr3.pt (passed explicitly, no fallback).',
        '"also by class" = the train114c / train132 cell classes of the channel-summed target (ZERO, LP <= per-light 25th percentile of '
        'positive, BR >= 90th percentile, MID = other positive): rel L1 and fractions per class; object regions (geometry.npz pobj) are '
        'reported in addition.',
        'scale = evaluate_checkpoint pred_over_target whole (prediction / target sums on val).',
        'VE: pred_C3 = L_single(x, w) = Bs[l, p, bin] + D (train132.forward deviation, the camera-event-3 single-flight estimand of the '
        'sidecar val); pred_C3s = Bs_C3s[l, p, bin] (D == 0). Sums over ok samples, all 4 lights, 3 channels, raw (no OWN denominator). '
        'Paired bootstrap = the same item resample indices for numerator and denominator; percentile 2.5 / 97.5 % of 2,000 resamples; a '
        'fresh default_rng(13261) per seed pairing (h2 s1320x vs scalar s1320x).',
        'Frames: the scene emitter SceneLights(64) state (source s / sigma by LR3Backend.source), tables from the frozen relation; launch '
        'seeds seed * 1000003 + k with b = 4 spp per launch (eval114a.readout decomposition used by WL114C), 2 halves 5001 / 5002 of 512 '
        'spp. GI_est = E2 + HIGH_single + HIGH_tail (integrated), e2 + hl (C1 historical), E2 (Z). Metrics = analyze114a.metrics / ldr '
        '(the WL114C analysis functions) vs C0 gi, Ref65 gi and Ref7 gi (Ref7 is depth-limited: labelled), full frame + every '
        'lr3_masks.npz mask with >= 500 px; half-difference noise = sqrt(mean((g0 - g1)^2)) / 2 (analyze114c).',
        'C2 frames use the split scalar tables {Bs, Bt} (HIGH_single / HIGH_tail torch readout) so that every integrated arm reads HIGH '
        'through the same code; the B1 HIGH_native parity is Stage B. Z frames are the C2 frame record with HIGH = 0 (same launches).',
        'V4 fraction = over relation rays with hit >= 0 (the rays the C3 flight consumes); a hs or ga row is non-uniform iff max - min > '
        '1e-6; the per-seed flag also requires the C3 checkpoint to carry the phi head (consumption). Effective per-ray variation of '
        'phi~ and of the spatial sender mix is reported as a diagnostic.',
        'V5 spread on the scene-emitter frame state of each C3 seed: b = functional single-flight outgoing coefficients (tail excluded: '
        'broadcast), spread_n = sum(max_s - min_s) / sum(mean_s) over the active nodes and all (bin, a, c); receivers with nonzero '
        'incident = sum of the flight incident functional e[n] > 0; patches with < 2 active nodes are included with spread 0 (variant '
        'without them reported).',
        'V10 LR3 closure: sum of component tags (EMIT, E1, E2, HIGH_single, HIGH_tail) vs EMIT + E1 + E2 + HIGH of frame_xri, and frame_xri '
        'HIGH vs HIGH_single + HIGH_tail, rel L1 <= 1e-6, every integrated arm and half. V11: EMIT, E1, E2 and >= 3-event tags present and '
        'finite, frame_xri slots equal E1 / E2 / sum of >= 3-event tags (rel L1 <= 1e-6); optical / CAM tags not applicable on LR3.',
        'phi stats: steps.jsonl rows with step in {1, 12000, 24000} (1-based); phi entropy ratio / KL / range (train132.phi_stats), '
        'head_phi gradient norm (gmod), zero-output fractions; plus phi_stats of the final model on the evaluation geometry and the val '
        'zero-output fraction of the evaluation pass.',
        'V12 clause booleans are provided as inputs (raw numbers next to them); the verdict is left to the verdict script.',
    ]
    chk, pinfo = protocol_assertions()
    result = {'module': 'eval132_lr3', 'protocol': pinfo, 'protocol_text_assertions': chk, 'mode': 'dev' if a.dev else 'full',
              'git_head': git_head(), 'script_uncommitted_status': git_dirty_self(), 'code_sha256': code_sha(),
              'date': time.strftime('%Y-%m-%d %H:%M:%S'), 'argv': sys.argv, 'python': sys.executable, 'interpretations': interp,
              'inputs': {'data': str(a.data), 'relation': str(a.relation), 'sidecar_root': str(a.sidecar_root), 'c0': str(a.c0),
                         'ref65': str(a.ref65), 'ref7': str(a.ref7), 'masks': str(a.masks), 'c1_ckpt': str(C1_CKPT),
                         'runs': {k: {kk: str(vv) for kk, vv in v.items()} for k, v in run_paths(a).items()}},
              'settings': {'frame_spp_per_half': DEV_FRAME_SPP if a.dev else FRAME_SPP, 'frame_seeds': FRAME_SEEDS, 'frame_b': FRAME_B,
                           'res': RES, 'val_items': DEV_ITEMS if a.dev else 'all (16)', 'VE_boot': VE_BOOT, 'VE_seed': VE_SEED,
                           'mask_min_px': MASK_MIN_PX, 'phi_steps': PHI_STEPS},
              'workers': {}}
    # relation identity = the content digest recorded in sources132 (tensors only). The raw file sha256 is reported, not gated: the
    # frozen lr3_132 selftest stage B re-saves results/int132/relation132_lr3.pt (same tensors, new JSON meta -> new file bytes).
    result['inputs']['relation_file_sha256'] = sha256_file(a.relation)
    result['inputs']['relation_file_sha256_matches_sources132'] = result['inputs']['relation_file_sha256'] == pinfo['relation_lr3_sources132']['file_sha256']
    checks = {'protocol_text_assertions': all(chk.values()), 'protocol_sha_matches_sources132': pinfo['protocol_sha_matches_sources132']}
    recs = {}
    parts = [p for p in a.parts.split(',') if p]
    for part in ('metrics', 'c1frames', 'intframes'):
        rp = out / f'worker_{part}.json'
        if part in parts and (a.force or not rp.exists()):
            cmd = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', part] + [x for x in sys.argv[1:] if x != '--force']
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
            t0 = now()
            with open(out / 'logs' / f'{part}.log', 'w', encoding='utf-8') as lf:
                cp = subprocess.run(cmd, cwd=str(HERE), stdout=lf, stderr=subprocess.STDOUT, env=env)
            result['workers'][part] = {'returncode': cp.returncode, 'seconds': now() - t0, 'log': str(out / 'logs' / f'{part}.log')}
        elif rp.exists():
            result['workers'][part] = {'reused': True}
        if rp.exists():
            recs[part] = json.loads(rp.read_text(encoding='utf-8'))
            result['workers'].setdefault(part, {})['record'] = str(rp)
            result['workers'][part]['record_sha256'] = sha256_file(rp)
            if recs[part].get('error'):
                checks[f'worker_{part}_error_free'] = False
        else:
            checks[f'worker_{part}_record'] = False
    res, c2 = aggregate(a, out, recs, interp)
    result.update(res)
    checks.update(c2)
    for part, r in recs.items():
        for k in ('nvidia_smi_start', 'nvidia_smi_end'):
            if k in r:
                result['workers'][part][k] = r[k]
    if 'intframes' in recs:
        it = recs['intframes']
        result['intframes_info'] = {k: it.get(k) for k in ('backend_init_s', 'geo_identity', 'relation', 'chart_vs_relation', 'source', 'mitsuba', 'lr3_132_code_sha256')}
        result['intframes_arms'] = {t: {k: v for k, v in ar.items() if k not in ('halves',)} | {'halves': [{kk: vv for kk, vv in hh.items() if kk != 'provenance'} for hh in ar.get('halves', [])]}
                                    for t, ar in it.get('arms', {}).items()}
        result['provenance_frames'] = {t: [hh.get('provenance') for hh in ar.get('halves', [])] for t, ar in it.get('arms', {}).items()}
        checks['chart_equals_relation_masses'] = bool((it.get('chart_vs_relation') or {}).get('pass'))
        for t, ar in it.get('arms', {}).items():
            if ar.get('available') and 'error' in ar:
                checks[f'intframes_{t}_ran'] = False
    dg = pinfo['relation_lr3_sources132']['digest']
    seen = {}
    for tag, ar in ((recs.get('metrics') or {}).get('arms') or {}).items():
        if ar.get('relation_file'):
            seen[f'metrics_{tag}'] = ar.get('relation_digest')
    if 'intframes' in recs and recs['intframes'].get('relation'):
        seen['intframes'] = recs['intframes']['relation'].get('digest')
    result['inputs']['relation_digests_used'] = seen
    checks['relation_digest_matches_sources132'] = bool(seen) and all(v == dg for v in seen.values())
    if 'c1frames' in recs:
        result['c1frames_info'] = recs['c1frames']
    if 'metrics' in recs:
        result['metrics_info'] = {k: recs['metrics'].get(k) for k in ('relation_file_sha256', 'geometry_npz_sha256', 'val_items_sha256', 'train132_code')}
    result['availability'] = {k: v['exists'] for k, v in run_paths(a).items()}
    result['checks'] = checks
    result['all_checks_pass'] = bool(all(checks.values()))
    result['seconds_total'] = now() - t_all
    jdump(out / 'lr3_result.json', result)
    print('LR3_RESULT', json.dumps({'all_checks_pass': result['all_checks_pass'], 'failed': [k for k, v in checks.items() if not v],
                                    'seconds': round(result['seconds_total'])}), flush=True)
    return 0 if result['all_checks_pass'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--c0', required=True, help='C0 reference npz from lr3_edit132.py ref (keys full / di / gi and halves _A / _B)')
    ap.add_argument('--ref65', default=str(REF65))
    ap.add_argument('--ref7', default=str(REF7))
    ap.add_argument('--masks', default=str(MASKS))
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--relation', default=str(REL))
    ap.add_argument('--sidecar-root', default=str(SIDE))
    ap.add_argument('--train-root', default=str(TRAIN))
    ap.add_argument('--ckpt-file', default='model.pt', help='checkpoint file name inside each run dir (full: model.pt)')
    ap.add_argument('--c3', action='append', help='SEED=PATH explicit C3 checkpoint (dev)')
    ap.add_argument('--c3s', action='append', help='SEED=PATH explicit C3s checkpoint (dev)')
    ap.add_argument('--parts', default='metrics,c1frames,intframes')
    ap.add_argument('--mem-gb', type=float, default=10.0, help='per-worker torch memory cap')
    ap.add_argument('--dev', action='store_true', help=f'reduced: {DEV_FRAME_SPP} spp per half, {DEV_ITEMS} val items')
    ap.add_argument('--force', action='store_true', help='re-run workers whose record exists')
    ap.add_argument('--device', default='cuda', help='metrics worker device (cpu: development checks only)')
    ap.add_argument('--worker', default=None, choices=[None, 'metrics', 'c1frames', 'intframes'])
    a = ap.parse_args()
    for k in ('out', 'c0', 'ref65', 'ref7', 'masks', 'data', 'relation', 'sidecar_root', 'train_root'):   # absolute paths (workers / records)
        setattr(a, k, str(Path(getattr(a, k)).resolve()))
    for k in ('c3', 'c3s'):
        if getattr(a, k):
            setattr(a, k, [s.split('=', 1)[0] + '=' + str(Path(s.split('=', 1)[1]).resolve()) for s in getattr(a, k)])
    if not a.dev:
        if a.ckpt_file != 'model.pt' or a.c3 or a.c3s:
            print('full mode: protocol arms are the final model.pt of each run (use --dev for other checkpoints)', flush=True)
            return 2
    if a.worker:
        out = Path(a.out)
        (out / 'frames').mkdir(parents=True, exist_ok=True)
        rp = out / f'worker_{a.worker}.json'
        t0 = now()
        try:
            fn = {'metrics': worker_metrics, 'c1frames': worker_c1frames, 'intframes': worker_intframes}[a.worker]
            rec = fn(a, out)
        except Exception:  # noqa: BLE001
            rec = {'worker': a.worker, 'error': traceback.format_exc()}
            print(rec['error'], flush=True)
        rec['seconds'] = now() - t0
        rec['code_sha256'] = code_sha()
        jdump(rp, rec)
        sys.stdout.flush()
        os._exit(0 if 'error' not in rec else 2)
    try:
        rc = orchestrate(a)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        rc = 2
    sys.stdout.flush()
    return rc


if __name__ == '__main__':
    sys.exit(main())
