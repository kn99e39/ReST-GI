"""WL118C Stage D focused physical / runtime contract checks of a trained checkpoint (any train118c arm), same machine.

  zero source          apply(f, 0) == 0 exactly
  non-negativity       min output >= 0 for 4 random non-negative sources and the dataset's first training item
  superposition        max |apply(s1 + s2) - apply(s1) - apply(s2)| / max |apply(s1 + s2)| (float32)
  source independence  the generator factors take no source (structural: factors(gs) is computed once and reused)
  determinism / state  factors(gs) twice in one process: bitwise equal; factors(gs_edit) after factors(gs) equals a fresh
                       evaluation of gs_edit (no persistent generator state)
  geometry conditioning supported edit = rigid translation of the whole scene by (0.5, 0, 0.25) m: hit / dbin / form factors are
                       invariant, the generator's centre input changes; frozen weights regenerate factors; reports the relative
                       change of the factors and of the table for the first training item (must be > 0: the generator reads the
                       edited geometry)
  ownership            single (use_global=False) + global (use_single=False) == full apply (no double counting, float32 rel)
  runtime              median of 20 warm runs (CUDA-synchronised): factors(gs), apply for one 4-light item; peak memory

    python contract118c.py <data_root> <out.json> TAG=RUN_DIR [...]
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train118c as TR  # noqa: E402

T, M, DEV = TR.T, TR.M, TR.DEV


def timed(fn, n=20):
    ts = []
    for i in range(n + 3):
        torch.cuda.synchronize(); t0 = time.perf_counter(); r = fn(); torch.cuda.synchronize()
        if i >= 3:
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), r


@torch.no_grad()
def check(rd, data):
    meta = json.loads((Path(rd) / 'meta.json').read_text())
    gs, rows = T.geostate(data); gin = T.input_state(gs)
    torch.manual_seed(meta['seed'])
    model = M.ECRO().to(DEV); model.mat_states = rows
    TR.STAB.init_arm(model, meta['arm'])
    model.load_state_dict(torch.load(Path(rd) / 'model.pt', map_location=DEV)); model.eval()
    arm = meta['arm']
    fac = lambda g: TR.factors(model, g, arm)
    f = fac(gin)
    s0 = TR.LazyItem(sorted((data / 'train').glob('g*.npz'))[0]).tensors()[0]
    g = torch.Generator(device=DEV).manual_seed(118)
    rnd = [torch.rand(s0.shape, generator=g, device=DEV) * s0.max() for _ in range(4)]
    out = {'arm': arm, 'seed': meta['seed']}
    out['zero_source_max_abs'] = float(model.apply(f, gs, torch.zeros_like(s0)).abs().max())
    out['min_output'] = min(float(model.apply(f, gs, x).min()) for x in rnd + [s0])
    y12 = model.apply(f, gs, rnd[0] + rnd[1]); y1 = model.apply(f, gs, rnd[0]); y2 = model.apply(f, gs, rnd[1])
    out['superposition_rel_max'] = float((y12 - y1 - y2).abs().max() / y12.abs().max())
    full = model.apply(f, gs, s0); a = model.apply(f, gs, s0, use_global=False); b = model.apply(f, gs, s0, use_single=False)
    out['single_plus_global_minus_full_rel_max'] = float((a + b - full).abs().max() / full.abs().max().clamp(min=1e-30))
    f2 = fac(gin)
    out['factors_repeat_bitwise'] = all(bool(torch.equal(f[k], f2[k])) for k in f)
    ge = type('GE', (), {})(); ge.__dict__.update(gin.__dict__)
    ge.cen = gin.cen + torch.tensor([0.5, 0.0, 0.25], device=DEV)
    fe = fac(ge)
    del f2
    torch.cuda.empty_cache()
    model2 = M.ECRO().to(DEV); model2.mat_states = rows; TR.STAB.init_arm(model2, arm)
    model2.load_state_dict(torch.load(Path(rd) / 'model.pt', map_location=DEV)); model2.eval()
    fe2 = TR.factors(model2, ge, arm)
    out['edit_after_base_equals_fresh_bitwise'] = all(bool(torch.equal(fe[k], fe2[k])) for k in fe)
    out['edit_factor_rel_change'] = {k: float((fe[k] - f[k]).abs().sum() / f[k].abs().sum().clamp(min=1e-30)) for k in f}
    te = model.apply(fe, gs, s0)
    out['edit_table_rel_change'] = float((te - full).abs().sum() / full.abs().sum().clamp(min=1e-30))
    del fe, fe2, model2, te
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out['factors_ms'], _ = timed(lambda: fac(gin)); out['factors_ms'] *= 1e3
    out['apply_4_lights_ms'], _ = timed(lambda: model.apply(f, gs, s0)); out['apply_4_lights_ms'] *= 1e3
    out['peak_mib_inference'] = torch.cuda.max_memory_allocated() / 2 ** 20
    out['N'] = gs.N
    out['pass'] = bool(out['zero_source_max_abs'] == 0.0 and out['min_output'] >= 0.0 and out['superposition_rel_max'] <= 1e-5 and
                       out['single_plus_global_minus_full_rel_max'] <= 1e-6 and out['factors_repeat_bitwise'] and
                       out['edit_after_base_equals_fresh_bitwise'] and out['edit_table_rel_change'] > 0.0)      # protocol stageCD contracts
    del model, f
    torch.cuda.empty_cache()
    return out


def main(data, outp, *specs):
    data = Path(data)
    res = json.loads(Path(outp).read_text()) if Path(outp).exists() else {}
    for spec in specs:
        tag, rd = spec.split('=', 1)
        if tag in res:
            continue
        res[tag] = check(rd, data); res[tag]['run_dir'] = rd; res[tag]['gpu'] = torch.cuda.get_device_name(0)
        Path(outp).write_text(json.dumps(res, indent=1))
        print('CONTRACT', tag, json.dumps(res[tag]), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
