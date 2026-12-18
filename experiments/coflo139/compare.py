"""Apply the frozen WL139 Stage 1 equivalence criteria to saved outputs."""

import json

import numpy as np
import torch

from stage1 import ARMS, HERE, OUT, PROTOCOL, save_json


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def compare(a, b, *, exact=False):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'Incompatible shape, dtype or finite support: {a.shape}, {b.shape}')
    is_exact = bool((a == b).all())
    scale = float(np.max(np.abs(a), initial=0.0))
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if exact or a.dtype.kind not in 'fc':
        passed = is_exact
    else:
        kind = 'float32' if a.dtype == np.float32 else 'float64'
        lim = PROTOCOL[f'{kind}_reduction_rtol'] * np.abs(a) + PROTOCOL[f'{kind}_reduction_scaled_atol'] * scale
        passed = bool((delta <= lim).all())
    return {'passed': passed, 'exact': is_exact, 'max_abs': float(delta.max(initial=0.0)), 'reference_peak': scale,
            'differing_elements': int(np.count_nonzero(delta))}


def family_comparisons(wl):
    r0, r1 = (OUT / a / wl for a in ('original', 'canonical'))
    f0, f1 = r0 / 'stack', r1 / 'stack'
    rm0, rm1 = (torch.load(d / 'receiver_state.pt', weights_only=True) for d in (r0, r1))
    m0, m1 = (torch.load(d / f'maps_{wl}.pt', weights_only=True) for d in (f0, f1))
    j0, j1 = (read(d / f'maps_{wl}.json') for d in (f0, f1))
    c0, c1 = (read(d / f'readout_{wl}.json') for d in (f0, f1))
    fields = {}
    for arm in ARMS:
        for key in rm0[arm]:
            fields[f'{arm}/{key}'] = compare(rm0[arm][key], rm1[arm][key])
        for key in m0['arms'][arm]:
            fields[f'{arm}/{key}'] = compare(m0['arms'][arm][key], m1['arms'][arm][key])
        for key, val in j0['ledger'][arm].items():
            fields[f'{arm}/ledger/{key}'] = compare(val, j1['ledger'][arm][key], exact=(key=='orders'))
        fields[f'{arm}/atom_count'] = compare(j0['n_atoms'][arm], j1['n_atoms'][arm], exact=True)

    with np.load(f0 / f'img_{wl}.npz') as im0, np.load(f1 / f'img_{wl}.npz') as im1:
        for key in im1.files:
            digits = key.startswith(('cls', 'cover'))
            fields[f'camera/{key}'] = compare(im0[key], im1[key], exact=digits)
        for arm in ARMS:
            combo = [f'M{h}_{arm}' for h in range(2)]
            if PROTOCOL['fixtures'][wl]['family'] == 'FIX':
                combo += [f'MO2{h}_{arm}' for h in range(2)]
            final = lambda z: sum(z[k] for k in combo) / 2
            fields[f'render/{arm}'] = compare(final(im0), final(im1))

    for h in range(2):
        for k in ('truncated', 'invocations'):
            key = f'{k}_h{h}'
            if key in c1:
                for arm in ARMS:
                    fields[f'camera/{k}/{h}/{arm}'] = compare(c0[key][arm], c1[key][arm], exact=(k=='invocations'))
    env = {side: {k: read(d / f'env_{k}.json') for k in ('maps', 'readout')}
           for side, d in (('R0', r0), ('R1', r1))}
    for record in (env['R0']['maps'], env['R0']['readout'], env['R1']['maps'], env['R1']['readout']):
        if record['protocol_sha256'] != env['R1']['maps']['protocol_sha256']:
            raise ValueError('Candidates used different protocols')
        if record['checkpoints'] != PROTOCOL['checkpoint_sha256']:
            raise ValueError('Candidates used different checkpoints')
        if record['revision'] != env['R1']['maps']['revision']:
            raise ValueError('Candidates were not run from the same frozen checkout')
    if j1['historical_imports'] or c1['historical_imports']:
        raise ValueError('Canonical run loaded historical modules')
    return {
        'passed': all(v['passed'] for v in fields.values()),
        'measurements': fields,
        'original': {'room_seconds': j0['room_state_seconds'], 'composition_seconds': j0['seconds'],
                     'peak_maps_bytes': j0['peak_gpu_bytes'], 'peak_readout_bytes': c0['peak_gpu_bytes']},
        'canonical': {'room_seconds': j1['room_state_seconds'], 'composition_seconds': j1['seconds'],
                      'peak_maps_bytes': j1['peak_gpu_bytes'], 'peak_readout_bytes': c1['peak_gpu_bytes'],
                      'state_bytes': j1['state_bytes'], 'readout_seconds': c1['seconds']},
        'environments': env,
        'intermediate': read(OUT / 'intermediate' / f'{wl}.json'),
    }


if __name__ == '__main__':
    results = {wl: family_comparisons(wl) for wl in PROTOCOL['fixtures']}
    save_json(OUT / 'comparison.json', results)
    for wl, record in results.items():
        failed = [k for k,v in record['measurements'].items() if not v['passed']]
        print(wl, 'PASS' if not failed else 'FAIL', len(record['measurements']), failed, flush=True)
    raise SystemExit(0 if all(r['passed'] for r in results.values()) else 1)
