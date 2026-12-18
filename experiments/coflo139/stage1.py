"""Run matched WL130B replay and canonical qualification as separate processes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / 'stage1.json').read_text(encoding='utf8'))
ARMS = PROTOCOL['canonical_arms']
OUT = ROOT / 'results/coflo139/stage1'
CHECKPOINTS = ROOT / 'results/mch130/stageT'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf8')


def open_legacy():
    sys.path.insert(0, str(HERE.parent / 'ecro_hist130b'))
    import stack130b
    return stack130b


def run_legacy(out, wl, stage):
    original = open_legacy()
    original.CM.OUT = out
    cfg, cam = original.cfg_cam(wl)
    fixture = PROTOCOL['fixtures'][wl]
    if cfg != fixture['configuration'] or cam != fixture['camera']:
        raise ValueError('Frozen fixture or camera differs from original.')
    if stage == 'maps':
        original_run = original.EV.run_config

        def capture(*args, **kwargs):
            result, info = original_run(*args, **kwargs)
            original.torch.save({a: result[a] for a in ARMS}, out / 'receiver_state.pt')
            return result, info

        original.EV.run_config = capture
        original.job_maps(wl)
    else:
        original.job_readout(wl)


def make_scene(fixture, device):
    from coflo.geometry.convex import Domain, Rigid
    from coflo.geometry.optical_room import OpticalRoom
    from coflo.geometry.ports import Face, Ports
    from lens_fixture import LensDomain, LensPorts

    cfg = fixture['configuration']
    if cfg['object']['shape'] == 'sphere':
        r = fixture['sphere_radius']
        domain = Domain('SPH', [('ball', (0, 0, 0), r)], faces=['sphere'], device=device)
        ports = Ports(domain, [Face('sphere', 8, 4, r=r, device=device)])
    else:
        domain = LensDomain(device)
        ports = LensPorts(domain)
    rigid = Rigid(None, cfg['object']['c'], device=device)
    return OpticalRoom(domain, rigid, ports, tuple(cfg['lights']), fixture['radius'], fixture['face_rgb'])


def load_arms(scene):
    from coflo.materials.dielectric import LearnK, PhysK, load_boundary_net

    arms = {'B4': PhysK(scene.dom)}
    for seed, expected in PROTOCOL['checkpoint_sha256'].items():
        name = f'C2_s{seed}'
        path = CHECKPOINTS / f'C2_SMOOTH_seed{seed}.pt'
        if sha(path) != expected:
            raise ValueError(f'Frozen checkpoint checksum mismatch: {path.name}')
        net = load_boundary_net(path, device=scene.device)
        arms[name] = LearnK(scene.dom, net)
    return arms


def response_seeds(source_seed):
    # WL130 eval130.stream_seed, B4 and the two learned C2 streams.
    return {
        a: [source_seed * 2 + h + 7_000_001 + (8 * 100_003 + 17 * (int(a[4:]) % 1000) if a.startswith('C2_s') else 0)
            for h in range(2)]
        for a in ARMS
    }


def settings():
    import torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.cuda.set_per_process_memory_fraction(0.85)
    return torch.device('cuda')


def standalone_check():
    legacy = ROOT / 'experiments'
    leaks = []
    for key, module in tuple(sys.modules.items()):
        file = getattr(module, '__file__', None)
        if isinstance(file, str) and Path(file).resolve().is_relative_to(legacy):
            if not Path(file).resolve().is_relative_to(HERE):
                leaks.append(key)
    if leaks:
        raise RuntimeError(f'Canonical execution used historical modules: {leaks}')
    return leaks


def canonical_maps(out, wl, fixture, scene, arms, smoke):
    import torch
    from coflo.transport.optical_room import solve_optical_room

    n = PROTOCOL['maps_samples_per_half'] if not smoke else 1024
    state = solve_optical_room(
        scene, scene.lights[0], arms, response_seeds(fixture['maps_seed']),
        family=fixture['family'], samples_per_half=n,
        source_seed=fixture['maps_seed'], room_seed=fixture['room_seed'],
        room_samples=PROTOCOL['room_samples_per_cell'],
        batch_size=PROTOCOL['maps_chunk'],
    )
    stack = out / 'stack'
    raw, maps = {}, {}
    for name, receiver in state.receivers.items():
        raw[name] = {'maps': receiver.families.float().cpu(), 'omaps': receiver.orders.float().cpu(),
                     'xb': receiver.boundary.float().cpu()}
        E, ER = receiver.float32_irradiance()
        maps[name] = {'E': E, 'ER': ER, 'flux_fam': raw[name]['maps'][:, :4].double().sum(2).float()}
    torch.save(raw, out / 'receiver_state.pt')
    torch.save({'kind': fixture['family'], 'arms': maps}, stack / f'maps_{wl}.pt')
    save_json(stack / f'maps_{wl}.json', {
        'workload': wl, 'n_half': n, 'n_atoms': state.atom_counts,
        'ledger': {a: ledger.report() for a, ledger in state.ledgers.items()},
        'seconds': state.composition_seconds, 'room_state_seconds': state.room_seconds,
        'state_bytes': sum(x.numel() * x.element_size() for receiver in state.receivers.values()
                           for x in (receiver.families, receiver.orders, receiver.boundary)),
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'historical_imports': standalone_check(),
    })


def canonical_readout(out, wl, fixture, scene, arms, smoke):
    import torch
    from coflo.rendering.optical_room import read_room, read_through_dielectric

    stack = out / 'stack'
    maps = torch.load(stack / f'maps_{wl}.pt', weights_only=True)['arms']
    res = PROTOCOL['resolution'] if not smoke else 24
    spp = PROTOCOL['camera_samples_per_half'] if not smoke else 4
    camera = fixture['camera']
    arrays, camera_stats = {}, {}
    start = time.perf_counter()
    for h, seed in enumerate(fixture['readout_seeds']):
        fields = {a: {'m': maps[a]['E'][h].double().to(scene.device)} for a in ARMS}
        if fixture['family'] == 'BOUNCE':
            for a in ARMS:
                fields[a]['mR'] = maps[a]['ER'][h].double().to(scene.device)
            r, cls, points = read_room(scene, camera, res, fields, spp, spp, seed)
            for a in ARMS:
                arrays[f'M{h}_{a}'] = r[a]['m'][..., 0, :]
                arrays[f'MR{h}_{a}'] = r[a]['mR'][..., 0, :]
        else:
            img, cover, trunc, calls = read_through_dielectric(
                scene, camera, res, spp, seed, arms, {a: e['m'] for a, e in fields.items()},
                samples_per_chunk=PROTOCOL['lens_camera_chunk'],
            )
            r, cls, points = read_room(scene, camera, res, fields, spp, spp, seed + 500)
            for a in ARMS:
                arrays[f'M{h}_{a}'] = img[a]
                arrays[f'MO2{h}_{a}'] = r[a]['m'][..., 1, :]
            arrays[f'cover{h}'] = cover
            camera_stats[f'truncated_h{h}'] = trunc
            camera_stats[f'invocations_h{h}'] = calls
        arrays[f'cls{h}'] = cls
        arrays[f'pmap{h}'] = points
    np.savez(stack / f'img_{wl}.npz', **{k: v.astype(np.float32) for k, v in arrays.items()})
    save_json(stack / f'readout_{wl}.json', {
        **camera_stats, 'seconds': time.perf_counter() - start, 'resolution': res,
        'spp_half': spp, 'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'historical_imports': standalone_check(),
    })


def canonical(out, wl, stage, smoke):
    import torch

    device = settings()
    fixture = PROTOCOL['fixtures'][wl]
    scene = make_scene(fixture, device)
    arms = load_arms(scene)
    torch.cuda.reset_peak_memory_stats()
    if stage == 'maps':
        canonical_maps(out, wl, fixture, scene, arms, smoke)
    else:
        canonical_readout(out, wl, fixture, scene, arms, smoke)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('original', 'canonical'))
    parser.add_argument('workload', choices=PROTOCOL['fixtures'])
    parser.add_argument('stage', choices=('maps', 'readout'))
    parser.add_argument('--smoke', action='store_true', help='Development only, canonical low-budget execution.')
    args = parser.parse_args()
    if args.smoke and args.arm != 'canonical':
        parser.error('--smoke is for canonical development only')
    out = OUT / ('development' if args.smoke else args.arm) / args.workload
    (out / 'stack').mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    start = time.perf_counter()
    if args.arm == 'original':
        run_legacy(out, args.workload, args.stage)
    else:
        canonical(out, args.workload, args.stage, args.smoke)
    import torch
    save_json(out / f'env_{args.stage}.json', {
        'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'protocol_sha256': sha(HERE / 'stage1.json'),
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': np.__version__,
        'gpu': torch.cuda.get_device_name(), 'elapsed_seconds': time.perf_counter() - start,
        'checkpoints': {seed: sha(CHECKPOINTS / f'C2_SMOOTH_seed{seed}.pt')
                        for seed in PROTOCOL['checkpoint_sha256']},
    })
    print(f'{args.arm} {args.workload} {args.stage} completed', flush=True)


if __name__ == '__main__':
    main()
