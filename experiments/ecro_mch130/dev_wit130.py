"""WL130 development probe (non-evidence): same-moment witness by axis and resolution on the WL128 fixtures (dev lights).
ws<n>: spatial-axis witness at n_xy = n (moments of every n_xy x n_xy x * x * lattice unchanged);
wa<n>: angular-axis witness at n_ang = n. Value = noise-corrected L1 bias of the witness response vs the exact response; any linear
consumption of those moments has error >= about half of it on one of the two inputs."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'ecro_opt128'))
import torch
import optics128 as O, ports128 as P, scene128 as S, arms128 as A, evalbc128 as E
from dev_src130 import witness_atoms
DT, DEV = O.DT, O.DEV

def run(name, n_half, li, NXY=(3, 5, 7, 9, 13, 17), NANG=(3, 7, 11, 15)):
    pl = S.placement(name); lt = S.sample_lights(1280001, 4, S.LIGHT_AVOID)[li]
    tests = [(f'ws{n}', P.Lattice(n, 3), (0, 1)) for n in NXY] + [(f'wa{n}', P.Lattice(3, n), (2, 3)) for n in NANG]
    arms = ['B0'] + [t[0] for t in tests]
    res = {a: E.zero_maps() for a in arms}
    for h in range(2):
        g = torch.Generator(device=DEV); g.manual_seed(130001 * 2 + h)
        ga = torch.Generator(device=DEV); ga.manual_seed(130001 * 2 + h + 7_000_001)
        sinks = {a: A.Sink(pl, lt, res[a][h]) for a in arms}
        done = 0
        while done < n_half:
            nb = min(1 << 18, n_half - done)
            Pb, f, d_in, flux = S.atoms(pl, lt, nb, g); flux = flux * (nb / n_half)
            A.arm_b0(pl, sinks['B0'], Pb, f, d_in, flux, ga)
            for nm, lat, ax in tests:
                Pw, fw, dw, flw = witness_atoms(pl, lat, Pb, f, d_in, flux, ax)
                A.arm_b0(pl, sinks[nm], Pw, fw, dw, flw, ga)
            done += nb
    out = {a: {k: v for k, v in E.metrics(res[a], res['B0']).items() if k in ('bias_0.78125', 'bias_3.125', 'bias_6.25', 'fam_bias3', 'core_capture')} for a in arms[1:]}
    out['noise'] = E.halves_noise(res['B0']); out['fam_share'] = E.metrics(res['B0'], res['B0'])['fam_share']
    return out

if __name__ == '__main__':
    name, n_half, li = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    r = run(name, n_half, li)
    print(name, li, 'share', [round(x, 3) for x in r['fam_share']], 'noise3', round(r['noise']['noise_3.125'], 4))
    for a, v in r.items():
        if a.startswith('w'):
            print(f"  {a:5s} b3 {v['bias_3.125']:.3f} b6 {v['bias_6.25']:.3f} core {v['core_capture']:.3f} fam3 {[None if x is None else round(x, 3) for x in v['fam_bias3']]}")
    o = HERE.parent.parent / 'results' / 'mch130' / 'dev' / 'wit' / f'{name}_L{li}.json'; o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(r, indent=1, default=float))
