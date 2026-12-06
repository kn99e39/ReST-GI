"""WL120 (OCQ v1) job plans: ROOT/plans/<stage>.jobs (one jobs120.py call per line).  SCALE divides the camera-pass and reference
sample budgets (development only; the frozen run uses SCALE 1).
  python plan120.py ROOT STAGE SCALE"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import views120 as J  # noqa: E402  (pure data: no CUDA import)

SPP = 512                 # camera passes: 16 launches x 32 spp per seed, 2 seeds (the WL119B Stage D probe budget)
REF_SPP = 32768           # path references of new fixture-views: 4 passes (the WL119B new-fixture-view budget)
GATED = J.GATED_VIEWS
MAPS = ([('sph', l, 'm1') for l in J.SPH_LAYS] + [('sph', 'coarse_m1', 'm0'), ('sph', 'spr_m4', 'm0')]
        + [('lens', l, 'm1') for l in J.LENS_LAYS] + [('lens', 'L72_m1', 'm0'), ('lens', 'L72x4_m4', 'm0')])


def plan(root, stage, scale):
    spp = max(32, SPP // scale); rspp = max(1024, REF_SPP // scale)
    if stage == 'B':
        L = ['contract']
    elif stage == 'M':
        L = [f'mapbuild {o} {l} {k}' for o, l, k in MAPS]
        L += [f'mapbuild {"lens" if fix.startswith("LZ") else "sph"} {lay} {order} {fix}' for fix, ms in J.MAPS_REBUILT.items()
              for order, lay in ms]
    elif stage == 'D1':
        L = [f'cpass {v} {k} {spp}' for v in GATED for k in (0, 1)]
    elif stage == 'D2':
        # heaviest first (lens views carry many TIR branches), then the references and the object-level E1 jobs
        rest = [v for v in J.VIEWS if v not in GATED]
        order = sorted(rest, key=lambda v: (0 if v.startswith('LZ') else 1, v))
        L = [f'cpass {v} {k} {spp}' for v in order for k in (0, 1)]
        L += [f'ref {v} {p} {rspp}' for v in sorted(J.NEW_FV) for p in range(4)]
        L += ['e1 sph', 'e1 lens']
    elif stage == 'E':
        L = ['bench']
    else:
        raise SystemExit(f'unknown stage {stage}')
    d = Path(root) / 'plans'; d.mkdir(parents=True, exist_ok=True)
    (d / f'{stage}.jobs').write_text(''.join(f'jobs120.py {root} {x}\n' for x in L))
    print(f'plan {stage}: {len(L)} jobs (spp {spp}, ref spp {rspp})')


if __name__ == '__main__':
    plan(sys.argv[1], sys.argv[2], int(sys.argv[3]))
