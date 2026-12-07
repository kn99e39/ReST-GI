"""WL119A development debug (NOT evidence): flux balance of the glass first event: entering flux from s vs leaving flux from the
probe table F1 and from EXC.  python dev3_d01.py OUT"""
import json, math, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import tracer_d01 as T  # noqa: E402


def main(out):
    out = Path(out); R = {}
    Te = np.load(out / 'exc_dev.npy')
    ctx = T.Ctx(C.FIXTURES['S'], 'V0', 128); L = ctx.L
    s = ctx.source(C.FIXTURES['S']['lights'])
    sg = s[L.NRECT:L.NRECT + 32]
    A = float(L.PAREA[L.NRECT])
    R['phi_in_from_s'] = float(sg.sum() * A)
    # exact entering flux: power of the light intercepted by the sphere (small-source approximation)
    lp = np.array(C.FIX_LIGHT['pos']); c = np.array(C.FIX_SPHERE_C); d = np.linalg.norm(lp - c)
    Ls = C.FIX_LIGHT['L'][0]
    R['phi_in_analytic'] = float(3 * Ls * math.pi * C.R_LIGHT ** 2 * math.pi * C.R_SPH ** 2 / d ** 2)
    tab = ctx.build_table(512, 960012, sub=1, glass_samples=1024)
    f1 = tab['F1'][L.NRECT:L.NRECT + 32]
    zc = (np.arange(C.NZ) + 0.5) / C.NZ
    cosb = np.repeat(zc, C.NPHI)
    R['phi_out_from_F1'] = float((f1 * cosb[None, :, None]).sum() * A * T.DOMEGA_BIN)
    bq = ctx.apply_exc_first(Te, s)
    R['phi_out_from_exc'] = float((bq * cosb[None, :, None]).sum() * A * T.DOMEGA_BIN)
    R['cnt_glass_mean'] = float(tab['cnt'][L.NRECT:L.NRECT + 32].mean())
    print(json.dumps(R, indent=1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
    os._exit(0)
