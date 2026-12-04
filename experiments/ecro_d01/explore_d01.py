"""WL119A (D01) fixture-design exploration (NOT evidence; seed family 95xxxx; before the protocol freeze): candidate fixture light
positions -> preview renders + whole-image path-family shares, to choose a light whose refractive caustic is camera-visible.
  python explore_d01.py OUT"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_d01 as C  # noqa: E402
import tracer_d01 as T  # noqa: E402

CANDS = {'L1': [0.35, 1.70, 0.15], 'L2': [0.45, 1.65, -0.60], 'L3': [0.60, 1.60, -0.90], 'L4': [-0.50, 1.65, -0.70]}


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = {}
    for name, pos in CANDS.items():
        for kind in ('diel', 'opaque'):
            cfg = {'object': C.sphere_cfg(kind, C.FIX_SPHERE_C), 'lights': [C.light(pos, 60.0)]}
            for cam in ('V0', 'V1'):
                ref = T.reference(cfg, cam, 128, 4096, 950001, 'path')
                np.save(out / f'ref_{name}_{kind}_{cam}.npy', ref)
            ctx = T.Ctx(cfg, 'V0', 128)
            dec = ctx.camera(128, 950002)
            m, _ = ctx.masks()
            em = m == 6
            ok = (m >= 1) & (m <= 5)
            for _ in range(3):   # dilate the emitter exclusion by 3 px
                e2 = em.copy(); e2[1:] |= em[:-1]; e2[:-1] |= em[1:]; e2[:, 1:] |= em[:, :-1]; e2[:, :-1] |= em[:, 1:]; em = e2
            ok &= ~em
            tot = dec[..., 0, :][ok].sum()
            sh = lambda b: float(dec[..., b, :][ok].sum() / tot)
            R[f'{name}_{kind}'] = {'HIGH_R1': sh(2 + 6 + 2) + sh(2 + 6 + 5), 'UNREACH_R1': sum(sh(2 + 6 + 3 + e) for e in range(3)),
                                   'dmed_HIGH': sh(25), 'EMITVIS': sh(1), 'addr_R0_c3': sh(28), 'addr_R1_c3': sh(31)}
            np.save(out / f'dec_{name}_{kind}.npy', dec[..., [0, 1, 10, 13, 25], :].astype(np.float32))
            print(name, kind, json.dumps(R[f'{name}_{kind}']), flush=True)
    C.jd(R, out / 'explore.json')


if __name__ == '__main__':
    main(sys.argv[1])
    os._exit(0)
