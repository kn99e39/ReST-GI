"""WL118 Stage D reference comparison (descriptive): F and arm A vs the WL101 D6 physical references at the 8 first-pass tour states.

  python refcmp118.py <V_SSS_TOUR|V_NEAR_TOUR> <tau> <phi> OUT_DIR
The tour is run from its start through the warm-up and the first pass with arm A holding its state (no reset); at each first-pass state
the F table (fresh eager gen117) and the A table are rendered at 4,096 spp (rt101.render_hq, WL101 seeds 101500 + 10 x state, b = 32)
and compared with REF_<state>_{0,1} with the WL101 analyze101 definitions (rrmse full / ROI, EH = |hl - h| / total, reference noise).
Physical correctness is not claimed from agreement with F; the comparison separates the learned model's own error (F vs reference) from
the additional error of A (A vs reference minus F vs reference).
"""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(EXP / 'ecro_rt117')); sys.path.insert(0, str(EXP / 'ecro_dyn101'))
os.environ['FREEZE'] = '1'
import numpy as np  # noqa: E402
import seq101 as Q  # noqa: E402
import rt117_sss as RS  # noqa: E402
import gen117 as G  # noqa: E402
import gen118 as G8  # noqa: E402
R = RS.R
torch = R.torch

wl, tau, phi, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
SPP = 4096
KEYS = ['e10', 'e11', 'e12', 'e20', 'e21', 'e22', 'hl0', 'hl1', 'hl2']


def pack(acc):
    o = {}
    for name in ('e1', 'e2', 'hl'):
        o[name] = np.stack([(acc[KEYS.index(f'{name}{c}')] / SPP).reshape(512, 512) for c in range(3)], -1)
    return o


def lum(x):
    return x.mean(-1)


def rrmse(p, r, m=None):
    if m is not None:
        p, r = p[m], r[m]
    return float(np.sqrt(((p - r) ** 2).mean()) / np.sqrt((r ** 2).mean()))


def main():
    import simA118 as SA  # noqa: E402  (ArmA; imported after the s86 stack is set up)
    out.mkdir(parents=True, exist_ok=True)
    case, states = Q.tour_states(wl)
    first = {s for _, _, s, _ in states}
    _, start, ev = Q.workload(wl)
    model = R.load_model(case)
    rt = RS.RT117(start[0], case, model, start[1], graph=False, gen_opts={'compile': False})
    gen = G8.Gen118(model, 'coarse')
    genF = G.Gen117(model, 'coarse')
    A = SA.ArmA(gen, tau, phi)
    cam = dict(R.C100.P['datasets'][case]['camera'], res=512)
    qd = EXP.parent / 'results' / 'ecro_dyn101' / 'evidence' / 'quality' / case
    roi_sid = 6 if case == 'sss' else 5
    rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
    A.step(rt.gs, rt.source())
    rows = []
    done = set()
    for i, (g, L, sid) in enumerate(ev[: Q.WARM + 8]):
        rt.set_geom(g); rt.rebuild_state(); rt.set_light(L)
        rt.gs.hit = rt.hit.long().view(rt.N, R.K); rt.gs.dbin = rt.dbin.long().view(rt.N, R.K)
        s = rt.source()
        oA, info = A.step(rt.gs, s)
        if i < Q.WARM or sid not in first or sid in done:
            continue
        done.add(sid)
        fF = genF.factors(rt.gs); BF = genF.apply(fF, rt.gs, s)[0].contiguous()
        BA = oA[0][0].contiguous()
        img = {}
        for name, B in (('F', BF), ('A', BA)):
            img[name] = pack(R.render_hq(rt, R.t2d(B.view(-1)), cam, 512, SPP, 101500 + 10 * sid))
        a, b = np.load(qd / f'REF_{sid}_0.npz'), np.load(qd / f'REF_{sid}_1.npz')
        tot = 0.5 * (a['e1'] + a['e2'] + a['h'] + b['e1'] + b['e2'] + b['h']).astype(np.float64)
        h = 0.5 * (a['h'] + b['h']).astype(np.float64)
        roi = np.load(qd / f'MAP_{sid}.npz')['sid'] == roi_sid
        row = {'state': sid, 'event': i, 'rows_recomputed_A': info['rows'], 'full_refresh_A': info['full_refresh'],
               'ref_noise_rrmse_full': rrmse(0.5 * (a['e1'] + a['e2'] + a['h']).astype(np.float64), 0.5 * (b['e1'] + b['e2'] + b['h']).astype(np.float64)) / np.sqrt(2),
               'table_A_vs_F_rel_l1': float((BA.double() - BF.double()).abs().sum() / BF.double().abs().sum())}
        for name in ('F', 'A'):
            t_ = (img[name]['e1'] + img[name]['e2'] + img[name]['hl']).astype(np.float64); hl = img[name]['hl'].astype(np.float64)
            row[name] = {'rrmse_full': rrmse(t_, tot), 'rrmse_roi': rrmse(t_, tot, roi), 'EH_full': float(np.abs(hl - h).sum() / tot.sum()),
                         'EH_roi': float(np.abs(hl - h)[roi].sum() / tot[roi].sum())}
        tA = (img['A']['e1'] + img['A']['e2'] + img['A']['hl']); tF = (img['F']['e1'] + img['F']['e2'] + img['F']['hl'])
        row['image_A_vs_F_rel_l1'] = float(np.abs(tA - tF).sum() / tF.sum())
        row['delta_rrmse_full_A_minus_F'] = row['A']['rrmse_full'] - row['F']['rrmse_full']
        row['delta_rrmse_roi_A_minus_F'] = row['A']['rrmse_roi'] - row['F']['rrmse_roi']
        rows.append(row)
        np.savez_compressed(out / f'HQ_{case}_{sid}.npz', F_tot=tF.astype(np.float32), A_tot=tA.astype(np.float32), F_hl=img['F']['hl'].astype(np.float32),
                            A_hl=img['A']['hl'].astype(np.float32))
        print('REF', wl, sid, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)}),
              {n: {k: round(v, 5) for k, v in row[n].items()} for n in ('F', 'A')}, flush=True)
    json.dump({'workload': wl, 'case': case, 'tau': tau, 'phi': phi, 'spp': SPP, 'rows': rows}, open(out / f'refcmp_{wl}.json', 'w'), indent=1)
    print('DONE', wl, flush=True)


if __name__ == '__main__':
    G.assert_fp32_matmul()
    main()
    sys.stdout.flush()
    os._exit(0)
