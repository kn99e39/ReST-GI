"""WL130 development probe (non-evidence): interface training smoke and composition equivalence on development lights."""
import sys, time, json
import common130 as CM
import torch
import optics128 as O
import scene128 as S
import arms128 as A
import evalbc128 as E
import response130 as RS
import compose130 as K
import learn130 as L

DEV = O.DEV
out = CM.REPO / 'results' / 'mch130' / 'dev' / 'k130'
log = CM.Log(out / 'log.txt')
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
nets = {}
for rough in (False, True):
    net, tr = L.train(rough, 990 + rough, 1 << 18, 1 << 15, steps, M=64, log=log)
    ev = L.interface_eval(net, rough, M=256, n_grid=1024)
    log('rough' if rough else 'smooth', 'train s', round(tr['seconds'], 1), json.dumps(ev)[:1500])
    nets[rough] = net

lt = S.sample_lights(1280001, 4, S.LIGHT_AVOID)[0]
for name in ('PRISM', 'RSPH'):
    pl = S.placement(name)
    res = {}
    for arm in ('B0', 'B4', 'C2', 'C4'):
        maps, omaps, xb = K.new_sink(pl, lt)
        t0 = time.time()
        for h in range(2):
            g = torch.Generator(device=DEV); g.manual_seed(13 + h)
            ga = torch.Generator(device=DEV); ga.manual_seed(1013 + h)
            n = 1 << 20
            Pb, f, d_in, flux = S.atoms(pl, lt, n, g)
            sk = K.Sink(pl, lt, maps[h], omaps[h], xb[h])
            if arm == 'B0':
                def cb(b, o, w, tau, face, plen, ntir):
                    sk.put(S.branch_family(b), K.ord_group(None if b == 0 else b - 1), o, w, flux * tau,
                           (ntir >= 1) if (b > 0 and pl.dom.alpha == 0) else None, face=face)
                O.exits(pl.dom, Pb, f, d_in, gen=ga, kmax=64, cb=cb)
            else:
                Kr = {'B4': RS.PhysK(pl.dom), 'C2': RS.LearnK(pl.dom, nets[pl.dom.alpha > 0]), 'C4': RS.PriorK(pl.dom)}[arm]
                led = K.compose_atoms(pl, Kr, sk, Pb, f, d_in, flux, ga)
        res[arm] = (maps.float().cpu(), omaps.float().cpu(), xb.float().cpu())
        log(name, arm, f'{time.time() - t0:.1f}s', 'ledger' if arm != 'B0' else '', led.report()['closure_rel'] if arm != 'B0' else '')
    for arm in ('B4', 'C2', 'C4'):
        m = E.metrics(res[arm][0], res['B0'][0])
        dx = float((res[arm][2] - res['B0'][2]).abs().sum() / res['B0'][2].abs().sum())
        log(name, arm, 'flux', round(m['flux_rel'], 5), 'bias3', round(m['bias_3.125'], 4), 'fam', m['fam_rel'], 'xb_L1', round(dx, 6))
