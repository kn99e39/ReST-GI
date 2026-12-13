"""WL130 development probe (non-evidence): harness smoke on development lights / bounce / mix with every arm."""
import sys, time, json
import common130 as CM
import torch
import optics128 as O
import scene128 as S
import arms128 as A
import learn128 as L8
import response130 as RS
import compose130 as K
import couple130 as CP
import eval130 as EV
import learn130 as L

DEV = O.DEV
out = CM.REPO / 'results' / 'mch130' / 'dev' / 'eval'
log = CM.Log(out / 'log.txt')
names = sys.argv[1].split(',') if len(sys.argv) > 1 else ['PRISM']
n_half = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 20
srcs = sys.argv[3].split(',') if len(sys.argv) > 3 else ['light', 'bounce', 'mix']
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
lt = S.sample_lights(1280001, 4, S.LIGHT_AVOID)[0]
nets = {}
for rough in (False, True):
    nets[rough], _ = L.train(rough, 990 + rough, 1 << 18, 1 << 15, steps, M=64)
for name in names:
    pl = S.placement(name)
    rough = pl.dom.alpha > 0
    src_dir = CM.OPT128 / 'stageBC' / name
    c3 = {}
    for s in (12801, 12802):
        net = L8.Net(rough).to(DEV); net.load_state_dict(torch.load(src_dir / f'C3_seed{s}.pt')); net.eval()
        c3[s] = L8.Learned(pl, net, 'all')
    c1 = A.ScalarTable.from_table(pl, torch.load(src_dir / 'C1_table.pt'))
    g = torch.Generator(device=DEV); g.manual_seed(5)
    t0 = time.time(); room = CP.RoomState(pl, lt, 16, g); log(name, 'room state', f'{time.time() - t0:.1f}s')
    ctx = {'lt': lt, 'room': room, 'nets': {1: nets[rough]}, 'c3': c3, 'c1': c1}
    arms = ['B0', 'B1', 'B2', 'B3', 'B4', 'B4d', 'B4m', 'C1', 'C2_s1', 'C3_s12801', 'C4']
    for src in srcs:
        t0 = time.time()
        res, info = EV.run_config(pl, src, lt, n_half, 130777, arms, ctx)
        m = EV.arm_metrics(res, 'B0', pl.ports)
        log(name, src, f'{time.time() - t0:.0f}s', {a: round(info[a]['seconds'], 1) for a in arms})
        log(name, src, 'bias3', {a: round(m[a]['bias_3.125'], 4) for a in m}, 'flux', {a: round(m[a]['flux_rel'], 4) for a in m})
        log(name, src, 'closure', {a: (info[a]['ledger'] or {}).get('closure_rel') for a in arms})
        for a in ('B4', 'C2_s1', 'B3'):
            if 'orders' in m[a]:
                log(name, src, a, 'orders', [(r['group'], round(r['share'], 4), round(r.get('flux_rel', 0), 4), round(r.get('recv3_bias', 0), 4),
                                              round(r.get('exit_joint', 0), 4)) for r in m[a]['orders'] if 'flux_rel' in r])
