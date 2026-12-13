import sys, torch
sys.path.insert(0, 'C:/Projects/ReST-GI/experiments/ecro_opt128')
import scene128 as S, learn128 as L, arms128 as A, stage128 as ST
name = sys.argv[1]; ck = sys.argv[2]
pl = S.placement(name)
net = L.Net(pl.dom.alpha > 0).to(S.DEV); net.load_state_dict(torch.load(ck)); net.eval()
gen = torch.Generator(device=S.DEV); gen.manual_seed(77)
Pb, f, d_in, flux = S.atoms(pl, ST.light_fix(), 200000, gen)
lr = L.Learned(pl, net, 'all')
def run(sl=slice(None)):
    maps = torch.zeros((S.NFAM + 1, S.NBIN, 3), dtype=S.DT, device=S.DEV)
    g = torch.Generator(device=S.DEV); g.manual_seed(5)
    lr.eval(A.Sink(pl, ST.light_fix(), maps), Pb[sl], f[sl], d_in[sl], flux[sl], g)
    return maps
n2 = Pb.shape[0] // 2
b1 = run(); b2 = run(); s = run(slice(0, n2)) + run(slice(n2, None))
tot = float(b1.sum())
print('base rerun', float((b1 - b2).abs().sum()) / tot)
d = (s - b1).abs()
print('per family share of |diff|/tot', [float(d[k].sum()) / tot for k in range(S.NFAM + 1)])
print('bins differing', int((d.sum(-1) > 1e-12 * tot).sum()), 'max bin diff / tot', float(d.max()) / tot)
# flux check per row: features on halves vs full
F = L.features(pl.dom, Pb, f, d_in); Fa = torch.cat([L.features(pl.dom, Pb[:n2], f[:n2], d_in[:n2]), L.features(pl.dom, Pb[n2:], f[n2:], d_in[n2:])])
print('features max diff', float((F - Fa).abs().max()))
with torch.no_grad():
    o1 = net(F); o2 = net(F[:n2]); o3 = net(F[n2:])
print('net same input full vs halves max diff', max(float((torch.cat([o2[k], o3[k]]) - o1[k]).abs().max()) for k in o1))
with torch.no_grad():
    o4 = net(F)
print('net full rerun max diff', max(float((o4[k] - o1[k]).abs().max()) for k in o1))
