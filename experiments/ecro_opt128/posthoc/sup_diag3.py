import sys, torch
sys.path.insert(0, 'C:/Projects/ReST-GI/experiments/ecro_opt128')
import scene128 as S, learn128 as L, stage128 as ST
name = sys.argv[1]; ck = sys.argv[2]
pl = S.placement(name)
net = L.Net(pl.dom.alpha > 0).to(S.DEV); net.load_state_dict(torch.load(ck)); net.eval()
gen = torch.Generator(device=S.DEV); gen.manual_seed(77)
Pb, f, d_in, flux = S.atoms(pl, ST.light_fix(), 200000, gen)
F = L.features(pl.dom, Pb, f, d_in); n2 = F.shape[0] // 2; print("rows", F.shape)
def md(a, b): return max(float((a[k] - b[k]).abs().max()) for k in a)
with torch.no_grad():
    o = net(F)
    sl = lambda d, s: {k: v[s] for k, v in d.items()}
    print('halves view', md(net(F[n2:]), sl(o, slice(n2, None))), 'halves clone', md(net(F[n2:].clone()), sl(o, slice(n2, None))))
    print('first 50k', md(net(F[:n2//2]), sl(o, slice(0, n2//2))), 'first 100k', md(net(F[:n2]), sl(o, slice(0, n2))))
    h = F
    for m in net.body if hasattr(net, 'body') else []:
        pass
    # first Linear layer only
    lin = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][0]
    y = lin(F); ya = lin(F[:n2])
    print('first linear full vs half max diff', float((y[:n2] - ya).abs().max()), 'rel', float((y[:n2] - ya).abs().max() / y.abs().max()))
print('NFEAT', L.NFEAT, 'HID', L.HID, 'NLAY', L.NLAY, torch.__version__, torch.version.cuda)
