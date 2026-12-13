import sys, torch
sys.path.insert(0, 'C:/Projects/ReST-GI/experiments/ecro_opt128')
import scene128 as S, learn128 as L, arms128 as A, stage128 as ST
name = sys.argv[1]; ck = sys.argv[2]
pl = S.placement(name)
net = L.Net(pl.dom.alpha > 0).to(S.DEV); net.load_state_dict(torch.load(ck)); net.eval()
gen = torch.Generator(device=S.DEV); gen.manual_seed(77)
Pb, f, d_in, flux = S.atoms(pl, ST.light_fix(), 200000, gen)
n2 = Pb.shape[0] // 2
with torch.no_grad():
    full = net(L.features(pl.dom, Pb, f, d_in))
    a = net(L.features(pl.dom, Pb[:n2], f[:n2], d_in[:n2])); b = net(L.features(pl.dom, Pb[n2:], f[n2:], d_in[n2:]))
for key in ('p', 'w', 'tau'):
    cat = torch.cat([a[key], b[key]])
    diff = (cat - full[key]).abs()
    print(key, full[key].dtype, 'max abs diff', float(diff.max()), 'rows differing', int((diff.reshape(diff.shape[0], -1).amax(1) > 0).sum()))
print('tf32 matmul', torch.backends.cuda.matmul.allow_tf32, 'cudnn tf32', torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())
# repeat the contract itself twice to see run-to-run
print('contract', ST.learned_contract(pl, net, (lambda g: (g.manual_seed(77), g)[1])(torch.Generator(device=S.DEV))))
# control: evaluate the same frozen net in fixed zero-padded 4,096-row blocks so that full and half batches use identical GEMM shapes
class Fixed(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x):
        B = 4096; n = x.shape[0]; pad = (-n) % B
        xp = torch.cat([x, x.new_zeros((pad, x.shape[1]))])
        outs = [s.n(xp[i:i + B]) for i in range(0, xp.shape[0], B)]
        return {k: torch.cat([o[k] for o in outs])[:n] for k in outs[0]}
g2 = torch.Generator(device=S.DEV); g2.manual_seed(77)
print('contract fixed-block control', ST.learned_contract(pl, Fixed(net), g2))
