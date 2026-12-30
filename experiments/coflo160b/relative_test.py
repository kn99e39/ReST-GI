"""relative_test.py: the relative generator on made-up patches: a common shift and turn of everything leaves tokens and factors as they are; moving one body alone does not; the sums that fall apart equal the sum over pairs."""
import math, sys, torch
sys.path.insert(0, "."); import generators as G
from types import SimpleNamespace
torch.manual_seed(0); P = 300; NB = 64
def frames(R, n, t): return n @ R.T, t @ R.T
x = torch.randn(P, 3) * .4; n = torch.nn.functional.normalize(torch.randn(P, 3), dim=1); t = torch.nn.functional.normalize(torch.linalg.cross(n, torch.randn(P, 3)), dim=1)
F = torch.rand(P, P) * (torch.rand(P, P) < .1); F = F / F.sum(1, keepdim=True) * torch.rand(P, 1); rest = torch.cat((torch.log(torch.rand(P, 1)) , torch.rand(P, 16), 1 - F.sum(1, keepdim=True)), 1); local = torch.nn.functional.normalize(torch.randn(NB, 3), dim=1)
def geo(x, n, t, F=F):
    b = torch.linalg.cross(n, t); g = SimpleNamespace(x=torch.cat((x, n, t, rest), 1), F=F, P=P, NB=NB, bin_local=local, bin_world=t[:, None] * local[None, :, :1] + b[:, None] * local[None, :, 1:2] + n[:, None] * local[None, :, 2:]); return g
first = geo(x, n, t); m = G.make("relative", octaves=10, by_place=True); lab = SimpleNamespace(x=first.x.clone(), bin_world=first.bin_world.clone()); area = torch.ones(P)
q = torch.linalg.qr(torch.randn(3, 3))[0]; q = q * torch.det(q); shift = torch.tensor([.3, -.2, .5])
with torch.no_grad():
    a = m.tokens(G.label(first, lab, area)); n2, t2 = frames(q, n, t); b = m.tokens(G.label(geo(x @ q.T + shift, n2, t2), lab, area)); print("all together: tokens change by %.1e" % float((a - b).norm() / a.norm()))
    x3 = x.clone(); x3[:50] += torch.tensor([.1, 0, 0]); c = m.tokens(G.label(geo(x3, n, t), lab, area)); print("one body alone: %.1e" % float((a - c).norm() / a.norm()))
    X, A, s = m.around(first); D = x[None] - x[:, None]; print("s against pairs: %.1e" % float((s[:, 0] - (F * (D ** 2).sum(2)).sum(1).sqrt()).abs().max()))
    v = torch.randn(P, 1); W = torch.einsum("pj,j,pjc->pc", F, v[:, 0], D); W2 = F @ (v * x) - (F @ v) * x; print("vector against pairs: %.1e" % float((W - W2).abs().max()), "its length over s and rms: %.2f" % float((W.norm(dim=1) / s[:, 0] / (F @ v ** 2).sqrt()[:, 0]).max()))
    mom = torch.rand(P, NB, 5, 3); E = m(G.label(first, lab, area), mom, torch.arange(5)); print("state", tuple(E.shape), float(E.min()) >= 0, "parameters", sum(p.numel() for p in m.parameters()), "present", sum(p.numel() for p in G.make("plain", octaves=10, by_place=True).parameters()))
m.tokens(G.label(first, lab, area)).square().mean().backward(); print("gradients finite", all(p.grad is None or bool(p.grad.isfinite().all()) for p in m.parameters()))
