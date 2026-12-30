"""scattered.py: how far apart the parts of a patch lie in the Lego scene: from 12 x 12 points a patch their extent against that of a square of the patch's area, how far their normals turn, and into how many pieces the triangles of a patch fall
(joined where they share a corner's place). By surface, weighted with the area."""
from lego import *                                                      # noqa: F401,F403
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
s = Lego(); car = s.carrier; n = 12; c = (torch.arange(n, dtype=torch.float64, device="cuda") + .5) / n; q = torch.stack((c.repeat_interleave(n), c.repeat(n), *torch.full((2, n * n), .5, dtype=torch.float64, device="cuda")), 1); X, Nn = [], []
for p in torch.arange(car.NP, device="cuda").split(1024): x, m, _ = car.rays(p.repeat_interleave(n * n), torch.zeros(len(p) * n * n, dtype=torch.long, device="cuda"), q.repeat(len(p), 1)); X.append(x.view(len(p), n * n, 3)); Nn.append(m.view(len(p), n * n, 3))
X, Nn = torch.cat(X), torch.cat(Nn); area = car.patch_area.double(); far = torch.cdist(X, X).amax((1, 2)); ratio = (far / (2 * area).sqrt()).cpu().numpy(); mean = Nn.mean(1); turn = (1 - mean.norm(dim=1)).cpu().numpy(); A = area.cpu().numpy(); surf = car.patch_surface.cpu().numpy(); pieces = np.zeros(car.NP, int); largest = np.ones(car.NP)
for name, i in s.spec.items():
    ch = car._charts[i][0]; P = len(ch.p_cnt); g = torch.repeat_interleave(torch.arange(P, device="cuda"), ch.p_cnt).cpu().numpy(); tri = ch.t_tri.cpu().numpy(); corner = np.round(ch.tri_x.reshape(-1, 3, 3).cpu().numpy()[tri] * 2e5).astype(np.int64)
    key = np.concatenate((np.repeat(g, 3)[:, None], corner.reshape(-1, 3)), 1); _, at = np.unique(key, axis=0, return_inverse=True); at = at.reshape(-1, 3); T, V = len(at), at.max() + 1
    k, lab = connected_components(coo_matrix((np.ones(3 * T), (np.repeat(np.arange(T), 3), at.reshape(-1) + T)), shape=(T + V, T + V)), directed=False); lab = lab[:T]
    w = np.linalg.norm(np.cross(*(ch.tri_x.reshape(-1, 3, 3).cpu().numpy()[tri][:, j] - ch.tri_x.reshape(-1, 3, 3).cpu().numpy()[tri][:, 0] for j in (1, 2))), axis=1); first = int(np.nonzero(surf == i)[0][0])
    pa = np.unique(np.stack((g, lab), 1), axis=0, return_inverse=True); per = np.bincount(pa[1].reshape(-1), w); order = pa[0][:, 0]; pieces[first:first + P] = np.bincount(order, minlength=P); m = np.zeros(P); np.maximum.at(m, order, per); t = np.bincount(order, per, minlength=P); largest[first:first + P] = m / np.maximum(t, 1e-30)
np.savez("C:/Projects/ReST-GI/results/lego/scattered.npz", ratio=ratio, turn=turn, pieces=pieces, largest=largest, area=A, surface=surf)
def q_(v, w, a): o = np.argsort(v); c = np.cumsum(w[o]); return [round(float(v[o][min(len(o) - 1, np.searchsorted(c, x * c[-1]))]), 2) for x in a]
for name, i in [*s.spec.items(), ("all", None)]:
    on = np.ones(car.NP, bool) if i is None else surf == i; w = A[on]
    print(f"{name:13s} by area: extent / square, median and 90 % {q_(ratio[on], w, (.5, .9))}; area in patches of extent > 2: {100 * w[ratio[on] > 2].sum() / w.sum():.0f} %, > 4: {100 * w[ratio[on] > 4].sum() / w.sum():.0f} % | pieces, median and 90 % {q_(pieces[on], w, (.5, .9))}, area in patches of more than one piece {100 * w[pieces[on] > 1].sum() / w.sum():.0f} %, whose largest piece holds under half {100 * w[largest[on] < .5].sum() / w.sum():.0f} % | normals turned by more than 30 degrees {100 * w[turn[on] > .067].sum() / w.sum():.0f} %", flush=True)
os._exit(0)
