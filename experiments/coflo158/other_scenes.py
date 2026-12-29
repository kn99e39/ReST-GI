"""other_scenes.py ship|lr3 out.json: what the Reconstructor that is told the light sample by sample could do in a scene that no such network was trained on (worklog 158A). No generator. Against the same state without noise, under the
scene's pixel filter: the image as it is, by the pixels' own samples and by all samples under the tent, at 1 to 16 samples; both networks of the Dining Room as they are (.. and the Spaceship's own of worklog 158, told 24 numbers);
the noise's share at edges; and how much of the light the camera owns (the rest is read from the state and has next to no noise)."""
import json, os, sys, time
which, out = sys.argv[1], sys.argv[2]
if which == "ship":
    from ship import *                                                  # noqa: F401,F403
    s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); ad = s.adapter
    poses = [lambda k=k: s.place(path_of(k)) for k in (0, 16, 32)]
    for k in range(66): s.place(path_of(k % 48)), r.update()
else:
    import coflo                                                        # noqa: F401  (first)
    import coflo.transport.split_states as split_states
    if not hasattr(split_states, "smallest_patches"): split_states.smallest_patches = None
    sys.path.insert(0, "C:/Projects/ReST-GI_wt150b/experiments/coflo140b")
    from fast import Scene, mi                                          # noqa: F401
    from coflo.rendering.first_hit import FirstHitRenderer
    s = Scene("lr3").compile(); ad = s.adapter; r = FirstHitRenderer(ad, s.carrier, s.operators, s.spatial, None, (s.features, s.frame))
    poses = [lambda k=k: s.place({"sofa": ([0, 0, -.05 * k], 0.)}, mitsuba=False) for k in (0, 1, 2)]
import copy
import numpy as np, torch
from coflo.rendering.reconstructor import SAMPLED, Network, Reconstructor
R = "C:/Projects/ReST-GI/results/spaceship/"; W, H = ad.resolution; FINE = 4
shown = lambda x: np.where((x := np.clip(np.asarray(x, np.float64), 0, 1)) <= .0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-12) ** (1 / 2.4) - .055)
def tent(x):
    k = torch.arange(-FINE, FINE, device=x.device); w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE; at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k; v = w * ((at >= 0) & (at < n * FINE)); x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x
nets = {"Dining Room's kept (24)": Reconstructor("C:/Projects/ReST-GI_wt150b/coflo/rendering/networks/dining_room_fe07813ee65decdc.pt"), "Dining Room's new (32)": Reconstructor(R + "dining_samples.pt")}
if which == "ship": nets["Spaceship's of WL158 (24)"] = Reconstructor(R + "reconstructor_full.pt")
teller, got, own = Reconstructor(Network("full", SAMPLED)), {}, []
fine = copy.copy(ad); fine.resolution = (W * FINE, H * FINE)
for p in poses:
    p(); r.update(); c = 0
    for j in range(12): c = c + r.image(1, 900 + j, adapter=fine, reconstructor=None)[0].float() / 12
    clean = shown(tent(c.view(H * FINE, W * FINE, 3)).cpu().numpy()); edge = np.hypot(*np.gradient(clean.mean(2))) > .04
    for spp in (1, 2, 4, 8, 16):
        for seed in (40, 41):
            cam = r._camera(r._view(spp, seed, reconstructor=teller), r.chains); base, h, _ = cam.whole(r.state); mine = base["EMIT"] + base["L1"]
            _, light = teller.tell(base["EMIT"], base["L1"], h, cam.shots, spp, (W, H), samples=cam.samples); own.append(float(mine.sum() / (mine + h).sum()))
            ways = {"as it is, own samples": mine + h, "as it is, under the tent": (light[:, :3] + light[:, 3:6]).float()}
            if spp <= 8: ways.update({n: r.image(spp, seed, reconstructor=net)[0] for n, net in nets.items()})
            for n, x in ways.items(): e = ((shown(x.cpu().numpy().reshape(H, W, 3)) - clean) ** 2).mean(2); got.setdefault((n, spp), []).append((e.mean(), e[edge].sum() / e.size))
rows = []
for (n, spp), v in sorted(got.items()): m = np.mean([-10 * np.log10(a) for a, _ in v]); rows.append(dict(way=n, spp=spp, psnr=float(m), edges=float(np.mean([b / a for a, b in v])))); print(f"{n:28s} {spp:2d} spp: {m:6.2f} dB, {100 * rows[-1]['edges']:.0f} % of the squared error at edges", flush=True)
print(f"the camera owns {100 * np.mean(own):.1f} % of the light"); json.dump(dict(rows=rows, camera=float(np.mean(own))), open(out, "w"), indent=1); os._exit(0)
