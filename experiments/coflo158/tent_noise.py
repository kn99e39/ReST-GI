"""tent_noise.py: four samples a pixel of the Spaceship put together by the pixels' own samples and by all samples under the scene's pixel filter (a tent), against the same state without noise with that filter, for 1, 2 and 4 directions
to the lamps at a read point; the parts of the error on the glass, at edges and elsewhere."""
import sys, time
from ship import *                                                      # noqa: F401,F403
from coflo.rendering.reconstructor import SAMPLED, Network, Reconstructor
from measures import shown
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); r.update(); teller, sky, got = Reconstructor(Network("full", SAMPLED)), r.points.sky, {}
for k in range(66): s.place(path_of(k % 48)), r.update()
for pose in (0, 16, 32):
    s.place(path_of(pose)); r.update(); clean = shown(filtered(r, 100)); yy, xx = np.mgrid[:360, :640]; dome = ((xx - (275 if pose == 0 else 270)) / 70.) ** 2 + ((yy - (142 if pose == 0 else 118)) / 72.) ** 2 < 1; edge = (np.hypot(*np.gradient(clean.mean(2))) > .05) & ~dome
    for suns in (1, 2, 4):
        sky.suns = suns
        for j in range(4):
            torch.cuda.synchronize(); t = time.perf_counter(); view = r._view(4, 40 + j, reconstructor=teller); cam = r._camera(view, r.chains); base, H, _ = cam.whole(r.state)
            told, light = teller.tell(base["EMIT"], base["L1"], H, cam.shots, 4, (640, 360), samples=cam.samples); torch.cuda.synchronize(); t = 1e3 * (time.perf_counter() - t)
            box = (base["EMIT"] + base["L1"] + H).cpu().numpy().reshape(360, 640, 3); tent_ = (light[:, :3] + light[:, 3:6]).float().cpu().numpy().reshape(360, 640, 3)
            assert abs(tent_.mean() / box.mean() - 1) < .01 and bool(torch.isfinite(told).all())
            for name, x in (("own samples", box), ("under the tent", tent_)):
                e = ((shown(x) - clean) ** 2).mean(2); got.setdefault((name, suns), []).append((t, *(1e5 * e[m].sum() / e.size for m in (e > -1, dome, edge, ~dome & ~edge))))
for (name, suns), v in sorted(got.items()): v = np.mean(v, 0); print(f"{name:15s} {suns} directions: {v[0]:.2f} ms, {-10 * np.log10(v[1] * 1e-5):.2f} dB; squared error x 1e5: all {v[1]:.0f}, glass {v[2]:.0f}, edges {v[3]:.0f}, elsewhere {v[4]:.0f}", flush=True)
say("end"); os._exit(0)
