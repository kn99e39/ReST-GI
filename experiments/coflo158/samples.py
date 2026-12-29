"""samples.py: samples a pixel against directions to the emitters at a read point: for each pair the time of the camera's kernels and how far images are from the same state without noise (PSNR, sRGB, white 1; and with the errors of
every block of 4 x 4 pixels averaged first, which tells what a filter has to go by), at the three poses of the reference point."""
import sys, time
from ship import *                                                      # noqa: F401,F403
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d, chains=dict(count=1 << 20)); r.update(); sky = r.points.sky; got = {}
curve = lambda x: torch.where((x := x.clamp(0, 1)) <= .0031308, 12.92 * x, 1.055 * x.clamp_min(1e-9) ** (1 / 2.4) - .055)
db = lambda a, b: float(-10 * torch.log10((curve(a) - curve(b)).square().mean())); block = lambda x: x.view(90, 4, 160, 4, 3).mean((1, 3))
for k in range(66): s.place(path_of(k % 48)), r.update()
for pose in (0, 16, 32):
    s.place(path_of(pose)); r.update(); clean = sum(r.image(32, 500 + j)[0] for j in range(24)) / 24
    for suns, spp in ((4, 4), (2, 4), (1, 4), (2, 6), (1, 6), (2, 8), (1, 8), (4, 8), (1, 12)):
        sky.suns = suns; t = []
        for j in range(12):
            torch.cuda.synchronize(); a = time.perf_counter(); x = r.image(spp, 40 + j)[0]; torch.cuda.synchronize(); t.append(1e3 * (time.perf_counter() - a))
            got.setdefault((suns, spp), []).append((np.median(t), db(x, clean), db(block(x), block(clean))))
    sky.suns = 4
for (suns, spp), v in got.items(): print(f"{spp:2d} samples, {suns} directions: image {np.mean([x[0] for x in v[4::12]]):5.2f} ms, {np.mean([x[1] for x in v]):.2f} dB, blocks {np.mean([x[2] for x in v]):.2f} dB", flush=True)
say("end"); os._exit(0)
