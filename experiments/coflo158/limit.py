"""limit.py: the Spaceship with its canopy without a generator and without noise (2,048 samples), beside path tracing, at pose 11; and what a sample is noisy by: the parts EMIT, L1 and H of images of 4 samples."""
from ship import *                                                      # noqa: F401,F403
s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d)
for k in range(64 + 12): s.place(path_of(k % 48)), r.update()
s.place(path_of(11)), r.update(); say("state")
few = [r.image(4, 900 + j) for j in range(16)]; many = [0, 0, 0, 0]
for j in range(64):
    x, p = r.image(32, 100 + j); many = [a + b.cpu().numpy() / 64 for a, b in zip(many, (x, p["EMIT"], p["L1"], p["H"]))]
im = lambda v: np.asarray(v).reshape(360, 640, 3).astype(np.float32); np.save("C:/Projects/ReST-GI/results/spaceship/limit.npy", im(many[0]))
np.savez("C:/Projects/ReST-GI/results/spaceship/limit_parts.npz", EMIT=im(many[1]), L1=im(many[2]), H=im(many[3]), few=im(few[0][0].cpu().numpy()))
for n, m in zip(("all", "EMIT", "L1", "H"), many):
    v = [((x[0] if n == "all" else x[1][n]).cpu().numpy() - m) for x in few]; print(f"{n:5s} mean {m.mean():.5f}, noise of 4 samples (rms) {np.sqrt(np.mean(np.square(v))) / many[0].mean():.3f} of the image mean", flush=True)
say("end"); os._exit(0)
