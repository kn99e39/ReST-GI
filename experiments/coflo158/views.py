"""views.py out_folder first last: what the Reconstructor of the Spaceship learns from: views first .. last - 1, a folder each (views that are there are left alone), as experiments/coflo155/data.py makes them for the Dining Room.

A view: the ship at a random height and turn, a little beyond the way of the measured motion on both sides, and a camera: every other time the scene's own, moved and turned a little, else one somewhere around the ship that looks at it.
For each: images with 1, 2, 4 and 8 samples (what the network is told of them, and their two lights) and the two lights without noise (4 x 4 sub-pixels with 16 samples each), with the scene's pixel filter, a tent. The state is the
renderer's own in both, so the network learns to take away noise, not the state's error; path-traced images are not used. The poses of the comparisons (frames 0, 16, 32 of runs/move.txt) are not among the views.
COFLO158_SECONDS: how long a run may take."""
import copy, sys, time
from ship import *                                                      # noqa: F401,F403
sys.path.insert(0, str(HERE.parent / "coflo155"))
from coflo.rendering.reconstructor import Network, Reconstructor        # noqa: E402
FINE, SPPS, SIZE = 4, (1, 2, 4, 8), (640, 360)


def tent(x):
    """[H, W, C] with the scene's pixel filter from an image of FINE x FINE sub-pixels (experiments/coflo155/data.py)."""
    k = torch.arange(-FINE, FINE, device=x.device)
    w = (1 - (k + .5).abs() / FINE).to(x.dtype)
    for _ in range(2):
        n = x.shape[0] // FINE
        at = torch.arange(n, device=x.device)[:, None] * FINE + FINE // 2 + k
        v = w * ((at >= 0) & (at < n * FINE))
        x = torch.einsum("pk,pkwc->pwc", v / v.sum(1, keepdim=True), x[at.clamp(0, n * FINE - 1)]).transpose(0, 1)
    return x


def camera(s, rng, own, middle):
    """An adapter of the same scene with another camera."""
    eye, ahead, right, up = (np.asarray(x, np.float64).reshape(3) for x in s.adapter.pinhole())
    r, u = right / np.linalg.norm(right), up / np.linalg.norm(up)
    fov, away = float(np.degrees(2 * np.arctan(np.linalg.norm(right)))), np.linalg.norm(middle - eye)
    if own:
        at = eye + .06 * away * (rng.normal() * r + rng.normal() * u + rng.normal() * ahead)
        way = ahead + .04 * rng.normal() * r + .04 * rng.normal() * u
        fov *= rng.uniform(.6, 1.1)
    else:
        turn, high, d = rng.uniform(0, 2 * math.pi), np.radians(rng.uniform(-2, 40)), away * rng.uniform(.45, 1.1)
        at = middle + d * np.array([math.cos(high) * math.cos(turn), math.sin(high), math.cos(high) * math.sin(turn)])
        at[1] = max(at[1], .15)
        way = middle + .35 * rng.normal(size=3) - at
        fov *= rng.uniform(.6, 1.3)
    view = copy.copy(s.adapter)
    look = mi.ScalarTransform4f.look_at(origin=at.tolist(), target=(at + way).tolist(), up=[0, 1, 0])
    film = dict(type="hdrfilm", width=SIZE[0], height=SIZE[1], rfilter=dict(type="box"), pixel_format="rgb")
    view.sensor, view.resolution = mi.load_dict(dict(type="perspective", fov=float(fov), fov_axis="x", near_clip=.01, far_clip=1000., to_world=look, film=film)), SIZE
    return view


def main(out, first, last):
    out = Path(out); todo = [k for k in range(first, last) if not (out / f"{k:04d}/clean.npy").exists()]
    if not todo: return
    s = Ship(True).compile(); d = s.canopy(); s.place(path_of(0), mitsuba=True); r = s.renderer(None, medium=d); teller, half = Reconstructor(Network()), lambda x: x.clamp(max=6e4).half().cpu().numpy()
    for k in range(68): s.place(path_of(k % 48)), r.update()
    t0, (W, H) = time.time(), SIZE
    for k in todo:
        if time.time() - t0 > float(os.environ.get("COFLO158_SECONDS", 100)): print("stopped before view", k, flush=True); break
        rng = np.random.default_rng(1580000 + k); v = rng.uniform(-.3, 1.3, 2); v[0] = max(v[0], -.2)
        s.place(v); r.update(); middle = s.middle + np.array([0, .3 * v[0], 0])
        for tries in range(20):
            view = camera(s, rng, k % 2 == 0, middle); cam = r._camera(r._view(1, 1, adapter=view, reconstructor=teller), r.chains); cam.whole(r.state)
            far = cam.shots["shade"][:, 3][cam.shots["key"] >= 0].float()
            if len(far) and float(torch.quantile(far[::7], .01)) > .3: break                     # (not inside of something, nor right before it)
        got = {}
        for spp in SPPS:
            cam = r._camera(r._view(spp, int(rng.integers(1 << 30)), adapter=view, reconstructor=teller), r.chains); base, h, _ = cam.whole(r.state)
            told, light = teller.tell(base["EMIT"], base["L1"], h, cam.shots, spp, SIZE, fold=1); got[f"told_{spp}"], got[f"light_{spp}"] = told.cpu().numpy(), half(light[:, :6].view(H, W, 6))
        fine = copy.copy(view); fine.resolution = (W * FINE, H * FINE); low = high = 0
        for _ in range(16):
            a, b = r.image(1, int(rng.integers(1 << 30)), adapter=fine, reconstructor=None); low, high = low + (a - b["H"]).float() / 16, high + b["H"].float() / 16
        both = tent(torch.cat((low, high), 1).view(H * FINE, W * FINE, 6)); (out / f"{k:04d}").mkdir(parents=True, exist_ok=True)
        for name, x in dict(got, clean=half(both)).items(): np.save(out / f"{k:04d}/{name}.npy", x)              # (the last one says that the view is whole)
        print(k, f"tries {tries + 1}, mean {float(both.mean()):.3f}, {time.time() - t0:.1f} s", flush=True)
    say("end"); os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
