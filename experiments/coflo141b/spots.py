"""spots.py SEEDS: BMW27 on the carrier of with_carrier.py: blocks of 8 x 8 pixels that are far too bright, for several draws of the rays that bring the lamps' light through mirrors (delta_chains, seed): is a bright spot the partition's or a draw's?"""
from scene import *                                                     # noqa: F401,F403  (first)
import gc
s = Scene("bmw27").compile(); W, H = s.adapter.resolution; s.place({}); z = np.load(Path(os.environ["COFLO140C_REFS"]) / "bmw27_rest.npz"); Y, on = z["R0"].sum(1).mean(0), z["surface"]; b = lambda v: (v * on[..., None]).reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3, 4)); y = b(Y); den = (y ** 2).sum()
for seed in range(int(sys.argv[1])):
    r = p = None; gc.collect(); torch.cuda.empty_cache(); r = FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, None, (s.features, s.frame), clusters=True, reconstructor=None, price=4e-4, seed=1000 * seed); r.update(); p = [r.image(4, 77000 + k)[1] for k in range(16)]; x = b(sum((q["L1"] + q["H"]).float().cpu().numpy().reshape(H, W, 3) for q in p) / 16); far = np.argwhere(x > y + .15)
    say("chains' seed", seed, "blocks more than .15 too bright:", len(far), [(int(i) * 8, int(j) * 8, round(float(x[i, j]), 2), round(float(y[i, j]), 2)) for i, j in far][:5], f"| share of the squared error {100 * float(((x - y)[tuple(far.T)] ** 2).sum() / ((x - y) ** 2).sum()) if len(far) else 0:.0f} %")
sys.stdout.flush(); os._exit(0)
