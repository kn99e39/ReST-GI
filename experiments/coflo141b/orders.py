"""orders.py SCENE OUT.json POSE;POSE.. [PRICE]: LR3 or BMW27 on the carrier of with_carrier.py: every order of the light by repeated coupling (compose.explicit_total, 16 orders, no generator), as a picture: error in blocks of 8 x 8 pixels
free of noise against path tracing, two halves of 64 samples (the measure of experiments/coflo140c/bench.py)."""
import gc, json, sys
from pathlib import Path
from scene import *                                                     # noqa: F401,F403  (first; experiments/coflo140c)
sys.path.insert(0, str(ROOT / "experiments" / "ecro_d01b"))
import stats_b as SB                                                    # noqa: E402
from coflo.rendering import first_hit as F                              # noqa: E402
from coflo.transport.compose import explicit_total                      # noqa: E402
F.coflo_total = lambda *a, generator=None, geometry=None, **how: explicit_total(*a, orders=16, **how)
name, out, poses = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(";"); more = dict(price=float(sys.argv[4])) if len(sys.argv) > 4 else {}
s = Scene(name).compile(); W, H = s.adapter.resolution; rows = {}; named = lambda *x: "_".join(x).replace(" ", "_").replace("%", "percent").replace(",", "")
for n in poses:
    r = None; gc.collect(); torch.cuda.empty_cache(); s.place({}); s.place(s.test(n)[0]); r = F.FirstHitRenderer(s.adapter, s.carrier, s.operators, s.spatial, None, (s.features, s.frame), clusters=True, reconstructor=None, **more); r.update(); half = []
    for h in (0, 1):
        p = [r.image(4, 77000 + 1000 * h + i)[1] for i in range(16)]; half.append(sum((q["L1"] + q["H"]).float().cpu().numpy().reshape(H, W, 3) for q in p) / 16); del p
    z = np.load(Path(os.environ["COFLO140C_REFS"]) / f"{named(name, n)}.npz"); y, on = z["R0"].sum(1), z["surface"]; e = SB.debiased(half[0], y[0], half[1], y[1], on)
    rows[n] = dict(error=float(e["eps"]), standard_error=float(e["se"]), light=float(SB.lum((half[0] + half[1]) / 2)[on].sum() / SB.lum(y.mean(0))[on].sum())); np.savez_compressed(out.with_name(f"{out.stem}_{named(n)}.npz"), image=((half[0] + half[1]) / 2).astype(np.float32))
    say(s.carrier.NP, "patches |", n, {k: round(100 * v, 2) for k, v in rows[n].items()}); out.write_text(json.dumps(rows, indent=1))
sys.stdout.flush(); os._exit(0)
