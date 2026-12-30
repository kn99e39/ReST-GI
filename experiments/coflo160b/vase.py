"""vase.py: LR3's vase moved along x: its light (traced here, two halves) and that of the generators; what the loss gives for it."""
from base import *                                                      # noqa: F403
import generators as G
b = setup("lr3"); car = b.car; G.bodies(b.scene.objects); area = car.patch_area[:b.P].float().cuda(); D = Path(os.environ["COFLO140B_TRAINED"]) / "lr3"
models = {k: G.load(D / f"{k}_1" / "generator.pt")[0].requires_grad_(False) for k in ("plain", "relative", "labelled")}; g, m = b.inputs({}); rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone()); on = b.scene.objects["vase"]; ix = torch.nonzero(on)[:, 0]
say("vase patches", len(ix)); keep = {}
for k, x in enumerate((-1.1, -.8, -.5, -.2, 0., .15, .3)):
    b.scene.place({"vase": ([x, 0., 0.], 0.)}); y = torch.stack([trace(b.scene, 21_000_000 + 1000 * k + 32 * h, 4)[0].sum(1).double() for h in (0, 1)]); g, m = b.inputs({"vase": ([x, 0., 0.], 0.)}); G.label(g, rest, area, G.bare_share(b.fast.r.coupling.exposure, b.P)); t = y.mean(0); line = f"x {x:+.2f}: light {float(t[on].sum()):.4f}, noise {100 * float((y[0] - y[1])[on].norm() / 2 / t[on].norm()):.1f} %"
    floor = .05 * float(t.sum(1).mean()) / 3; share = float((t[on].sum(1) / 3 / (t[on].sum(1) / 3 + floor)).mean())
    for n, model in models.items():
        with torch.no_grad():
            tk = model.tokens(g); z = model.receiver_latent(tk, model.sender_latent(tk, g, m)); v = torch.cat([q for _, q in GT.predict_bins(model, SimpleNamespace(geo=g, spatial=b.scene.spatial, layout=None, boundary=None, moments=m), b.scene.operators, state=(tk, z))]).sum(1).double()
        line += f" | {n}: off {100 * off(v, y, on):.1f}, light x {float(v[on].sum() / t[on].sum()):.2f}"; keep[n] = v
    say(line, f"| floor of the loss against a patch's light: {floor:.5f} / {float(t[on].sum(1).mean() / 3):.5f}, mean patch of the scene {float(t.sum(1).mean() / 3):.4f}")
o = t[ix].sum(1).argsort(descending=True)[:9]; say("x +.30, patch by patch, light over traced:"); [say(int(ix[j]), f"traced {float(t[ix[j]].sum()):.4f}", *(f"{n} {float(v[ix[j]].sum() / t[ix[j]].sum()):.2f}" for n, v in keep.items()), "normal", (g.x[ix[j], 3:6] * 100).round().int().tolist()) for j in o]
say("squared error of the vase as a part of all patches' at x +.30:", {n: f"{100 * float((v - t)[on].square().sum() / (v - t).square().sum()):.4f} %" for n, v in keep.items()}); sys.stdout.flush(); os._exit(0)
