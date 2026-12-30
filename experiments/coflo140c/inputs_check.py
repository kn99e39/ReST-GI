"""inputs_check.py: LR3 at rest: the same generators on the form factors and the source state of the renderer that makes the pictures: light per patch and place against 64 traced records; form factors kept for a comparison with those of the training."""
from scene import *                                                     # noqa: F403  (first)
import generators as G
scene = Scene("lr3").compile(); scene.place({}); G.bodies(scene.objects); P = scene.carrier.NP
r = FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, GlobalGenerator().to("cuda").eval(), (scene.features, scene.frame), clusters=True); r.factors = None; r.coupling.update()
g = r.coupling.patch_geometry(*r.local); s = r.points.add(r.adapter, r.states.incident(moments=True), r.seed, None); m = s.moments.view(P, -1, 5, 3).float(); del s; gc.collect(); torch.cuda.empty_cache()
rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone()); area = scene.carrier.patch_area[:P].float().cuda(); G.label(g, rest, area, r.coupling.exposure.exposed.float())
W = [5825, 5824, 5814, 5803, 5792, 5781, 5770]; Y = torch.load(Path(os.environ["COFLO140C_REFS"]).parent / "traced" / "rest_places_lr3.pt").cuda().sum(3).double(); y = Y.mean(0)
seen_ = torch.as_tensor(np.bincount(np.maximum(np.load(Path(os.environ["COFLO140C_REFS"]).parent / "seen" / "partition_lr3.npz")["rest|patch"].reshape(-1), 0), minlength=P) > 0, device="cuda"); off = lambda x: 100 * math.sqrt(max(float(((x - Y[0])[seen_] * (x - Y[1])[seen_]).sum()), 0) / float((Y[0] * Y[1])[seen_].sum()))
torch.save(dict(F=g.F.half().cpu(), x=g.x.cpu(), bare=g.bare.cpu(), m=m[:, :, 0].sum((1, 2)).cpu()), Path(os.environ["COFLO140C_KEPT"]) / "inputs_renderer_lr3.pt"); say("row sums of the wall patches", [round(float(v), 3) for v in g.F.sum(1)[W]], "source light in all %.4f" % float(m[:, :, 0].sum()))
for spec in sys.argv[1:]:
    k, path = spec.split("=", 1); model = G.load(path)[0].requires_grad_(False)
    with torch.no_grad(): x = torch.cat([v[1] for _, v in GT.predict_bins(model, SimpleNamespace(geo=g, spatial=scene.spatial, layout=None, boundary=None, moments=m), scene.operators, places=True)]).sum(2).double()
    say(k, "seen patches: per place %.2f %%, in sum %.2f %%" % (off(x), 100 * float((x.sum(1) - y.sum(1))[seen_].norm() / y.sum(1)[seen_].norm())), "| light in all %.3f" % float(x.sum() / y.sum()), "| wall patches", [round(float(x[i].sum() / y[i].sum()), 3) for i in W], *(("| by the relay", [round(1e3 * float(model.relay(g, m)[i].sum()), 1) for i in W]) if hasattr(model, "relay") else ()))
sys.stdout.flush(); os._exit(0)
