"""tests.py SCENE OUT LABEL=FILE ..: the tests of moves.json for trained candidates, on the present relation. all: every patch; seen: those that the camera sees with nothing moved; object: the moved one. renewed: share of the object's
patches whose c and a would be made again (token further than 0.1 from that at rest; for a plain generator also turned)."""
from base import *                                                      # noqa: F403
import generators as G
b = setup(sys.argv[1]); car = b.car; G.bodies(b.scene.objects); area = car.patch_area[:b.P].float().cuda(); every = torch.ones(b.P, dtype=torch.bool, device="cuda")
seen = torch.as_tensor(np.bincount(np.maximum(np.load(Path(__file__).parent / "data" / "seen" / f"partition_{sys.argv[1]}.npz")["rest|patch"].reshape(-1), 0), minlength=b.P) > 0, device="cuda")
models = {k: G.load(p)[0].requires_grad_(False) for k, p in (s.split("=", 1) for s in sys.argv[3:])}; rows = {k: {} for k in models}; first = {}
g, m = b.inputs({}); rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone())
for n in b.names:
    moves, on = b.scene.test(n)
    if n != "rest": g = m = None; g, m = b.inputs(moves)
    G.label(g, rest, area, G.bare_share(b.fast.r.coupling.exposure, b.P)); y = b.truth(n)
    for k, model in models.items():
        with torch.no_grad():
            record = SimpleNamespace(geo=g, spatial=b.scene.spatial, layout=None, boundary=None, moments=m)
            torch.cuda.synchronize(); t0 = time.perf_counter(); t = model.tokens(g); z = model.receiver_latent(t, model.sender_latent(t, g, m)); torch.cuda.synchronize(); ms = 1e3 * (time.perf_counter() - t0)
            x = torch.cat([v for _, v in GT.predict_bins(model, record, b.scene.operators, state=(t, z))]).sum(1)
        if n == "rest": first[k] = t.clone()
        gone = torch.linalg.vector_norm(t - first[k], dim=1) / torch.linalg.vector_norm(first[k], dim=1) > .1
        if getattr(model, "kind", "plain") == "plain": gone |= torch.linalg.vector_norm((g.x[:, 3:9] - rest.x[:, 3:9]).view(-1, 2, 3), dim=2).amax(1) > .1
        rows[k][n] = dict(all=off(x, y, every), open=off(x, y, g.bare > .5), object_open=off(x, y, on & (g.bare > .5)), seen=off(x, y, seen), object=off(x, y, on), renewed=float(gone[on].float().mean()) if on.any() else None, light=float(x.sum() / y.mean(0).sum()), ms=ms)
    say(n, " | ".join(f"{k}: " + " ".join(f"{a} {100 * v:.1f}" for a, v in r[n].items() if v is not None and a != "ms") + f" {r[n]['ms']:.1f} ms" for k, r in rows.items()))
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1)); say("OK"); sys.stdout.flush(); os._exit(0)
