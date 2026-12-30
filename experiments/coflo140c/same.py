"""same.py SCENE LABEL=FILE ..: the runtime of run.py against the generator as it is trained (generators.py) on the same source state: the largest difference of the added state."""
from scene import *                                                     # noqa: F403  (first)
import generators as G
import run
from coflo.transport.split_states import INCIDENT, Modes, SplitField

scene = Scene(sys.argv[1]).compile(); scene.place({}); G.bodies(scene.objects)
r = FirstHitRenderer(scene.adapter, scene.carrier, scene.operators, scene.spatial, GlobalGenerator().to("cuda").eval(), (scene.features, scene.frame), clusters=True); r.factors = None
r.coupling.update(); g = r.coupling.patch_geometry(*r.local); rest = SimpleNamespace(x=g.x.clone(), bin_world=g.bin_world.clone())
moments = torch.rand((scene.carrier.NP, scene.carrier.NB, 5, 3), generator=torch.Generator("cuda").manual_seed(3), device="cuda") * (torch.rand((scene.carrier.NP, scene.carrier.NB, 1, 1), device="cuda") < .1)
source = SimpleNamespace(moments=moments)
for spec in sys.argv[2:]:
    label, path = spec.split("=", 1)
    m = (G.load(path)[0] if path not in G.KINDS else G.make(path, octaves=10, by_place=True, **(dict(follow=True) if "follow" in label else dict(own_of=scene.carrier.NP, sees=int(G.BODY.max()) + 1, RHO=64, sharp="sharp" in label, hats="hats" in label, spots="spots" in label, whole="whole" in label, apart="apart" in label, steps=2 if "apart" in label else 8, by_bare="bare" in label, bounded="flow" if "flow" in label else "sum") if "sees" in label else {})).cuda()).requires_grad_(False).eval()
    runs = run.runtime(m, r, rest); modes = Modes(r.states.split, m); e = torch.rand((scene.carrier.NP, 49), device="cuda"); g.arrive = G.spread(e); runs.arrive = e; a = runs.incident(g, source); b = SplitField.unset(r.states.split, INCIDENT)
    with torch.no_grad():
        k = m.tokens(g); z = m.sender_latent(k, g, moments); of = lambda patches: torch.cat([m.coefficients(k, g, z, p) for p in patches.split(512)])
        modes.flat(b, slice(None), of(r.states.split.flat_patches).sum(1), False); modes.directed(b, of(torch.cat((r.states.split.full_patches, r.states.split.lobed_patches))), add=False)
    x, y = a.values.double(), b.values.double(); say(label, "relative difference %.2e" % float((x - y).norm() / y.norm()), "largest %.2e of the largest" % float((x - y).abs().max() / y.abs().max()))
sys.stdout.flush(); os._exit(0)
