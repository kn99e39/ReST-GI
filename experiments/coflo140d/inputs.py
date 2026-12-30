"""inputs.py SCENE OUT.pt: what a generator reads (form factors, features, source moments) at rest and at two tests, by the lean renderer of the code on the path: the present one (train.Inputs), or fast.Lean of worklog 140B where that is on the path
(COFLO140D_OLD=1). inputs.py --compare A.pt B.pt: how far the two are apart."""
import os, sys
if sys.argv[1] == "--compare":
    import torch
    a, b = (torch.load(p, map_location="cpu") for p in sys.argv[2:4]); off = lambda x, y: 100 * float((x.double() - y.double()).norm() / x.double().norm())
    for n in a: print(f"{n}: form factors {off(a[n]['F'], b[n]['F']):.2f} %, sums of the rows {off(a[n]['F'].sum(1), b[n]['F'].sum(1)):.2f} %, features {off(a[n]['x'][:, 9:], b[n]['x'][:, 9:]):.3f} %, moments {off(a[n]['m'], b[n]['m']):.2f} %, flux per patch {off(a[n]['m'][:, :, 0].sum(1), b[n]['m'][:, :, 0].sum(1)):.3f} %")
    sys.exit()
if os.environ.get("COFLO140D_OLD"):
    from placements import *                                            # noqa: F403  (experiments/coflo140b)
    from coflo.transport.generator import GlobalGenerator
    s = Scene(sys.argv[1]).compile(); s.place({}); f = Lean(s, GlobalGenerator().to("cuda").eval(), small=.04 if s.name == "bmw27" else None, quick=False)
else:
    from train import *                                                 # noqa: F403
    s = Scene(sys.argv[1]).compile(); s.place({}); f = Inputs(s)
out = {}
for n in ["rest"] + [t["name"] for t in MOVES[s.name]["tests"]][1:4:2]:
    s.place(s.test(n)[0]); g, m = f.inputs(); out[n] = dict(F=g.F.cpu().clone(), x=g.x.cpu().clone(), m=m.moments.view(s.carrier.NP, s.carrier.NB, 5, 3).float().cpu().clone()); say(n, f.facts)
torch.save(out, sys.argv[2]); sys.stdout.flush(); os._exit(0)
