"""images.py scene out.npz: camera images after the edit of WL148 (results/coflo148/final/edit_<scene>.json: every object and the lamp of the scene moved, with a
path-traced reference), first-hit readout, 256 x 256, 64 camera samples, the same samples for every state, as experiments/coflo149/images.py. The states differ in
the Global state alone:

  new     all factors made again at the edited pose (the control of the kept ones)
  bins    the factors of the start pose, made again where coflo.transport.kept_factors asks for it (the default of a state build)
  whole   the same by the rule of WL149
  none    c and a of the start pose on all patches, Q and P anew
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import *                                             # noqa: E402,F401,F403

scene, out = sys.argv[1:3]
r = Room(scene)
images, facts = {}, {}


def show(name, s, E):
    r.hold(r.compose(s, E))
    images[f"{name}_direct"], images[f"{name}_state"] = (np.asarray(v, dtype=np.float32) for v in r.image())


geometry, s = r.geometry(), r.source()
rules = dict(bins=KeptFactors(r.gen, r.states).follow(geometry), whole=WholePatch(r.gen, r.states).follow(geometry), none=KeptFactors(r.gen, r.states, float("inf")).follow(geometry))
show("start", s, r.learned(geometry, s))
facts["links_kept"] = (lambda q: q["entries_kept"] / q["entries"])(r.stand(json.load(open(ROOT / f"results/coflo148/final/edit_{scene}.json"))))
geometry, s = r.geometry(), r.source()
show("new", s, r.learned(geometry, s))
for name, k in rules.items():
    show(name, s, k.incident(geometry, s))
    facts[f"renewed_{name}"], facts[f"change_{name}"] = k.renewed / int(r.car.NP), k.report()["largest_change"]
assert facts["renewed_none"] == 0
np.savez(out, **images, **facts)
total = {n: images[f"{n}_direct"].astype(np.float64) + images[f"{n}_state"] for n in ("new", *rules)}
R = np.load(ROOT / f"results/coflo148/final/edit_ref_{scene}.npz")
ref = (R["image"].astype(np.float64) if "image" in R.files else sum(R[k].astype(np.float64) for k in ("n0", "d1", "c1", "h"))).reshape(total["new"].shape)
off = lambda a, b: (100 * float(np.sqrt((((a - b).mean(-1)) ** 2).mean()) / b.mean()), 100 * float((a - b).mean() / b.mean()))
for n, v in total.items():
    print(f"{scene} {n:6s} against the reference rms {off(v, ref)[0]:.3f} % mean {off(v, ref)[1]:+.3f} % | against new rms {off(v, total['new'])[0]:.4f} % largest pixel {100 * np.abs((v - total['new']).mean(-1)).max() / total['new'].mean():.3f} %"
          + (f" | made again {100 * facts[f'renewed_{n}']:.1f} %" if n in rules else ""))
sys.stdout.flush()
os._exit(0)
