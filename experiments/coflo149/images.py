"""images.py scene out.npz: camera images after the edit of WL148 (results/coflo148/final/edit_<scene>.json: every object and the lamp of the scene moved, with a
path-traced reference), first-hit readout, 256 x 256, 64 camera samples, the same samples for every state. The states differ in the Global state alone:

  new        all factors made again at the edited pose (the control of the kept ones)
  kept       the factors of the start pose, made again where coflo.transport.kept_factors asks for it (the default of a state build)
  stale      the factors of the start pose for all patches
  explicit   the orders that the generator stands for, one after the other by the same responses and links (the control without a generator)
  without    no Global state: what the learned part brings to the picture
"""

import sys

from lib149 import *                                            # noqa: F401,F403

from coflo.transport.kept_factors import KeptFactors

scene, out = sys.argv[1:3]
r = Room(scene)
images, facts = {}, {}


def show(name, s, E):
    r.hold(r.compose(s, E))
    images[f"{name}_direct"], images[f"{name}_state"] = (np.asarray(v, dtype=np.float32) for v in r.image())


geometry, s = r.geometry(), r.source()
kept = KeptFactors(r.gen, r.states).follow(geometry)
show("start", s, r.learned(geometry, s))
report = r.stand(json.load(open(ROOT / f"results/coflo148/final/edit_{scene}.json")))
facts["links_kept"] = report["entries_kept"] / report["entries"]
geometry, s = r.geometry(), r.source()
stale = object.__new__(KeptFactors)
stale.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in kept.__dict__.items()})
stale.tolerance, stale.pose = float("inf"), geometry.x[:, :stale.pose.shape[1]].clone()
show("new", s, r.learned(geometry, s))
show("kept", s, kept.incident(geometry, s))
facts["renewed"] = kept.renewed / int(r.car.NP)
facts["largest_change"] = kept.report()["largest_change"]
show("stale", s, stale.incident(geometry, s))
assert stale.renewed == 0
show("explicit", s, r.explicit(r.source(whole=True)))
zero = r.states.incident()
show("without", s, zero)
np.savez(out, **images, **facts)
total = {n: images[f"{n}_direct"].astype(np.float64) + images[f"{n}_state"] for n in ("new", "kept", "stale", "explicit", "without")}
R = np.load(ROOT / f"results/coflo148/final/edit_ref_{scene}.npz")
ref = R["image"].astype(np.float64) if "image" in R.files else sum(R[k].astype(np.float64) for k in ("n0", "d1", "c1", "h"))
ref = ref.reshape(total["new"].shape)
off = lambda a, b: (100 * float(np.sqrt((((a - b).mean(-1)) ** 2).mean()) / b.mean()), 100 * float((a - b).mean() / b.mean()))
for n, v in total.items():
    print(f"{scene} {n:9s} against the reference rms {off(v, ref)[0]:.3f} % mean {off(v, ref)[1]:+.3f} % | against new rms {off(v, total['new'])[0]:.4f} % largest pixel {100 * np.abs((v - total['new']).mean(-1)).max() / total['new'].mean():.3f} %")
print(f"{scene} renewed {facts['renewed']:.3f}, largest change of a kept token {facts['largest_change']:.3f}, links kept {facts['links_kept']:.3f}")
sys.stdout.flush()
os._exit(0)
