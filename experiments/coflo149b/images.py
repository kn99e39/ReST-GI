"""images.py scene seed out.npz: images after one edit of every movable object of a scene, first-hit readout, 256 x 256, 64 camera samples, the same samples for every state:

  before   the start pose
  new      the state composed in full at the edited pose (the control)
  t        patches whose outgoing light G has changed by no more than t (relative L2 over the patch, 0.01, 0.03 and 0.1) send what they sent before the edit: J' = C G'
  stale    all patches send what they sent before the edit, through the links of the edited pose: J' = C G of the start pose
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib149b import *                                           # noqa: E402,F401,F403

scene, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
r = Room(scene)
first = KeptFactors(r.gen, r.states)
old, start, images, facts = Build(r, first), r.b.config(), {}, {}


def show(name, values):
    r.hold(r.read.field(values))
    images[f"{name}_direct"], images[f"{name}_state"] = (np.asarray(v, dtype=np.float32) for v in r.image())


show("before", old.R)
objects = [n for n in start if not n.startswith("light")]
for label, name, amount, config in drawn(r, len(objects), seed, lights=False, start=start, moves=(.1, .3), turns=(20, 60)):
    r.stand(start)
    r.stand(config)
    k = object.__new__(KeptFactors)
    k.__dict__.update({n: v.clone() if torch.is_tensor(v) else v for n, v in first.__dict__.items()})
    new = Build(r, k, old.received)
    show(f"{name}|new", new.R)
    change = torch.nan_to_num(r.change("G", old.G, new.G))
    total = lambda what: images[f"{name}|{what}_direct"].astype(np.float64) + images[f"{name}|{what}_state"]
    for t in (.01, .03, .1, float("inf")):
        keep = change <= t
        J = r.C(r.field(r.mix(old.G, new.G, keep, OUTGOING), OUTGOING), unread=r.chain.unread).values
        what = "stale" if t == float("inf") else str(t)
        show(f"{name}|{what}", r.read_state(J))
        d, n = (total(what) - total("new")).mean(-1), total("new").mean()
        facts[f"{name}|{what}"] = np.array([float((~keep).float().mean()), 100 * np.sqrt((d ** 2).mean()) / n, 100 * np.abs(d).max() / n])
        print(f"{scene} {label}: t {what}: {100 * facts[f'{name}|{what}'][0]:.1f} % of the patches send anew, image rms {facts[f'{name}|{what}'][1]:.4f} %, largest pixel {facts[f'{name}|{what}'][2]:.3f} %", flush=True)
    d, n = (images["before_direct"].astype(np.float64) + images["before_state"] - total("new")).mean(-1), total("new").mean()
    facts[f"{name}|label"] = np.array(label)
    del new, J
np.savez(out, objects=np.array(objects), **images, **{f"facts:{k}": v for k, v in facts.items()})
sys.stdout.flush()
os._exit(0)
